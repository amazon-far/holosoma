# The IK solve below is adapted from GMR, General Motion Retargeting (https://github.com/YanjieZe/GMR) at
# bb1bbe40774794fceb2a7c579a3464a28e68c844, general_motion_retargeting/motion_retarget.py, MIT License,
# Copyright 2025 Yanjieze. Modified: reduced to one IK table, keyword arguments for mink 1.1, no printing, an
# in-solver self- and ground-collision limit, a posture task and a fixed initialization. ``_CollisionLimit`` adapts
# ``mink.CollisionAvoidanceLimit`` from mink (https://github.com/kevinzakka/mink) 1.1.0 by Kevin Zakka,
# Apache-2.0. Modified: the bound is in displacement units and ground-root pairs are kept. See THIRD_PARTY_LICENSES.
"""Per-frame IK retargeting of the calibrated source targets onto the G1 (GMR on mink)."""

from __future__ import annotations

import itertools
from pathlib import Path
from typing import Any

import mink
import mujoco
import numpy as np
from mink.limits.collision_avoidance_limit import (
    _is_pass_contype_conaffinity_check,
    _is_welded_together,
    compute_contact_normal_jacobian,
)
from mink.limits.limit import Constraint
from scipy.spatial.transform import Rotation

from holosoma_retargeting.cascaded_retargeting import soma_assets
from holosoma_retargeting.cascaded_retargeting.bvh import Array
from holosoma_retargeting.cascaded_retargeting.config import GROUND_GEOM, GmrConfig, robot_collision_geoms


def ik_table(config: GmrConfig) -> dict[str, tuple[str, float, float, Array, Array]]:
    """G1 body -> (source joint, position weight, orientation weight, position offset, rotation offset wxyz).

    Sorted by G1 body name: the order of the IK tasks, which the QP's row order follows.
    """
    soma = soma_assets.tables()
    table = {}
    for name, (body, position_weight, orientation_weight) in soma.ik_map.items():
        if name in ("LeftFoot", "RightFoot"):
            orientation_scale = config.feet_orientation_scale
        elif name in ("Hips", "Chest"):
            orientation_scale = config.core_orientation_scale
        elif name in ("LeftForeArm", "LeftHand", "RightForeArm", "RightHand"):
            orientation_scale = config.hand_orientation_scale
        else:
            orientation_scale = 0.0
        position_scale = config.pelvis_position_scale if name == "Hips" else 1.0
        if not 0.0 <= orientation_scale <= 1.0 or not 0.0 < position_scale <= 1.0:
            raise ValueError(f"{name}: orientation scales must be in [0, 1] and position scales in (0, 1]")
        offset, (x, y, z, w) = soma.joint_offsets[name]
        table[body] = (
            name,
            position_weight * position_scale,
            orientation_weight * orientation_scale,
            np.asarray(offset, dtype=np.float64),
            np.asarray((w, x, y, z), dtype=np.float64),
        )
    return dict(sorted(table.items()))


class _CollisionLimit(mink.CollisionAvoidanceLimit):
    """``mink.CollisionAvoidanceLimit`` with its bound in the units of the QP variable, and ground pairs on the root.

    mink 1.1 solves for the configuration displacement ``dq`` but returns this limit's bound as a velocity,
    ``gain * (distance - margin) / dt``; at the 2 ms timestep of the G1 scene that is 500 times too loose and the
    limit never binds. Here the bound is ``gain * (distance - margin)``. mink also drops pairs between a body and
    its parent, which removes every pair between the ground (on the world body) and the floating root; those pairs
    are added back.
    """

    def _construct_geom_id_pairs(self, geom_pairs: Any) -> list[tuple[int, int]]:
        pairs: list[tuple[int, int]] = super()._construct_geom_id_pairs(geom_pairs)
        have = {tuple(sorted(pair)) for pair in pairs}
        for id_pair in self._collision_pairs_to_geom_id_pairs(geom_pairs):
            for geom_a, geom_b in itertools.product(*id_pair):
                body_a = int(self.model.geom_bodyid[geom_a])
                body_b = int(self.model.geom_bodyid[geom_b])
                if body_a == body_b or (body_a != 0 and body_b != 0):
                    continue
                key = tuple(sorted((int(geom_a), int(geom_b))))
                if key in have or _is_welded_together(self.model, geom_a, geom_b):
                    continue
                if not _is_pass_contype_conaffinity_check(self.model, geom_a, geom_b):
                    continue
                have.add(key)
                pairs.append((int(geom_a), int(geom_b)))
        return pairs

    def compute_qp_inequalities(self, configuration: mink.Configuration, dt: float) -> Constraint:
        model = self.model
        data = configuration.data
        upper_bound = np.full((self.max_num_contacts,), np.inf)
        coefficient_matrix = np.zeros((self.max_num_contacts, model.nv))
        distmax = self.collision_detection_distance
        min_dist = self.minimum_distance_from_collisions
        for idx, (geom1_id, geom2_id) in enumerate(self.geom_id_pairs):
            dist = mujoco.mj_geomDistance(model, data, geom1_id, geom2_id, distmax, self._fromto)
            if abs(dist - distmax) < 1e-12:
                continue
            row = compute_contact_normal_jacobian(
                model, data, geom1_id, geom2_id, self._fromto, self._normal, self._jac1, self._jac2
            )
            bound = self.gain * (dist - min_dist) if dist > min_dist else 0.0
            upper_bound[idx] = bound + self.bound_relaxation
            coefficient_matrix[idx] = (-1.0 if dist >= 0 else 1.0) * row
        return Constraint(G=coefficient_matrix, h=upper_bound)


class GmrRetargeter:
    """GMR's IK retargeter on a MuJoCo G1 scene, with the corpus' collision limit and posture regularization."""

    def __init__(self, scene_xml: Path, config: GmrConfig) -> None:
        self.config = config
        self.model = mujoco.MjModel.from_xml_path(str(scene_xml))
        self.configuration = mink.Configuration(self.model)
        self.human_root_name = "Hips"
        self.scale_table = dict(soma_assets.tables().joint_scales)
        self.tasks: list[Any] = []
        self.task_by_joint: dict[str, Any] = {}
        self.position_offsets: dict[str, Array] = {}
        self.rotation_offsets: dict[str, Any] = {}
        for body, (name, position_weight, orientation_weight, offset, rotation) in ik_table(config).items():
            if position_weight == 0 and orientation_weight == 0:
                continue
            task = mink.FrameTask(
                frame_name=body,
                frame_type="body",
                position_cost=position_weight,
                orientation_cost=orientation_weight,
                lm_damping=1,
            )
            self.task_by_joint[name] = task
            self.position_offsets[name] = offset
            self.rotation_offsets[name] = Rotation.from_quat(rotation, scalar_first=True)
            self.tasks.append(task)
        self.limits: list[Any] = [mink.ConfigurationLimit(self.model)]
        self.collision_limit = self._collision_limit()
        self.limits.append(self.collision_limit)

    def _collision_limit(self) -> _CollisionLimit:
        model = self.model
        geoms = robot_collision_geoms(model)
        if len(geoms) < 2:
            raise ValueError("the G1 scene has fewer than two robot collision geoms")
        geom_pairs: list[tuple[list[int], list[int]]] = [(geoms, geoms)]
        if self.config.ground_avoidance:
            ground = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, GROUND_GEOM)
            if ground < 0:
                raise ValueError(f"the G1 scene has no {GROUND_GEOM!r} geom")
            geom_pairs.append((geoms, [ground]))
        limit = _CollisionLimit(
            model,
            geom_pairs=geom_pairs,
            gain=self.config.collision_gain,
            minimum_distance_from_collisions=self.config.collision_min_distance_m,
            collision_detection_distance=self.config.collision_detection_distance_m,
        )
        if limit.max_num_contacts < 1:
            raise ValueError("collision avoidance produced no geom pairs")
        return limit

    def _scaled(self, frame: dict[str, list[Array]]) -> dict[str, list[Array]]:
        """Scale each target about the root in the world frame, then apply the effector offsets in the joint frame."""
        root_position, root_rotation = frame[self.human_root_name]
        scaled_root = self.scale_table[self.human_root_name] * root_position
        scaled = {self.human_root_name: [scaled_root, root_rotation]}
        for name, (position, rotation) in frame.items():
            if name in self.scale_table and name != self.human_root_name:
                scaled[name] = [(position - root_position) * self.scale_table[name] + scaled_root, rotation]
        result = {}
        for name, (position, rotation) in scaled.items():
            updated = (Rotation.from_quat(rotation, scalar_first=True) * self.rotation_offsets[name]).as_quat(
                scalar_first=True
            )
            offset = Rotation.from_quat(updated, scalar_first=True).apply(self.position_offsets[name])
            result[name] = [position + offset, updated]
        return result

    def _set_targets(self, frame: dict[str, list[Array]]) -> None:
        targets = self._scaled({name: [np.asarray(p), np.asarray(q)] for name, (p, q) in frame.items()})
        for name, task in self.task_by_joint.items():
            position, rotation = targets[name]
            task.set_target(mink.SE3.from_rotation_and_translation(mink.SO3(rotation), position))

    def _error(self) -> float:
        return float(np.linalg.norm(np.concatenate([task.compute_error(self.configuration) for task in self.tasks])))

    def _step(self) -> None:
        dt = self.configuration.model.opt.timestep
        velocity = mink.solve_ik(
            self.configuration,
            self.tasks,
            dt,
            solver=self.config.solver,
            damping=self.config.damping,
            limits=self.limits,
        )
        self.configuration.integrate_inplace(velocity, dt)

    def solve(self, frame: dict[str, list[Array]]) -> Array:
        """One frame: a solve, then up to ``max_iterations`` more while the task error falls by more than 1e-3."""
        self._set_targets(frame)
        current = self._error()
        self._step()
        following = self._error()
        iterations = 0
        while current - following > 0.001 and iterations < self.config.max_iterations:
            current = following
            self._step()
            following = self._error()
            iterations += 1
        return np.asarray(self.configuration.data.qpos.copy())

    def retarget(self, frames: list[dict[str, list[Array]]]) -> Array:
        """``(T, 36)`` qpos (root position, root quaternion wxyz, 29 joints) for the 50 Hz targets."""
        if not frames:
            raise ValueError("the source has no frames")
        detection = self.collision_limit.collision_detection_distance
        self.collision_limit.collision_detection_distance = max(
            detection, self.config.initialization_detection_distance_m
        )
        try:
            for _ in range(self.config.initialization_steps):
                self.solve(frames[0])
        finally:
            self.collision_limit.collision_detection_distance = detection
        posture = None
        if self.config.posture_weight > 0.0:
            posture = mink.PostureTask(model=self.model, cost=self.config.posture_weight)
            self.tasks.append(posture)
        outputs = []
        for frame in frames:
            if posture is not None:
                posture.set_target(self.configuration.q.copy())
            outputs.append(self.solve(frame))
        qpos = np.stack(outputs)
        norms = np.linalg.norm(qpos[:, 3:7], axis=1, keepdims=True)
        if qpos.shape != (len(frames), 36) or np.any(norms <= 1.0e-12) or not np.isfinite(qpos).all():
            raise ValueError(f"GMR produced invalid qpos of shape {qpos.shape}")
        qpos[:, 3:7] /= norms
        return qpos
