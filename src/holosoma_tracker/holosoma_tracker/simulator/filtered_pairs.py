"""IsaacSim of the Holosoma trackers with the G1's pelvis / hip_roll self-collision pairs filtered.

The trackers train with self-collision on. In the G1 URDF's geometry the pelvis sphere and each hip_roll capsule
interpenetrate once hip flexion passes about 83 degrees, so sitting, getting up and deep squats produce a pelvis /
hip_roll self-contact that the undesired-contact penalty counts on three bodies. This simulator filters the two pairs
(``G1_PELVIS_HIP_ROLL_PAIRS``); the MuJoCo variant of the recipe excludes the same pairs from the MJCF.

The filter is a ``UsdPhysics.FilteredPairsAPI`` on the first body of each pair targeting the second, authored on the
env_0 robot before the environments are cloned, so every clone inherits it with its own body paths (checked on the
first and the last environment). Under GPU PhysX the two pairs filter the whole {pelvis, left hip_roll, right hip_roll}
cluster: the left / right hip_roll capsules stop colliding with each other as well. Those two overlap on about 0.02% of
corpus frames, against about 4% for the pelvis / hip_roll pairs. Every other self-collision pair is unchanged.

The class keeps the name ``IsaacSim``: the simulator type is derived from the class name.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
from loguru import logger

from holosoma_tracker.config_values.robot import G1_PELVIS_HIP_ROLL_PAIRS
from holosoma_tracker.simulator.isaacsim import IsaacSim as TrackerIsaacSim

ENV0_ROBOT = "/World/envs/env_0/Robot"


def author_filtered_pairs(stage: Any, robot_prim_path: str, pairs: Sequence[tuple[str, str]]) -> list[tuple[str, str]]:
    """Filter collisions between each ``(body_a, body_b)`` under ``robot_prim_path``; returns the authored pairs."""
    from pxr import Sdf, UsdPhysics

    authored = []
    for body_a, body_b in pairs:
        prim_a = stage.GetPrimAtPath(f"{robot_prim_path}/{body_a}")
        prim_b = stage.GetPrimAtPath(f"{robot_prim_path}/{body_b}")
        if not prim_a.IsValid() or not prim_b.IsValid():
            raise ValueError(f"filtered pair {body_a}/{body_b}: no such body under {robot_prim_path}")
        relationship = UsdPhysics.FilteredPairsAPI.Apply(prim_a).CreateFilteredPairsRel()
        relationship.AddTarget(Sdf.Path(f"{robot_prim_path}/{body_b}"))
        authored.append((body_a, body_b))
    return authored


def filtered_pair_targets(stage: Any, robot_prim_path: str, body: str) -> list[str]:
    """The composed ``FilteredPairsAPI`` targets of one body, relative to ``robot_prim_path``."""
    from pxr import UsdPhysics

    prim = stage.GetPrimAtPath(f"{robot_prim_path}/{body}")
    if not prim.IsValid() or not prim.HasAPI(UsdPhysics.FilteredPairsAPI):
        return []
    targets = UsdPhysics.FilteredPairsAPI(prim).GetFilteredPairsRel().GetTargets()
    prefix = robot_prim_path.rstrip("/") + "/"
    return sorted(str(t).removeprefix(prefix) for t in targets)


def expected_targets(pairs: Sequence[tuple[str, str]]) -> dict[str, list[str]]:
    """``{body_a: sorted body_b targets}`` of ``pairs``."""
    expected: dict[str, list[str]] = {}
    for body_a, body_b in pairs:
        expected.setdefault(body_a, []).append(body_b)
    return {body: sorted(targets) for body, targets in expected.items()}


class IsaacSim(TrackerIsaacSim):
    """The tracker IsaacSim with ``filtered_body_pairs`` filtered out of the robot's self-collisions."""

    filtered_body_pairs: tuple[tuple[str, str], ...] = G1_PELVIS_HIP_ROLL_PAIRS

    def _bind_robot_link_material(self) -> None:
        # Runs once the env_0 robot is spawned and before the environments are cloned (core IsaacSim._setup_scene).
        super()._bind_robot_link_material()
        import isaacsim.core.utils.stage as stage_utils

        authored = author_filtered_pairs(stage_utils.get_current_stage(), ENV0_ROBOT, self.filtered_body_pairs)
        logger.info(f"Filtered robot self-collision pairs on {ENV0_ROBOT}: {authored}")

    def create_envs(  # type: ignore[override]
        self, num_envs: int, env_origins: torch.Tensor, base_init_state: torch.Tensor
    ) -> Any:
        result = super().create_envs(num_envs, env_origins, base_init_state)
        import isaacsim.core.utils.stage as stage_utils

        stage = stage_utils.get_current_stage()
        for env_id in sorted({0, num_envs - 1}):
            root = f"/World/envs/env_{env_id}/Robot"
            for body, targets in expected_targets(self.filtered_body_pairs).items():
                found = filtered_pair_targets(stage, root, body)
                if found != targets:
                    raise RuntimeError(f"{root}/{body}: filtered pairs {found}, expected {targets}")
        logger.info(f"Filtered robot self-collision pairs verified on env_0 and env_{num_envs - 1}")
        return result


__all__ = ["IsaacSim", "author_filtered_pairs", "expected_targets", "filtered_pair_targets"]
