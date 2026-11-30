"""One motion package -> one QC record and, when it passes every gate, one Holosoma motion clip.

The stages are the cascaded retargeting pipeline that made the HiPHI part of the Holosoma-Local corpus: calibrated
50 Hz targets, GMR (mink IK with self- and ground-collision avoidance), causal One-Euro smoothing of the joints, spike
repair, a contact-aware root-height lift, conversion to the Holosoma schema and the admission gates, all evaluated on
the stored float32 clip.
"""

from __future__ import annotations

import dataclasses
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np

from holosoma_retargeting.cascaded_retargeting import bvh_source, qc
from holosoma_retargeting.cascaded_retargeting.bvh import Array
from holosoma_retargeting.cascaded_retargeting.config import PipelineConfig
from holosoma_retargeting.cascaded_retargeting.gmr import GmrRetargeter
from holosoma_retargeting.cascaded_retargeting.motion import FPS, HolosomaMotionWriter
from holosoma_retargeting.cascaded_retargeting.smoothing import one_euro_filter
from holosoma_retargeting.cascaded_retargeting.spike_repair import repair_kinematic_spikes
from holosoma_retargeting.cascaded_retargeting.support import (
    contact_aware_root_z_correction,
    floating_by_body,
    floating_metrics,
)

QC_SCHEMA = "holosoma-cascaded-retarget-qc-v2"


@dataclasses.dataclass
class ClipResult:
    record: dict[str, Any]
    arrays: dict[str, Array] | None


class Evaluator:
    """QC of retargeted qpos on one G1 scene; reused across clips by a worker process."""

    def __init__(self, scene_xml: Path, config: PipelineConfig) -> None:
        self.scene_xml = scene_xml
        self.config = config
        self.auditor = qc.CollisionAuditor(scene_xml)
        self.writer = HolosomaMotionWriter(scene_xml)

    def evaluate(self, qpos: Array, contacts: dict[str, Array]) -> ClipResult:
        config = self.config
        repair = config.repair
        if qpos.ndim != 2 or qpos.shape[1] != 36 or len(qpos) < 2 or not np.isfinite(qpos).all():
            raise ValueError(f"invalid qpos of shape {qpos.shape}")
        if not np.allclose(np.linalg.norm(qpos[:, 3:7], axis=1), 1.0, atol=1.0e-5):
            raise ValueError("qpos root quaternion is not normalized")
        spike_report = None
        if repair.spike_repair:
            qpos, spike_report = repair_kinematic_spikes(
                qpos,
                fps=FPS,
                limits=config.gates.kinematic_limits(),
                joint_lower=self.auditor.joint_lower,
                joint_upper=self.auditor.joint_upper,
                max_extension_frames=repair.spike_repair_max_extension_frames,
            )
        joint_limits = qc.joint_limit_metrics(
            qpos, self.auditor.joint_lower, self.auditor.joint_upper, self.writer.joint_names
        )
        bodies = [str(body) for body in contacts["contact_bodies"]]
        matrix = np.asarray(contacts["contact_matrix"], dtype=bool)
        if matrix.shape != (len(bodies), len(qpos)):
            raise ValueError("source contact traces and qpos have different frame counts")
        source_contact = {body: matrix[index] for index, body in enumerate(bodies)}
        hand_leg = {
            str(hand): np.asarray(contacts["hand_leg_matrix"][index], dtype=bool)
            for index, hand in enumerate(contacts["hand_leg_bodies"])
        }
        heights = self.auditor.ground_heights(qpos)
        all_min_z = np.minimum(heights["nonfoot"], np.minimum(heights["left_foot"], heights["right_foot"]))
        body_z = {body: heights[f"body:{body}"] for body in bodies}
        correction, projection = contact_aware_root_z_correction(
            all_min_z,
            body_z,
            source_contact,
            target_clearance_m=repair.ground_clearance_m,
            airborne_clearance_m=repair.airborne_clearance_m,
            fps=FPS,
            max_correction_m=repair.max_root_z_correction_m,
            max_velocity_m_s=repair.max_root_z_correction_speed_m_s,
            max_acceleration_m_s2=repair.max_root_z_correction_acceleration_m_s2,
            penetration_tolerance_m=config.gates.max_nonfoot_ground_depth_m,
        )
        projected = qpos.copy()
        projected[:, 2] += correction
        support_floating = floating_by_body(source_contact, {body: body_z[body] + correction for body in body_z})
        arrays = self.writer.arrays(projected)
        validation = self.writer.validate(arrays)
        stored = np.asarray(arrays["joint_pos"], dtype=np.float64)
        collision = self.auditor.audit(stored, hand_leg)
        gates = config.gates
        floating = {
            side: floating_metrics(
                source_contact[f"{side.title()}Foot"], collision["foot_min_z_m"][side], gates.floating_foot_height_m
            )
            for side in ("left", "right")
        }
        kinematics = qc.kinematic_metrics(
            arrays["joint_vel"], self.writer.joint_names, gates.accel_sign_flip_deadband_rad_s2
        )
        structural, quality = qc.gate_reasons(
            gates,
            frames=len(stored),
            validation=validation,
            collision=collision,
            floating=floating,
            support_floating=support_floating,
            kinematics=kinematics,
            spike_repair=spike_report,
        )
        exemption = collision["self_collision_exemption"]
        record = {
            "status": "success",
            "frames": int(validation["frames"]),
            "fps": FPS,
            "structural_pass": not structural,
            "quality_pass": not structural and not quality,
            "structural_failure_reasons": structural,
            "quality_failure_reasons": quality,
            "validation": validation,
            "collision": {"ground": collision["ground"], "self": collision["self"]},
            "left_foot_min_z_m": qc.quantiles(collision["foot_min_z_m"]["left"]),
            "right_foot_min_z_m": qc.quantiles(collision["foot_min_z_m"]["right"]),
            "self_collision_exemption": {
                "max_depth_m": exemption["max_depth_m"],
                "max_depth_non_exempt_m": exemption["max_depth_non_exempt_m"],
                "non_exempt_frames_gt_report": int(
                    np.count_nonzero(exemption["non_exempt_frames_by_depth"] > gates.self_collision_report_depth_m)
                ),
                "exempt_frame_count": exemption["exempt_frame_count"],
                "max_exempt_depth_m": exemption["max_exempt_depth_m"],
            },
            "root_z_projection": projection,
            "source_contact": {"ground_z_m": float(contacts["ground_z_m"]), **floating},
            "support_floating": support_floating,
            "joint_limits": joint_limits,
            "kinematics": kinematics,
            "pose_fidelity": qc.pose_fidelity_metrics(
                contacts["source_joint_positions"],
                tuple(str(name) for name in contacts["source_joint_names"]),
                arrays["body_pos_w"],
            ),
            "spike_repair": spike_report,
        }
        return ClipResult(record, arrays)


def _failure(status: str, error: BaseException) -> ClipResult:
    return ClipResult(
        {
            "status": status,
            "error": repr(error),
            "traceback": traceback.format_exc(),
            "structural_pass": False,
            "quality_pass": False,
            "structural_failure_reasons": [status],
            "quality_failure_reasons": [],
        },
        None,
    )


def _reasons(record: dict[str, Any]) -> set[str]:
    return set(record["structural_failure_reasons"]) | set(record["quality_failure_reasons"])


def process_package(directory: Path, evaluator: Evaluator) -> ClipResult:
    """Retarget one package and admit or reject it."""
    config = evaluator.config
    started = time.time()
    header: dict[str, Any] = {"schema": QC_SCHEMA, "motion_id": directory.name}
    try:
        package = bvh_source.load_package(directory)
        header.update(
            source_sha256=package.sha256,
            source_frames=package.frames,
            source_fps=package.fps,
            mirrored=package.mirrored,
            actor_id=package.metadata.get("actor_id"),
            frame_lu=package.metadata.get("frame_lu"),
        )
        targets = bvh_source.retarget_targets(package)
        raw = GmrRetargeter(evaluator.scene_xml, config.gmr).retarget(targets.frames)
    except Exception as error:
        result = _failure("retarget_failed", error)
        result.record = {**header, **result.record, "elapsed_seconds": time.time() - started}
        return result
    smoothing = config.smoothing
    smoothed = raw.copy()
    if smoothing.enabled:
        smoothed[:, 7:] = one_euro_filter(
            raw[:, 7:],
            fps=FPS,
            mincutoff_hz=smoothing.mincutoff_hz,
            beta=smoothing.beta,
            dcutoff_hz=smoothing.dcutoff_hz,
        )
    try:
        result = evaluator.evaluate(smoothed, targets.contacts)
    except Exception as error:
        result = _failure("processing_failed", error)
    if (
        smoothing.enabled
        and smoothing.guard
        and result.record["status"] == "success"
        and not result.record["quality_pass"]
    ):
        try:
            unsmoothed = evaluator.evaluate(raw, targets.contacts)
        except Exception:
            unsmoothed = None
        if unsmoothed is not None:
            introduced = _reasons(result.record) - _reasons(unsmoothed.record)
            if introduced:
                unsmoothed.record["smoothing_reverted"] = True
                unsmoothed.record["smoothing_reverted_gates"] = sorted(introduced)
                result = unsmoothed
            else:
                result.record["smoothing_reverted"] = False
    result.record = {**header, **result.record, "elapsed_seconds": time.time() - started}
    return result
