"""IsaacSim of the Holosoma trackers with the G1's pelvis / hip_roll self-collision pairs filtered.

The trackers train with self-collision on. This simulator filters the pelvis / left hip_roll and pelvis / right
hip_roll pairs (``G1_PELVIS_HIP_ROLL_PAIRS``), which interpenetrate in deep hip flexion; the MuJoCo variant of the
recipe excludes the same pairs from the MJCF. The filter is a ``UsdPhysics.FilteredPairsAPI`` on the first body of each
pair targeting the second, authored on the env_0 robot before the environments are cloned, so every clone inherits it.
Under GPU PhysX the two pairs filter the whole {pelvis, left hip_roll, right hip_roll} cluster: the left / right
hip_roll pair stops colliding as well.

The class keeps the name ``IsaacSim``: the simulator type is derived from the class name.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from loguru import logger

from holosoma_tracker.config_values.robot import G1_PELVIS_HIP_ROLL_PAIRS
from holosoma_tracker.simulator.isaacsim import IsaacSim as TrackerIsaacSim

if TYPE_CHECKING:
    from holosoma.config_types.scene import PhysicsConfig

ENV0_ROBOT = "/World/envs/env_0/Robot"


def author_filtered_pairs(stage: Any, robot_prim_path: str, pairs: Sequence[tuple[str, str]]) -> None:
    """Filter collisions between each ``(body_a, body_b)`` under ``robot_prim_path``."""
    from pxr import UsdPhysics

    for body_a, body_b in pairs:
        prim_a = stage.GetPrimAtPath(f"{robot_prim_path}/{body_a}")
        prim_b = stage.GetPrimAtPath(f"{robot_prim_path}/{body_b}")
        if not prim_a.IsValid() or not prim_b.IsValid():
            raise ValueError(f"filtered pair {body_a}/{body_b}: no such body under {robot_prim_path}")
        relationship = UsdPhysics.FilteredPairsAPI.Apply(prim_a).CreateFilteredPairsRel()
        relationship.AddTarget(prim_b.GetPath())


class IsaacSim(TrackerIsaacSim):
    """The tracker IsaacSim with ``filtered_body_pairs`` filtered out of the robot's self-collisions."""

    filtered_body_pairs: tuple[tuple[str, str], ...] = G1_PELVIS_HIP_ROLL_PAIRS

    def _bind_link_material(self, prim_path: str, physics: PhysicsConfig | None, label: str) -> None:
        # For the env_0 robot this runs once it is spawned and before the environments are cloned (core
        # IsaacSim._setup_scene).
        super()._bind_link_material(prim_path, physics, label)
        if prim_path != ENV0_ROBOT:
            return
        import isaacsim.core.utils.stage as stage_utils

        author_filtered_pairs(stage_utils.get_current_stage(), ENV0_ROBOT, self.filtered_body_pairs)
        logger.info(f"Filtered robot self-collision pairs on {ENV0_ROBOT}: {list(self.filtered_body_pairs)}")


__all__ = ["IsaacSim", "author_filtered_pairs"]
