"""Reference motion clips for the Holosoma trackers.

A clip is a holosoma motion NPZ:

- ``fps``: frame rate; it must equal the policy control rate (one reference frame per tick).
- ``joint_names`` (J,) and ``joint_pos`` (T, 7 + J) or (T, J): joint positions, optionally after a
  root pose prefix. ``joint_vel`` (T, 6 + J) or (T, J) is read only for checkpoints that consume the
  stored joint velocity.
- ``body_names`` (B,) and ``body_quat_w`` (T, B, 4, wxyz): world body orientations; the checkpoint's
  anchor body must be present.
- ``body_pos_w`` (T, B, 3): world body positions, read only for checkpoints that track the root
  translation (Holosoma-Global).
- ``motion_ends`` (T,), optional: marks the last frame of each concatenated segment. The tracker plays one
  motion, so a clip with more than one segment is rejected; split it into one clip per motion.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np

from holosoma_inference.utils.math.misc import get_index_of_a_in_b


def _decode_names(values: np.ndarray) -> list[str]:
    return [value.decode("utf-8") if isinstance(value, bytes) else str(value) for value in values.tolist()]


def _segments(frame_count: int, motion_ends: np.ndarray | None) -> list[slice]:
    if motion_ends is None:
        return [slice(0, frame_count)]
    ends = np.asarray(motion_ends)
    if ends.shape != (frame_count,) or not np.all(np.isin(ends, (0, 1))):
        raise ValueError(f"motion_ends must be a boolean array of shape ({frame_count},)")
    if not bool(ends[-1]):
        raise ValueError("motion_ends must mark the final frame")
    stops = np.flatnonzero(ends) + 1
    starts = np.concatenate(([0], stops[:-1]))
    return [slice(int(start), int(stop)) for start, stop in zip(starts, stops, strict=False)]


def forward_difference_joint_velocity(
    joint_pos: np.ndarray, fps: float, motion_ends: np.ndarray | None = None
) -> np.ndarray:
    """Per-segment forward differences; a segment's last frame repeats its second-to-last difference."""
    velocity = np.zeros_like(joint_pos)
    for segment in _segments(joint_pos.shape[0], motion_ends):
        positions = joint_pos[segment]
        if positions.shape[0] < 2:
            continue
        differences = (positions[1:] - positions[:-1]) * fps
        terminal = differences[-2:-1] if differences.shape[0] > 1 else differences[-1:]
        velocity[segment] = np.concatenate((differences, terminal), axis=0)
    return velocity


class ReferenceMotion:
    """A float32 reference clip in a given joint order, read one frame per control tick.

    The final frame is absorbing: a request at or past it returns its pose with zero joint
    velocity, so lookahead slots announce the stop before the current frame reaches it.
    """

    def __init__(
        self,
        *,
        joint_pos: np.ndarray,
        joint_vel: np.ndarray,
        anchor_quat_w: np.ndarray,
        anchor_pos_w: np.ndarray | None = None,
    ):
        num_frames = joint_pos.shape[0]
        if num_frames < 1:
            raise ValueError("A reference motion needs at least one frame")
        if joint_vel.shape != joint_pos.shape or anchor_quat_w.shape != (num_frames, 4):
            raise ValueError("Reference motion arrays have inconsistent shapes")
        if anchor_pos_w is not None and anchor_pos_w.shape != (num_frames, 3):
            raise ValueError("Reference motion arrays have inconsistent shapes")
        arrays = (joint_pos, joint_vel, anchor_quat_w) + (() if anchor_pos_w is None else (anchor_pos_w,))
        if not all(np.all(np.isfinite(array)) for array in arrays):
            raise ValueError("Reference motion contains non-finite values")
        self._joint_pos = joint_pos
        self._joint_vel = joint_vel
        self._anchor_quat_w = anchor_quat_w
        self._anchor_pos_w = anchor_pos_w
        self._zero_joint_vel = np.zeros_like(joint_vel[0])

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        dof_names: Sequence[str],
        anchor_body: str,
        joint_velocity: str,
        control_rate_hz: float,
        anchor_position: bool = False,
    ) -> ReferenceMotion:
        """Load a clip and reorder its joints into ``dof_names``; ``anchor_position`` also reads the anchor position."""
        with np.load(path) as data:
            for key in ("fps", "joint_names", "joint_pos", "body_names", "body_quat_w"):
                if key not in data.files:
                    raise ValueError(f"Reference motion {path} is missing {key!r}")
            fps = float(np.asarray(data["fps"]).reshape(-1)[0])
            if abs(fps - control_rate_hz) > 1e-6:
                raise ValueError(
                    f"Reference motion {path} is {fps:g} Hz but the tracker advances one frame per "
                    f"{control_rate_hz:g} Hz control tick; resample the clip first."
                )
            joint_names = _decode_names(data["joint_names"])
            missing = sorted(set(dof_names) - set(joint_names))
            if missing or len(joint_names) != len(dof_names):
                raise ValueError(f"Reference motion joint_names do not match the robot joints (missing {missing})")
            order = np.array(get_index_of_a_in_b(dof_names, joint_names), dtype=np.int64)

            joint_pos = data["joint_pos"].astype(np.float32)
            joint_pos = joint_pos[:, 7:] if joint_pos.shape[1] == 7 + len(joint_names) else joint_pos
            if joint_pos.shape[1] != len(joint_names):
                raise ValueError(
                    f"Reference joint_pos has {joint_pos.shape[1]} joint columns, expected {len(joint_names)}"
                )
            joint_pos = joint_pos[:, order]

            motion_ends = data["motion_ends"] if "motion_ends" in data.files else None
            segments = len(_segments(joint_pos.shape[0], motion_ends))
            if segments > 1:
                raise ValueError(
                    f"Reference motion {path} concatenates {segments} motions (motion_ends); the tracker would jump "
                    "between them mid-episode, so split it into one clip per motion"
                )
            if joint_velocity == "forward_difference":
                joint_vel = forward_difference_joint_velocity(joint_pos, fps, motion_ends)
            elif joint_velocity == "stored":
                if "joint_vel" not in data.files:
                    raise ValueError(f"Reference motion {path} is missing 'joint_vel'")
                joint_vel = data["joint_vel"].astype(np.float32)
                joint_vel = joint_vel[:, 6:] if joint_vel.shape[1] == 6 + len(joint_names) else joint_vel
                if joint_vel.shape[1] != len(joint_names):
                    raise ValueError(
                        f"Reference joint_vel has {joint_vel.shape[1]} joint columns, expected {len(joint_names)}"
                    )
                joint_vel = joint_vel[:, order]
            else:
                raise ValueError(f"Unsupported reference joint velocity {joint_velocity!r}")

            body_names = _decode_names(data["body_names"])
            if anchor_body not in body_names:
                raise ValueError(f"Reference motion body_names has no {anchor_body!r}")
            body_quat_w = data["body_quat_w"].astype(np.float32)
            if body_quat_w.shape[1:] != (len(body_names), 4):
                raise ValueError("Reference body_quat_w does not match body_names")
            anchor_pos_w = None
            if anchor_position:
                if "body_pos_w" not in data.files:
                    raise ValueError(f"Reference motion {path} is missing 'body_pos_w'")
                body_pos_w = data["body_pos_w"].astype(np.float32)
                if body_pos_w.shape[1:] != (len(body_names), 3):
                    raise ValueError("Reference body_pos_w does not match body_names")
                anchor_pos_w = body_pos_w[:, body_names.index(anchor_body)]
            return cls(
                joint_pos=joint_pos,
                joint_vel=joint_vel,
                anchor_quat_w=body_quat_w[:, body_names.index(anchor_body)],
                anchor_pos_w=anchor_pos_w,
            )

    @property
    def num_frames(self) -> int:
        return int(self._joint_pos.shape[0])

    @property
    def terminal_frame(self) -> int:
        return self.num_frames - 1

    def clamp(self, frame: int) -> int:
        return min(max(int(frame), 0), self.terminal_frame)

    def joint_pos(self, frame: int) -> np.ndarray:
        return self._joint_pos[self.clamp(frame)]

    def joint_vel(self, frame: int) -> np.ndarray:
        if frame >= self.terminal_frame:
            return self._zero_joint_vel
        return self._joint_vel[self.clamp(frame)]

    def anchor_quat_w(self, frame: int) -> np.ndarray:
        return self._anchor_quat_w[self.clamp(frame)]

    def anchor_pos_w(self, frame: int) -> np.ndarray:
        if self._anchor_pos_w is None:
            raise ValueError("This reference motion was loaded without the anchor position")
        return self._anchor_pos_w[self.clamp(frame)]
