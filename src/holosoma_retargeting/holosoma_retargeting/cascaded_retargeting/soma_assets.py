"""The G1 retargeting tables of NVIDIA soma-retargeter, read from an upstream checkout at the pinned commit.

The GMR solve uses soma-retargeter's G1 IK map and its human-to-G1 joint scales and joint offsets, which this module
reads from a checkout of the upstream repository at ``COMMIT`` (``setup_soma.sh``), given by ``configure`` or the
``HOLOSOMA_SOMA_RETARGETER`` environment variable; none of them ships with this package. The joint frames of
soma-retargeter's zero pose, computed once with its own BVH importer, are package data (``zero_pose_frames.py``).
"""

from __future__ import annotations

import dataclasses
import json
import os
from pathlib import Path

from holosoma_retargeting.cascaded_retargeting.bvh import Array
from holosoma_retargeting.cascaded_retargeting.zero_pose_frames import ZERO_POSE_FRAME_OFFSETS

REPOSITORY = "https://github.com/NVIDIA/soma-retargeter"
COMMIT = "b3ef2708d84bfd1314ddb52d0db6c9c211df1f57"
CHECKOUT_ENV = "HOLOSOMA_SOMA_RETARGETER"
RETARGETER_CONFIG = "soma_retargeter/configs/unitree_g1/soma_to_g1_retargeter_config.json"
SCALER_CONFIG = "soma_retargeter/configs/unitree_g1/soma_to_g1_scaler_config.json"


@dataclasses.dataclass(frozen=True)
class SomaTables:
    """``ik_map``: source joint -> (G1 body, position weight, orientation weight), in the IK map's order.

    ``joint_offsets``: source joint -> (position offset in the joint frame, rotation offset x, y, z, w).
    ``zero_pose_frame_offsets``: rotation from each anatomical frame to the zero-pose joint frame.
    """

    ik_map: dict[str, tuple[str, float, float]]
    joint_scales: dict[str, float]
    joint_offsets: dict[str, tuple[tuple[float, float, float], tuple[float, float, float, float]]]
    zero_pose_frame_offsets: dict[str, Array]

    @property
    def calibrated_joints(self) -> tuple[str, ...]:
        return tuple(self.ik_map)


_checkout: Path | None = None
_tables: SomaTables | None = None


def configure(checkout: Path | str | None) -> None:
    """Use this soma-retargeter checkout (``None``: the ``HOLOSOMA_SOMA_RETARGETER`` environment variable)."""
    global _checkout, _tables  # noqa: PLW0603 - one checkout and its tables per process
    _checkout = None if checkout is None else Path(checkout)
    _tables = None


def checkout_path() -> Path:
    path = _checkout if _checkout is not None else os.environ.get(CHECKOUT_ENV)
    if not path:
        raise RuntimeError(
            f"the GMR path reads soma-retargeter's G1 tables from a checkout of {REPOSITORY} at {COMMIT}: run "
            f"holosoma_retargeting/cascaded_retargeting/setup_soma.sh <dir>, then pass --soma-retargeter <dir> or set "
            f"{CHECKOUT_ENV}"
        )
    return Path(path)


def tables() -> SomaTables:
    global _tables  # noqa: PLW0603 - loaded once per process
    if _tables is None:
        _tables = load(checkout_path())
    return _tables


def _read_json(root: Path, relative: str) -> dict:
    path = root / relative
    if not path.is_file():
        raise RuntimeError(f"{path}: missing; is {root} a checkout of {REPOSITORY} at {COMMIT}?")
    return json.loads(path.read_text(encoding="utf-8"))


def load(checkout: Path) -> SomaTables:
    root = Path(checkout)
    retargeter = _read_json(root, RETARGETER_CONFIG)
    scaler = _read_json(root, SCALER_CONFIG)
    ik_map: dict[str, tuple[str, float, float]] = {}
    for name, entry in retargeter["ik_map"].items():
        if entry["t_body"] != entry["r_body"]:
            raise RuntimeError(f"{name}: the IK map targets different bodies for position and orientation")
        ik_map[name] = (str(entry["t_body"]), float(entry["t_weight"]), float(entry["r_weight"]))
    if set(ik_map) != set(ZERO_POSE_FRAME_OFFSETS):
        raise RuntimeError(f"{root}: the IK map's joints differ from the zero-pose frames of {COMMIT}")
    joint_scales = {name: float(scaler["joint_scales"][name]) for name in ik_map}
    joint_offsets = {}
    for name in ik_map:
        (px, py, pz), (rx, ry, rz, rw) = scaler["joint_offsets"][name]
        joint_offsets[name] = ((float(px), float(py), float(pz)), (float(rx), float(ry), float(rz), float(rw)))
    return SomaTables(
        ik_map=ik_map,
        joint_scales=joint_scales,
        joint_offsets=joint_offsets,
        zero_pose_frame_offsets=dict(ZERO_POSE_FRAME_OFFSETS),
    )
