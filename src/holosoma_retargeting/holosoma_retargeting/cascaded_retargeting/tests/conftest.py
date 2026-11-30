from __future__ import annotations

import numpy as np
import pytest

from holosoma_retargeting.cascaded_retargeting import soma_assets

# Stand-in tables with the structure of soma-retargeter's G1 tables; the real ones are read from an upstream checkout.
BODIES = {
    "Hips": "pelvis",
    "Chest": "torso_link",
    "LeftArm": "left_shoulder_roll_link",
    "LeftForeArm": "left_elbow_link",
    "LeftHand": "left_wrist_yaw_link",
    "RightArm": "right_shoulder_roll_link",
    "RightForeArm": "right_elbow_link",
    "RightHand": "right_wrist_yaw_link",
    "LeftLeg": "left_hip_roll_link",
    "LeftShin": "left_knee_link",
    "LeftFoot": "left_ankle_roll_link",
    "RightLeg": "right_hip_roll_link",
    "RightShin": "right_knee_link",
    "RightFoot": "right_ankle_roll_link",
}
FEET_AND_ROOT = ("Hips", "LeftFoot", "RightFoot")


def stand_in_tables() -> soma_assets.SomaTables:
    return soma_assets.SomaTables(
        ik_map={name: (body, 4.0 if name in FEET_AND_ROOT else 1.0, 1.0) for name, body in BODIES.items()},
        joint_scales=dict.fromkeys(BODIES, 0.9),
        joint_offsets=dict.fromkeys(BODIES, ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0))),
        zero_pose_frame_offsets={name: np.eye(3) for name in BODIES},
    )


@pytest.fixture(autouse=True)
def soma_tables(monkeypatch: pytest.MonkeyPatch) -> soma_assets.SomaTables:
    tables = stand_in_tables()
    monkeypatch.setattr(soma_assets, "_tables", tables)
    monkeypatch.setattr(soma_assets, "_checkout", None)
    return tables
