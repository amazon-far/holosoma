from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from holosoma_retargeting.cascaded_retargeting import soma_assets
from holosoma_retargeting.cascaded_retargeting.tests.conftest import BODIES
from holosoma_retargeting.cascaded_retargeting.zero_pose_frames import ZERO_POSE_FRAME_OFFSETS


def _checkout(root: Path, bodies: dict[str, str]) -> Path:
    configs = root / "soma_retargeter" / "configs" / "unitree_g1"
    configs.mkdir(parents=True)
    ik_map = {name: {"t_body": body, "r_body": body, "t_weight": 2.0, "r_weight": 0.5} for name, body in bodies.items()}
    (configs / "soma_to_g1_retargeter_config.json").write_text(json.dumps({"ik_map": ik_map}))
    scaler = {
        "human_height_assumption": 1.7,
        "joint_scales": {**dict.fromkeys(bodies, 0.8), "Neck1": 0.75},
        "joint_offsets": {name: [[0.0, 0.01, 0.0], [0.0, 0.0, 0.0, 1.0]] for name in bodies},
    }
    (configs / "soma_to_g1_scaler_config.json").write_text(json.dumps(scaler))
    return root


def test_the_tables_are_read_from_a_checkout(tmp_path: Path) -> None:
    tables = soma_assets.load(_checkout(tmp_path, BODIES))
    assert tables.calibrated_joints == tuple(BODIES)
    assert tables.ik_map["Hips"] == ("pelvis", 2.0, 0.5)
    assert tables.joint_scales == dict.fromkeys(BODIES, 0.8), "only the IK map's joints are kept"
    assert tables.joint_offsets["LeftHand"] == ((0.0, 0.01, 0.0), (0.0, 0.0, 0.0, 1.0))
    assert set(tables.zero_pose_frame_offsets) == set(BODIES)


def test_the_shipped_zero_pose_frames_are_rotations() -> None:
    assert set(ZERO_POSE_FRAME_OFFSETS) == set(BODIES)
    for matrix in ZERO_POSE_FRAME_OFFSETS.values():
        np.testing.assert_allclose(matrix @ matrix.T, np.eye(3), atol=1e-9)
        assert np.linalg.det(matrix) == pytest.approx(1.0, abs=1e-9)


def test_an_ik_map_for_other_joints_is_refused(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="zero-pose frames"):
        soma_assets.load(_checkout(tmp_path, {**BODIES, "Neck1": "torso_link"}))


def test_a_missing_checkout_names_the_setup_script(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(soma_assets.CHECKOUT_ENV, raising=False)
    monkeypatch.setattr(soma_assets, "_tables", None)
    with pytest.raises(RuntimeError, match="setup_soma.sh"):
        soma_assets.tables()


def test_the_pinned_commit_agrees_everywhere() -> None:
    root = Path(soma_assets.__file__).resolve().parent
    assert f'COMMIT="{soma_assets.COMMIT}"' in (root / "setup_soma.sh").read_text(encoding="utf-8")
    assert soma_assets.COMMIT in (root / "README.md").read_text(encoding="utf-8")
    assert soma_assets.COMMIT[:8] in (root / "zero_pose_frames.py").read_text(encoding="utf-8").splitlines()[0]
