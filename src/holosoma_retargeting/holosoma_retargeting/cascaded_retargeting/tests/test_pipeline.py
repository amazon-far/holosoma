from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from holosoma_retargeting.cascaded_retargeting.config import GmrConfig
from holosoma_retargeting.cascaded_retargeting.tests import synthetic

pytest.importorskip("mink")

from holosoma_retargeting.cascaded_retargeting import cli, gmr


def test_ik_table_follows_the_corpus_preset(soma_tables) -> None:
    table = gmr.ik_table(GmrConfig())
    assert list(table) == sorted(table), "the task order is the sorted G1 body order"
    name, position_weight, orientation_weight, _, rotation = table["pelvis"]
    _, hips_position, hips_orientation = soma_tables.ik_map["Hips"]
    assert name == "Hips" and position_weight == hips_position * 0.1 and orientation_weight == hips_orientation
    assert table["left_ankle_roll_link"][2] == soma_tables.ik_map["LeftFoot"][2] * 0.3
    assert table["left_elbow_link"][2] == 0.0 and table["left_knee_link"][2] == 0.0
    np.testing.assert_array_equal(rotation, [1.0, 0.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="orientation scales"):
        gmr.ik_table(GmrConfig(feet_orientation_scale=1.5))


def test_cli_retargets_a_package_end_to_end(tmp_path: Path) -> None:
    synthetic.write_package(tmp_path / "data", frames=46)
    synthetic.write_package(tmp_path / "data", motion_id="Gesture-wave_0001__mirror", frames=46)
    output = tmp_path / "out"
    args = cli.Args(input=tmp_path / "data", output=output, scene_xml=synthetic.G1_SCENE, write_rejected=True)
    summary = cli.run(args)
    assert summary["packages"] == 2 and summary["processed"] == 2
    rows = [json.loads(line) for line in (output / cli.LOG_NAME).read_text().splitlines()]
    assert [row["motion_id"] for row in rows] == ["Gesture-wave_0001", "Gesture-wave_0001__mirror"]
    record = json.loads((output / "qc" / "Gesture-wave_0001.json").read_text())
    assert record["status"] == "success", record.get("error")
    assert record["frames"] == 25 and record["mirrored"] is False
    path = output / rows[0]["path"]
    with np.load(path) as clip:
        assert tuple(clip.files) == (
            "fps",
            "joint_pos",
            "joint_vel",
            "body_pos_w",
            "body_quat_w",
            "body_lin_vel_w",
            "body_ang_vel_w",
            "joint_names",
            "body_names",
        )
        assert clip["joint_pos"].shape == (25, 36) and clip["body_pos_w"].shape == (25, 30, 3)
        assert int(clip["fps"]) == 50 and np.isfinite(clip["joint_pos"]).all()
    # A resumed run skips finished packages and keeps their rows, but refuses outputs of another QC schema.
    again = cli.run(cli.Args(input=tmp_path / "data", output=output, scene_xml=synthetic.G1_SCENE, skip_existing=True))
    assert again["processed"] == 2
    qc_path = output / "qc" / "Gesture-wave_0001.json"
    qc_path.write_text(json.dumps({**record, "schema": "holosoma-cascaded-retarget-qc-v1"}))
    with pytest.raises(SystemExit, match="is not supported"):
        cli.run(cli.Args(input=tmp_path / "data", output=output, scene_xml=synthetic.G1_SCENE, skip_existing=True))
