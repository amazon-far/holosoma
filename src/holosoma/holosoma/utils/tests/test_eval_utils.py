from __future__ import annotations

import copy
import os
import time
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest import mock

import pytest
import torch
import yaml
from pydantic.dataclasses import dataclass

from holosoma.config_types.experiment import CONFIG_CLASS_KEY, ExperimentConfig
from holosoma.config_types.mujoco import MujocoConfig, MujocoWarpConfig
from holosoma.config_values.simulator import SIMULATOR_REGISTRY
from holosoma.utils.config_utils import CONFIG_NAME
from holosoma.utils.eval_utils import (
    CheckpointConfig,
    load_checkpoint,
    load_saved_experiment_config,
)

pytestmark = pytest.mark.no_sim


@pytest.mark.parametrize(
    "checkpoint",
    [
        "wandb://test_entity/test_project/test_run_id/model_100.pt",
        "wandb://test_entity/test_project/runs/test_run_id/model_100.pt",
    ],
    ids=["run-id", "runs-segment"],
)
def test_load_saved_experiment_config_from_wandb(checkpoint: str, tmp_path: Path) -> None:
    cfg = ExperimentConfig()
    config_path = tmp_path / CONFIG_NAME
    config_path.write_text(yaml.safe_dump(cfg.to_serializable_dict()))
    with mock.patch("holosoma.utils.eval_utils.get_cached_file_path", return_value=str(config_path)):
        loaded_cfg, run_path = load_saved_experiment_config(CheckpointConfig(checkpoint=checkpoint))
    assert loaded_cfg == cfg
    assert run_path == "test_entity/test_project/test_run_id"


def test_load_saved_experiment_config_from_checkpoint(tmp_path: Path) -> None:
    checkpoint_path = tmp_path / "model.pt"
    cfg = ExperimentConfig()
    torch.save(
        {
            "actor_model_state_dict": {},
            "experiment_config": cfg.to_serializable_dict(),
            "wandb_run_path": "entity/project/run",
        },
        checkpoint_path,
    )
    checkpoint_cfg = CheckpointConfig(
        checkpoint=str(checkpoint_path),
    )
    loaded_cfg, run_path = load_saved_experiment_config(checkpoint_cfg)
    assert loaded_cfg == cfg
    assert run_path == "entity/project/run"


@dataclass(frozen=True)
class _ServedExperimentConfig(ExperimentConfig):
    address: str = ""


@pytest.mark.parametrize("source", ["checkpoint", "wandb"])
def test_saved_config_restores_experiment_subclass(
    source: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _ServedExperimentConfig(address="127.0.0.1:1")
    loaded, _ = _load_saved_config(cfg.to_serializable_dict(), source, tmp_path, monkeypatch)
    assert loaded == cfg


def test_saved_config_with_unimportable_class_loads_as_experiment_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    saved = {**ExperimentConfig().to_serializable_dict(), CONFIG_CLASS_KEY: "_holosoma_config_file_1.Served"}
    loaded, _ = _load_saved_config(saved, "checkpoint", tmp_path, monkeypatch)
    assert type(loaded) is ExperimentConfig


def _load_saved_config(
    data: dict[str, Any], source: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[ExperimentConfig, str | None]:
    if source == "checkpoint":
        path = tmp_path / "model.pt"
        torch.save({"experiment_config": data, "wandb_run_path": "entity/project/run"}, path)
        reference = str(path)
    else:
        path = tmp_path / CONFIG_NAME
        path.write_text(yaml.safe_dump(data))
        monkeypatch.setattr("holosoma.utils.eval_utils.get_cached_file_path", lambda _: str(path))
        reference = "wandb://entity/project/run"
    return load_saved_experiment_config(CheckpointConfig(checkpoint=reference))


@pytest.mark.parametrize("source", ["checkpoint", "wandb"])
@pytest.mark.parametrize("backend", ["isaacsim", "mujoco", "mjwarp"])
def test_historical_saved_configs_transition_warp_capacities(
    source: str, backend: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = replace(ExperimentConfig(), simulator=SIMULATOR_REGISTRY[backend], plugin={})
    saved = cfg.to_serializable_dict()
    saved["simulator"]["config"]["sim"].pop("mujoco")
    saved["simulator"]["config"]["mujoco_warp"] = {"nconmax_per_env": 128, "njmax_per_env": 900}
    loaded, run_path = _load_saved_config(saved, source, tmp_path, monkeypatch)
    assert run_path == "entity/project/run"
    assert loaded.simulator.config.name == cfg.simulator.config.name
    assert loaded.simulator.config.mujoco_backend == cfg.simulator.config.mujoco_backend
    assert loaded.simulator.config.sim.mujoco.warp == MujocoWarpConfig(nconmax_per_env=128, njmax_per_env=900)
    assert loaded.robot == cfg.robot
    assert loaded.training == cfg.training
    assert loaded.plugin == {}
    assert "mujoco_warp" not in loaded.to_serializable_dict()["simulator"]["config"]


@pytest.mark.parametrize("source", ["checkpoint", "wandb"])
@pytest.mark.parametrize("gravity", [None, [0, 0, 0], [0, 0, -2]])
def test_saved_native_gravity_transitions_to_extra(
    source: str, gravity: list[float] | None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    saved = ExperimentConfig().to_serializable_dict()
    saved["simulator"]["config"]["sim"]["mujoco"]["gravity"] = gravity
    loaded, _ = _load_saved_config(saved, source, tmp_path, monkeypatch)
    assert loaded.simulator.config.sim.mujoco.extra == ({} if gravity is None else {"gravity": gravity})


@pytest.mark.parametrize("source", ["checkpoint", "wandb"])
def test_saved_native_physics_preserves_zero_false_and_extras(
    source: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    simulator = SIMULATOR_REGISTRY["mjwarp"]
    native = MujocoConfig(
        integrator="rk4",
        cone="elliptic",
        impratio=10,
        iterations=0,
        extra={"gravity": [0, 0, -2]},
        warp=MujocoWarpConfig(nconmax_per_env=128, naconmax=300, graph_conditional=False),
    )
    simulator = replace(simulator, config=replace(simulator.config, sim=replace(simulator.config.sim, mujoco=native)))
    saved = replace(ExperimentConfig(), simulator=simulator, plugin={}).to_serializable_dict()
    loaded, _ = _load_saved_config(saved, source, tmp_path, monkeypatch)
    assert loaded.simulator.config.sim.mujoco == native
    assert loaded.plugin == {}
    assert loaded.to_serializable_dict() == saved


@pytest.mark.parametrize("source", ["checkpoint", "wandb"])
def test_saved_warp_transition_rejects_conflicting_values(
    source: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    saved = ExperimentConfig().to_serializable_dict()
    saved["simulator"]["config"]["mujoco_warp"] = {"nconmax_per_env": 128}
    saved["simulator"]["config"]["sim"]["mujoco"]["warp"]["nconmax_per_env"] = 64
    with pytest.raises(ValueError, match=r"conflicting mujoco_warp\.nconmax_per_env.*sim\.mujoco\.warp"):
        _load_saved_config(saved, source, tmp_path, monkeypatch)


def test_load_saved_experiment_config_uses_generic_remote_loader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    checkpoint_path = tmp_path / "model.pt"
    cfg = ExperimentConfig()
    torch.save(
        {
            "experiment_config": cfg.to_serializable_dict(),
            "wandb_run_path": None,
        },
        checkpoint_path,
    )
    uri = "s3://bucket/model.pt"
    monkeypatch.setattr(
        "holosoma.utils.file_cache.get_cached_file_path",
        lambda value: str(checkpoint_path) if value == uri else None,
    )

    loaded_cfg, run_path = load_saved_experiment_config(CheckpointConfig(checkpoint=uri))

    assert loaded_cfg == cfg
    assert run_path is None


@pytest.mark.parametrize("extra_default", [False, True], ids=["exact-defaults", "superset-defaults"])
def test_load_saved_experiment_config_migrates_legacy_checkpoint(tmp_path: Path, extra_default: bool) -> None:
    """A checkpoint dumped before the RobotConfig refactor loads through the legacy migration."""
    legacy_dump = Path(__file__).parent / "data" / "legacy_experiments" / "g1_29dof_isaacsim.yaml"
    raw = yaml.safe_load(legacy_dump.read_text())
    raw["robot"]["init_state"]["rot"] = [0.0, 0.6, 0.0, 0.8]  # xyzw; a non-identity rotation pins the reorder
    expected_defaults = dict(raw["robot"]["init_state"]["default_joint_angles"])
    if extra_default:
        raw["robot"]["init_state"]["default_joint_angles"]["imu_in_torso_joint"] = 0.0
    checkpoint_path = tmp_path / "model.pt"
    torch.save({"experiment_config": raw}, checkpoint_path)

    loaded_cfg, _ = load_saved_experiment_config(CheckpointConfig(checkpoint=str(checkpoint_path)))
    assert loaded_cfg.robot.body_tags["#feet"] == frozenset({"left_ankle_roll_link", "right_ankle_roll_link"})
    assert loaded_cfg.robot.init_state.orientation == [0.8, 0.0, 0.6, 0.0]
    assert loaded_cfg.robot.init_state.orientation_xyzw == [0.0, 0.6, 0.0, 0.8]
    assert loaded_cfg.robot.init_state.default_joint_positions == expected_defaults
    assert loaded_cfg.robot.default_dof_positions() == expected_defaults
    assert list(loaded_cfg.robot.default_dof_positions()) == raw["robot"]["dof_names"]
    assert "default_joint_angles" not in loaded_cfg.to_serializable_dict()["robot"]["init_state"]


def test_load_saved_experiment_config_no_inputs() -> None:
    """Test that load_saved_experiment_config raises ValueError when no inputs are provided."""
    checkpoint_cfg = CheckpointConfig(
        checkpoint=None,
    )

    with pytest.raises(ValueError, match="No checkpoint provided"):
        load_saved_experiment_config(checkpoint_cfg)


@pytest.mark.parametrize(
    ("checkpoint", "copy_name"),
    [
        ("wandb://test_user/test_project/test_run/model_100.pt", "test_run_model_100.pt"),
        ("wandb://test_entity/test_project/runs/test_run_id/model_100.pt", "test_run_id_model_100.pt"),
    ],
    ids=["run-id", "runs-segment"],
)
def test_load_checkpoint_copies_wandb_file_under_run_prefixed_name(
    checkpoint: str, copy_name: str, tmp_path: Path
) -> None:
    cached_file = tmp_path / "cache" / "def456hash.pt"
    cached_file.parent.mkdir()
    cached_file.write_bytes(b"fake checkpoint")
    log_dir = tmp_path / "logs"

    with mock.patch("holosoma.utils.eval_utils.get_cached_file_path", return_value=str(cached_file)):
        checkpoint_path = load_checkpoint(checkpoint=checkpoint, log_dir=str(log_dir))

    # The run-id prefix keeps checkpoints from different runs from colliding.
    assert checkpoint_path == log_dir / copy_name
    assert checkpoint_path.read_bytes() == b"fake checkpoint"


def test_load_checkpoint_returns_local_path_unchanged(tmp_path: Path) -> None:
    local_checkpoint = tmp_path / "local_model.pt"
    local_checkpoint.write_bytes(b"local checkpoint")
    checkpoint_path = load_checkpoint(checkpoint=str(local_checkpoint), log_dir=str(tmp_path / "logs"))
    assert str(checkpoint_path) == str(local_checkpoint)


def test_load_checkpoint_uses_generic_remote_loader(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    local_checkpoint = tmp_path / "cached.pt"
    local_checkpoint.write_bytes(b"checkpoint")
    uri = "s3://bucket/model.pt"
    monkeypatch.setattr(
        "holosoma.utils.file_cache.get_cached_file_path",
        lambda value: str(local_checkpoint) if value == uri else None,
    )

    assert load_checkpoint(uri, str(tmp_path / "logs")) == local_checkpoint


def test_load_checkpoint_log_dir_copy_behavior(tmp_path: Path) -> None:
    """Test that checkpoints are copied from cache to log_dir."""
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    cached_file = cache_dir / "model_5000.pt"
    cached_file.write_bytes(b"fake checkpoint content")

    log_dir = tmp_path / "logs"

    # Mock get_cached_file_path to return our fake cache
    with mock.patch("holosoma.utils.eval_utils.get_cached_file_path", return_value=str(cached_file)):
        # First call - creates copy
        result1 = load_checkpoint("wandb://entity/project/run_id/model_5000.pt", str(log_dir))
        result1_path = Path(result1)
        mtime1 = result1_path.stat().st_mtime

        # Verify copy exists in log_dir
        assert log_dir in result1_path.parents
        assert result1_path.exists()
        assert result1_path.read_bytes() == b"fake checkpoint content"

        # Small delay
        time.sleep(0.01)

        # Second call - should reuse existing copy
        result2 = load_checkpoint("wandb://entity/project/run_id/model_5000.pt", str(log_dir))
        result2_path = Path(result2)
        mtime2 = result2_path.stat().st_mtime

        # Should return same path and not re-copy (mtime unchanged)
        assert result1 == result2
        assert mtime1 == mtime2


def test_load_checkpoint_updates_stale_copy(tmp_path: Path) -> None:
    """Test that log_dir copy is refreshed when cache is newer."""
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    cached_file = cache_dir / "model_5000.pt"
    cached_file.write_bytes(b"new content")

    log_dir = tmp_path / "logs"
    log_dir.mkdir()

    # Create old file in log_dir, under the run-id-prefixed name load_checkpoint
    # actually writes -- seeding a bare "model_5000.pt" would leave the refresh
    # path untested, since the copy would simply be missing.
    old_log_file = log_dir / "run_id_model_5000.pt"
    old_log_file.write_bytes(b"old content")
    old_mtime = time.time() - 3600  # 1 hour ago
    os.utime(old_log_file, (old_mtime, old_mtime))

    # Mock get_cached_file_path to return newer cache
    with mock.patch("holosoma.utils.eval_utils.get_cached_file_path", return_value=str(cached_file)):
        result = load_checkpoint("wandb://entity/project/run_id/model_5000.pt", str(log_dir))
        result_path = Path(result)

        # Should have updated content from cache
        assert result_path.read_bytes() == b"new content"
        assert result_path.stat().st_mtime > old_mtime


# Saved configurations with the legacy robot and simulator schemas.
_PREVIOUS_SCHEMA_DIR = Path(__file__).parent / "data" / "legacy_experiments"
_SURVIVING_BACKEND_FIXTURES = {
    "g1_29dof_mujoco": "mujoco",
    "t1_29dof_isaacsim": "isaacsim",
    "g1_29dof_wbt_w_object_mjwarp_g1_head": "mjwarp",
}
_MATERIAL_TERM = "randomize_object_rigid_body_material_startup"


def _previous_schema(name: str) -> dict[str, Any]:
    with open(_PREVIOUS_SCHEMA_DIR / f"{name}.yaml") as f:
        data: dict[str, Any] = yaml.safe_load(f)
    return data


@pytest.mark.parametrize("boundary", ["checkpoint", "wandb"])
def test_saved_all_membership_is_discarded_and_resolved_from_current_names(
    boundary: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    saved = ExperimentConfig().to_serializable_dict()
    saved["robot"]["body_tags"]["#all"] = ["obsolete_body"]
    saved["robot"]["joint_tags"]["#all"] = ["obsolete_joint"]
    saved["robot"]["joint_tags"]["#whole"] = ["#all"]
    saved["robot"]["init_state"]["default_joint_positions"] = {"#whole": 0.0}
    original = copy.deepcopy(saved)

    loaded, _ = _load_saved_config(saved, boundary, tmp_path, monkeypatch)

    assert loaded.robot.default_dof_positions() == dict.fromkeys(loaded.robot.dof_names, 0.0)
    assert loaded.to_serializable_dict()["robot"]["joint_tags"]["#whole"] == ["#all"]
    assert "#all" not in loaded.robot.body_tags and "#all" not in loaded.robot.joint_tags
    assert saved == original


@pytest.mark.parametrize("boundary", ["checkpoint", "wandb"])
@pytest.mark.parametrize("fixture_name", sorted(_SURVIVING_BACKEND_FIXTURES))
def test_previous_schema_configs_load_with_backend_settings_intact(
    fixture_name: str, boundary: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    saved = _previous_schema(fixture_name)
    if _SURVIVING_BACKEND_FIXTURES[fixture_name] == "mjwarp":
        # Old MuJoCo body order cannot be inferred from the saved schema.
        saved["command"]["setup_terms"]["motion_command"]["params"]["motion_config"]["root_body"] = "pelvis"

    loaded_cfg, _ = _load_saved_config(saved, boundary, tmp_path, monkeypatch)
    loaded = loaded_cfg.to_serializable_dict()

    preset = SIMULATOR_REGISTRY[_SURVIVING_BACKEND_FIXTURES[fixture_name]]
    assert (loaded_cfg.simulator._target_, loaded_cfg.simulator.config.name) == (preset._target_, preset.config.name)
    saved_simulator = copy.deepcopy(saved["simulator"])
    saved_simulator["config"].pop("contact_sensor_history_length")
    # Unread legacy fields; loading drops them.
    saved_simulator.pop("_recursive_")
    saved_simulator["config"]["sim"].pop("render_mode")
    for key in ("num_threads", "enable_dof_force_sensors"):
        saved_simulator["config"]["sim"]["physx"].pop(key)
    saved_simulator["config"]["bridge"].pop("use_ros")
    saved_warp = saved_simulator["config"].pop("mujoco_warp")
    loaded_simulator = copy.deepcopy(loaded["simulator"])
    loaded_simulator["config"]["sim"].pop("mujoco")
    assert loaded_simulator["config"]["sim"].pop("num_rerenders_on_reset") == 0
    assert loaded_simulator == saved_simulator
    assert loaded_cfg.simulator.config.sim.mujoco.warp.nconmax_per_env == saved_warp["nconmax_per_env"]
    assert loaded_cfg.simulator.config.sim.mujoco.warp.njmax_per_env == saved_warp["njmax_per_env"]
    assert loaded["robot"]["asset"]["link_physics"] == saved["robot"]["asset"]["link_physics"]
    for name, sensor in saved["sensor"].items():
        loaded_sensor = copy.deepcopy(loaded["sensor"][name])
        assert loaded_sensor.pop("intrinsics") is None
        loaded_isaacsim = loaded_sensor["isaacsim"]
        assert loaded_isaacsim.pop("renderer") == "rtx"
        assert loaded_isaacsim.pop("mesh_prim_paths") is None
        assert loaded_isaacsim.pop("non_square_pixels") == "raise"
        assert loaded_sensor.pop("remote") is None
        assert loaded_sensor == sensor
    saved_material_term = saved["randomization"]["setup_terms"].get(_MATERIAL_TERM)
    if saved_material_term is not None:
        loaded_material = loaded["randomization"]["setup_terms"][_MATERIAL_TERM]["params"]["material"]
        assert loaded_material == saved_material_term["params"]["material"]


@pytest.mark.parametrize(
    ("fixture_name", "locomotion"),
    [("g1_29dof_mujoco", True), ("g1_29dof_wbt_w_object_mjwarp_g1_head", False)],
)
def test_saved_task_subclass_configs_load_onto_policy_task_with_the_terms_that_replace_them(
    fixture_name: str, locomotion: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    saved = _previous_schema(fixture_name)
    if not locomotion:
        # This historical Warp fixture needs an explicit former motion-column-zero body.
        saved["command"]["setup_terms"]["motion_command"]["params"]["motion_config"]["root_body"] = "pelvis"
    loaded, _ = _load_saved_config(saved, "checkpoint", tmp_path, monkeypatch)

    assert loaded.env_class == "holosoma.envs.policy_task.PolicyTask"
    assert loaded.randomization is not None
    assert (next(iter(loaded.randomization.reset_terms), None) == "randomize_spawn") is locomotion
    assert loaded.curriculum is not None
    tracker = loaded.curriculum.setup_terms["average_episode_tracker"]
    assert ("base_num_envs" in tracker.params) is locomotion
