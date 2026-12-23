"""Typed Newton and renderer configuration survives CLI and saved-file loading."""

from __future__ import annotations

import dataclasses
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from holosoma.config_types.experiment import ExperimentConfig
from holosoma.config_types.mujoco import MujocoConfig, MujocoWarpConfig
from holosoma.config_types.simulator import (
    IsaacLab3Config,
    IsaacLab3NewtonConfig,
    IsaacLab3RendererConfig,
    IsaacLabBackend,
    MujocoBackend,
    NewtonCollisionConfig,
    SimulatorInitConfig,
)
from holosoma.config_values.simulator import isaaclab3
from holosoma.simulator.isaacsim.backends.physics_engines import newton_solver_settings as solver_settings
from holosoma.utils.config_registry import parse_config
from holosoma.utils.eval_utils import _experiment_config_from_saved

pytestmark = pytest.mark.no_sim


def test_shared_solver_controls_preserve_defaults_and_explicit_zero() -> None:
    defaults = solver_settings(MujocoConfig(), IsaacLab3NewtonConfig())
    assert defaults == {"nconmax": 128, "use_mujoco_contacts": True, "disable_sensors": False}
    settings = solver_settings(
        MujocoConfig(
            iterations=0,
            ls_iterations=0,
            tolerance=0,
            ls_tolerance=0,
            jacobian="sparse",
            warp=MujocoWarpConfig(nconmax_per_env=256, njmax_per_env=512),
        ),
        IsaacLab3NewtonConfig(),
    )
    assert settings["iterations"] == settings["ls_iterations"] == settings["tolerance"] == settings["ls_tolerance"] == 0
    assert settings["jacobian"] == "sparse"
    assert (settings["nconmax"], settings["njmax"]) == (256, 512)


@pytest.mark.parametrize(
    ("shared", "path"),
    [
        (MujocoConfig(solver="pgs"), "solver"),
        (MujocoConfig(integrator="implicit"), "integrator"),
        (MujocoConfig(integrator="discrete"), "integrator"),
        (MujocoConfig(fricmix="min"), "fricmix"),
        (MujocoConfig(solmix="series"), "solmix"),
        (MujocoConfig(noslip_iterations=1), "noslip_iterations"),
        (MujocoConfig(warp=MujocoWarpConfig(naconmax=1024)), "naconmax"),
    ],
)
def test_unsupported_shared_inputs_report_the_config_path(shared: MujocoConfig, path: str) -> None:
    with pytest.raises(ValueError, match=path):
        solver_settings(shared, IsaacLab3NewtonConfig())


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("max_distance", 5.0),
        ("depth_clipping_behavior", "max"),
        ("colorize_semantic_segmentation", True),
        ("colorize_instance_segmentation", True),
    ],
)
def test_renderer_rejects_duplicate_camera_controls_and_unavailable_outputs(field: str, value: Any) -> None:
    with pytest.raises(ValidationError, match="Unexpected keyword argument"):
        IsaacLab3RendererConfig(**{field: value})


def test_collision_options_have_one_selector() -> None:
    with pytest.raises(ValidationError, match="requires collision_source"):
        IsaacLab3NewtonConfig(collision=NewtonCollisionConfig(broad_phase="sap"))
    settings = solver_settings(MujocoConfig(), IsaacLab3NewtonConfig(collision_source="newton"))
    assert settings["use_mujoco_contacts"] is False


def test_public_options_reject_sdk_constructor_dictionaries() -> None:
    kwargs: dict[str, Any] = {"physics": {"solver_cfg": {"iterations": 17}}}
    with pytest.raises(ValidationError, match="Unexpected keyword argument"):
        IsaacLab3Config(**kwargs)
    kwargs = {"_type_": "isaaclab_ov.renderers:OVRTXRendererCfg"}
    with pytest.raises(ValidationError, match="Unexpected keyword argument"):
        IsaacLab3RendererConfig(**kwargs)


@pytest.mark.parametrize("name", ["isaacsim", "isaaclab2", "isaaclab3"])
@pytest.mark.parametrize("backend", [None, *IsaacLabBackend])
def test_simulator_constructor_keeps_positional_field_order(name: str, backend: IsaacLabBackend | None) -> None:
    preset = ExperimentConfig().simulator.config
    config = SimulatorInitConfig(
        name,
        preset.sim,
        preset.debug_viz,
        preset.viewer,
        preset.robot_mjcf_filter,
        preset.isaacsim,
        MujocoBackend.WARP,
        preset.bridge,
        preset.virtual_gantry,
        False,
        *([backend] if backend is not None else []),
    )
    assert config.mujoco_backend == MujocoBackend.WARP
    assert config.bridge == preset.bridge
    assert config.virtual_gantry == preset.virtual_gantry
    assert not config.record_contact_history
    expected = backend or (IsaacLabBackend.ISAACLAB3 if name == "isaaclab3" else IsaacLabBackend.ISAACLAB2)
    assert config.isaaclab_backend == expected
    assert config.name == expected.value


@pytest.mark.parametrize("source", ["cli", "saved"])
@pytest.mark.parametrize("physics", ["physx", "ovphysx", "newton"])
def test_native_configuration_round_trip(tmp_path: Path, source: str, physics: str) -> None:
    values = {
        "isaaclab3.physics-backend": physics,
        "isaaclab3.renderer": "newton_warp",
        "isaaclab3.newton.use-cuda-graph": "False",
        "isaaclab3.newton.default-shape-margin": "0.003",
        "isaaclab3.newton.debug-mode": "True",
        "mujoco.iterations": "17",
        "mujoco.cone": "elliptic",
        "mujoco.warp.nconmax-per-env": "256",
        "mujoco.warp.njmax-per-env": "512",
        "isaaclab3.renderer-options.enable-shadows": "False",
    }
    if source == "cli":
        args = ["simulator:isaaclab3"]
        for name, value in values.items():
            args.extend([f"--simulator.config.sim.{name}", value])
        config = parse_config(ExperimentConfig, args=args)
    else:
        config = ExperimentConfig(simulator=isaaclab3)
        saved = config.to_serializable_dict()
        for name, value in values.items():
            parts = name.split(".")
            target = saved["simulator"]["config"]["sim"]
            for part in parts[:-1]:
                target = target[part.replace("-", "_")]
            target[parts[-1].replace("-", "_")] = yaml.safe_load(value)
        config = _experiment_config_from_saved(saved)
    path = tmp_path / "typed.yaml"
    config.save_config(str(path))
    restored = _experiment_config_from_saved(yaml.safe_load(path.read_text()))
    assert restored == config
    native = restored.simulator.config.sim.isaaclab3
    assert native.physics_backend == physics
    assert native.newton == IsaacLab3NewtonConfig(use_cuda_graph=False, default_shape_margin=0.003, debug_mode=True)
    assert native.renderer_options.enable_shadows is False
    active = dataclasses.replace(native, physics_backend="newton")
    resolved = solver_settings(restored.simulator.config.sim.mujoco, active.newton)
    assert {name: resolved[name] for name in ("iterations", "nconmax", "njmax", "cone")} == {
        "iterations": 17,
        "nconmax": 256,
        "njmax": 512,
        "cone": "elliptic",
    }


def test_native_configuration_construction_does_not_import_sdk() -> None:
    before = set(sys.modules)
    config = IsaacLab3Config(
        physics_backend="newton",
        renderer="newton_warp",
        newton=IsaacLab3NewtonConfig(use_cuda_graph=False),
        use_fabric=False,
        create_stage_in_memory=True,
        use_newton_actuators=False,
        contact_force_mode="total",
    )
    replaced = dataclasses.replace(config, newton=dataclasses.replace(config.newton, debug_mode=True))
    assert not replaced.newton.use_cuda_graph
    assert replaced.newton.debug_mode
    assert (replaced.use_fabric, replaced.create_stage_in_memory, replaced.use_newton_actuators) == (False, True, False)
    assert not any(name.startswith(("isaaclab.", "isaaclab_newton.")) for name in set(sys.modules) - before)


@pytest.mark.parametrize("config_type", ["ExperimentConfig", "RunSimConfig"])
def test_lab_presets_and_released_alias_parse_in_a_fresh_process(config_type: str) -> None:
    module = "experiment" if config_type == "ExperimentConfig" else "run_sim"
    child = subprocess.run(
        [
            sys.executable,
            "-c",
            f"""
import dataclasses
import json
from holosoma.config_types.{module} import {config_type}
from holosoma.utils.config_registry import parse_config

legacy = parse_config({config_type}, args=["simulator:isaacsim"]).simulator
lab2 = parse_config({config_type}, args=["simulator:isaaclab2"]).simulator
native = parse_config({config_type}, args=["simulator:isaaclab3"]).simulator
override = parse_config(
    {config_type}, args=["simulator:isaacsim", "--simulator.config.isaaclab-backend=ISAACLAB3"]
).simulator
print(json.dumps({{
    "name": native.config.name,
    "backend": native.config.isaaclab_backend,
    "override_backend": override.config.isaaclab_backend,
    "legacy_backend": legacy.config.isaaclab_backend,
    "alias_matches": legacy == lab2,
    "same_defaults": dataclasses.replace(
        native.config, isaaclab_backend=legacy.config.isaaclab_backend
    ) == legacy.config,
    "same_target": native._target_ == legacy._target_,
    "bridge": native.config.bridge.enabled,
    "gantry": native.config.virtual_gantry.enabled,
    "fps": native.config.sim.fps,
}}))
""",
        ],
        env={**os.environ, "HOLOSOMA_ISAACSIM_BACKEND": "unsupported-obsolete-value"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert child.returncode == 0, child.stderr
    actual = json.loads(child.stdout.strip())
    assert actual == {
        "name": "isaaclab3",
        "backend": "isaaclab3",
        "override_backend": "isaaclab3",
        "legacy_backend": "isaaclab2",
        "alias_matches": True,
        "same_defaults": True,
        "same_target": True,
        "bridge": config_type == "RunSimConfig",
        "gantry": config_type == "RunSimConfig",
        "fps": 200,
    }
