"""Select the native API family without importing the optional simulator runtime."""

from __future__ import annotations

from typing import Any, Literal
from pydantic import ValidationError
from holosoma.config_types.simulator import IsaacLab3Config, IsaacLab3NewtonConfig, IsaacLab3RendererConfig
from holosoma.simulator.isaacsim.backends.isaaclab3 import IsaacLab3Backend
import importlib.metadata
import gc
import sys
import weakref
import re
from argparse import Namespace
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import make_dataclass
from importlib.machinery import ModuleSpec
from types import ModuleType, SimpleNamespace

import pytest

from holosoma.simulator.isaacsim import backends

pytestmark = pytest.mark.no_sim


@pytest.mark.parametrize("backend_name", ["isaaclab2", "isaaclab3"])
def test_simulation_config_uses_control_cadence(monkeypatch: pytest.MonkeyPatch, backend_name: str) -> None:
    """Translate the current engine config at the SDK boundary for either version."""
    from holosoma.config_values.simulator import isaacsim
    from holosoma.simulator.isaacsim.backends.isaaclab3 import IsaacLab3Backend

    sim = ModuleType("isaaclab.sim")
    lab = ModuleType("isaaclab")
    setattr(lab, "sim", sim)
    for name in ("SimulationCfg", "PhysxCfg", "RigidBodyMaterialCfg"):
        setattr(sim, name, SimpleNamespace)
    materials = ModuleType("isaaclab.sim.spawners.materials")
    setattr(materials, "RigidBodyMaterialBaseCfg", SimpleNamespace)
    monkeypatch.setitem(sys.modules, "isaaclab", lab)
    monkeypatch.setitem(sys.modules, "isaaclab.sim", sim)
    monkeypatch.setitem(sys.modules, "isaaclab.sim.spawners.materials", materials)
    monkeypatch.setattr(backends, "_installed_isaaclab_major", lambda: None)
    monkeypatch.setattr(IsaacLab3Backend, "physics_config", lambda *_args: object())
    engine = isaacsim.config.sim
    translated = backends.get_backend(backend_name).simulation_config(engine, "cuda:1")
    assert translated.dt == 0.005
    assert translated.render_interval == 4
    assert translated.device == "cuda:1"


@pytest.mark.parametrize(
    ("metadata_version", "physx_package", "expected_family", "expected_backend"),
    [("0.54.2", False, 2, "isaaclab2"), ("52.2.1", True, 3, "isaaclab3")],
)
def test_source_extension_versions_validate_the_explicit_api_family(
    monkeypatch: pytest.MonkeyPatch,
    metadata_version: str,
    physx_package: bool,
    expected_family: int,
    expected_backend: str,
) -> None:
    """Source-installed metadata numbers must not be interpreted as release tags."""
    # A conflicting environment value must not affect declarative selection.
    conflicting_backend = "isaaclab3" if expected_backend == "isaaclab2" else "isaaclab2"
    monkeypatch.setenv("HOLOSOMA_ISAACSIM_BACKEND", conflicting_backend)
    monkeypatch.setattr(backends.importlib.metadata, "version", lambda _name: metadata_version)
    monkeypatch.setattr(
        backends.importlib.util,
        "find_spec",
        lambda _name: ModuleSpec("isaaclab_isaacsim", loader=None) if physx_package else None,
    )
    selected = backends.get_backend(expected_backend)
    assert selected.isaaclab_major == expected_family
    assert selected.is_isaaclab3 == (expected_family == 3)
    assert type(backends.get_backend(expected_backend)) is type(selected)
    with pytest.raises(RuntimeError, match="requires Isaac Lab"):
        backends.get_backend(conflicting_backend)


def test_optional_runtime_absent_leaves_explicit_selection_available(monkeypatch: pytest.MonkeyPatch) -> None:
    def missing(_name: str) -> str:
        raise importlib.metadata.PackageNotFoundError("isaaclab")

    monkeypatch.setattr(backends.importlib.metadata, "version", missing)
    monkeypatch.setattr(backends.importlib.util, "find_spec", lambda _name: None)
    monkeypatch.setenv("HOLOSOMA_ISAACSIM_BACKEND", "unsupported-obsolete-value")
    assert backends.get_backend("isaaclab2").isaaclab_major == 2
    assert backends.get_backend("isaaclab3").isaaclab_major == 3
    with pytest.raises(TypeError, match="backend"):
        backends.get_backend()  # type: ignore[call-arg]


def test_unknown_selection_fails_with_the_supported_choices() -> None:
    with pytest.raises(ValueError, match="'isaaclab2' or 'isaaclab3'"):
        backends.get_backend("physx")


@pytest.mark.parametrize("family", [2, 3])
def test_backend_selection_accepts_the_config_enum(monkeypatch: pytest.MonkeyPatch, family: int) -> None:
    from holosoma.config_types.simulator import IsaacLabBackend

    monkeypatch.setattr(backends, "_installed_isaaclab_major", lambda: None)
    selection = IsaacLabBackend.ISAACLAB3 if family == 3 else IsaacLabBackend.ISAACLAB2
    assert type(backends.get_backend(selection)) is type(backends.get_backend(selection.value))
    assert backends.get_backend(selection).isaaclab_major == family


@pytest.mark.parametrize("family", [2, 3])
def test_tensor_boundary_keeps_the_native_torch_view(family: int) -> None:
    """An adapter must return the native tensor itself, preserving writes and storage."""
    from holosoma.simulator.isaacsim.backends.isaaclab2 import IsaacLab2Backend
    from holosoma.simulator.isaacsim.backends.isaaclab3 import IsaacLab3Backend
    from holosoma.utils.safe_torch_import import torch

    native_torch = torch.tensor([1.0, 2.0, 3.0])
    backend = IsaacLab3Backend() if family == 3 else IsaacLab2Backend()
    native = SimpleNamespace(torch=native_torch) if family == 3 else native_torch
    converted = backend.tensor(native)
    assert converted is native_torch
    converted[1] = 17.0
    assert native_torch.tolist() == [1.0, 17.0, 3.0]


@pytest.mark.parametrize(("family", "expected_namespace"), [(2, "/World/envs/env_.*"), (3, "/World/envs/env_[^/]+")])
def test_environment_namespace_keeps_native_clone_roots_in_one_path_segment(
    family: int, expected_namespace: str
) -> None:
    from holosoma.simulator.isaacsim.backends.isaaclab2 import IsaacLab2Backend
    from holosoma.simulator.isaacsim.backends.isaaclab3 import IsaacLab3Backend

    backend = IsaacLab3Backend() if family == 3 else IsaacLab2Backend()
    assert backend.env_regex_ns == expected_namespace
    assert re.fullmatch(backend.env_regex_ns, "/World/envs/env_0")
    assert re.fullmatch(f"{backend.env_regex_ns}/Robot", "/World/envs/env_12/Robot")
    assert re.fullmatch(f"{backend.env_regex_ns}/Robot/.*", "/World/envs/env_0/Robot/Geometry/pelvis")
    if family == 3:
        assert not re.fullmatch(backend.env_regex_ns, "/World/envs/env_0/freebox")
        assert not re.fullmatch(f"{backend.env_regex_ns}/Robot", "/World/envs/env_0/freebox/Geometry/Robot")
        assert not re.fullmatch(
            f"{backend.env_regex_ns}/freebox", "/World/envs/env_0/freebox/Geometry/envs/env_0/freebox"
        )


def test_native_physics_clock_uses_steps_when_the_manager_clock_is_stopped() -> None:
    """Lab 3 PhysxManager's inherited clock stays zero while physical steps advance."""
    from holosoma.simulator.isaacsim.backends.isaaclab3 import IsaacLab3Backend

    step_count = 0
    sim = SimpleNamespace(
        get_physics_step_count=lambda: step_count,
        get_physics_dt=lambda: 0.005,
        physics_manager=SimpleNamespace(get_simulation_time=lambda: 0.0),
    )
    backend = IsaacLab3Backend()
    assert backend.physics_time(sim) == 0.0
    for step_count, expected_seconds in ((1, 0.005), (20, 0.1), (200, 1.0)):
        assert backend.physics_time(sim) == pytest.approx(expected_seconds)
        assert backend.physics_time(sim) == pytest.approx(expected_seconds), "reading time must not advance it"


@pytest.mark.parametrize(("namespace_args", "exit_code"), [(False, 0), (True, 23)])
def test_native_launch_context_outlives_the_returned_app(
    monkeypatch: pytest.MonkeyPatch, namespace_args: bool, exit_code: int
) -> None:
    """Dropping a wrapper must not finalize the real external launch context."""
    from holosoma.simulator.isaacsim.backends import isaaclab3

    monkeypatch.delenv("ISAACSIM_ROOT_PATH", raising=False)
    monkeypatch.delenv("ISAACLAB3_KIT_PYTHONPATH", raising=False)
    events: list[tuple[str, str | int | None]] = []
    context_refs: list[weakref.ReferenceType[object]] = []
    native_app = SimpleNamespace(is_running=lambda: True)

    @contextmanager
    def runtime() -> Iterator[None]:
        events.append(("enter", None))
        try:
            yield
        finally:
            exception = sys.exc_info()[1]
            events.append(("exit", exception.code if isinstance(exception, SystemExit) else None))

    def launch_simulation(_cfg: Namespace, _args: dict[str, object]) -> object:
        assert _cfg.sim.device == "cuda:0"
        _cfg.sim.visualizer_cfgs = ["resolved kit viewer"]
        context = runtime()
        context_refs.append(weakref.ref(context))
        return context

    modules = {
        name: ModuleType(name)
        for name in (
            "isaaclab",
            "isaaclab.app",
            "isaaclab.scene",
            "isaaclab.sim",
            "isaaclab.sim.spawners.materials",
            "isaaclab_isaacsim",
            "isaaclab_isaacsim.physics",
            "isaaclab_isaacsim.renderers",
            "isaaclab_newton.renderers",
            "omni",
            "omni.kit",
            "omni.kit.app",
        )
    }
    setattr(modules["isaaclab"], "app", modules["isaaclab.app"])
    setattr(modules["isaaclab.app"], "launch_simulation", launch_simulation)
    setattr(modules["isaaclab.scene"], "InteractiveSceneCfg", SimpleNamespace)
    setattr(modules["isaaclab.sim"], "SimulationCfg", SimpleNamespace)
    setattr(modules["isaaclab.sim.spawners.materials"], "RigidBodyMaterialBaseCfg", SimpleNamespace)
    setattr(modules["isaaclab_isaacsim"], "physics", modules["isaaclab_isaacsim.physics"])
    setattr(modules["isaaclab_isaacsim.physics"], "PhysxCfg", SimpleNamespace)
    setattr(modules["isaaclab_isaacsim.renderers"], "IsaacRtxRendererCfg", make_dataclass("IsaacRtxRendererCfg", []))
    setattr(modules["isaaclab_newton.renderers"], "NewtonWarpRendererCfg", make_dataclass("NewtonWarpRendererCfg", []))
    setattr(modules["omni"], "kit", modules["omni.kit"])
    setattr(modules["omni.kit"], "app", modules["omni.kit.app"])
    setattr(modules["omni.kit.app"], "get_app", lambda: native_app)
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(isaaclab3, "_RUNTIME", ExitStack())

    telemetry_setting = "--/exts/omni.kit.telemetry/skipDeferredStartup"
    requested_args = {
        "headless": False,
        "visualizer": None,
        "kit_args": f"{telemetry_setting}=false --/custom/sentinel=23" if namespace_args else "--/custom/sentinel=23",
    }
    args = Namespace(**requested_args) if namespace_args else requested_args.copy()
    app = isaaclab3.IsaacLab3Backend().launch_app(args)
    assert app.is_running()
    from holosoma.config_values.simulator import isaacsim

    simulator_backend = isaaclab3.IsaacLab3Backend()
    simulation = simulator_backend.simulation_config(isaacsim.config.sim, "cuda:0")
    assert simulation.visualizer_cfgs == ["resolved kit viewer"]
    forwarded = vars(args) if isinstance(args, Namespace) else args
    assert forwarded["visualizer"] == "kit"
    assert forwarded["kit_args"] == (
        requested_args["kit_args"] if namespace_args else f"--/custom/sentinel=23 {telemetry_setting}=true"
    )
    app_ref = weakref.ref(app)
    del app
    gc.collect()

    assert app_ref() is None
    assert context_refs[0]() is not None
    assert events == [("enter", None)]

    # The adapter's explicit close entry point unwinds the retained context.
    closer = isaaclab3.IsaacLab3Runtime(native_app)
    closer.close(exit_code=exit_code)
    assert events == [("enter", None), ("exit", exit_code)]
    assert simulator_backend.simulation_config(isaacsim.config.sim, "cuda:0").visualizer_cfgs == []
    closer.close(exit_code=91)
    assert events == [("enter", None), ("exit", exit_code)]


@pytest.mark.parametrize("launcher_failure", [False, True])
def test_native_teardown_failure_still_exits_launch_context(
    monkeypatch: pytest.MonkeyPatch, launcher_failure: bool
) -> None:
    """A failed native release must not retain launchers or report a successful exit."""
    from holosoma.simulator.isaacsim.backends import isaaclab3

    events: list[str] = []

    @contextmanager
    def runtime() -> Iterator[None]:
        try:
            yield
        finally:
            events.append(str(sys.exc_info()[1]))
            if launcher_failure:
                raise ValueError("launcher cleanup failed")

    def clear_instance() -> None:
        events.append("clear")
        raise RuntimeError("native cleanup failed")

    sim = ModuleType("isaaclab.sim")
    setattr(sim, "SimulationContext", SimpleNamespace(clear_instance=clear_instance))
    monkeypatch.setitem(sys.modules, "isaaclab.sim", sim)
    stack = ExitStack()
    stack.enter_context(runtime())
    monkeypatch.setattr(isaaclab3, "_RUNTIME", stack)
    app = isaaclab3.IsaacLab3Runtime()
    with pytest.raises(ValueError if launcher_failure else RuntimeError) as error:
        app.close()
    assert str(error.value) == ("launcher cleanup failed" if launcher_failure else "native cleanup failed")
    if launcher_failure:
        assert str(error.value.__context__) == "native cleanup failed"
    assert events == ["clear", "native cleanup failed"]
    app.close(exit_code=91)
    assert events == ["clear", "native cleanup failed"]


@pytest.mark.parametrize(
    ("physics", "renderer", "engine", "render_uses_kit"),
    [
        ("physx", "isaac_rtx", "isaacsim_physx", True),
        ("physx", "newton_warp", "isaacsim_physx", True),
        ("ovphysx", "ovrtx", "ovphysx", False),
        ("ovphysx", "newton_warp", "ovphysx", False),
        ("newton", "isaac_rtx", "newton_mjwarp", True),
        ("newton", "ovrtx", "newton_mjwarp", False),
        ("newton", "newton_warp", "newton_mjwarp", False),
    ],
)
def test_rendering_preserves_the_configured_physics_engine(
    physics: Literal["physx", "ovphysx", "newton"],
    renderer: Literal["isaac_rtx", "ovrtx", "newton_warp"],
    engine: str,
    render_uses_kit: bool,
) -> None:
    config = IsaacLab3Config(physics_backend=physics, renderer=renderer)
    headless = IsaacLab3Backend(config, rendering=False)
    rendering = IsaacLab3Backend(config, rendering=True)
    assert headless.physics.launch_name == rendering.physics.launch_name == engine
    assert headless.uses_kit == (physics == "physx")
    assert rendering.uses_kit == render_uses_kit


@pytest.mark.parametrize(
    ("physics", "renderer", "message"),
    [("ovphysx", "isaac_rtx", "Isaac RTX requires Kit"), ("physx", "ovrtx", "OVRTX runs without Kit")],
)
def test_incompatible_renderer_fails_only_when_rendering_is_active(
    physics: Literal["physx", "ovphysx"], renderer: Literal["isaac_rtx", "ovrtx"], message: str
) -> None:
    config = IsaacLab3Config(physics_backend=physics, renderer=renderer)
    assert IsaacLab3Backend(config, rendering=False).uses_kit == (physics == "physx")
    with pytest.raises(ValueError, match=message):
        IsaacLab3Backend(config, rendering=True)


@pytest.mark.parametrize("enabled", [False, True])
def test_ovrtx_rejects_ineffective_shadow_control_before_importing_sdk(enabled: bool) -> None:
    before = set(sys.modules)
    backend = IsaacLab3Backend(
        IsaacLab3Config(
            physics_backend="ovphysx",
            renderer="ovrtx",
            renderer_options=IsaacLab3RendererConfig(enable_shadows=enabled),
        )
    )
    with pytest.raises(ValueError, match="renderer_options.enable_shadows is Warp-only"):
        backend.renderer_config()
    assert not any(name.startswith("isaaclab_ov.") for name in set(sys.modules) - before)


@pytest.mark.parametrize("field", ["nconmax", "njmax", "solver_iterations"])
def test_newton_rejects_duplicate_shared_solver_options(field: str) -> None:
    kwargs: dict[str, Any] = {field: 128}
    with pytest.raises(ValidationError, match="Unexpected keyword argument"):
        IsaacLab3NewtonConfig(**kwargs)


@pytest.mark.parametrize("value", [-0.01, float("inf"), float("nan")])
def test_newton_rejects_invalid_default_shape_margin(value: float) -> None:
    with pytest.raises(ValidationError, match="default_shape_margin"):
        IsaacLab3NewtonConfig(default_shape_margin=value)


def test_warp_rejects_usd_fisheye_before_constructing_camera(monkeypatch: pytest.MonkeyPatch) -> None:
    sensors = ModuleType("isaaclab.sensors")
    sensors.CameraCfg = SimpleNamespace  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "isaaclab.sensors", sensors)
    backend = IsaacLab3Backend(IsaacLab3Config(renderer="newton_warp"))
    with pytest.raises(ValueError, match="USD 'fisheyePolynomial'"):
        backend.create_camera_cfg(
            offset_position=(0.0, 0.0, 0.0),
            offset_orientation=(1.0, 0.0, 0.0, 0.0),
            spawn=SimpleNamespace(projection_type="fisheyePolynomial"),
        )


@pytest.mark.parametrize("renderer", ["isaac_rtx", "newton_warp"])
def test_depth_misses_preserve_shared_clipping_semantics(
    renderer: Literal["isaac_rtx", "newton_warp"],
) -> None:
    import torch

    backend = IsaacLab3Backend(IsaacLab3Config(renderer=renderer))
    source = torch.tensor([0.0, 0.89, 2.5, float("inf")])
    actual = backend.camera_depth(SimpleNamespace(torch=source))
    expected = torch.tensor([float("inf") if renderer == "newton_warp" else 0.0, 0.89, 2.5, float("inf")])
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(source, torch.tensor([0.0, 0.89, 2.5, float("inf")]), rtol=0, atol=0)


@pytest.mark.parametrize("options", [{"rendering_mode": "quality"}, {"kit_args": "--/rtx/shadows/enabled=false"}])
def test_ovrtx_rejects_kit_options_before_starting_runtime(
    monkeypatch: pytest.MonkeyPatch, options: dict[str, Any]
) -> None:
    app = ModuleType("isaaclab.app")
    app.launch_simulation = lambda *_args: pytest.fail("invalid OVRTX config started a runtime")  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "isaaclab.app", app)
    backend = IsaacLab3Backend(IsaacLab3Config(physics_backend="ovphysx", renderer="ovrtx"))
    with pytest.raises(ValueError, match="This run is Kit-less"):
        backend.launch_app({"headless": True, **options})
