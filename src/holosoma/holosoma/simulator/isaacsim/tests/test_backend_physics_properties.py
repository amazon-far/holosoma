"""Isaac Lab property and quaternion contracts at native SDK boundaries."""

from __future__ import annotations

import subprocess
from types import ModuleType
import numpy as np
import numpy.typing as npt
from holosoma.simulator.isaacsim.state_utils import fullstate_wxyz_to_xyzw
import sys
from enum import IntFlag
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any
from holosoma.simulator.isaacsim.backends import physics_engines
from holosoma.config_types.simulator import IsaacLab3Config
import importlib.util
import math
from types import SimpleNamespace

import pytest
import torch
import warp as wp

from holosoma.simulator.isaacsim.backends.isaaclab2 import IsaacLab2Backend
from holosoma.simulator.isaacsim.backends.isaaclab3 import IsaacLab3Backend

from holosoma.utils.sampler import STAGE_SETUP, TermSampler

pytestmark = pytest.mark.no_sim


@pytest.fixture(scope="module", autouse=True)
def initialize_warp() -> None:
    wp.init()


@pytest.mark.parametrize(
    ("name", "input_shape", "native_shape"),
    [
        ("masses", (4, 2), (4, 2)),
        ("coms", (4, 2, 7), (4, 2, 7)),
        ("inertias", (4, 2, 9), (4, 2, 9)),
        ("inertias", (4, 9), (4, 1, 9)),
    ],
)
@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
def test_native_property_setters_receive_warp_selectors_and_full_values(
    name: str, input_shape: tuple[int, ...], native_shape: tuple[int, ...], index_dtype: torch.dtype
) -> None:
    """The native public setter gets typed indices, preserving sparse row order and payload."""
    values = torch.arange(math.prod(input_shape), dtype=torch.float32).reshape(input_shape)
    # A non-contiguous selector exercises conversion without hiding a row-order mistake.
    env_ids = torch.tensor([3, 99, 1, 99], dtype=index_dtype)[::2]
    calls: list[dict[str, torch.Tensor]] = []

    def setter(*, env_ids: wp.array, full_data: bool, **properties: torch.Tensor) -> None:
        assert isinstance(env_ids, wp.array), "native indexed setters require an explicit Warp selector"
        assert env_ids.dtype == wp.int64
        assert str(env_ids.device) == "cpu"
        assert wp.to_torch(env_ids).tolist() == [3, 1]
        assert full_data is True
        assert set(properties) == {name}
        supplied = properties[name]
        assert isinstance(supplied, torch.Tensor)
        assert supplied.device == torch.device("cpu")
        assert tuple(supplied.shape) == native_shape
        torch.testing.assert_close(supplied.reshape(input_shape), values, rtol=0, atol=0)
        calls.append(properties)

    asset = SimpleNamespace(device="cpu", **{f"set_{name}_index": setter})
    IsaacLab3Backend().write_physics_property(asset, name, values, env_ids)
    assert len(calls) == 1


def test_native_raw_material_writer_keeps_cpu_int32_selectors() -> None:
    """The raw PhysX material setter keeps its separate CPU index contract."""
    values = torch.arange(4 * 2 * 3, dtype=torch.float32).reshape(4, 2, 3)
    env_ids = torch.tensor([3, 99, 1, 99], dtype=torch.int64)[::2]
    calls: list[tuple[wp.array, wp.array]] = []

    def setter(materials: wp.array, indices: wp.array) -> None:
        assert isinstance(materials, wp.array)
        assert isinstance(indices, wp.array)
        assert indices.dtype == wp.int32
        assert str(indices.device) == "cpu"
        assert wp.to_torch(indices).tolist() == [3, 1]
        torch.testing.assert_close(wp.to_torch(materials), values, rtol=0, atol=0)
        calls.append((materials, indices))

    asset = SimpleNamespace(root_view=SimpleNamespace(set_material_properties=setter))
    IsaacLab3Backend().write_physics_property(asset, "material_properties", values, env_ids)
    assert len(calls) == 1


@pytest.mark.parametrize("name", ["masses", "coms", "inertias", "material_properties"])
def test_legacy_property_writer_preserves_raw_torch_arguments(name: str) -> None:
    """Lab 2 still receives the original Torch values and CPU selectors."""
    values = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    env_ids = torch.tensor([3, 1], dtype=torch.int64)
    calls: list[tuple[torch.Tensor, torch.Tensor]] = []

    def setter(supplied: torch.Tensor, indices: torch.Tensor) -> None:
        assert supplied is values
        assert indices is env_ids
        calls.append((supplied, indices))

    asset = SimpleNamespace(root_physx_view=SimpleNamespace(**{f"set_{name}": setter}))
    IsaacLab2Backend().write_physics_property(asset, name, values, env_ids)
    assert len(calls) == 1


def test_native_startup_restore_writes_world_states_without_mutating_defaults() -> None:
    """Startup integration is discarded using configured poses, velocities and joint state."""
    defaults = {
        "root_pose": torch.tensor([[1.0, 2.0, 0.6, 0.0, 0.0, 1.0, 0.0], [-2.0, 3.0, 0.8, 0.0, 1.0, 0.0, 0.0]]),
        "root_velocity": torch.tensor([[0.1, 0.2, 0.3, 0.4, 0.5, 0.6], [-0.1, -0.2, -0.3, -0.4, -0.5, -0.6]]),
        "position": torch.tensor([[0.2, -0.4], [0.3, -0.5]]),
        "velocity": torch.tensor([[0.7, -0.8], [0.9, -1.0]]),
    }
    original_defaults = {name: value.clone() for name, value in defaults.items()}
    origins = torch.tensor([[10.0, -20.0, 0.5], [-30.0, 40.0, -0.25]])
    original_origins = origins.clone()
    received: dict[str, torch.Tensor] = {}
    calls: list[str] = []

    def write(**state: torch.Tensor) -> None:
        assert len(state) == 1, "all environments use the SDK's default index selection"
        name, value = next(iter(state.items()))
        received[name] = value
        calls.append(name)

    def reset() -> None:
        assert calls == ["root_pose", "root_velocity", "position", "velocity"]
        calls.append("reset")

    asset = SimpleNamespace(
        is_fixed_base=False,
        data=SimpleNamespace(
            default_root_pose=SimpleNamespace(torch=defaults["root_pose"]),
            default_root_vel=SimpleNamespace(torch=defaults["root_velocity"]),
            default_joint_pos=SimpleNamespace(torch=defaults["position"]),
            default_joint_vel=SimpleNamespace(torch=defaults["velocity"]),
        ),
        write_root_pose_to_sim_index=write,
        write_root_velocity_to_sim_index=write,
        write_joint_position_to_sim_index=write,
        write_joint_velocity_to_sim_index=write,
        reset=reset,
    )
    IsaacLab3Backend().restore_initial_articulation_state(asset, origins)

    assert calls == ["root_pose", "root_velocity", "position", "velocity", "reset"]
    expected_pose = torch.tensor([[11.0, -18.0, 1.1, 0.0, 0.0, 1.0, 0.0], [-32.0, 43.0, 0.55, 0.0, 1.0, 0.0, 0.0]])
    torch.testing.assert_close(received["root_pose"], expected_pose, rtol=0, atol=0)
    for name in ("root_velocity", "position", "velocity"):
        torch.testing.assert_close(received[name], original_defaults[name], rtol=0, atol=0)
    # The external writer can retain its input; later changes must not corrupt configured defaults.
    for name, value in received.items():
        value.fill_(-99.0)
        torch.testing.assert_close(defaults[name], original_defaults[name], rtol=0, atol=0)
    torch.testing.assert_close(origins, original_origins, rtol=0, atol=0)


@pytest.mark.parametrize(
    ("name", "shape", "expected"),
    [
        ("masses", (4, 2), [[6.0, 7.0], [2.0, 3.0]]),
        ("coms", (4, 2, 7), [[[42.0, 43.0, 44.0], [49.0, 50.0, 51.0]], [[14.0, 15.0, 16.0], [21.0, 22.0, 23.0]]]),
        (
            "inertias",
            (4, 1, 9),
            [
                [[27.0, 28.0, 29.0, 30.0, 31.0, 32.0, 33.0, 34.0, 35.0]],
                [[9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0]],
            ],
        ),
        (
            "inertias",
            (4, 9),
            [
                [[27.0, 28.0, 29.0, 30.0, 31.0, 32.0, 33.0, 34.0, 35.0]],
                [[9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0]],
            ],
        ),
    ],
)
@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
def test_body_writes_pass_partial_rows_without_physx_keywords(
    name: str, shape: tuple[int, ...], expected: list[Any], index_dtype: torch.dtype
) -> None:
    values = torch.arange(math.prod(shape), dtype=torch.float32).reshape(shape)
    original = values.clone()
    selector = torch.tensor([3, 99, 1, 99], dtype=index_dtype)[::2]
    calls: list[torch.Tensor] = []

    def setter(*, env_ids: wp.array, **properties: torch.Tensor) -> None:
        assert isinstance(env_ids, wp.array)
        assert env_ids.dtype == wp.int64
        assert str(env_ids.device) == "cpu"
        assert wp.to_torch(env_ids).tolist() == [3, 1]
        assert set(properties) == {name}, "Newton public setters do not accept full_data"
        selected = properties[name]
        assert selected.device.type == "cpu"
        assert selected.dtype == torch.float32
        torch.testing.assert_close(selected, torch.tensor(expected), rtol=0, atol=0)
        calls.append(selected)

    asset = SimpleNamespace(device="cpu", **{f"set_{name}_index": setter})
    backend = IsaacLab3Backend(IsaacLab3Config(physics_backend="newton"))
    backend.write_physics_property(asset, name, values, selector)
    assert len(calls) == 1
    torch.testing.assert_close(values, original, rtol=0, atol=0)


@pytest.mark.parametrize("kind", ["articulation", "rigid_object", "fixed_object"])
def test_materials_expose_two_real_channels_and_write_only_selected_rows(
    monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    """Selected material writes preserve interleaved shapes owned by other actors."""
    friction = wp.array(
        [1.0, 101.0, 2.0, 3.0, 4.0, 102.0, 5.0, 6.0, 7.0, 103.0, 8.0, 9.0, 10.0, 104.0, 11.0, 12.0],
        dtype=wp.float32,
        device="cpu",
    )
    restitution = wp.array(
        [0.01, 0.91, 0.02, 0.03, 0.04, 0.92, 0.05, 0.06, 0.07, 0.93, 0.08, 0.09, 0.10, 0.94, 0.11, 0.12],
        dtype=wp.float32,
        device="cpu",
    )
    notifications: list[object] = []
    body_count = 2 if kind == "articulation" else 1
    body_names = ["pelvis", "hand"] if kind == "articulation" else ["freebox"]
    body_shapes = {}
    for row in range(4):
        body = row * body_count
        body_shapes[body] = [4 * row] if kind == "articulation" else [4 * row, 4 * row + 2, 4 * row + 3]
        if kind == "articulation":
            body_shapes[body + 1] = [4 * row + 2, 4 * row + 3]
    model = SimpleNamespace(
        shape_material_mu=friction,
        shape_material_restitution=restitution,
        articulation_start=wp.array([row * body_count for row in range(4)], dtype=wp.int32, device="cpu"),
        articulation_end=wp.array([(row + 1) * body_count for row in range(4)], dtype=wp.int32, device="cpu"),
        joint_child=wp.array(list(range(4 * body_count)), dtype=wp.int32, device="cpu"),
        body_label=[f"actor/{name}" for _ in range(4) for name in body_names],
        body_shapes=body_shapes,
    )
    manager = SimpleNamespace(backend=SimpleNamespace(model=model), add_model_change=notifications.append)
    native_sim = ModuleType("isaaclab.sim")
    native_sim.SimulationContext = SimpleNamespace(  # type: ignore[attr-defined]
        instance=lambda: SimpleNamespace(physics_manager=manager)
    )

    class ModelFlags(IntFlag):
        SHAPE_PROPERTIES = 8

    native_newton = ModuleType("newton")
    native_newton.ModelFlags = ModelFlags  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "isaaclab.sim", native_sim)
    monkeypatch.setitem(sys.modules, "newton", native_newton)

    view = SimpleNamespace(
        articulation_ids=wp.array([[0], [1], [2], [3]], dtype=wp.int32, device="cpu"),
        link_names=body_names,
        shape_count=3,
    )
    asset = (
        SimpleNamespace(
            is_world_fixed=True,
            shape_ids=torch.tensor([[4 * row, 4 * row + 2, 4 * row + 3] for row in range(4)]),
            num_instances=4,
        )
        if kind == "fixed_object"
        else SimpleNamespace(root_view=view, num_instances=4)
    )
    full_values = physics_engines.read_materials(asset)
    expected_read = torch.tensor(
        [
            [[1.0, 0.01], [2.0, 0.02], [3.0, 0.03]],
            [[4.0, 0.04], [5.0, 0.05], [6.0, 0.06]],
            [[7.0, 0.07], [8.0, 0.08], [9.0, 0.09]],
            [[10.0, 0.10], [11.0, 0.11], [12.0, 0.12]],
        ]
    )
    assert tuple(full_values.shape) == (4, 3, 2)
    assert full_values.device.type == "cpu"
    torch.testing.assert_close(full_values, expected_read, rtol=0, atol=0)
    full_values[3] = torch.tensor([[30.0, 0.30], [31.0, 0.31], [32.0, 0.32]])
    full_values[1] = torch.tensor([[20.0, 0.20], [21.0, 0.21], [22.0, 0.22]])
    # Reading creates an owned buffer; only an explicit write changes the model.
    torch.testing.assert_close(
        wp.to_torch(friction),
        torch.tensor([1.0, 101.0, 2.0, 3.0, 4.0, 102.0, 5.0, 6.0, 7.0, 103.0, 8.0, 9.0, 10.0, 104.0, 11.0, 12.0]),
        rtol=0,
        atol=0,
    )

    selector = torch.tensor([3, 99, 1, 99], dtype=torch.int32)[::2]
    physics_engines.write_materials(asset, full_values, selector)
    torch.testing.assert_close(
        wp.to_torch(friction),
        torch.tensor([1.0, 101.0, 2.0, 3.0, 20.0, 102.0, 21.0, 22.0, 7.0, 103.0, 8.0, 9.0, 30.0, 104.0, 31.0, 32.0]),
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        wp.to_torch(restitution),
        torch.tensor([0.01, 0.91, 0.02, 0.03, 0.20, 0.92, 0.21, 0.22, 0.07, 0.93, 0.08, 0.09, 0.30, 0.94, 0.31, 0.32]),
        rtol=0,
        atol=0,
    )
    assert notifications == [ModelFlags.SHAPE_PROPERTIES]
    with pytest.raises(ValueError, match="must have shape"):
        physics_engines.write_materials(asset, torch.zeros(4, 3, 3), selector)
    assert notifications == [ModelFlags.SHAPE_PROPERTIES]


@pytest.fixture
def sdk_math(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Stand in for the optional SDK's documented array conversion boundary."""
    calls: list[str] = []
    module = ModuleType("isaaclab.utils.math")

    def convert_quat(quat: npt.NDArray[np.float64], to: str) -> npt.NDArray[np.float64]:
        assert isinstance(quat, np.ndarray)
        assert quat.shape == (4,)
        calls.append(to)
        return np.roll(quat, -1 if to == "xyzw" else 1)

    module.convert_quat = convert_quat  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "isaaclab.utils.math", module)
    return calls


@pytest.mark.parametrize("family", [2, 3])
@pytest.mark.parametrize("container", [list, tuple])
def test_config_quaternions_reuse_the_sdk_boundary_in_the_declared_direction(
    sdk_math: list[str], family: int, container: type
) -> None:
    backend = IsaacLab3Backend() if family == 3 else IsaacLab2Backend()
    config = container([0.4, 0.1, -0.2, 0.3])
    expected_native = (0.1, -0.2, 0.3, 0.4) if family == 3 else (0.4, 0.1, -0.2, 0.3)
    native = backend.config_quat_to_native(config)
    restored = backend.config_quat_from_native(container(expected_native))
    assert native == expected_native
    assert restored == (0.4, 0.1, -0.2, 0.3)
    # Native ray patterns use Torch's default float dtype. NumPy float64
    # scalars here would make the SDK's quaternion rotation reject those rays.
    assert torch.tensor(native).dtype == torch.get_default_dtype()
    assert torch.tensor(restored).dtype == torch.get_default_dtype()
    assert sdk_math == (["xyzw", "wxyz"] if family == 3 else [])
    assert config == container([0.4, 0.1, -0.2, 0.3])


@pytest.mark.parametrize("family", [2, 3])
def test_runtime_quaternions_keep_batched_values_dtype_and_native_identity(family: int) -> None:
    backend = IsaacLab3Backend() if family == 3 else IsaacLab2Backend()
    xyzw = torch.tensor([[[0.1, -0.2, 0.3, 0.4], [0.5, 0.6, -0.7, 0.8]]], dtype=torch.float64)
    native = xyzw.roll(1, dims=-1) if family == 2 else xyzw
    torch.testing.assert_close(backend.quat_from_native(native), xyzw, rtol=0, atol=0)


def test_full_state_helper_preserves_other_columns_and_input() -> None:
    values = torch.tensor([[10, 20, 30, 4, 1, 2, 3, 40, 50]], dtype=torch.float32)
    original = values.clone()
    result = fullstate_wxyz_to_xyzw(values)
    expected = torch.tensor([[10, 20, 30, 1, 2, 3, 4, 40, 50]], dtype=torch.float32)
    torch.testing.assert_close(result, expected, rtol=0, atol=0)
    torch.testing.assert_close(values, original, rtol=0, atol=0)
    assert result.data_ptr() != values.data_ptr()


def test_backend_selection_imports_without_the_sdk() -> None:
    code = """
import sys
from holosoma.simulator.isaacsim.backends.isaaclab2 import IsaacLab2Backend
from holosoma.simulator.isaacsim.backends.isaaclab3 import IsaacLab3Backend
IsaacLab2Backend()
IsaacLab3Backend()
assert not any(name == 'isaaclab' or name.startswith('isaaclab.') for name in sys.modules)
"""
    completed = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert completed.returncode == 0, completed.stdout + completed.stderr


@pytest.mark.parametrize("family", [2, 3])
def test_mass_event_uses_the_supplied_frontend_backend_for_sparse_writes(
    monkeypatch: pytest.MonkeyPatch, family: int
) -> None:
    """Run the real event and sampler, mocking only SDK imports and asset buffers."""
    assets = ModuleType("isaaclab.assets")
    assets.Articulation = object  # type: ignore[attr-defined]
    assets.RigidObject = object  # type: ignore[attr-defined]
    managers = ModuleType("isaaclab.managers")
    managers.SceneEntityCfg = SimpleNamespace  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "isaaclab.assets", assets)
    monkeypatch.setitem(sys.modules, "isaaclab.managers", managers)
    # Load the unchanged production module under an isolated name so its external
    # SDK import substitutes cannot leak into another test's normal module cache.
    path = Path(__file__).resolve().parents[1] / "events.py"
    spec = importlib.util.spec_from_file_location("_explicit_backend_events", path)
    assert spec is not None and spec.loader is not None
    events = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(events)

    backend = IsaacLab3Backend() if family == 3 else IsaacLab2Backend()
    monkeypatch.setenv("HOLOSOMA_ISAACSIM_BACKEND", "isaaclab2" if family == 3 else "isaaclab3")
    physical_masses = torch.tensor([[2.0, 3.0], [5.0, 7.0], [11.0, 13.0], [17.0, 19.0]])
    expected = torch.tensor([[2.0, 3.0], [5.0, 9.5], [11.0, 13.0], [17.0, 21.5]])
    received_selectors: list[list[int]] = []

    def legacy_setter(values: torch.Tensor, env_ids: torch.Tensor) -> None:
        assert isinstance(env_ids, torch.Tensor)
        assert env_ids.device.type == "cpu"
        received_selectors.append(env_ids.tolist())
        physical_masses[env_ids] = values[env_ids]

    def native_setter(*, masses: torch.Tensor, env_ids: wp.array, full_data: bool) -> None:
        assert isinstance(env_ids, wp.array)
        assert env_ids.dtype == wp.int64
        assert str(env_ids.device) == "cpu"
        assert full_data is True
        indices = wp.to_torch(env_ids)
        received_selectors.append(indices.tolist())
        physical_masses[indices] = masses[indices]

    asset = SimpleNamespace(
        device="cpu",
        num_bodies=2,
        data=SimpleNamespace(body_mass=SimpleNamespace(torch=physical_masses)),
        root_physx_view=SimpleNamespace(get_masses=lambda: physical_masses.clone(), set_masses=legacy_setter),
        set_masses_index=native_setter,
    )

    class Scene(dict[str, Any]):
        num_envs = 4

    env = SimpleNamespace(backend=backend, scene=Scene(robot=asset))
    sampler = TermSampler.bind(base_seed=23, term_name="explicit-backend-mass", stage=STAGE_SETUP)
    events.randomize_rigid_body_mass(
        env,
        torch.tensor([3, 1]),
        SimpleNamespace(name="robot", body_ids=[1]),
        mass=[2.5, 2.5],
        operation="add",
        sampler=sampler,
        recompute_inertia=False,
    )
    assert received_selectors == [[3, 1]]
    torch.testing.assert_close(physical_masses, expected, rtol=0, atol=0)
