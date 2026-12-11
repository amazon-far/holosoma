"""Focused tests for explicit MuJoCo renderer cleanup."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest

pytest.importorskip("mujoco")

from holosoma.config_types.video import VideoConfig
from holosoma.hooks import HookRegistry, Phase
from holosoma.simulator.mujoco import mujoco as mujoco_module
from holosoma.simulator.mujoco.backends import classic_backend as classic_backend_module
from holosoma.simulator.mujoco.backends.base import apply_sensor_scene_flags
from holosoma.simulator.mujoco.backends.classic_backend import ClassicBackend
from holosoma.simulator.mujoco.mujoco import MuJoCo
from holosoma.simulator.mujoco.video_recorder import MuJoCoVideoRecorder
from holosoma.simulator.shared.video_recorder import VideoRecorderInterface

pytestmark = pytest.mark.no_sim


class _Renderer:
    def __init__(self, *, fail: bool = False, events: list[str] | None = None, label: str = "") -> None:
        self.closed = 0
        self.fail = fail
        self.events = events
        self.label = label

    def close(self) -> None:
        self.closed += 1
        if self.events is not None:
            self.events.append(self.label)
        if self.fail:
            raise RuntimeError("close failed")


def _mujoco_simulator() -> MuJoCo:
    simulator_config = SimpleNamespace(
        debug_viz=False,
        sim=SimpleNamespace(kinematic_playback=False, fps=200.0, control_decimation_steps=4),
    )
    tyro_config = SimpleNamespace(
        training=SimpleNamespace(num_envs=1),
        simulator=simulator_config,
        scene=SimpleNamespace(),
        sensors={},
        robot=SimpleNamespace(),
        logger=SimpleNamespace(video=VideoConfig(enabled=False), headless_recording=False),
        experiment_dir=None,
        joint_drive=None,
    )
    return MuJoCo(tyro_config, terrain_manager=SimpleNamespace(), device="cpu", hooks=HookRegistry())  # type: ignore[arg-type]


@pytest.mark.parametrize("fixed", [False, True], ids=["floating", "fixed"])
def test_render_tracks_the_selected_world_robot_root(fixed: bool) -> None:
    simulator = object.__new__(MuJoCo)
    selected_world = 3
    root_position = np.array([4.0, 5.0, 6.0])
    data = SimpleNamespace(qpos=np.zeros(10), xpos=np.zeros((8, 3)))
    data.qpos[2:5] = root_position
    data.xpos[7] = root_position
    render_worlds: list[int] = []
    syncs: list[None] = []

    def get_render_data(*, world_id: int) -> Any:
        render_worlds.append(world_id)
        return data

    simulator.backend = cast("Any", SimpleNamespace(get_render_data=get_render_data))
    simulator.current_world_id = selected_world
    simulator.viewer = SimpleNamespace(
        cam=SimpleNamespace(lookat=np.zeros(3)),
        sync=lambda: syncs.append(None),
    )
    simulator.simulator_config = cast("Any", SimpleNamespace(viewer=SimpleNamespace(enable_tracking=True)))
    simulator.object_addrs = {} if fixed else {"robot": {"qpos_addr": 2}}
    simulator.static_object_body_ids = {"robot": 7} if fixed else {}
    simulator.debug_viz_enabled = False

    simulator.render()

    assert render_worlds == [selected_world]
    np.testing.assert_array_equal(simulator.viewer.cam.lookat, root_position)
    assert syncs == [None]


def test_mujoco_closes_viewer_before_backend_once(monkeypatch: pytest.MonkeyPatch) -> None:
    simulator = _mujoco_simulator()
    events: list[str] = []
    backend = _Renderer(events=events, label="backend")
    viewer = _Renderer(events=events, label="viewer")
    simulator.backend = backend  # type: ignore[assignment]
    simulator.headless = False
    simulator.root_model = object()
    simulator.root_data = object()
    simulator.debug_viz_enabled = False
    viewer.opt = object()  # type: ignore[attr-defined]
    monkeypatch.setattr(mujoco_module, "ViewerInputController", lambda _sim: SimpleNamespace(on_key=None))
    monkeypatch.setattr(mujoco_module.mujoco.viewer, "launch_passive", lambda *_args, **_kwargs: viewer)
    monkeypatch.setattr(mujoco_module, "apply_sensor_scene_flags", lambda *_args, **_kwargs: None)

    simulator.setup_viewer()
    simulator.hooks.emit(Phase.CLOSE)
    simulator.hooks.emit(Phase.CLOSE)

    assert events == ["viewer", "backend"]
    assert viewer.closed == 1
    assert backend.closed == 1
    assert cast("object", simulator.backend) is backend


def test_classic_backend_continues_closing_after_renderer_failure() -> None:
    backend = object.__new__(ClassicBackend)
    backend._closed = False
    failed = _Renderer(fail=True)
    healthy = _Renderer()
    backend._cam_ids = {"head": 1}
    backend._mj_renderers = {"head": {"rgb": failed, "depth": healthy}}

    with pytest.raises(RuntimeError, match="head/rgb"):
        backend.close()

    assert failed.closed == 1
    assert healthy.closed == 1
    assert backend._mj_renderers == {}


@pytest.mark.mujoco_classic
@pytest.mark.parametrize(
    ("initial_size", "camera_sizes", "expected_size"),
    [
        pytest.param(
            (640, 480),
            ((1920, 720), (1280, 1080)),
            (1920, 1080),
            id="largest-dimensions-across-cameras",
        ),
        pytest.param(
            (2560, 480),
            ((1920, 1080),),
            (2560, 1080),
            id="preserve-larger-existing-width",
        ),
        pytest.param(
            (640, 1440),
            ((1920, 1080),),
            (1920, 1440),
            id="preserve-larger-existing-height",
        ),
    ],
)
def test_classic_backend_sizes_framebuffer_for_mounted_cameras(
    monkeypatch: pytest.MonkeyPatch,
    initial_size: tuple[int, int],
    camera_sizes: tuple[tuple[int, int], ...],
    expected_size: tuple[int, int],
) -> None:
    created_sizes: list[tuple[int, int]] = []

    class _CameraRenderer:
        def __init__(self, _model: Any, *, height: int, width: int) -> None:
            created_sizes.append((width, height))

        def enable_depth_rendering(self) -> None:
            return None

    backend = object.__new__(ClassicBackend)
    backend._closed = False
    backend.model = SimpleNamespace(
        vis=SimpleNamespace(
            global_=SimpleNamespace(offwidth=initial_size[0], offheight=initial_size[1]),
        ),
    )
    backend._cam_ids = {}
    backend._mj_renderers = {}
    monkeypatch.setattr(classic_backend_module.mujoco, "mj_name2id", lambda *_args: 7)
    monkeypatch.setattr(classic_backend_module.mujoco, "Renderer", _CameraRenderer)
    cameras = [
        SimpleNamespace(
            name=f"camera_{index}",
            config=SimpleNamespace(width=width, height=height, data_types=["depth"]),
        )
        for index, (width, height) in enumerate(camera_sizes)
    ]

    backend.create_renderers([cast("Any", camera) for camera in cameras])

    assert (backend.model.vis.global_.offwidth, backend.model.vis.global_.offheight) == expected_size
    assert created_sizes == list(camera_sizes)


def test_video_cleanup_closes_renderer_even_if_shared_cleanup_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    recorder = object.__new__(MuJoCoVideoRecorder)
    renderer = _Renderer()
    recorder._renderer = renderer
    recorder._camera = object()
    recorder.recording_thread = None

    def _fail_cleanup(_self: Any) -> None:
        raise RuntimeError("shared cleanup failed")

    monkeypatch.setattr(VideoRecorderInterface, "cleanup", _fail_cleanup)
    with pytest.raises(RuntimeError, match=r"shared cleanup failed"):
        recorder.cleanup()

    assert renderer.closed == 1
    assert recorder._renderer is None
    assert recorder._camera is None  # type: ignore[unreachable]  # cleanup mutates the narrowed attribute.


def test_sensor_scene_flags_show_robot_visual_group_only() -> None:
    option = apply_sensor_scene_flags(False)

    assert [index for index, enabled in enumerate(option.geomgroup) if enabled] == [0, 1, 2, 4]
