"""Frame freshness through SimulationTask.run and the shared BaseTask control-frame schedule.

A backend renders its offscreen outputs at the start of FRAME_END, after the control step's last
substep, so a camera consumer egresses the frame drawn for the state written on that same step.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
import torch

from holosoma.config_types.env import EnvConfig
from holosoma.config_types.plugin import MotionPlaybackPluginConfig
from holosoma.config_types.robot import RobotConfig
from holosoma.envs.base_task.base_task import BaseTask
from holosoma.envs.simulation_task import SimulationTask
from holosoma.hooks import HookRegistry, Phase
from holosoma.managers.randomization import RandomizationManager
from holosoma.managers.termination import TerminationManager
from holosoma.simulator.base_simulator.base_simulator import BaseSimulator
from holosoma.simulator.shared.scene_types import EnvOriginsScene

FPS = 200
DECIMATION = 4
"""IsaacSim's registered defaults (holosoma.config_values.simulator): 200 Hz physics, 50 Hz control."""

SUBSTEP = "physics_substep"
"""Marker the fake records where the physics substep runs, so hooks are placed relative to it."""


class _LoopOverranError(AssertionError):
    """The loop outlived the fake's substep budget."""


class _FakeSim:
    """Stand-in simulator that draws when rendered and records the loop's phases.

    ``offscreen`` marks a backend with offscreen outputs (RTX cameras, video), which renders them
    from its own FRAME_END ``sensors.render`` hook, ahead of every consumer, as IsaacSim does.

    A playback-style plugin samples on FRAME_BEGIN, writes on PRE_STEP and egresses the last draw on
    FRAME_END. A substep budget makes a loop that never finishes fail instead of hanging.
    """

    def __init__(self, *, frames: int, decimation: int = DECIMATION, offscreen: bool = True) -> None:
        self.hooks = HookRegistry()
        self.decimation = decimation
        self.offscreen = offscreen
        self.frames = frames
        self._budget = (frames + 2) * decimation
        self.substeps = 0
        self._shutdown = False
        self._sampled: int | None = None
        self._written: int | None = None
        self._rendered: object = None
        self.rendered_at: int | None = None
        self.control_steps = 0
        self.captured: list[object] = []
        self.drawn_at_egress: list[int | None] = []
        self.phases: list[Phase | str] = []
        self.renders: list[int] = []
        self.video_recorder = None

        self.hooks.add(Phase.FRAME_END, self._render_sensors, name="sensors.render")
        self.hooks.add(Phase.FRAME_BEGIN, self._sample, name="fake.sample")
        self.hooks.add(Phase.PRE_STEP, self._write, name="fake.write")
        self.hooks.add(Phase.POST_STEP, self._post_step, name="fake.post_step")
        self.hooks.add(Phase.FRAME_END, self._egress, name="fake.egress")

    @property
    def shutdown_requested(self) -> bool:
        return self._shutdown or len(self.captured) >= self.frames

    def request_shutdown(self, reason: str = "") -> None:
        self._shutdown = True

    def _render_sensors(self) -> None:
        if self.offscreen:
            self.render()

    def render(self, sync_frame_time: bool = True) -> None:
        self.renders.append(self.substeps)
        self._rendered = self._scene_state()
        self.rendered_at = self.substeps

    def simulate_at_each_physics_step(self) -> None:
        self.substeps += 1
        if self.substeps > self._budget:
            raise _LoopOverranError(
                f"the loop ran {self.substeps} substeps without reaching {self.frames} frame(s) "
                f"(budget {self._budget}); egressed {len(self.captured)}"
            )
        # Physics phases bracket the substep here, as BaseSimulator.simulate_at_each_physics_step emits them.
        self.hooks.emit(Phase.PRE_STEP)
        self.phases.append(SUBSTEP)
        self.hooks.emit(Phase.POST_STEP)

    def _scene_state(self) -> object:
        """What a draw captures: the value PRE_STEP wrote."""
        return self._written

    def _sample(self) -> None:
        self.phases.append(Phase.FRAME_BEGIN)
        self._sampled = self.control_steps
        self.control_steps += 1

    def _write(self) -> None:
        self.phases.append(Phase.PRE_STEP)
        self._written = self._sampled

    def _post_step(self) -> None:
        self.phases.append(Phase.POST_STEP)

    def _egress(self) -> None:
        self.phases.append(Phase.FRAME_END)
        self.captured.append(self._rendered)
        self.drawn_at_egress.append(self.rendered_at)


class _LoopTask(SimulationTask):
    """The production scheduler and run loop over a fake simulator, without backend construction."""

    def __init__(self, sim: _FakeSim, *, headless: bool = True, viewer_update_decimation: int = 1) -> None:
        self.simulator = cast("BaseSimulator", sim)
        self.hooks = sim.hooks
        self.config = cast(
            "EnvConfig",
            SimpleNamespace(
                viewer_update_decimation=viewer_update_decimation,
                time_scale=0.0,
                robot=SimpleNamespace(asset=SimpleNamespace(robot_type="test")),
                simulator=SimpleNamespace(
                    _target_="test.Simulator",
                    config=SimpleNamespace(
                        sim=SimpleNamespace(
                            fps=FPS,
                            control_decimation_steps=sim.decimation,
                        )
                    ),
                ),
                terrain=SimpleNamespace(terrain_term=SimpleNamespace(mesh_type="plane", func="test.terrain")),
            ),
        )
        self.device = "cpu"
        self.num_envs = 1
        self.viewer = None if headless else object()
        self.sim_dt = 1 / FPS
        self.randomization_manager = cast("RandomizationManager", SimpleNamespace(step=lambda: None))
        no_ends = torch.zeros(self.num_envs, dtype=torch.bool)
        self.termination_manager = cast("TerminationManager", SimpleNamespace(check=lambda: (no_ends, no_ends)))
        self.robot_config = cast("RobotConfig", SimpleNamespace(default_dof_positions=dict))
        self.dof_names: list[str] = []
        self._episode_open = torch.zeros(self.num_envs, dtype=torch.bool)
        self._init_buffers()
        self._add_pacing_hooks()

    def reset_envs_idx(
        self,
        env_ids: torch.Tensor | None = None,
        target_states: dict[str, Any] | None = None,
        target_buf: dict[str, Any] | None = None,
    ) -> None:
        self._start_episodes(torch.arange(self.num_envs) if env_ids is None else env_ids)


def _run(sim: _FakeSim, *, headless: bool = True, viewer_update_decimation: int = 1) -> None:
    """Drive the real SimulationTask loop over ``sim``, unthrottled."""
    _LoopTask(sim, headless=headless, viewer_update_decimation=viewer_update_decimation).run()


def _expected_phases(groups: int, decimation: int = DECIMATION) -> list[Phase | str]:
    """The schedule ``BaseTask._physics_step`` emits: FRAME_BEGIN, every substep, then FRAME_END."""
    substeps: list[Phase | str] = [Phase.PRE_STEP, SUBSTEP, Phase.POST_STEP] * decimation
    return [Phase.FRAME_BEGIN, *substeps, Phase.FRAME_END] * groups


# ----- frame freshness -----


@pytest.mark.parametrize("decimation", [DECIMATION, 1])
def test_each_frame_egresses_the_draw_of_its_own_control_step(decimation: int) -> None:
    """Offscreen outputs draw once per frame, at FRAME_END, so it egresses that frame's state."""
    sim = _FakeSim(frames=3, decimation=decimation)

    _run(sim)

    last_substeps = [decimation, 2 * decimation, 3 * decimation]
    assert sim.captured == [0, 1, 2]
    assert sim.drawn_at_egress == last_substeps
    assert sim.phases == _expected_phases(groups=3, decimation=decimation)


# ----- shutdown and the viewer -----


def test_shutdown_asked_for_inside_a_frame_still_egresses_that_frame() -> None:
    """request_shutdown stops the run after the current frame, which still egresses."""
    sim = _FakeSim(frames=99)

    def ask_mid_frame() -> None:
        if sim.substeps == DECIMATION + 1:  # first substep of the second frame
            sim.request_shutdown("test")

    sim.hooks.add(Phase.POST_STEP, ask_mid_frame, name="test.ask")

    _run(sim)

    assert sim.captured == [0, 1]
    assert sim.substeps == 2 * DECIMATION


def test_a_frame_that_opens_always_closes() -> None:
    """Shutdown asked for from FRAME_BEGIN still closes that frame, so the phases stay paired."""
    sim = _FakeSim(frames=99)

    def ask_on_frame_begin() -> None:
        if sim.control_steps == 3:  # the third frame asks to stop while being opened
            sim.request_shutdown("test")

    sim.hooks.add(Phase.FRAME_BEGIN, ask_on_frame_begin, name="test.ask")

    _run(sim)

    assert sim.captured == [0, 1, 2]
    assert sim.phases == _expected_phases(groups=3)
    assert sim.substeps == 3 * DECIMATION


def test_episode_events_fire_once_per_batch_of_envs() -> None:
    sim = _FakeSim(frames=1)
    task = _LoopTask(sim)
    task._episode_open = torch.zeros(3, dtype=torch.bool)
    events: list[tuple[str, list[int]]] = []
    task.hooks.add(Phase.EPISODE_START, lambda ids: events.append(("start", ids.tolist())), name="t.start")
    task.hooks.add(Phase.EPISODE_END, lambda ids: events.append(("end", ids.tolist())), name="t.end")

    task._start_episodes(torch.tensor([0, 2]))
    task._end_episodes(torch.tensor([0, 2]))
    task._end_episodes(torch.tensor([], dtype=torch.long))

    assert events == [("start", [0, 2]), ("end", [0, 2])]


def test_viewer_renders_on_its_own_schedule_when_not_headless() -> None:
    """A windowed run draws the viewport every ``viewer_update_decimation``, here after each frame's last substep."""
    sim = _FakeSim(frames=3, offscreen=False)

    _run(sim, headless=False, viewer_update_decimation=DECIMATION)

    assert sim.renders == [4, 8, 12]


def test_headless_never_renders_the_viewport() -> None:
    """Headless leaves the viewport alone even at a decimation that would draw every step."""
    sim = _FakeSim(frames=3, offscreen=False)

    _run(sim, headless=True, viewer_update_decimation=1)

    assert sim.renders == []


# ----- integration: the real playback plugin driven by the real loop -----


CLIP_FRAMES = 5
CLIP_JOINT0 = [10.0 + i for i in range(CLIP_FRAMES)]
"""``joint0`` per clip frame."""


@pytest.fixture
def local_path_loaders(monkeypatch: pytest.MonkeyPatch) -> None:
    """Register the production local path loaders directly instead of through entry points."""
    from holosoma.utils import core_path_loaders, path

    monkeypatch.setattr(
        path,
        "_entrypoint_loaders",
        lambda: (
            (path._RegisteredLoader(core_path_loaders.local_path_loader, "local"),),
            (path._RegisteredLoader(core_path_loaders.local_paths_loader, "local"),),
        ),
    )


def _clip(tmp_path: Path, name: str) -> str:
    """A ``CLIP_FRAMES``-row floating-base clip whose ``joint0`` counts 10, 11, 12, ... per frame."""
    frames = np.arange(CLIP_FRAMES, dtype=np.float32)
    root = np.zeros((CLIP_FRAMES, 7), dtype=np.float32)
    root[:, 3] = 1.0  # identity quat, wxyz
    joints = np.stack([10 + frames, 20 + frames], axis=1).astype(np.float32)
    target = tmp_path / name
    np.save(target, np.concatenate([root, joints], axis=1))
    return str(target)


class _PlaybackSim(_FakeSim):
    """``_FakeSim`` plus the surface MotionPlaybackPlugin writes through; a draw captures ``joint0``."""

    def __init__(self, *, decimation: int, budget_frames: int) -> None:
        super().__init__(frames=budget_frames, decimation=decimation)
        self.num_envs = 1
        self.num_dof = 2
        self.dof_names = ["joint_0", "joint_1"]
        self.sim_device = "cpu"
        self.dof_pos = torch.zeros(1, self.num_dof)
        self.dof_vel = torch.zeros(1, self.num_dof)
        self.robot_root_states = torch.zeros(1, 13)
        self.scene = EnvOriginsScene(torch.zeros(1, 3), self.sim_device)
        self.robot_config = SimpleNamespace(asset=SimpleNamespace(fix_base_link=False))
        self.simulator_config = SimpleNamespace(sim=SimpleNamespace(fps=FPS, control_decimation_steps=self.decimation))

    @property
    def shutdown_requested(self) -> bool:
        return self._shutdown

    def set_actor_states(self, names: list[str], env_ids: torch.Tensor, states: torch.Tensor) -> None:
        pass

    def _scene_state(self) -> object:
        return round(float(self.dof_pos[0, 0]), 4)


@pytest.mark.parametrize("clips", [1, 2])
@pytest.mark.parametrize("decimation", [1, 2, DECIMATION])
def test_playback_egresses_every_clip_frame_exactly_once(
    tmp_path: Path, local_path_loaders: None, decimation: int, clips: int
) -> None:
    """A finite playlist egresses each clip frame once: no stale first frame, no doubled last one."""
    sim = _PlaybackSim(decimation=decimation, budget_frames=(CLIP_FRAMES + 2) * clips)
    cfg = MotionPlaybackPluginConfig(
        motion_files=[_clip(tmp_path, f"clip{index}.npy") for index in range(clips)],
        fps=FPS / decimation,  # one clip frame per control step
        n_run=1,
    )
    task = _LoopTask(sim)
    cfg.get_cls()(cfg, task)

    task.run()

    assert sim.captured == CLIP_JOINT0 * clips


def test_episode_start_hooks_run_after_the_reset_steps() -> None:
    sim = _FakeSim(frames=1)
    task = _LoopTask(sim)
    task.episode_count = torch.zeros(task.num_envs, dtype=torch.long)
    task._reset_targets = (None, None)
    order: list[str] = []

    def record(step: str) -> Any:
        def _record(*_args: Any) -> None:
            order.append(step)

        return _record

    task._reset_envs_idx_impl = record("write state")  # type: ignore[method-assign]
    task.randomization_manager = cast("RandomizationManager", SimpleNamespace(reset=record("reset randomization")))
    task.termination_manager = cast("TerminationManager", SimpleNamespace(reset=record("reset termination")))
    task._refresh_envs_after_reset = record("forward kinematics")  # type: ignore[method-assign]
    sim.sensor_manager = SimpleNamespace(reset_contacts=record("reset contacts"))  # type: ignore[attr-defined]
    sim.simulator_config = SimpleNamespace(sim=SimpleNamespace(num_rerenders_on_reset=0))  # type: ignore[attr-defined]
    sim.render_sensors = record("re-render")  # type: ignore[attr-defined]
    task._reanchor_gantry = record("re-anchor gantry")  # type: ignore[method-assign]
    task._register_step_hooks()
    task.hooks.add(Phase.EPISODE_START, record("episode start"), name="t.start")

    BaseTask.reset_envs_idx(task, torch.tensor([0]))

    assert order == [
        "write state",
        "reset randomization",
        "reset termination",
        "forward kinematics",
        "reset contacts",
        "re-render",
        "re-anchor gantry",
        "episode start",
    ]
