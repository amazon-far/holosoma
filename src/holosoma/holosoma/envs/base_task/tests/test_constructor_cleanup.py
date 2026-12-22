from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from holosoma.envs.base_task import base_task as base_task_module
from holosoma.envs.base_task.base_task import BaseTask
from holosoma.hooks import HookRegistry, Phase

pytestmark = pytest.mark.no_sim


def test_task_setup_failure_emits_close(monkeypatch: pytest.MonkeyPatch) -> None:
    close = MagicMock()

    def fail_during_setup(self: BaseTask, *_args: object, **_kwargs: object) -> None:
        self.hooks = HookRegistry()
        self.hooks.add(Phase.CLOSE, close, name="backend.close")
        raise ValueError("manager setup failed")

    monkeypatch.setattr(BaseTask, "_initialize_base_task", fail_during_setup)

    with pytest.raises(ValueError, match="manager setup failed"):
        BaseTask(object())  # type: ignore[arg-type]

    close.assert_called_once_with()


def test_task_preserves_interrupt_when_constructor_cleanup_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    close = MagicMock(side_effect=RuntimeError("close failed"))

    def interrupt_during_setup(self: BaseTask, *_args: object, **_kwargs: object) -> None:
        self.hooks = HookRegistry()
        self.hooks.add(Phase.CLOSE, close, name="backend.close")
        raise KeyboardInterrupt

    monkeypatch.setattr(BaseTask, "_initialize_base_task", interrupt_during_setup)

    with pytest.raises(KeyboardInterrupt):
        BaseTask(object())  # type: ignore[arg-type]

    close.assert_called_once_with()


def test_task_builds_plugins_before_state_reads_with_pacing_after_them(monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[str] = []

    class _Simulator:
        def __init__(self, *, hooks: HookRegistry, **_kwargs: object) -> None:
            self.sim_dt = 0.005
            self.hooks = hooks
            self.prepared = False
            events.append("simulator")

        def set_headless(self, _headless: bool) -> None:
            pass

        def setup(self) -> None:
            pass

        def setup_terrain(self) -> None:
            pass

        def get_dof_limits_properties(self) -> tuple[object, object, object]:
            return object(), object(), object()

        def prepare_sim(self) -> None:
            self.prepared = True

        def setup_viewer(self) -> None:
            assert self.prepared
            self.viewer = object()
            events.append("viewer")

        def render_sensors(self, env_ids: object = None, num_renders: object = None) -> None:
            events.append("capture")

        def register_mount_poses(self) -> None:
            events.append("mount_poses")

    class _ProbePlugin:
        def __init__(self, _cfg: object, task: BaseTask) -> None:
            assert task.hooks is task.simulator.hooks
            events.append("plugins")
            task.hooks.add(Phase.POST_STEP, lambda: None, name="probe.post_step")

    simulator_config = SimpleNamespace(
        _target_="test.Simulator",
        config=SimpleNamespace(name="test", sim=SimpleNamespace(fps=200, control_decimation_steps=4)),
    )
    config = SimpleNamespace(
        simulator=simulator_config,
        terrain=object(),
        robot=SimpleNamespace(dof_names=["j0"], body_names=["base"], body_tags={}, joint_tags={}),
        action=None,
        training=SimpleNamespace(num_envs=1, seed=0, headless=False, torch_deterministic=False, dr_seed_per_rank=False),
        logger=object(),
        scene=object(),
        sensors={},
        plugin={"probe": SimpleNamespace(get_cls=lambda: _ProbePlugin)},
        device="cpu",
        viewer_update_decimation=1,
        time_scale=0.0,
    )

    monkeypatch.setattr(base_task_module, "get_class", lambda _target: _Simulator)
    monkeypatch.setattr(base_task_module, "FullSimConfig", lambda **kwargs: SimpleNamespace(**kwargs))
    monkeypatch.setattr(base_task_module, "TerrainManager", lambda *_args: SimpleNamespace())
    monkeypatch.setattr(BaseTask, "_load_assets", lambda _task: None)
    monkeypatch.setattr(BaseTask, "_create_envs", lambda _task: None)
    monkeypatch.setattr(BaseTask, "_initialize_task_managers", lambda _task: events.append("managers"))
    monkeypatch.setattr(BaseTask, "_init_buffers", lambda _task: None)
    monkeypatch.setattr(BaseTask, "_prepare_manager_fields", lambda _task: None)
    monkeypatch.setattr(BaseTask, "_setup_task_managers", lambda _task: None)
    monkeypatch.setattr(base_task_module, "get_timestamp", lambda: "timestamp")
    monkeypatch.setattr(base_task_module, "get_experiment_dir", lambda *_args, **_kwargs: ".")

    task = BaseTask(config)  # type: ignore[arg-type]

    order = ["viewer", "mount_poses", "plugins", "capture", "managers"]
    assert [event for event in events if event in order] == order
    assert task.hooks.names(Phase.POST_STEP) == ("probe.post_step", "task.viewer")


def test_overriding_a_removed_extension_hook_fails_at_class_definition() -> None:
    with pytest.raises(TypeError, match=r"_reset_task_managers: BaseTask does not call it; hook Phase.EPISODE_START"):

        class _OldTask(BaseTask):
            def _reset_task_managers(self, env_ids: object) -> None:
                pass
