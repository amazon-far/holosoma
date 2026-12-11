"""Subprocess scenarios for failures around native simulation shutdown."""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import os
import signal
import sys
from collections.abc import Callable
from pathlib import Path
from threading import Event
from types import ModuleType, SimpleNamespace
from typing import Any, cast

import pytest

# Keep native SDK import banners separate from the stdout shutdown-event sequence.
with contextlib.redirect_stdout(sys.stderr):
    from holosoma.utils import sim_utils
    from holosoma.utils.simulator_config import SimulatorType


def configure_logging(monkeypatch: pytest.MonkeyPatch, sink_kind: str) -> None:
    """Configure the child's logging sink."""
    logger = sim_utils.logger
    if sink_kind == "queued":
        sink_started = Event()
        release_sink = Event()

        def queued_sink(message: str) -> None:
            sink_started.set()
            assert release_sink.wait(10), "Queued sink was never released"
            sys.stderr.write(message)
            sys.stderr.flush()

        logger.remove()
        logger.add(queued_sink, level="WARNING", enqueue=True, catch=False)

        def release_before_drain(drain: Callable[..., Any]) -> Callable[..., Any]:
            def wrapped(*args: Any, **kwargs: Any) -> Any:
                # Hold the real queue worker until draining begins; a missing
                # drain must not pass merely because the worker ran first.
                assert sink_started.wait(10), "Queued sink never received the failure"
                release_sink.set()
                return drain(*args, **kwargs)

            return wrapped

        monkeypatch.setattr(logger, "complete", release_before_drain(logger.complete))
        monkeypatch.setattr(logger, "remove", release_before_drain(logger.remove))


class UsdContext:
    def close_stage(self) -> bool:
        return False


class NativeApp:
    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.quit_requests: list[int] = []
        self.usd_context = UsdContext()
        self.sim_context = SimpleNamespace(_disable_app_control_on_stop_handle=False)

        # Substitute only the native provider boundary; run the real workarounds.
        omni = ModuleType("omni")
        usd = ModuleType("omni.usd")
        omni.__dict__["usd"] = usd
        usd.__dict__["get_context"] = lambda: self.usd_context
        isaaclab = ModuleType("isaaclab")
        sim = ModuleType("isaaclab.sim")
        isaaclab.__dict__["sim"] = sim
        sim.__dict__["SimulationContext"] = SimpleNamespace(instance=lambda: self.sim_context)
        for name, module in (("omni", omni), ("omni.usd", usd), ("isaaclab", isaaclab), ("isaaclab.sim", sim)):
            monkeypatch.setitem(sys.modules, name, module)

    @property
    def app(self) -> NativeApp:
        return self

    def post_uncancellable_quit(self, return_code: int) -> None:
        self.quit_requests.append(return_code)

    def close(self, **_kwargs: Any) -> None:
        assert self.usd_context.close_stage(), "Stage shutdown workaround was skipped"
        assert self.sim_context._disable_app_control_on_stop_handle, "Stop workaround was skipped"
        print("WORKAROUNDS_OK", flush=True)
        print("APP_CLOSE", flush=True)
        os._exit(self.quit_requests[-1] if self.quit_requests else 0)


@dataclasses.dataclass(frozen=True)
class EnvConfigStub:
    """The EnvConfig fields task_session reads."""

    env_class: str
    training: object
    device: str | None = None


class Environment:
    def __init__(self, ready_file: Path | None) -> None:
        self.ready_file = ready_file

    def close(self) -> None:
        print("ENV_CLOSE", flush=True)
        if self.ready_file is not None:
            self.ready_file.touch()
            Event().wait()


def run_task_session(
    monkeypatch: pytest.MonkeyPatch,
    scenario: str,
    fail: Callable[[], None],
    env: Any,
    app: Any,
    *,
    on_enter: Callable[[], None] | None = None,
) -> None:
    """Run ``fail`` at ``scenario``'s point in a real task session over a stub task and provider.

    ``on_enter`` runs once the task exists, before the scenario fails.
    """
    from holosoma.envs.simulation_task import SimulationTask
    from holosoma.hooks import HookRegistry
    from holosoma.simulator import session

    class Task(SimulationTask):
        def __init__(self, _config: object) -> None:
            if scenario == "construct":
                fail()
            self.simulator = cast("Any", SimpleNamespace(video_recorder=None, shutdown_requested=False))
            self.hooks = HookRegistry()
            self.sim_dt = 0.01
            self.config = cast(
                "Any",
                SimpleNamespace(
                    robot=SimpleNamespace(asset=SimpleNamespace(robot_type="test")),
                    simulator=SimpleNamespace(
                        _target_="test.Simulator",
                        config=SimpleNamespace(sim=SimpleNamespace(fps=100, control_decimation_steps=1)),
                    ),
                    terrain=SimpleNamespace(terrain_term=SimpleNamespace(mesh_type="plane", func="test")),
                ),
            )

        def reset_envs_idx(
            self,
            env_ids: Any = None,
            target_states: dict[str, Any] | None = None,
            target_buf: dict[str, Any] | None = None,
        ) -> None:
            if scenario == "run_reset":
                fail()

        def step(self) -> None:
            fail()

        def close(self) -> None:
            env.close()

    monkeypatch.setattr(session, "setup_simulator_imports", lambda _config: None)
    monkeypatch.setattr(session, "resolve_simulation_device", lambda *_args: "cpu")
    monkeypatch.setattr(session, "get_simulator_type", lambda: SimulatorType.ISAACSIM)
    monkeypatch.setattr(session, "setup_isaaclab_launcher", lambda _config, _device: app)
    monkeypatch.setattr(session, "get_class", lambda _target: Task)
    config = cast("Any", EnvConfigStub(env_class="test.Task", training=SimpleNamespace(headless=True)))
    with session.task_session(config, SimulationTask) as task:
        if on_enter is not None:
            on_enter()
        if scenario in {"run_reset", "run_step"}:
            task.run()
        else:
            fail()


def run_entrypoint(
    monkeypatch: pytest.MonkeyPatch,
    entrypoint: str,
    fail: Callable[[], None],
    env: Environment,
    app: NativeApp,
    configure: Callable[[], None],
) -> None:
    if entrypoint == "app":
        configure()
        try:
            fail()
        finally:
            sim_utils.close_simulation_app(app)
    else:
        # Logging faults start once the task exists, so task setup logs cannot trip them first.
        run_task_session(monkeypatch, entrypoint, fail, env, app, on_enter=configure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("entrypoint")
    parser.add_argument("error")
    parser.add_argument("--sink", default="direct")
    parser.add_argument("--ready-file", type=Path)
    args = parser.parse_args()

    failure = {
        "runtime": RuntimeError("Missing LiDAR prim: /World/missing_chair"),
        "interrupt": KeyboardInterrupt(),
        "exit_code": SystemExit(7),
        "exit_message": SystemExit("Invalid simulator configuration"),
        "exit_success": SystemExit(),
    }.get(args.error)

    def fail() -> None:
        if args.error == "terminate":
            os.kill(os.getpid(), signal.SIGTERM)
        elif failure is not None:
            raise failure

    monkeypatch = pytest.MonkeyPatch()

    def configure() -> None:
        configure_logging(monkeypatch, args.sink)

    app = NativeApp(monkeypatch)
    env = Environment(args.ready_file)
    monkeypatch.setattr(sim_utils, "get_simulator_type", lambda: SimulatorType.ISAACSIM)
    with sim_utils.exit_on_sigterm():
        run_entrypoint(monkeypatch, args.entrypoint, fail, env, app, configure)

    raise AssertionError("Native provider shutdown must terminate the process")


if __name__ == "__main__":
    main()
