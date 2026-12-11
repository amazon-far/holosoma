"""Run one side of a co-simulation with an MJWarp head and save its last camera frame and state.

usage: cosim_pair_roles.py head --peer LAUNCH.yaml --output DIR [--frames N] [--num-envs N] [--loopback]
       cosim_pair_roles.py peer --endpoint ipc://... --output DIR [--num-envs N] [--loopback]
       [--simulator {mjwarp,isaacsim}]
The head starts the peer from its launch file and closes it when done. ``--simulator`` selects the peer's
backend; the head is always MJWarp.

The head resets every environment at the start, and the last one halfway through; both sides re-render
starting environments (``sim.num_rerenders_on_reset=1``). With ``--loopback`` both sides add rgb + depth
cameras ``loopback`` and ``still`` at ``overview``'s pose; the head's ``loopback`` is remote, and halfway
through, just before that reset, the head moves ``overview`` and ``loopback`` the same way.
:func:`run_pair` runs both roles for tests.
"""

from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
import tempfile
from dataclasses import replace
from pathlib import Path
from typing import Any

_REPO = Path(__file__).resolve().parents[4]
_TIMEOUT_S = 900


def config(num_envs: int, loopback: bool = False, *, peer: Path | None = None, backend: str = "mjwarp") -> Any:
    """The scene both sides run on ``backend``; with ``peer``, the head's, starting the peer from that file."""
    from holosoma.config_types.plugin import CosimRenderPluginConfig, PluginConfig
    from holosoma.config_types.run_sim import RunSimConfig
    from holosoma.config_values import sensor, simulator
    from holosoma.utils.simulator_config import set_simulator_type

    preset = getattr(simulator, backend)
    init = preset.config
    init = replace(
        init,
        sim=replace(init.sim, fps=200, control_decimation=1, num_rerenders_on_reset=1),
        bridge=replace(init.bridge, enabled=False),
        virtual_gantry=replace(init.virtual_gantry, enabled=False),
    )
    run = RunSimConfig(simulator=replace(preset, config=init), device="cuda:0", time_scale=0)
    camera = replace(sensor.overview_camera, width=64, height=48, update_decimation=1)
    cameras: dict[str, Any] = {"overview": camera}
    if loopback:
        camera = replace(camera, data_types=["rgb", "depth"])
        remote = replace(camera, remote=None if peer is None else "cosim")
        cameras = {"overview": camera, "loopback": remote, "still": camera}
    plugins: dict[str, PluginConfig] = {} if peer is None else {"cosim": CosimRenderPluginConfig(peer=str(peer))}
    run = replace(run, training=replace(run.training, num_envs=num_envs, headless=True), sensor=cameras, plugin=plugins)
    set_simulator_type(run.simulator)
    return run


def capture(sim: Any, saved: dict[str, Any]) -> None:
    """Save the latest frame's cameras and state into ``saved``, and the first frame's into ``saved["first"]``."""
    latest: dict[str, Any] = cameras(sim)
    latest["robot_root_states"] = sim.robot_root_states.clone().cpu()
    latest["dof_pos"] = sim.dof_pos.clone().cpu()
    latest["body_pos"] = sim.rigid_body_pos_w.clone().cpu()
    latest["body_rot"] = sim.rigid_body_quat_w.clone().cpu()
    latest["body_names"] = list(sim.body_names)
    saved.update(latest)
    saved.setdefault("first", latest)


def cameras(sim: Any) -> dict[str, Any]:
    """Every camera output of ``sim``, copied to the host, by ``<camera>/<data type>``."""
    return {
        f"{name}/{data_type}": sim.get_camera_data(name, data_type).clone().cpu()
        for name in sim.sensor_manager.camera_names
        for data_type in sim.sensor_manager.get(name).config.data_types
    }


def record_episodes(sim: Any, saved: dict[str, Any]) -> None:
    """Append each episode emission on ``sim`` to ``saved["episodes"]`` as ``(phase, env_ids)``."""
    from holosoma.hooks import Phase

    episodes = saved.setdefault("episodes", [])
    for phase in (Phase.EPISODE_END, Phase.EPISODE_START):
        sim.hooks.add(phase, lambda env_ids, phase=phase: episodes.append((phase.value, env_ids.tolist())))


def peer(endpoint: str, output: Path, num_envs: int, loopback: bool, backend: str) -> None:
    import torch

    from holosoma.cosim.bridge import PeerBridge
    from holosoma.cosim.render.renderer import RenderHandler, create_render_task
    from holosoma.hooks import Phase

    saved: dict[str, Any] = {}

    with create_render_task(config(num_envs, loopback, backend=backend)) as task:
        sim = task.simulator
        sim.hooks.add(Phase.FRAME_END, lambda: capture(sim, saved), after=sim.sensor_render_hook)
        record_episodes(sim, saved)

        class LinkCheckingHandler(RenderHandler):
            def step(self, snapshot: Any, state: Any) -> None:
                # The renderer's state is the head's memory, not a copy of it.
                saved["linked"] = all(state[name] is sim.state.get(name) for name in state)
                # Its cameras render straight into the exports.
                saved["exports_in_place"] = all(
                    sim.state.get(name).data_ptr() == allocation.ptr for name, allocation in self.allocations.items()
                )
                super().step(snapshot, state)

        bridge = PeerBridge(LinkCheckingHandler(task), endpoint=endpoint)
        bridge.run()
        # Inside the session: closing Isaac Sim's app ends the process.
        torch.save({**saved, "frames": task.frames_rendered}, output / "peer.pt")


def head(peer_launch: Path, output: Path, frames: int, num_envs: int, loopback: bool) -> None:
    import torch

    from holosoma.hooks import Phase

    saved: dict[str, Any] = {}
    with config(num_envs, loopback, peer=peer_launch).create_task() as task:
        sim = task.simulator
        cosim = task.installed_plugins["cosim"]
        sim.hooks.add(Phase.FRAME_END, lambda: capture(sim, saved), after=sim.sensor_render_hook)
        record_episodes(sim, saved)
        task.reset_envs_idx()
        for frame in range(frames):
            if loopback and frame == frames // 2:
                # Move both cameras the same way; the remote one moves through the renderer.
                manager = sim.sensor_manager
                moved = manager.get_mount_pose("overview")
                moved[:, 0] += 0.2
                for name in ("overview", "loopback"):
                    manager.set_mount_pose(name, moved)
            if frame == frames // 2:
                # The reset re-renders the last env at the moved mounts; the others keep their frame.
                before = cameras(sim)
                task.reset_envs_idx(torch.tensor([num_envs - 1], device=task.device))
                saved["reset"] = (before, cameras(sim))
            task.step()
        saved["episodes"] = list(saved["episodes"])  # without the episode ends that close emits
        # Remote camera outputs are the renderer's exports, not copies.
        saved["imports_in_place"] = all(
            sim.state.get(name).data_ptr() == tensor.data_ptr() for name, tensor in cosim.bridge.imports.items()
        )
    saved["exchanges"] = cosim.bridge.sequence
    torch.save(saved, output / "head.pt")


def _peer_command(output: Path, args: list[str], renderer: str) -> str:
    """The peer's shell command line, taking the head's ``{endpoint}`` and logging to ``output/peer.log``."""
    command = [str(Path(__file__)), "peer", "--output", str(output), *args, "--simulator", renderer]
    log = shlex.quote(str(output / "peer.log"))
    if renderer == "mjwarp":
        return f"exec {shlex.join([sys.executable, *command])} --endpoint {{endpoint}} > {log} 2>&1"
    # Another simulator's environment, running this tree; its own PYTHONPATH (Isaac Sim images) is kept.
    setup = shlex.quote(str(_REPO / "scripts" / f"source_{renderer}_setup.sh"))
    tree = shlex.quote(str(_REPO / "src/holosoma"))
    pythonpath = f"PYTHONPATH={tree}${{PYTHONPATH:+:$PYTHONPATH}}"
    return f"source {setup} && {pythonpath} exec python {shlex.join(command)} --endpoint {{endpoint}} > {log} 2>&1"


def run_pair(num_envs: int, *extra: str, renderer: str = "mjwarp") -> tuple[dict, dict]:
    """Run an MJWarp head, which starts a ``renderer`` peer from a launch file, to completion; return what each saved.

    A ``renderer`` other than ``mjwarp`` runs under ``scripts/source_<renderer>_setup.sh``.
    """
    import torch
    import yaml

    with tempfile.TemporaryDirectory(prefix="cosim-") as directory:
        output = Path(directory)
        args = ["--num-envs", str(num_envs), *extra]
        launch = output / "peer.yaml"
        launch.write_text(yaml.safe_dump({"command": _peer_command(output, args, renderer)}))
        head_args = [str(Path(__file__)), "head", "--peer", str(launch), "--output", str(output), *args]
        with (output / "head.log").open("wb") as log:
            head = subprocess.run(
                [sys.executable, *head_args], stdout=log, stderr=subprocess.STDOUT, timeout=_TIMEOUT_S, check=False
            )
        peer_log = output / "peer.log"
        logs = (output / "head.log").read_text() + (peer_log.read_text() if peer_log.exists() else "")
        assert head.returncode == 0, logs
        return torch.load(output / "head.pt"), torch.load(output / "peer.pt")


def assert_loopback_pair(sent: dict, rendered: dict, **tolerance: Any) -> None:
    """Assert the checks every ``--loopback`` pair shares; ``tolerance`` goes to the root/dof ``assert_close``."""
    import torch

    assert rendered["frames"] > 1 and rendered["linked"]
    starts = sum(phase == "episode_start" for phase, _ in rendered["episodes"])
    assert sent["exchanges"] == rendered["frames"] + starts  # each renders or starts episodes
    assert rendered["exports_in_place"] and sent["imports_in_place"]
    torch.testing.assert_close(rendered["robot_root_states"], sent["robot_root_states"], **tolerance)
    torch.testing.assert_close(rendered["dof_pos"], sent["dof_pos"], **tolerance)
    for output in ("loopback/rgb", "loopback/depth"):
        assert torch.equal(sent[output], rendered[output])
    # The mid-run reset re-renders only the reset env's rows, at the moved mount.
    before, after = sent["reset"]
    assert torch.equal(after["loopback/rgb"][0], before["loopback/rgb"][0])
    assert not torch.equal(after["loopback/depth"][1], before["loopback/depth"][1])
    moved, still = rendered["loopback/depth"], rendered["still/depth"]
    finite = moved.isfinite() & still.isfinite()
    assert (moved - still)[finite].abs().mean() > 0.005  # metres; the head moved the mount 0.2 m


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("role", choices=["head", "peer"])
    parser.add_argument("--endpoint")
    parser.add_argument("--peer", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frames", type=int, default=40)
    parser.add_argument("--num-envs", type=int, default=2)
    parser.add_argument("--loopback", action="store_true")
    parser.add_argument("--simulator", choices=["mjwarp", "isaacsim"], default="mjwarp")
    args = parser.parse_args()
    if args.role == "peer":
        peer(args.endpoint, args.output, args.num_envs, args.loopback, args.simulator)
    else:
        head(args.peer, args.output, args.frames, args.num_envs, args.loopback)


if __name__ == "__main__":
    main()
