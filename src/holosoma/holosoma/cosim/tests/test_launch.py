"""Launching a co-simulation peer from a YAML launch file."""

from __future__ import annotations

import os
import time
from pathlib import Path

import pytest

from holosoma.cosim.launch import PeerLaunch, PeerProcess

pytestmark = pytest.mark.no_sim


@pytest.mark.parametrize("text", ["command: [a, b]\n", "args: x\n", "command: x\nlog: y\n", "- command\n"])
def test_a_launch_file_holds_exactly_a_command(tmp_path: Path, text: str) -> None:
    path = tmp_path / "peer.yaml"
    path.write_text(text)
    with pytest.raises(ValueError, match="exactly a string 'command'"):
        PeerLaunch.load(path)


def test_the_peer_gets_the_shell_quoted_endpoint_and_is_reaped(tmp_path: Path) -> None:
    path = tmp_path / "peer.yaml"
    out = tmp_path / "endpoint.txt"
    path.write_text(f"command: printf %s {{endpoint}} > {out}\n")
    endpoint = f"ipc://{tmp_path}/a b.sock"
    peer = PeerProcess(PeerLaunch.load(path), endpoint)
    peer.stop()
    assert not peer.alive() and peer.process.returncode == 0
    assert out.read_text() == endpoint


def test_a_peer_that_does_not_exit_is_terminated_with_its_process_group() -> None:
    peer = PeerProcess(PeerLaunch("sleep 60 & sleep 60"), "ipc:///unused")
    peer.stop(timeout_s=0.1)
    assert not peer.alive()
    with pytest.raises(ProcessLookupError):
        os.killpg(peer.process.pid, 0)


def test_the_head_stops_waiting_once_the_peer_exits(tmp_path: Path) -> None:
    pytest.importorskip("zmq")
    from holosoma.cosim.bridge import ControlChannel, MessageType

    control = ControlChannel(endpoint=f"ipc://{tmp_path}/control.sock", timeout_ms=60000, peer_alive=lambda: False)
    started = time.monotonic()
    try:
        with pytest.raises(RuntimeError, match="peer exited"):
            control.exchange(MessageType.OPEN_REQUEST)
    finally:
        control.close()
    assert time.monotonic() - started < 10
