"""Launching a co-simulation peer from a YAML launch file."""

from __future__ import annotations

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


def _running(pid: int) -> bool:
    """Whether ``pid`` is a live process; an unreaped zombie is not."""
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except FileNotFoundError:
        return False


def test_a_peer_that_does_not_exit_is_terminated_with_its_process_group(tmp_path: Path) -> None:
    child = tmp_path / "child.pid"
    peer = PeerProcess(PeerLaunch(f"sleep 60 & echo $! > {child}; sleep 60"), "ipc:///unused")
    while not child.exists() or not child.read_text().strip():
        time.sleep(0.01)
    peer.stop(timeout_s=0.1)
    assert not peer.alive()
    assert not _running(int(child.read_text()))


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
