"""Start a co-simulation peer from a YAML launch file, and stop it with the head.

A launch file holds one ``command``: a shell command line, run with ``bash -c`` in the head's working
directory, in which ``{endpoint}`` is replaced by the bridge's endpoint, shell-quoted::

    command: >-
      source scripts/source_isaaclab2_setup.sh &&
      python -m holosoma.cosim.render --endpoint {endpoint} simulator:isaaclab2 robot:g1-29dof
      sensor.overview:overview > renderer.log 2>&1

The peer runs in its own session, so a terminal interrupt reaches only the head, which then closes the
bridge and lets the peer exit.
"""

from __future__ import annotations

import os
import shlex
import signal
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

from loguru import logger

ENDPOINT = "{endpoint}"
# How long a closed peer may take to exit (an Isaac Sim renderer shuts its app down) before it is terminated.
PEER_EXIT_TIMEOUT_S = 60.0


@dataclass(frozen=True)
class PeerLaunch:
    """A peer's launch file: the shell command that starts it."""

    command: str

    @classmethod
    def load(cls, path: str | Path) -> PeerLaunch:
        """Read a launch file; raise if it is not a mapping with exactly a string ``command``."""
        import yaml

        spec = yaml.safe_load(Path(path).read_text())
        if not isinstance(spec, dict) or set(spec) != {"command"} or not isinstance(spec["command"], str):
            raise ValueError(f"Co-simulation launch file {path} must hold exactly a string 'command'")
        return cls(spec["command"])


def private_endpoint(slot: str) -> str:
    """An endpoint unique to this process and plugin ``slot``, short enough for a Unix socket path."""
    directory = os.environ.get("XDG_RUNTIME_DIR") or tempfile.gettempdir()
    return f"ipc://{directory}/holosoma-cosim-{os.getpid()}-{slot}.sock"


class PeerProcess:
    """A peer started from ``launch``'s command with ``endpoint`` substituted."""

    def __init__(self, launch: PeerLaunch, endpoint: str) -> None:
        command = launch.command.replace(ENDPOINT, shlex.quote(endpoint))
        logger.info(f"Starting co-simulation peer: {command}")
        self.process = subprocess.Popen(["/bin/bash", "-c", command], start_new_session=True)

    def alive(self) -> bool:
        """Whether the peer is still running."""
        return self.process.poll() is None

    def stop(self, timeout_s: float = PEER_EXIT_TIMEOUT_S) -> None:
        """Wait up to ``timeout_s`` for the peer to exit, then terminate its process group."""
        try:
            self.process.wait(timeout_s)
        except subprocess.TimeoutExpired:
            logger.warning(f"Co-simulation peer (pid {self.process.pid}) did not exit; terminating it")
            for sig in (signal.SIGTERM, signal.SIGKILL):
                try:
                    os.killpg(self.process.pid, sig)
                except ProcessLookupError:
                    break
                try:
                    self.process.wait(10.0)
                    break
                except subprocess.TimeoutExpired:
                    continue
        if self.process.returncode:
            logger.warning(f"Co-simulation peer exited with status {self.process.returncode}")
