"""Stop a subprocess started with ``start_new_session=True`` together with everything it spawned."""

from __future__ import annotations

import os
import signal
import subprocess
from collections.abc import Callable


def signal_process_group(process: subprocess.Popen, sig: int) -> None:
    try:
        os.killpg(process.pid, sig)
    except ProcessLookupError:
        pass


def stop_process_group(process: subprocess.Popen, timeout: float, wait: Callable[..., object] | None = None) -> None:
    """SIGTERM the group, then SIGKILL it if the leader is still running after ``timeout``.

    ``wait`` is called as ``wait(timeout=...)`` and defaults to ``process.wait``; pass
    ``process.communicate`` to keep draining the output pipes while the group shuts down.
    """
    wait = wait or process.wait
    signal_process_group(process, signal.SIGTERM)
    try:
        wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        signal_process_group(process, signal.SIGKILL)
        wait(timeout=timeout)
