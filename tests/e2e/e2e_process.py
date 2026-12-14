"""Stop a subprocess started with ``start_new_session=True`` together with everything it spawned."""

from __future__ import annotations

import os
import signal
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any


def signal_process_group(process: subprocess.Popen, sig: int) -> None:
    try:
        os.killpg(process.pid, sig)
    except ProcessLookupError:
        pass


def stop_process_group(process: subprocess.Popen, timeout: float, wait: Callable[..., Any] | None = None) -> Any:
    """SIGTERM the group, then SIGKILL it if the leader is still running after ``timeout``.

    ``wait`` is called as ``wait(timeout=...)`` and defaults to ``process.wait``; pass
    ``process.communicate`` to keep draining the output pipes while the group shuts down.
    Returns what the last ``wait`` call returned.
    """
    wait = wait or process.wait
    signal_process_group(process, signal.SIGTERM)
    try:
        return wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        signal_process_group(process, signal.SIGKILL)
        return wait(timeout=timeout)


def is_alive(pid: int) -> bool:
    """Whether ``pid`` is running; a zombie (a killed orphan nobody reaped) counts as dead."""
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
    except FileNotFoundError:
        return False
    except OSError:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        return True
    return stat.rsplit(")", 1)[1].split()[0] not in ("Z", "X")
