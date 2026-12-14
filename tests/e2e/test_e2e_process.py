"""Bind stop_process_group with real processes."""

from __future__ import annotations

import signal
import subprocess
import sys
import time

import pytest
from e2e_process import stop_process_group

pytestmark = pytest.mark.no_sim

_IGNORES_SIGTERM = (
    "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); print('ready', flush=True); time.sleep(60)"
)


def _start(code: str) -> subprocess.Popen:
    process = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True, start_new_session=True)
    assert process.stdout is not None and process.stdout.readline() == "ready\n"
    return process


def test_sigterm_stops_a_cooperative_group():
    process = _start("import time; print('ready', flush=True); time.sleep(60)")
    stop_process_group(process, timeout=5)
    assert process.returncode == -signal.SIGTERM


def test_a_leader_that_ignores_sigterm_is_killed_after_the_timeout():
    process = _start(_IGNORES_SIGTERM)
    started = time.monotonic()
    stop_process_group(process, timeout=1)
    assert process.returncode == -signal.SIGKILL
    assert time.monotonic() - started < 10
