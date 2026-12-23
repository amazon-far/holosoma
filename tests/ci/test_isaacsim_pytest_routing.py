"""Exercise simulator harness profile routing and real subprocess verdicts."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

pytest_plugins = ["pytester"]
pytestmark = pytest.mark.no_sim
ROOT = Path(__file__).resolve().parents[2]

_CHILD = """
import argparse
import json
import sys
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--simulator", required=True, choices=["isaaclab2", "isaaclab3", "isaacsim"])
parser.add_argument("--report", required=True)
parser.add_argument("--result-file", required=True)
parser.add_argument("--completion", choices=["ok", "missing", "fail"], default="ok")
parser.add_argument("--skip", action="store_true")
args = parser.parse_args()
if args.skip:
    print("SKIP: controlled external feature unavailable")
    sys.exit(77)
Path(args.report).write_text(json.dumps({"simulator": args.simulator, "argv": sys.argv[1:]}))
if args.completion != "missing":
    Path(args.result_file).write_text("OK\\n" if args.completion == "ok" else "FAIL\\n")
"""

_PROFILE_TESTS = """
import json
from pathlib import Path

import pytest

from tests.simulators._run_harness import run_isaacsim_harness as run_selected

CHILD = Path(__file__).with_name("child.py")
EXPECTED_BACKEND = {backend!r}

@pytest.mark.parametrize("caller_args", [
    [],
    ["--simulator", "isaacsim"],
    ["--simulator=isaaclab3"],
    ["--simulator", "isaacsim", "--simulator=isaaclab3"],
])
def test_child_receives_selected_profile(
    tmp_path, isaaclab_backend, run_isaacsim_harness, caller_args
):
    assert isaaclab_backend == EXPECTED_BACKEND
    report = tmp_path / "child.json"
    result_file = tmp_path / "complete.txt"
    result = run_isaacsim_harness(
        CHILD, *caller_args, "--report", str(report), "--result-file", str(result_file),
        label="profile child", timeout=10, result_file=result_file
    )
    assert result.returncode == 0
    actual = json.loads(report.read_text())
    assert actual["simulator"] == EXPECTED_BACKEND
    assert actual["argv"].count("--simulator") == 1
    assert result_file.read_text() == "OK\\n"

@pytest.mark.parametrize("completion", ["missing", "fail"])
def test_routing_does_not_admit_exit_zero_without_completion(tmp_path, run_isaacsim_harness, completion):
    report = tmp_path / "child.json"
    result_file = tmp_path / "complete.txt"
    with pytest.raises(AssertionError, match="profile child failed"):
        run_isaacsim_harness(
            CHILD, "--report", str(report), "--result-file", str(result_file),
            "--completion", completion, label="profile child", timeout=10, result_file=result_file
        )
    assert json.loads(report.read_text())["simulator"] == EXPECTED_BACKEND

def test_runtime_skip_survives_profile_routing(tmp_path, run_isaacsim_harness):
    with pytest.raises(pytest.skip.Exception, match="controlled external feature unavailable"):
        run_isaacsim_harness(
            CHILD, "--report", str(tmp_path / "child.json"),
            "--result-file", str(tmp_path / "complete.txt"), "--skip",
            label="profile child", timeout=10, result_file=tmp_path / "complete.txt"
        )

def test_non_isaac_preset_cannot_enter_native_runner():
    with pytest.raises(ValueError, match="Expected an Isaac Sim preset"):
        run_selected(CHILD, simulator="mujoco", label="profile child", timeout=10)

def test_missing_caller_preset_is_not_silently_consumed(run_isaacsim_harness):
    with pytest.raises(ValueError, match="requires a preset value"):
        run_isaacsim_harness(CHILD, "--simulator", label="profile child", timeout=10)
"""


@pytest.mark.parametrize("backend", ["isaaclab2", "isaaclab3"])
def test_pytest_profile_routes_real_children(pytester: pytest.Pytester, backend: str) -> None:
    pytester.makeconftest((ROOT / "conftest.py").read_text())
    pytester.makepyfile(child=_CHILD, test_profile=_PROFILE_TESTS.format(backend=backend))
    result = pytester.runpytest_subprocess("-q", "--strict-markers", "--isaaclab-backend", backend)
    result.assert_outcomes(passed=9)


def test_pytest_rejects_unknown_backend(pytester: pytest.Pytester) -> None:
    pytester.makeconftest((ROOT / "conftest.py").read_text())
    pytester.makepyfile("def test_unused(): pass")
    result = pytester.runpytest_subprocess("--isaaclab-backend", "unknown")
    assert result.ret == pytest.ExitCode.USAGE_ERROR
    assert "invalid choice: 'unknown'" in result.stderr.str()


@pytest.mark.parametrize(
    ("action", "status", "error_text", "traceback"),
    [
        ("return 0", 0, None, False),
        ("return 19", 19, None, False),
        ("raise RuntimeError('controlled harness failure')", 1, "RuntimeError: controlled harness failure", True),
        ("raise KeyboardInterrupt", 130, None, False),
        ("raise SystemExit(17)", 17, None, False),
        ("raise SystemExit()", 0, None, False),
        ("raise SystemExit('controlled explicit failure')", 1, "controlled explicit failure", False),
    ],
)
def test_hard_exit_preserves_real_child_verdict(
    action: str, status: int, error_text: str | None, traceback: bool
) -> None:
    script = f"""
import atexit
import os
import sys

from tests.simulators._sim_harness import run_and_hard_exit

# Model the native launcher teardown replacing a normal exception exit with zero.
atexit.register(lambda: os._exit(0))

def main():
    print("buffered harness stdout", end="")
    print("buffered harness stderr", end="", file=sys.stderr)
    {action}

run_and_hard_exit(main)
"""
    child = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert child.returncode == status, child.stderr
    assert "buffered harness stdout" in child.stdout
    assert "buffered harness stderr" in child.stderr
    if error_text is not None:
        assert error_text in child.stderr
    if traceback:
        assert "Traceback (most recent call last)" in child.stderr
