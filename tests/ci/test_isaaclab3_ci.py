"""Isaac Lab CI routing and Docker startup order."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = ROOT / ".github/workflows"


def _jobs(name: str) -> dict:
    return yaml.safe_load((WORKFLOWS / name).read_text())["jobs"]


@pytest.mark.parametrize(
    ("simulator", "expected"),
    [
        ("isaaclab2", ["--backend", "isaaclab2"]),
        ("isaaclab3", ["--backend", "isaaclab3"]),
        ("isaacsim", ["--backend", "isaaclab2"]),
        ("mujoco", []),
    ],
)
def test_reusable_workflow_passes_explicit_version_only_to_isaac_suite(
    tmp_path: Path, simulator: str, expected: list[str]
) -> None:
    workflow = _jobs("test-simulator-image.yaml")["simulator-tests"]
    assert "HOLOSOMA_ISAACSIM_BACKEND" not in workflow["container"]["env"]
    command = workflow["steps"][0]["run"]
    assert command.count("cd /workspace/holosoma") == 1
    command = command.replace("cd /workspace/holosoma", 'cd "$WORKFLOW_CHECKOUT"').replace(
        "${{ inputs.simulator }}", simulator
    )
    scripts = tmp_path / "tests/ci"
    scripts.mkdir(parents=True)
    suite = "isaaclab" if simulator in ("isaaclab2", "isaaclab3") else simulator
    if simulator == "isaacsim":
        (scripts / "isaacsim_ci_tests.sh").write_text((ROOT / "tests/ci/isaacsim_ci_tests.sh").read_text())
        suite = "isaaclab"
    (scripts / f"{suite}_ci_tests.sh").write_text('printf "%s\\n" "$@" > "$WORKFLOW_ARG_LOG"\n')
    log = tmp_path / "args"
    result = subprocess.run(
        ["bash", "-e", "-c", command],
        env={
            **os.environ,
            "WORKFLOW_CHECKOUT": str(tmp_path),
            "WORKFLOW_ARG_LOG": str(log),
            "HOLOSOMA_ISAACSIM_BACKEND": "isaaclab2" if simulator == "isaaclab3" else "isaaclab3",
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert [line for line in log.read_text().splitlines() if line] == expected


def test_image_installs_native_shim_before_starting_python_dependency_setup(tmp_path: Path) -> None:
    """Execute the Docker RUN with external shim/uv boundaries stopped before installation."""
    dockerfile = (ROOT / "docker/isaaclab3.Dockerfile").read_text()
    lines = dockerfile.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("RUN --mount=type=cache,target=/root/.cache/uv"))
    command = []
    for line in lines[start + 1 :]:
        command.append(line.removesuffix("\\").strip())
        if not line.endswith("\\"):
            break

    runtime = tmp_path / "isaac-sim"
    runtime.mkdir()
    (runtime / "VERSION").write_text("6.2.0-rc.14+release\n")
    (runtime / "setup_python_env.sh").write_text("")
    lab = tmp_path / "lab"
    installer = lab / "docker/scripts/install_carb_env_shim.sh"
    installer.parent.mkdir(parents=True)
    installer.write_text('#!/bin/bash\nset -e\ntest "$1" = "$ISAACSIM_ROOT_PATH"\necho shim >> "$IMAGE_SETUP_EVENTS"\n')
    for args in [
        ["init", "-q"],
        ["add", "."],
        ["-c", "user.name=Test", "-c", "user.email=test@example.com", "commit", "-qm", "release"],
        ["tag", "v3.0.0"],
    ]:
        subprocess.run(["git", "-C", str(lab), *args], check=True, capture_output=True)
    binaries = tmp_path / "bin"
    binaries.mkdir()
    uv = binaries / "uv"
    uv.write_text('#!/bin/bash\necho "uv:$1" >> "$IMAGE_SETUP_EVENTS"\nexit 77\n')
    uv.chmod(0o755)
    events = tmp_path / "events"
    result = subprocess.run(
        ["bash", "-c", " ".join(command)],
        cwd=ROOT,
        env={
            **os.environ,
            "PATH": f"{binaries}:{os.environ['PATH']}",
            "ISAACLAB3_DIR": str(lab),
            "ISAACSIM_ROOT_PATH": str(runtime),
            "HOLOSOMA_DEPS_DIR": str(tmp_path / "deps"),
            "IMAGE_SETUP_EVENTS": str(events),
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 77, result.stderr
    assert events.read_text().splitlines() == ["shim", "uv:venv"]


@pytest.mark.parametrize("preflight_status", [0, 23])
def test_lab3_ci_entrypoint_gates_tests_on_preflight(tmp_path: Path, preflight_status: int) -> None:
    checkout = tmp_path / "checkout"
    scripts = checkout / "scripts"
    scripts.mkdir(parents=True)
    (scripts / "source_isaaclab3_setup.sh").write_text(
        "export ACTIVE_PROFILE=isaaclab3\nisaaclab3_install_holosoma() { :; }\n"
    )
    ci = (ROOT / "tests/ci/isaaclab_ci_tests.sh").read_text().replace("cd /workspace/holosoma", 'cd "$CI_CHECKOUT"')
    binaries = tmp_path / "bin"
    binaries.mkdir()
    python = binaries / "python"
    python.write_text(
        "#!/bin/bash\n"
        'printf "%s %s\\n" "$ACTIVE_PROFILE" "$*" >> "$CI_CALLS"\n'
        'if [[ $1 == scripts/validate_isaaclab_runtime.py ]]; then exit "$PREFLIGHT_STATUS"; fi\n'
    )
    python.chmod(0o755)
    log = tmp_path / "calls"
    result = subprocess.run(
        ["bash", "-c", ci, "test", "--backend", "isaaclab3"],
        env={
            **os.environ,
            "PATH": f"{binaries}:{os.environ['PATH']}",
            "CI_CHECKOUT": str(checkout),
            "CI_CALLS": str(log),
            "PREFLIGHT_STATUS": str(preflight_status),
            "HOLOSOMA_MULTIGPU": "True",
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == preflight_status, result.stderr
    calls = log.read_text().splitlines()
    assert calls[0] == "isaaclab3 scripts/validate_isaaclab_runtime.py --backend isaaclab3 --multigpu"
    assert len(calls) == (1 if preflight_status else 2)
    if preflight_status == 0:
        assert "--isaaclab-backend isaaclab3 -m isaacsim and multi_gpu" in calls[1]
