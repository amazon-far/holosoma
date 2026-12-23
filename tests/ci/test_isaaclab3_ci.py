"""Isaac Lab CI routing, Docker startup order, and runtime preflight."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = ROOT / ".github/workflows"
PREFLIGHT = ROOT / "scripts/validate_isaaclab_runtime.py"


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
    (runtime / "VERSION").write_text("6.3.0-rc.14+release\n")
    (runtime / "setup_python_env.sh").write_text("")
    lab = tmp_path / "lab"
    installer = lab / "docker/scripts/install_carb_env_shim.sh"
    installer.parent.mkdir(parents=True)
    installer.write_text('#!/bin/bash\nset -e\ntest "$1" = "$ISAACSIM_ROOT_PATH"\necho shim >> "$IMAGE_SETUP_EVENTS"\n')
    for args in [
        ["init", "-q"],
        ["add", "."],
        ["-c", "user.name=Test", "-c", "user.email=test@example.com", "commit", "-qm", "release"],
        ["tag", "v3.1.0"],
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


def _runtime(
    tmp_path: Path,
    *,
    backend: str = "isaaclab3",
    torch_version: str = "2.11.0+cu130",
    warp_version: str = "1.20.1",
    cuda: bool = True,
    devices: int = 1,
    multigpu: bool = False,
    requested_backend: str | None = None,
    missing_video: str | None = None,
    importer_version: str | None = "6.2.0.1",
) -> subprocess.CompletedProcess[str]:
    lab_version = "52.2.1" if backend == "isaaclab3" else "0.54.2"
    for name, version in [("isaaclab", lab_version), ("torch", torch_version), ("warp-lang", warp_version)]:
        metadata = tmp_path / f"{name.replace('-', '_')}-{version}.dist-info"
        metadata.mkdir()
        (metadata / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n")
    if backend == "isaaclab3" and importer_version is not None:
        metadata = tmp_path / f"isaacsim_asset_isolated-{importer_version}.dist-info"
        metadata.mkdir()
        (metadata / "METADATA").write_text(
            f"Metadata-Version: 2.1\nName: isaacsim-asset-isolated\nVersion: {importer_version}\n"
        )
    unavailable = []
    if backend == "isaaclab3":
        (tmp_path / "isaaclab_isaacsim").mkdir()
        (tmp_path / "isaaclab_isaacsim/__init__.py").write_text("")
    else:
        unavailable.append("isaaclab_isaacsim")
    for package in ("moviepy", "imageio_ffmpeg", "ovrtx", "ovphysx", "ovstage", "physx_usd_schemas"):
        if backend == "isaaclab3" and package != missing_video:
            (tmp_path / f"{package}.py").write_text("")
        else:
            unavailable.append(package)
    # PYTHONPATH does not hide packages installed in the interpreter's own
    # site-packages. Model absence at the external module boundary.
    sitecustomize = "import sys\n" + "".join(f"sys.modules[{package!r}] = None\n" for package in unavailable)
    if importer_version is None:
        # An actual Lab 3 environment has the importer installed. Model its
        # absence at the metadata boundary as well as omitting the fixture.
        sitecustomize += (
            "import importlib.metadata as metadata\n"
            "original_version = metadata.version\n"
            "def version(name):\n"
            "    if name == 'isaacsim-asset-isolated':\n"
            "        raise metadata.PackageNotFoundError(name)\n"
            "    return original_version(name)\n"
            "metadata.version = version\n"
        )
    (tmp_path / "sitecustomize.py").write_text(sitecustomize)
    (tmp_path / "torch.py").write_text(
        f"from types import SimpleNamespace\ncuda = SimpleNamespace(is_available=lambda: {cuda}, "
        f"device_count=lambda: {devices})\n"
    )
    return subprocess.run(
        [
            sys.executable,
            str(PREFLIGHT),
            "--backend",
            requested_backend or backend,
            *(["--multigpu"] if multigpu else []),
        ],
        env={
            **os.environ,
            # Preserve the real production dependencies when CI's interpreter
            # receives them through PYTHONPATH rather than its own site-packages.
            "PYTHONPATH": os.pathsep.join([str(tmp_path), *sys.path]),
            "HOLOSOMA_ISAACSIM_BACKEND": "isaaclab2" if backend == "isaaclab3" else "isaaclab3",
        },
        check=False,
        capture_output=True,
        text=True,
    )


@pytest.mark.parametrize(
    ("backend", "torch_version", "warp_version", "devices", "multigpu"),
    [
        ("isaaclab2", "2.7.0+cu128", "1.16.0", 1, False),
        ("isaaclab3", "2.11.0+cu130", "1.20.1", 1, False),
        ("isaaclab3", "2.11.0+cu130", "1.20.1", 2, True),
    ],
)
def test_preflight_accepts_matching_native_profiles(
    tmp_path: Path,
    backend: str,
    torch_version: str,
    warp_version: str,
    devices: int,
    multigpu: bool,
) -> None:
    result = _runtime(
        tmp_path,
        backend=backend,
        torch_version=torch_version,
        warp_version=warp_version,
        devices=devices,
        multigpu=multigpu,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == {
        "backend": backend,
        "isaaclab_package": "52.2.1" if backend == "isaaclab3" else "0.54.2",
        "torch": torch_version,
        "warp": warp_version,
        "cuda_devices": devices,
    }


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"cuda": False}, "requires a usable CUDA device"),
        ({"devices": 0}, "requires 1 CUDA devices; found 0"),
        ({"devices": 1, "multigpu": True}, "requires 2 CUDA devices; found 1"),
        ({"torch_version": "2.7.0"}, "requires torch 2.11.0; found 2.7.0"),
        ({"warp_version": "1.16.0"}, "requires warp-lang 1.20.1; found 1.16.0"),
        ({"missing_video": "moviepy"}, "video/OV extras are missing moviepy"),
        ({"missing_video": "imageio_ffmpeg"}, "video/OV extras are missing imageio_ffmpeg"),
        ({"missing_video": "ovrtx"}, "video/OV extras are missing ovrtx"),
        ({"missing_video": "ovphysx"}, "video/OV extras are missing ovphysx"),
        ({"missing_video": "ovstage"}, "video/OV extras are missing ovstage"),
        ({"importer_version": None}, "importer extra is missing"),
        ({"importer_version": "6.3.0.0"}, "requires standalone importers 6.2.0.1; found 6.3.0.0"),
    ],
)
def test_preflight_rejects_environments_that_could_hide_runtime_failures_as_skips(
    tmp_path: Path,
    options: dict,
    message: str,
) -> None:
    result = _runtime(tmp_path, **options)
    assert result.returncode != 0
    assert message in result.stderr
    assert result.stdout == ""


def test_preflight_rejects_wrong_isaac_api_family(tmp_path: Path) -> None:
    result = _runtime(tmp_path, requested_backend="isaaclab2")
    assert result.returncode != 0
    assert "requires Isaac Lab 2.x" in result.stderr
    assert "Isaac Lab 3.x is installed" in result.stderr


def test_preflight_accepts_released_backend_alias(tmp_path: Path) -> None:
    result = _runtime(
        tmp_path,
        backend="isaaclab2",
        requested_backend="isaacsim",
        torch_version="2.7.0+cu128",
        warp_version="1.16.0",
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["backend"] == "isaaclab2"
