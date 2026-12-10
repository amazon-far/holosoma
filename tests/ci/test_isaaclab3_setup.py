"""Installer contracts runnable without downloading or launching Isaac Sim."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import venv
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SETUP = ROOT / "scripts/setup_isaaclab3.sh"
SOURCE = ROOT / "scripts/source_isaaclab3_setup.sh"


def _shell(script: str, *args: Path, env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", "-c", script, "test", *(str(arg) for arg in args)],
        env={**os.environ, **env},
        check=False,
        capture_output=True,
        text=True,
    )


def _runtime(tmp_path: Path, version: str = "6.2.0", *, activation: bool = True) -> Path:
    runtime = tmp_path / "sim"
    runtime.mkdir()
    (runtime / "VERSION").write_text(version)
    if activation:
        (runtime / "setup_python_env.sh").write_text("")
    return runtime


def _release_checkout(tmp_path: Path, *, extra_commit: bool = False) -> Path:
    checkout = tmp_path / "lab"
    checkout.mkdir()
    commands = [
        ["init", "-q"],
        ["-c", "user.name=Test", "-c", "user.email=test@example.com", "commit", "--allow-empty", "-qm", "release"],
        ["tag", "v3.0.0"],
    ]
    if extra_commit:
        commands.append(
            ["-c", "user.name=Test", "-c", "user.email=test@example.com", "commit", "--allow-empty", "-qm", "changed"]
        )
    for args in commands:
        subprocess.run(["git", "-C", str(checkout), *args], check=True, capture_output=True)
    return checkout


def _environment(tmp_path: Path) -> tuple[Path, Path]:
    env_root = tmp_path / "venv"
    venv.EnvBuilder(with_pip=False).create(env_root)
    site = subprocess.check_output(
        [str(env_root / "bin/python"), "-c", "import site; print(site.getsitepackages()[0])"], text=True
    ).strip()
    return env_root, Path(site)


@pytest.mark.parametrize(
    ("version", "activation", "message"),
    [
        ("5.1.0", True, "Expected Isaac Sim 6.2.0; found 5.1.0"),
        ("6.1.0", True, "Expected Isaac Sim 6.2.0; found 6.1.0"),
        ("6.2.1", True, "Expected Isaac Sim 6.2.0; found 6.2.1"),
        ("6.2.0-rc.1+release\n", True, None),
        ("6.2.0", False, "Isaac Sim runtime not found"),
    ],
)
def test_runtime_validation_precedes_installation(
    tmp_path: Path, version: str, activation: bool, message: str | None
) -> None:
    runtime = _runtime(tmp_path, version, activation=activation)
    result = _shell(
        'source "$1"; isaaclab3_validate_runtime',
        SETUP,
        env={"HOLOSOMA_DEPS_DIR": str(tmp_path / "deps"), "ISAACSIM_ROOT_PATH": str(runtime)},
    )
    if message is None:
        assert result.returncode == 0, result.stderr
    else:
        assert result.returncode != 0
        assert message in result.stderr
    assert not (tmp_path / "deps").exists()


@pytest.mark.parametrize("already_installed", [False, True])
def test_setup_rejects_changed_isaaclab_checkout(tmp_path: Path, already_installed: bool) -> None:
    checkout = _release_checkout(tmp_path, extra_commit=True)
    before = subprocess.check_output(["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True)
    result = _shell(
        'source "$1"; '
        + ('mkdir -p "$WORKSPACE_DIR"; touch "$ISAACLAB3_SENTINEL"; ' if already_installed else "")
        + "isaaclab3_setup_main",
        SETUP,
        env={
            "HOLOSOMA_DEPS_DIR": str(tmp_path / "deps"),
            "ISAACLAB3_DIR": str(checkout),
            "ISAACSIM_ROOT_PATH": "",
        },
    )
    assert result.returncode != 0
    assert "Isaac Lab checkout for isaaclab3 is not at v3.0.0" in result.stderr
    assert subprocess.check_output(["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True) == before


@pytest.mark.parametrize("native", [False, True], ids=["standalone", "native"])
def test_missing_environment_runs_locked_setup(tmp_path: Path, native: bool) -> None:
    checkout = _release_checkout(tmp_path)
    lock_packages = ("isaacsim", "isaacsim-kernel", "isaacsim-robot-schema", "isaacsim-asset-isolated")
    wheel_hash = "sha256:" + "a" * 64
    (checkout / "uv.lock").write_text(
        "".join(
            f'[[package]]\nname = "{name}"\nversion = "6.2.0.0"\nwheels = [{{ hash = "{wheel_hash}" }}]\n'
            for name in lock_packages
        )
    )
    deps = tmp_path / "deps"
    deps.mkdir()
    stamp = ".env_setup_finished_hslab3_isaacsim-6.2.0_isaaclab-v3.0.0"
    (deps / stamp).touch()
    runtime = _runtime(tmp_path)
    binaries = tmp_path / "bin"
    binaries.mkdir()
    uv = binaries / "uv"
    uv.write_text(
        """#!/bin/bash
"$INSTALLER_TEST_PYTHON" - "$@" <<'PY'
import json, os, sys, venv
with open(os.environ["INSTALLER_TEST_LOG"], "a") as log:
    log.write(json.dumps(sys.argv[1:]) + "\\n")
if sys.argv[1] == "venv":
    venv.EnvBuilder(with_pip=False).create(sys.argv[-1])
if sys.argv[1] == "sync":
    sys.exit(77)
PY
"""
    )
    uv.chmod(0o755)
    log = tmp_path / "invocations.jsonl"
    env_root = deps / "env"
    result = _shell(
        'source "$1"; isaaclab3_setup_main',
        SETUP,
        env={
            "PATH": f"{binaries}:{os.environ['PATH']}",
            "HOLOSOMA_DEPS_DIR": str(deps),
            "ISAACLAB3_DIR": str(checkout),
            "ISAACSIM_ROOT_PATH": str(runtime) if native else "",
            "ISAACLAB3_ENV_ROOT": str(env_root),
            "INSTALLER_TEST_PYTHON": sys.executable,
            "INSTALLER_TEST_LOG": str(log),
        },
    )
    assert result.returncode == 77, result.stderr
    invocations = [json.loads(line) for line in log.read_text().splitlines()]
    expected = [
        [
            "venv",
            "--seed",
            "--allow-existing",
            "--python",
            str(runtime / "kit/python/bin/python3") if native else "3.12",
            str(env_root),
        ]
    ]
    expected.append(
        [
            "sync",
            "--frozen",
            "--inexact",
            "--extra",
            "video",
            "--extra",
            "ov",
            "--extra",
            "importers",
            *([] if native else ["--extra", "isaacsim"]),
            *([] if native else ["--no-install-package", "isaacsim", "--no-install-package", "isaacsim-kernel"]),
        ],
    )
    assert invocations == expected
    if not native:
        requirements = (env_root / "isaacsim-runtime-requirements.txt").read_text()
        assert "isaacsim-kernel==6.2.0.0 --hash=sha256:" in requirements
        assert "isaacsim-robot-schema==6.2.0.0 --hash=sha256:" in requirements
        assert "isaacsim-asset-isolated" not in requirements
    assert not (deps / stamp).exists()


def test_activation_keeps_kit_python_packages_deferred(tmp_path: Path) -> None:
    inherited_backend = "isaaclab2"
    env_root, site = _environment(tmp_path)
    runtime = tmp_path / "sim"
    runtime.mkdir()
    prebundle = runtime / "pip_prebundle"
    prebundle.mkdir()
    (prebundle / "runtime_stack_probe.py").write_text('VERSION = "kit"\n')
    (Path(site) / "runtime_stack_probe.py").write_text('VERSION = "venv"\n')
    (runtime / "setup_python_env.sh").write_text(
        'export PYTHONPATH="$ISAAC_PATH/pip_prebundle"\n'
        'export LD_LIBRARY_PATH="$ISAAC_PATH/kit${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"\n'
    )
    result = _shell(
        'source "$1"; python -c \'import json, os, runtime_stack_probe, sys; '
        'print(json.dumps([runtime_stack_probe.VERSION, os.environ.get("HOLOSOMA_ISAACSIM_BACKEND"), '
        'sys.prefix, os.environ["LD_LIBRARY_PATH"], '
        'os.environ["ISAACLAB3_KIT_PYTHONPATH"], os.environ.get("PYTHONPATH", "")]))\'',
        SOURCE,
        env={
            "HOLOSOMA_DEPS_DIR": str(tmp_path / "deps"),
            "ISAACLAB3_ENV_ROOT": str(env_root),
            "ISAACSIM_ROOT_PATH": str(runtime),
            "HOLOSOMA_ISAACSIM_BACKEND": inherited_backend,
        },
    )
    assert result.returncode == 0, result.stderr
    version, backend, prefix, native_paths, deferred_paths, active_paths = json.loads(result.stdout.strip())
    assert [version, backend, prefix] == ["venv", inherited_backend, str(env_root)]
    inherited_paths = os.environ.get("LD_LIBRARY_PATH", "")
    assert native_paths.split(os.pathsep) == [str(runtime / "kit")] + (
        inherited_paths.split(os.pathsep) if inherited_paths else []
    )
    assert deferred_paths == f"{site}:{prebundle}"
    assert str(prebundle) not in active_paths.split(os.pathsep)


@pytest.mark.parametrize("kit", [False, True], ids=["standalone", "kit"])
def test_runtime_selection_uses_normal_package_discovery(tmp_path: Path, kit: bool) -> None:
    env_root, site = _environment(tmp_path)
    importer = site / "isaacsim/asset/importer/urdf"
    importer.mkdir(parents=True)
    (importer / "__init__.py").write_text('ORIGIN = "standalone"\n')
    runtime = tmp_path / "sim"
    full_root = runtime / "python_packages/isaacsim"
    full_root.mkdir(parents=True)
    (full_root / "__init__.py").write_text('ORIGIN = "kit"\n')
    (runtime / "setup_python_env.sh").write_text(
        'export PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}$ISAAC_PATH/python_packages"\n'
    )
    activate = ROOT / "src/holosoma/holosoma/simulator/isaacsim/backends/runtime.py"
    consumer = tmp_path / "consumer.py"
    consumer.write_text(
        """import importlib.machinery
import json
import runpy
import sys

if sys.argv[1] == "kit":
    runpy.run_path(sys.argv[2])["activate_kit"]()
import isaacsim
spec = importlib.machinery.PathFinder.find_spec("isaacsim")
if sys.argv[1] == "kit":
    print(json.dumps([isaacsim.ORIGIN, spec.origin == isaacsim.__file__]))
else:
    from isaacsim.asset.importer import urdf
    print(json.dumps([urdf.ORIGIN, spec.origin is None,
                      isinstance(isaacsim.__spec__.loader, importlib.machinery.NamespaceLoader)]))
"""
    )
    result = _shell(
        'source "$1"; python "$2" "$3" "$4"',
        SOURCE,
        consumer,
        Path("kit" if kit else "standalone"),
        activate,
        env={
            "HOLOSOMA_DEPS_DIR": str(tmp_path / "deps"),
            "ISAACLAB3_ENV_ROOT": str(env_root),
            "ISAACSIM_ROOT_PATH": str(runtime),
            # An inherited binary activation must not shadow the namespace.
            "PYTHONPATH": str(runtime / "python_packages"),
        },
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == (["kit", True] if kit else ["standalone", True, True])
