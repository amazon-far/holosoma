"""Isaac Lab installer, activation, and script compatibility tests."""

from __future__ import annotations

import json
import os
import shutil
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


def _runtime(tmp_path: Path, version: str = "6.3.0", *, activation: bool = True) -> Path:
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
        ["tag", "v3.1.0"],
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
        ("5.1.0", True, "Expected Isaac Sim 6.3.0; found 5.1.0"),
        ("6.1.0", True, "Expected Isaac Sim 6.3.0; found 6.1.0"),
        ("6.3.1", True, "Expected Isaac Sim 6.3.0; found 6.3.1"),
        ("6.3.0-rc.1+release\n", True, None),
        ("6.3.0", False, "Isaac Sim runtime not found"),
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
@pytest.mark.parametrize("is_checkout", [False, True])
def test_setup_rejects_wrong_isaaclab_checkout(tmp_path: Path, already_installed: bool, is_checkout: bool) -> None:
    checkout = _release_checkout(tmp_path, extra_commit=True) if is_checkout else tmp_path / "lab"
    checkout.mkdir(exist_ok=True)
    before = (
        subprocess.check_output(["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True) if is_checkout else ""
    )
    result = _shell(
        'source "$1"; '
        + ('mkdir -p "$ISAACLAB3_ENV_ROOT"; echo pip > "$ISAACLAB3_SENTINEL"; ' if already_installed else "")
        + "uv() { return 77; }; "
        + "isaaclab3_setup_main",
        SETUP,
        env={
            "HOLOSOMA_DEPS_DIR": str(tmp_path / "deps"),
            "ISAACLAB3_DIR": str(checkout),
            "ISAACSIM_ROOT_PATH": "",
        },
    )
    assert result.returncode == 1
    assert "Isaac Lab checkout for isaaclab3 is not at v3.1.0" in result.stderr
    if is_checkout:
        assert subprocess.check_output(["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True) == before


@pytest.mark.parametrize(
    ("installed_runtime", "use_binary"),
    [
        ("pip", True),
        ("old-pip", True),
        ("previous-release", False),
        ("other-binary", True),
        ("other-binary", False),
        ("same-binary", True),
        ("pip", False),
    ],
)
def test_setup_reuses_only_matching_runtime(tmp_path: Path, installed_runtime: str, use_binary: bool) -> None:
    checkout = _release_checkout(tmp_path)
    runtime = _runtime(tmp_path)
    runtime_alias = tmp_path / "runtime-alias"
    runtime_alias.symlink_to(runtime, target_is_directory=True)
    env_root, _ = _environment(tmp_path)
    stamp = env_root / ".env_setup_finished_isaacsim-6.3.0_isaaclab-v3.1.0"
    if installed_runtime in {"pip", "old-pip"}:
        (env_root / "isaacsim-runtime/isaacsim").mkdir(parents=True)
        (env_root / "isaacsim-runtime/isaacsim/__init__.py").touch()
    if installed_runtime == "previous-release":
        (env_root / ".env_setup_finished_isaacsim-6.2.0_isaaclab-v3.0.0").write_text("pip\n")
    elif installed_runtime != "old-pip":
        marker = {"pip": "pip", "other-binary": str(tmp_path / "other"), "same-binary": str(runtime.resolve())}
        stamp.write_text(f"{marker[installed_runtime]}\n")

    result = _shell(
        'source "$1"; uv() { return 77; }; isaaclab3_setup_main',
        SETUP,
        env={
            "HOLOSOMA_DEPS_DIR": str(tmp_path / "deps"),
            "ISAACLAB3_DIR": str(checkout),
            "ISAACLAB3_ENV_ROOT": str(env_root),
            "ISAACSIM_ROOT_PATH": str(runtime_alias) if use_binary else "",
        },
    )
    if installed_runtime == ("same-binary" if use_binary else "pip"):
        assert result.returncode == 0, result.stderr
        if use_binary:
            assert (checkout / "_isaac_sim").readlink() == runtime.resolve()
    else:
        assert result.returncode == 1
        expected = (
            "different Isaac Sim / Isaac Lab release"
            if installed_runtime == "previous-release"
            else ("different Isaac Sim runtime")
        )
        assert expected in result.stderr
        assert not (checkout / "_isaac_sim").is_symlink()


@pytest.mark.parametrize("native", [False, True], ids=["standalone", "native"])
def test_missing_environment_runs_locked_setup(tmp_path: Path, native: bool) -> None:
    checkout = _release_checkout(tmp_path)
    lock_packages = {
        "isaacsim": "6.3.0.0",
        "isaacsim-kernel": "6.3.0.0",
        "isaacsim-robot-schema": "6.2.0.0",
        "isaacsim-asset-isolated": "6.2.0.1",
    }
    wheel_hash = "sha256:" + "a" * 64
    (checkout / "uv.lock").write_text(
        "".join(
            f'[[package]]\nname = "{name}"\nversion = "{version}"\nwheels = [{{ hash = "{wheel_hash}" }}]\n'
            for name, version in lock_packages.items()
        )
    )
    deps = tmp_path / "deps"
    deps.mkdir()
    runtime = _runtime(tmp_path)
    binaries = tmp_path / "bin"
    binaries.mkdir()
    uv = binaries / "uv"
    uv.write_text(
        """#!/bin/bash
"$INSTALLER_TEST_PYTHON" - "$@" <<'PY'
import json, os, sys, venv
from pathlib import Path

with open(os.environ["INSTALLER_TEST_LOG"], "a") as log:
    log.write(json.dumps(sys.argv[1:]) + "\\n")
if sys.argv[1] == "venv":
    venv.EnvBuilder(with_pip=False).create(sys.argv[-1])
if sys.argv[1] == "sync":
    if os.environ["ISAACSIM_ROOT_PATH"]:
        sys.exit(77)
    venv.EnvBuilder(with_pip=False, clear=True).create(os.environ["UV_PROJECT_ENVIRONMENT"])
if sys.argv[1:3] == ["pip", "install"]:
    print(Path(sys.argv[sys.argv.index("--requirement") + 1]).read_text(), end="")
    sys.exit(77)
PY
"""
    )
    uv.chmod(0o755)
    log = tmp_path / "invocations.jsonl"
    env_root = deps / "env"
    env_root.mkdir()
    stamp = env_root / ".env_setup_finished_isaacsim-6.3.0_isaaclab-v3.1.0"
    stamp.write_text(f"{runtime.resolve() if native else 'pip'}\n")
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
    if not native:
        expected.append(
            [
                "pip",
                "install",
                "--python",
                str(env_root / "bin/python"),
                "--no-deps",
                "--require-hashes",
                "--index",
                "https://pypi.nvidia.com",
                "--target",
                str(env_root / "isaacsim-runtime"),
                "--requirement",
                invocations[-1][-1],
            ]
        )
        assert result.stdout.splitlines() == [
            f"{name}=={version} --hash={wheel_hash}"
            for name, version in lock_packages.items()
            if name != "isaacsim-asset-isolated"
        ]
    assert invocations == expected
    assert not stamp.exists()


@pytest.mark.parametrize("shell", ["bash", "zsh"])
def test_activation_fails_without_a_virtual_environment(tmp_path: Path, shell: str) -> None:
    if shutil.which(shell) is None:
        pytest.skip(f"{shell} is not installed")
    result = subprocess.run(
        [shell, "-c", 'source "$1"', "test", str(SOURCE)],
        env={**os.environ, "ISAACLAB3_ENV_ROOT": str(tmp_path / "missing"), "ISAACSIM_ROOT_PATH": ""},
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert "bin/activate" in result.stderr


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


@pytest.mark.parametrize("name", ["setup", "reset"])
def test_released_commands_forward_arguments_and_exit_status(tmp_path: Path, name: str) -> None:
    alias = tmp_path / f"{name}_isaacsim.sh"
    shutil.copyfile((ROOT / "scripts") / alias.name, alias)
    (tmp_path / f"{name}_isaaclab2.sh").write_text('printf "%s\\n" "$@" > "$ALIAS_ARGUMENT_LOG"\nexit 23\n')
    log = tmp_path / "arguments"
    result = subprocess.run(
        ["bash", str(alias), "argument with spaces", "--flag"],
        env={**os.environ, "ALIAS_ARGUMENT_LOG": str(log)},
        check=False,
    )
    assert result.returncode == 23
    assert log.read_text().splitlines() == ["argument with spaces", "--flag"]


@pytest.mark.parametrize("shell", ["bash", "zsh"])
@pytest.mark.parametrize("status", [0, 23])
def test_released_activation_exports_environment_and_preserves_failure(tmp_path: Path, shell: str, status: int) -> None:
    if shutil.which(shell) is None:
        pytest.skip(f"{shell} is not installed")
    alias = tmp_path / "source_isaacsim_setup.sh"
    shutil.copyfile((ROOT / "scripts") / alias.name, alias)
    (tmp_path / "source_isaaclab2_setup.sh").write_text(f"export ALIAS_ACTIVATED_PROFILE=isaaclab2\nreturn {status}\n")
    result = subprocess.run(
        [
            shell,
            "-c",
            'source "$1"; status_code=$?; echo "$ALIAS_ACTIVATED_PROFILE"; exit "$status_code"',
            "test",
            str(alias),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == status, result.stderr
    assert result.stdout.strip() == "isaaclab2"


def test_lab2_reset_keeps_paths_with_spaces_intact(tmp_path: Path) -> None:
    deps = tmp_path / "dependencies with spaces"
    result = subprocess.run(
        [
            "bash",
            "-c",
            'rm() { printf "%s\\0" "$@"; }; source "$1"',
            "test",
            str((ROOT / "scripts") / "reset_isaaclab2.sh"),
        ],
        env={**os.environ, "HOLOSOMA_DEPS_DIR": str(deps), "CONDA_ENV_NAME": "hssim"},
        input="y",
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip().split("\0") == [
        "-rf",
        "--",
        str(deps / "miniconda3/envs/hssim"),
        "-rf",
        "--",
        str(deps / "IsaacLab"),
        "-f",
        "--",
        str(deps / ".env_setup_finished_hssim_isaacsim-5.1.0_isaaclab-v2.3.2"),
        "",
    ]


@pytest.mark.parametrize("script", ["setup_isaaclab2.sh", "setup_isaacsim.sh", "setup_isaacsim_delta.sh"])
def test_lab2_setup_entry_points_reuse_the_binary_setup_marker(tmp_path: Path, script: str) -> None:
    (tmp_path / ".env_setup_finished_hssim_isaacsim-5.1.0_isaaclab-v2.3.2").touch()
    result = subprocess.run(
        ["bash", str(ROOT / "scripts" / script)],
        env={
            **os.environ,
            "HOLOSOMA_DEPS_DIR": str(tmp_path),
            "CONDA_ENV_NAME": "hssim",
            "ISAACSIM_ROOT_PATH": str(tmp_path / "sim"),
        },
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
