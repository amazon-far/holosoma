"""When ``holosoma.run_sim`` caps the CPU math thread pool.

Only the classic MuJoCo backend on CPU is capped, and never over a thread count already set in the
environment. Cases use real ``SIMULATOR_REGISTRY`` presets, because every preset inherits
``mujoco_backend=CLASSIC`` from ``SimulatorInitConfig`` unless it overrides it.
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from types import SimpleNamespace
from typing import cast

import pytest

import holosoma.config_values.simulator
from holosoma.config_types.run_sim import RunSimConfig
from holosoma.config_types.simulator import SimulatorConfig
from holosoma.config_values.simulator import SIMULATOR_REGISTRY
from holosoma.run_sim import limit_cpu_math_threads
from holosoma.utils.safe_torch_import import torch

# Set explicitly rather than leaning on the root conftest's fallback: these cases are deselected by
# ``-m no_sim`` whenever pytest resolves its rootdir to src/holosoma, which puts the repo-root
# conftest outside confcutdir.
pytestmark = pytest.mark.no_sim

CLASSIC_PRESET = "mujoco"  # the only single-env CPU-physics backend
OTHER_PRESETS = ["isaacsim", "mjwarp"]
THREAD_LIMIT_VARIABLES = ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"]


@pytest.fixture(autouse=True)
def _no_inherited_thread_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    """Start every case from an environment with no thread limit, whatever the runner exported."""
    for name in THREAD_LIMIT_VARIABLES:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def requested(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Record ``torch.set_num_threads`` calls instead of mutating the test process's pool."""
    calls: list[int] = []
    monkeypatch.setattr(torch, "set_num_threads", calls.append)
    return calls


def _config(preset: str, device: str | None) -> RunSimConfig:
    """A real simulator preset plus the device. The rest of RunSimConfig the guard never reads."""
    return cast("RunSimConfig", SimpleNamespace(simulator=SIMULATOR_REGISTRY.get(preset), device=device))


def _in_tree_presets() -> set[str]:
    """The simulator presets declared in ``holosoma.config_values.simulator``.

    The registry also holds presets loaded from entry points, so membership is checked by identity.
    """
    declared = {
        id(value) for value in vars(holosoma.config_values.simulator).values() if isinstance(value, SimulatorConfig)
    }
    return {key for key, value in SIMULATOR_REGISTRY.items() if id(value) in declared}


def test_known_backends_are_the_ones_this_file_decides_for() -> None:
    # A new in-tree backend needs a case here.
    assert _in_tree_presets() == {CLASSIC_PRESET, *OTHER_PRESETS}


@pytest.mark.parametrize("device", ["cpu", "cpu:0"])
def test_classic_mujoco_on_cpu_is_serialized(requested: list[int], device: str) -> None:
    # "cpu:0" is why the check is a prefix match rather than equality; Torch accepts the indexed
    # form and an exact comparison would silently skip the cap for it.
    limit_cpu_math_threads(_config(CLASSIC_PRESET, device))
    assert requested == [1]


@pytest.mark.parametrize("preset", OTHER_PRESETS)
def test_other_backends_keep_the_default_pool_even_on_cpu(requested: list[int], preset: str) -> None:
    # IsaacSim reports mujoco_backend=CLASSIC and falls back to cpu without CUDA.
    limit_cpu_math_threads(_config(preset, "cpu"))
    assert requested == []


@pytest.mark.parametrize("device", ["cuda:0", None])
def test_classic_mujoco_off_cpu_keeps_the_default_pool(requested: list[int], device: str | None) -> None:
    limit_cpu_math_threads(_config(CLASSIC_PRESET, device))
    assert requested == []


@pytest.mark.parametrize("name", THREAD_LIMIT_VARIABLES)
def test_an_empty_environment_value_is_not_a_limit(
    requested: list[int], monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    # OpenMP ignores an empty value.
    monkeypatch.setenv(name, "")
    limit_cpu_math_threads(_config(CLASSIC_PRESET, "cpu"))
    assert requested == [1]


@pytest.mark.parametrize("name", THREAD_LIMIT_VARIABLES)
def test_explicit_environment_limit_wins(requested: list[int], monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    # Nothing in this repo sets these; the FAR-pi sim launcher sets them on the container child,
    # and an operator may export them by hand. Either way the process must not override them.
    monkeypatch.setenv(name, "8")
    limit_cpu_math_threads(_config(CLASSIC_PRESET, "cpu"))
    assert requested == []


# A child process drives the real run_simulation with a parsed RunSimConfig and reads the pool back
# out of Torch at task construction and at loop start.
_CHILD = textwrap.dedent(
    """
    import contextlib
    import dataclasses

    import holosoma.run_sim as runner
    from holosoma.config_types.run_sim import RunSimConfig
    from holosoma.utils.config_registry import parse_config
    from holosoma.utils.safe_torch_import import torch

    class Task:
        def run(self):
            print(f"AT_RUN={torch.get_num_threads()}", flush=True)

    @contextlib.contextmanager
    def create_task(_config):
        # The cap must land before the task is constructed.
        print(f"AT_SETUP={torch.get_num_threads()}", flush=True)
        yield Task()

    RunSimConfig.create_task = create_task

    # Every case starts from the untouched pool, whatever the previous case set.
    POOL = torch.get_num_threads()
    print(f"POOL={POOL}", flush=True)
    for PRESET, DEVICE in CASES:
        torch.set_num_threads(POOL)
        print(f"CASE={PRESET}/{DEVICE}", flush=True)
        config = parse_config(RunSimConfig, args=[f"simulator:{PRESET}"])
        if DEVICE is not None:
            config = dataclasses.replace(config, device=DEVICE)
        runner.run_simulation(config)
    """
)

# ``None`` is the default invocation: run_simulation resolves it to cpu for the classic backend.
# MuJoCo Warp on cpu is rejected at device resolution, before any task exists.
_OTHER_CASES = [("isaacsim", "cpu"), ("isaacsim", None), ("mjwarp", None)]
_CASES = [(CLASSIC_PRESET, "cpu"), (CLASSIC_PRESET, None), *_OTHER_CASES]


@pytest.fixture(scope="module")
def child_pools() -> dict[str, dict[str, int]]:
    """Run the real ``run_simulation`` for every case in one child; return per-case pools and ``POOL``.

    The environment is built here rather than inherited so that an operator's exported
    OMP_NUM_THREADS cannot shift the child's baseline.
    """
    env = {k: v for k, v in os.environ.items() if k not in THREAD_LIMIT_VARIABLES}
    source = f"CASES = {_CASES!r}\n{_CHILD}"
    done = subprocess.run([sys.executable, "-c", source], capture_output=True, text=True, check=False, env=env)
    assert done.returncode == 0, f"child failed: {done.stderr[-2000:]}"
    pools: dict[str, dict[str, int]] = {}
    case = "POOL"
    for line in done.stdout.splitlines():
        key, sep, value = line.partition("=")
        if not sep or not key.isupper():
            continue
        if key == "CASE":
            case = value
            pools[case] = {}
        else:
            pools.setdefault(case, {})[key] = int(value)
    return pools


def _pools_after_run_simulation(pools: dict[str, dict[str, int]], preset: str, device: str | None) -> dict[str, int]:
    """The pool one case saw at env construction and at loop start."""
    observed = pools[f"{preset}/{device}"]
    assert set(observed) == {"AT_SETUP", "AT_RUN"}, observed
    return observed


@pytest.mark.parametrize("device", ["cpu", None])
def test_run_simulation_applies_the_limit_before_building_the_env(
    child_pools: dict[str, dict[str, int]], device: str | None
) -> None:
    assert _pools_after_run_simulation(child_pools, CLASSIC_PRESET, device) == {"AT_SETUP": 1, "AT_RUN": 1}


@pytest.mark.parametrize(("preset", "device"), _OTHER_CASES)
def test_run_simulation_leaves_other_backends_alone(
    child_pools: dict[str, dict[str, int]], preset: str, device: str | None
) -> None:
    # Only meaningful while Torch's default pool is above 1.
    untouched_pool = child_pools["POOL"]["POOL"]
    assert untouched_pool > 1, "cannot distinguish capped from uncapped when Torch defaults to 1"
    assert _pools_after_run_simulation(child_pools, preset, device) == {
        "AT_SETUP": untouched_pool,
        "AT_RUN": untouched_pool,
    }
