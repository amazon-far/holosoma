"""Behavioral physics tests on the IsaacSim backend via the behavior_assert.py harness.

Each test asserts one behavioral scenario at num_envs=4; all selected scenarios run in one shared
subprocess and Kit app, each on a fresh stage. The harness asserts a physical OUTCOME in EVERY env.
Marked ``isaacsim`` so the IsaacSim CI job (``-m isaacsim``) collects it; importorskip
("isaaclab")/CUDA-gated for direct/unfiltered runs.
"""

from __future__ import annotations

import sys
from contextlib import nullcontext
from pathlib import Path

import pytest

pytestmark = pytest.mark.isaacsim

pytest.importorskip("isaaclab")
torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("IsaacSim requires a CUDA device", allow_module_level=True)

from tests.simulators._run_harness import run_batched  # noqa: E402

_HARNESS = Path(__file__).resolve().parents[1] / "behavior_assert.py"

# The released PhysX catalog is preserved. Newton runs the same downstream assertions
# except explicitly PhysX-only damping/combine-mode contracts. All checks run in every world.
_SCENARIOS = [
    "collide-into-fixed",
    "momentum-transfer",
    "static-support",
    "friction-slide",
    "dr-friction-governs",
    "dr-damping-governs",
    "galileo-freefall",
    "external-force",
    "damping-decay",
    "restitution-bounce",
    "angular-velocity-spin",
    "velocity-restore-reset",
    "mass-force-response",
    "inertia-torque-response",
    "object-obs-robot-pose",
    "pose-jitter-settle",
    "loader-invariance",
    "loader-invariance-file",
    "multibody-independence",
    "per-env-relocation",
    "actor-set-states-robot-object",
    # link_physics robot/object parity (one-link robot vs object twin) plus the friction-combine-mode
    # semantics guard (the material bind is IsaacSim-specific). damped-fall-twin exercises the
    # physx damping path.
    "galileo-twin",
    "damped-fall-twin",
    "restitution-twin",
    "combine-mode-collision",
    "robot-combine-mode",
]


def _cell(item):
    """Batch cell for a behavior test item: one subprocess runs every selected scenario."""
    if getattr(item, "module", None) is not sys.modules[__name__] or item.originalname != "test_behavior_isaacsim":
        return None
    if item.callspec.params["physics"] != "physx":
        return None
    scenario = item.callspec.params["scenario"]
    args = ["--scenario", scenario, "--simulator", "isaaclab2", "--num-envs", "4"]
    return "behavior/isaacsim", scenario, "behavior_assert", args


@pytest.mark.parametrize("scenario", _SCENARIOS)
@pytest.mark.parametrize("physics", ["physx", "newton"])
def test_behavior_isaacsim(scenario, physics, isaaclab_backend, tmp_path, run_isaacsim_harness, request):
    if isaaclab_backend == "isaaclab2" and physics == "physx":
        if scenario == "galileo-twin":
            request.node.add_marker(pytest.mark.xfail(strict=True, reason="Lab 2 robot/object free-fall parity fails."))
        run_batched(request, _cell, label=f"isaaclab2/{scenario} (num_envs=4)", timeout=1800)
        return
    if isaaclab_backend == "isaaclab3" and physics == "physx":
        physics = "ovphysx"
    if physics == "newton":
        if isaaclab_backend != "isaaclab3":
            pytest.skip("Newton MJWarp requires Isaac Lab 3")
        from tests.simulators.behavior_assert import NEWTON_UNSUPPORTED

        if scenario in NEWTON_UNSUPPORTED:
            pytest.skip(f"Newton MJWarp: {NEWTON_UNSUPPORTED[scenario]}")
    result_file = tmp_path / f"behavior_{scenario}.txt"
    # These assertions concern scene objects, not a collapsing humanoid.
    # The pinned Newton stack can overflow/diverge during unactuated G1 falls.
    robot = (
        "onelink-box-articulation"
        if physics == "newton" and scenario in {"collide-into-fixed", "per-env-relocation"}
        else "g1-29dof"
    )
    expected_outcome = (
        pytest.raises(AssertionError, match="RandomizerNotSupportedError: Live USD body-damping randomization")
        if scenario == "dr-damping-governs"
        else nullcontext()
    )
    with expected_outcome:
        result = run_isaacsim_harness(
            _HARNESS,
            "--scenario",
            scenario,
            "--physics-backend",
            physics,
            "--robot",
            robot,
            "--num-envs",
            "4",
            "--result-file",
            str(result_file),
            label=f"isaacsim/{physics}/{robot}/{scenario} (num_envs=4)",
            timeout=900,
            result_file=result_file,
        )
        assert result.returncode == 0, result.stderr[-3000:]
        output = (result.stdout + result.stderr).lower()
        assert all(message not in output for message in ("nefc overflow", "ncon overflow", "narrowphase overflow")), (
            result.stdout[-3000:]
        )
