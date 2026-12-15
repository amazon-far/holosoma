"""PhysicsDiverged puts diverged envs at rest before sensors capture and ends their episodes with its reason."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from holosoma.config_types.termination import TerminationManagerCfg, TerminationTermCfg
from holosoma.hooks import HookRegistry, Phase
from holosoma.managers.termination.manager import TerminationManager
from holosoma.managers.termination.terms.common import PHYSICS_DIVERGED_REASON
from holosoma.utils.safe_torch_import import torch

pytestmark = pytest.mark.no_sim


class _Simulator:
    """Four envs with one object each; sensors record whether they captured a diverged state."""

    def __init__(self, hooks: HookRegistry) -> None:
        self.robot_root_states = torch.zeros(4, 13)
        self.dof_pos = torch.zeros(4, 2)
        self.dof_vel = torch.zeros(4, 2)
        self.object_root_states = torch.zeros(4, 1, 13)
        self.native = torch.zeros(4, dtype=torch.bool)
        self.rested: list[list[int]] = []
        self.captured: list[bool] = []
        self.sensor_capture_hook = hooks.add(Phase.FRAME_END, self._capture, name="sensors.capture")

    def _capture(self) -> None:
        state = (self.robot_root_states, self.dof_vel, self.object_root_states)
        self.captured.append(bool(self.native.any()) or any(s.isnan().any() or (s.abs() > 200).any() for s in state))

    def _find_diverged_envs(self, max_abs_qvel: float | None) -> torch.Tensor:
        return self.native.clone()

    def _rest_envs(self, env_ids: torch.Tensor) -> None:
        self.rested.append(env_ids.tolist())
        self.native[env_ids] = False

    def forward_kinematics(self) -> None:
        pass


def test_diverged_envs_rest_at_their_start_pose_before_capture_and_terminate() -> None:
    hooks = HookRegistry()
    simulator = _Simulator(hooks)
    requests: list[tuple[list[bool], tuple[str, ...]]] = []

    def reset_robot(env_ids: torch.Tensor) -> None:
        simulator.dof_pos[env_ids] = 1.0
        simulator.dof_vel[env_ids] = 3.0

    def reset_objects(env_ids: torch.Tensor) -> None:
        simulator.object_root_states[env_ids, :, 7:] = 5.0  # a configured initial velocity

    env = SimpleNamespace(
        num_envs=4,
        device="cpu",
        config=SimpleNamespace(simulator=SimpleNamespace(config=SimpleNamespace(name="isaacsim"))),
        hooks=hooks,
        simulator=simulator,
        request_episode_end=lambda mask, reasons: requests.append((mask.tolist(), reasons)),
        _reset_robot_states_callback=reset_robot,
        _reset_objects_callback=reset_objects,
    )
    terms = {
        "physics_diverged": TerminationTermCfg(
            func="holosoma.managers.termination.terms.common:PhysicsDiverged", params={"max_abs_qvel": 200.0}
        )
    }
    manager = TerminationManager(TerminationManagerCfg(terms=terms), env, "cpu")
    hooks.validate()
    simulator.dof_vel[1, 0] = float("nan")
    simulator.object_root_states[2, 0, 9] = 500.0
    simulator.native[3] = True

    hooks.emit(Phase.FRAME_END)
    manager.check()
    assert requests.pop() == ([False, True, True, True], (PHYSICS_DIVERGED_REASON,))
    assert simulator.rested == [[1, 2, 3]]
    assert simulator.dof_pos[1:].eq(1.0).all()
    assert not simulator.dof_vel.any() and not simulator.object_root_states.any()

    hooks.emit(Phase.FRAME_END)
    manager.check()
    assert requests.pop() == ([False, False, False, False], (PHYSICS_DIVERGED_REASON,))
    assert simulator.captured == [False, False]
