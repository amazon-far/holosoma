"""Randomization terms of the Holosoma trackers."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from typing import Any

import torch
from loguru import logger

from holosoma.managers.randomization.base import RandomizationTermBase
from holosoma.managers.randomization.terms.locomotion import randomize_mass_startup
from holosoma.simulator.shared.field_decorators import mujoco_required_field
from holosoma.utils.rotations import quat_mul
from holosoma.utils.sampler import TermSampler

REFERENCE_PITCH_BIAS_TERM = "ref_pitch_bias"
"""Name under which the reference pitch bias term is configured; the observation terms look it up by this name."""

ANKLE_PITCH_JOINTS = ("left_ankle_pitch_joint", "right_ankle_pitch_joint")
_AXIS_ACTIVE, _AXIS_INITIAL, _AXIS_TARGET, _AXIS_HOLD = 0, 1, 2, 3


def bias_joint_pos(joint_pos: torch.Tensor, bias: torch.Tensor, ankle_indices: Sequence[int]) -> torch.Tensor:
    """Joint positions ``(num_envs, frames, dofs)`` with ``bias`` subtracted from the ankle pitch joints."""
    out = joint_pos.clone()
    out[..., list(ankle_indices)] -= bias.to(out.dtype).view(-1, *([1] * (out.dim() - 2)), 1)
    return out


def bias_ref_quat(ref_quat_xyzw: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    """Reference orientations ``(num_envs, ..., 4)`` pitched by ``bias`` about their own y axis."""
    half = 0.5 * bias.to(ref_quat_xyzw.dtype)
    rotation = torch.zeros(*bias.shape, 4, dtype=ref_quat_xyzw.dtype, device=ref_quat_xyzw.device)
    rotation[..., 1] = torch.sin(half)
    rotation[..., 3] = torch.cos(half)
    rotation = rotation.view(-1, *([1] * (ref_quat_xyzw.dim() - 2)), 4).expand_as(ref_quat_xyzw)
    return quat_mul(ref_quat_xyzw, rotation, w_last=True)


class ReferencePitchBias(RandomizationTermBase):
    """A slowly drifting pitch bias on the reference the actor observes.

    Motion-capture references can carry a pelvis pitch that drifts by several degrees over a session; a tracker that
    copies it leans with it. In ``active_prob`` of the episodes this term rotates the whole observed reference about
    the ankles (anchor pitch ``+bias``, both ankle pitch joints ``-bias``). The bias starts in ``initial_deg``, decays
    with time constant ``tau_s`` toward a target in ``target_deg`` that is redrawn every ``hold_s``. Rewards,
    terminations and the critic keep the true reference. The bias is zero during evaluation.
    """

    def __init__(self, cfg: Any, env: Any) -> None:
        super().__init__(cfg, env)
        params = cfg.params or {}
        self.enabled = bool(params.get("enabled", True))
        self.active_prob = float(params.get("active_prob", 0.7))
        degree = torch.pi / 180.0
        self.initial_range = [float(value) * degree for value in params.get("initial_deg", [-2.0, 1.0])]
        self.target_range = [float(value) * degree for value in params.get("target_deg", [-8.0, 3.0])]
        self.hold_range_s = [float(value) for value in params.get("hold_s", [5.0, 20.0])]
        self.tau_s = float(params.get("tau_s", 3.0))
        if not 0.0 <= self.active_prob <= 1.0 or self.tau_s <= 0.0:
            raise ValueError("ReferencePitchBias needs 0 <= active_prob <= 1 and tau_s > 0")
        self._ankle_indices: list[int] | None = None
        logger.info(
            f"[Randomization] ReferencePitchBias (enabled={self.enabled}, active_prob={self.active_prob}, "
            f"target_deg={params.get('target_deg', [-8.0, 3.0])}, hold_s={self.hold_range_s}, tau_s={self.tau_s})"
        )

    def ankle_pitch_indices(self) -> list[int]:
        if self._ankle_indices is None:
            names = list(self.env.simulator.dof_names)
            self._ankle_indices = [names.index(name) for name in ANKLE_PITCH_JOINTS]
        return self._ankle_indices

    def setup(self, sampler: TermSampler) -> None:
        n, device = self.env.num_envs, self.env.device
        self.bias = torch.zeros(n, dtype=torch.float32, device=device)
        self.target = torch.zeros(n, dtype=torch.float32, device=device)
        self.active = torch.zeros(n, dtype=torch.bool, device=device)
        self.hold_left_s = torch.zeros(n, dtype=torch.float32, device=device)
        self.resample_count = torch.zeros(n, dtype=torch.long, device=device)
        self._draw_episode(torch.arange(n, device=device, dtype=torch.long), sampler)

    def reset(self, env_ids: torch.Tensor | None, sampler: TermSampler) -> None:
        if env_ids is None:
            ids = torch.arange(self.env.num_envs, device=self.env.device, dtype=torch.long)
        else:
            ids = torch.as_tensor(env_ids, device=self.env.device, dtype=torch.long).flatten()
        if ids.numel() > 0:
            self._draw_episode(ids, sampler)

    def step(self, sampler: TermSampler) -> None:
        if not self.enabled:
            return
        if getattr(self.env, "is_evaluating", False):
            self.bias.zero_()
            return
        dt = float(self.env.dt)
        self.hold_left_s -= dt
        due = torch.nonzero(self.active & (self.hold_left_s <= 0.0), as_tuple=False).flatten()
        if due.numel() > 0:
            self.resample_count[due] += 1
            coords = (self.resample_count[due].cpu(),)
            device = self.env.device
            self.target[due] = sampler.draw(
                self.target_range, env_ids=due, coords=(_AXIS_TARGET, *coords), device=device
            )
            self.hold_left_s[due] = sampler.draw(
                self.hold_range_s, env_ids=due, coords=(_AXIS_HOLD, *coords), device=device
            )
        self.bias += (self.target - self.bias) * min(1.0, dt / self.tau_s)
        self.bias.masked_fill_(~self.active, 0.0)

    def _draw_episode(self, ids: torch.Tensor, sampler: TermSampler) -> None:
        device = self.env.device
        self.resample_count[ids] = 0
        active = (sampler.draw([0.0, 1.0], env_ids=ids, coords=(_AXIS_ACTIVE,), device=device) < self.active_prob) & (
            self.enabled
        )
        self.active[ids] = active
        initial = sampler.draw(self.initial_range, env_ids=ids, coords=(_AXIS_INITIAL,), device=device)
        target = sampler.draw(self.target_range, env_ids=ids, coords=(_AXIS_TARGET,), device=device)
        hold = sampler.draw(self.hold_range_s, env_ids=ids, coords=(_AXIS_HOLD,), device=device)
        self.bias[ids] = torch.where(active, initial, torch.zeros_like(initial))
        self.target[ids] = torch.where(active, target, torch.zeros_like(target))
        self.hold_left_s[ids] = hold


def _scale_range(name: str, value: Sequence[float]) -> tuple[float, float]:
    if len(value) != 2:
        raise ValueError(f"{name} must contain exactly two values, got {value!r}")
    low, high = float(value[0]), float(value[1])
    if low <= 0.0 or high < low:
        raise ValueError(f"{name} must be a positive ordered scale range, got {value!r}")
    return low, high


@mujoco_required_field("body_mass")
def randomize_mass_split_startup(
    env: Any,
    env_ids: Any = None,
    *,
    sampler: TermSampler,
    link_bodies: Sequence[str] = (),
    link_mass_range: Sequence[float] = (1.0, 1.0),
    link_mass_ranges_by_body: dict[str, Sequence[float]] | None = None,
    enable_link_mass: bool = True,
    enable_base_mass: bool = True,
    added_mass_range: Sequence[float] = (0.0, 0.0),
    enabled: bool = True,
    **_: Any,
) -> None:
    """Scale link masses with per-body ranges through the core mass randomizer.

    ``link_mass_ranges_by_body`` gives some bodies their own scale range; the other ``link_bodies`` use
    ``link_mass_range``. Bodies are grouped by range and each group goes through ``randomize_mass_startup``.
    """
    if not enabled:
        return
    default_range = _scale_range("link_mass_range", link_mass_range)
    overrides = {
        body: _scale_range(f"link_mass_ranges_by_body[{body!r}]", body_range)
        for body, body_range in (link_mass_ranges_by_body or {}).items()
    }
    groups: dict[tuple[float, float], list[str]] = defaultdict(list)
    if enable_link_mass:
        names = list(dict.fromkeys([*link_bodies, *overrides]))
        for body in names:
            groups[overrides.get(body, default_range)].append(body)
    for body_range, bodies in groups.items():
        randomize_mass_startup(
            env,
            env_ids,
            sampler=sampler,
            link_bodies=bodies,
            enable_link_mass=True,
            link_mass_range=body_range,
            enable_base_mass=False,
            added_mass_range=(0.0, 0.0),
            enabled=True,
        )
    if enable_base_mass:
        randomize_mass_startup(
            env,
            env_ids,
            sampler=sampler,
            enable_link_mass=False,
            link_mass_range=(1.0, 1.0),
            enable_base_mass=True,
            added_mass_range=added_mass_range,
            enabled=True,
        )
    env._randomize_link_mass = bool(enable_link_mass and groups)
    env._randomize_base_mass = bool(enable_base_mass)


def randomize_material_buckets_startup(
    env: Any,
    env_ids: Any = None,
    *,
    static_friction_range: Sequence[float],
    dynamic_friction_range: Sequence[float],
    restitution_range: Sequence[float],
    num_buckets: int,
    enabled: bool = True,
    **_: Any,
) -> None:
    """IsaacSim: draw ``num_buckets`` (static friction, dynamic friction, restitution) materials uniformly, then give
    every collision shape of the robot one bucket at random (Isaac Lab's bucketed material randomization)."""
    if not enabled:
        return
    from isaaclab.utils.math import sample_uniform

    asset = env.simulator.scene["robot"]
    ids = torch.arange(env.simulator.scene.num_envs) if env_ids is None else torch.as_tensor(env_ids).cpu()
    ranges = torch.tensor([static_friction_range, dynamic_friction_range, restitution_range])
    buckets = sample_uniform(ranges[:, 0], ranges[:, 1], (int(num_buckets), 3), device="cpu")
    bucket_ids = torch.randint(0, int(num_buckets), (len(ids), asset.root_physx_view.max_shapes))
    materials = asset.root_physx_view.get_material_properties()
    materials[ids] = buckets[bucket_ids]
    asset.root_physx_view.set_material_properties(materials, ids)


def apply_pushes(
    env: Any,
    *,
    sampler: TermSampler,
    enabled: bool | None = None,
    push_interval_s: Sequence[float] | None = None,
    max_push_vel: Sequence[float] | None = None,
    **_: Any,
) -> None:
    """The core ``apply_pushes`` schedule, with each push drawn from the global random stream.

    An environment due for a push gets a base-velocity twist uniform in ``±max_push_vel`` per component, added to its
    root velocity; the draw comes from the global random stream (``torch.rand``), where the core term draws from the
    term sampler. ``max_push_vel`` has 6 components (linear, angular). An environment with ``note_pushed_envs`` (the
    tracker environment) is told which environments were pushed.
    """
    state = env.randomization_manager.get_state("push_randomizer_state")
    if state is None:
        raise AttributeError("PushRandomizerState is not registered with the randomization manager.")

    state.configure(enabled=enabled, push_interval_s=push_interval_s, max_push_vel=max_push_vel)
    env._push_robots_enabled = state.enabled

    if env.is_evaluating or not state.enabled:
        return

    env_ids = state.due_envs(env.dt)
    if env_ids.numel() == 0:
        return

    state.zero_counters(env_ids)
    state.resample(env_ids, sampler)
    max_vel = state.max_push_vel.clone().to(env.device)
    if max_vel.numel() != 6:
        raise ValueError(f"the tracker push needs a 6-component max_push_vel, got {max_vel.numel()}")
    unit = torch.rand(len(env_ids), 6, device=env.device) * 2 - 1
    env.simulator.robot_root_states[env_ids, 7:13] += unit * max_vel.unsqueeze(0)
    note_pushed_envs = getattr(env, "note_pushed_envs", None)
    if note_pushed_envs is not None:
        note_pushed_envs(env_ids)


__all__ = [
    "ANKLE_PITCH_JOINTS",
    "REFERENCE_PITCH_BIAS_TERM",
    "ReferencePitchBias",
    "apply_pushes",
    "bias_joint_pos",
    "bias_ref_quat",
    "randomize_mass_split_startup",
    "randomize_material_buckets_startup",
]
