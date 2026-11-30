"""Replay buffer of the tracker FastSAC.

The core ``SimpleReplayBuffer`` stores four observation tensors per transition: the actor and critic observations of
the transition and of its next state. ``CompactReplayBuffer`` stores each observation once, in a chosen dtype, and
leaves out the actor columns that are a constant plus uniform observation noise (the reserved inputs of the tracker
observation), so the recipe's 8,192-step replay fits on one GPU:

- slot ``i + 1`` holds the next observation of the transition in slot ``i``. The learner's next observation is the
  following transition's observation, except at a time-out, where it is the terminal observation: the terminal
  observation is kept and the reset observation after it is dropped, so the first transition of the new episode is
  never drawn as a start, nor is the slot after the newest transition;
- samples refill the constant columns with their value plus fresh noise of the same distribution, and return float32.

Samples follow the core buffer's n-step returns and equal its samples at the same start slots, with one difference: a
sequence's rewards end at its first truncation as well as at its first done. The two differ only at the newest
transition of a full buffer, which both mark truncated so that no sequence runs on into the oldest transitions; the
core buffer still adds the oldest transitions' rewards.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
from tensordict import TensorDict
from torch import nn

from holosoma.agents.fast_sac.fast_sac_utils import SimpleReplayBuffer

CONSTANT_TERM_FUNCS = {
    "holosoma_tracker.terms.observation:reserved_zeros": lambda params: [0.0] * int(params["dim"]),
    "holosoma_tracker.terms.observation:constant": lambda params: [float(value) for value in params["value"]],
}
REDRAWS = 4
"""Redraws of a start slot that may not start a transition; a slot still invalid after them is replaced by the slot
before it, the time-out transition or the newest one."""


def constant_actor_columns(
    observation_manager: Any, actor_obs_keys: Sequence[str]
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Column indices, values and uniform noise half-widths of the actor inputs that are a constant plus noise.

    The actor vector concatenates the groups in ``actor_obs_keys`` order, the terms of a group in sorted name order,
    each ``term_shape * history_length`` wide.
    """
    columns: list[int] = []
    values: list[float] = []
    noise: list[float] = []
    offset = 0
    for key in actor_obs_keys:
        group = observation_manager.cfg.groups[key]
        for name in sorted(group.terms):
            term = group.terms[name]
            width = int(observation_manager.term_shape(key, name)[0]) * max(1, group.history_length)
            constant = CONSTANT_TERM_FUNCS.get(term.func)
            if constant is not None:
                if group.history_length > 1 or term.clip is not None or not isinstance(term.scale, int | float):
                    raise ValueError(f"constant actor term {name!r} must be unclipped, scalar-scaled, without history")
                term_values = constant(term.params)
                if len(term_values) != width:
                    raise ValueError(f"constant actor term {name!r} has {len(term_values)} values for {width} columns")
                # The term adds noise, then scales.
                half_width = abs(float(term.scale)) * float(term.noise) if group.enable_noise else 0.0
                columns.extend(range(offset, offset + width))
                values.extend(float(term.scale) * value for value in term_values)
                noise.extend([half_width] * width)
            offset += width
    return torch.tensor(columns, dtype=torch.long), torch.tensor(values), torch.tensor(noise)


class CompactReplayBuffer(SimpleReplayBuffer):
    """FastSAC replay buffer that stores every observation once (module docstring)."""

    def __init__(
        self,
        n_env: int,
        buffer_size: int,
        n_obs: int,
        n_act: int,
        n_critic_obs: int,
        *,
        constant_columns: torch.Tensor,
        constant_values: torch.Tensor,
        constant_noise: torch.Tensor,
        n_steps: int,
        gamma: float,
        dtype: torch.dtype = torch.float16,
        device: torch.device | str | None = None,
    ) -> None:
        nn.Module.__init__(self)  # not the core buffer's: it allocates the four full-width observation tensors
        if n_steps < 1:
            raise ValueError("n_steps must be at least 1")
        keep = torch.ones(n_obs, dtype=torch.bool)
        keep[constant_columns] = False
        self.n_env, self.buffer_size, self.n_obs, self.n_act = n_env, buffer_size, n_obs, n_act
        self.n_critic_obs, self.n_steps, self.gamma, self.device = n_critic_obs, n_steps, gamma, device
        self.kept_columns = keep.nonzero().flatten().to(device)
        self.constant_columns = constant_columns.to(device)
        self.constant_values = constant_values.to(device=device, dtype=torch.float)
        self.constant_noise = constant_noise.to(device=device, dtype=torch.float)
        n_kept = int(self.kept_columns.numel())
        self.observations = torch.zeros((n_env, buffer_size, n_kept), device=device, dtype=dtype)
        self.critic_observations = torch.zeros((n_env, buffer_size, n_critic_obs), device=device, dtype=dtype)
        self.actions = torch.zeros((n_env, buffer_size, n_act), device=device)
        self.rewards = torch.zeros((n_env, buffer_size), device=device)
        self.dones = torch.zeros((n_env, buffer_size), device=device, dtype=torch.long)
        self.truncations = torch.zeros((n_env, buffer_size), device=device, dtype=torch.long)
        self.valid_start = torch.zeros((n_env, buffer_size), device=device, dtype=torch.bool)
        self.after_timeout = torch.zeros(n_env, device=device, dtype=torch.bool)
        self.ptr = 0

    def _check_constant_columns(self, obs: torch.Tensor) -> None:
        deviation = (obs[:, self.constant_columns] - self.constant_values).abs()
        if bool((deviation > self.constant_noise * (1 + 1e-5) + 1e-6).any()):
            raise RuntimeError("an actor input the replay buffer does not store is not its constant plus noise")

    def _store(self, obs: torch.Tensor, columns: torch.Tensor | None = None) -> torch.Tensor:
        stored = (obs if columns is None else obs[:, columns]).to(self.observations.dtype)
        if not bool(torch.isfinite(stored).all()) and bool(torch.isfinite(obs).all()):
            raise RuntimeError(f"an observation overflows the {self.observations.dtype} replay storage")
        return stored

    def extend(self, tensor_dict: TensorDict) -> None:
        ptr, nxt = self.ptr % self.buffer_size, (self.ptr + 1) % self.buffer_size
        if self.ptr == 0:
            self._check_constant_columns(tensor_dict["observations"])
            # Afterwards slot ptr already holds this observation: the previous transition's next observation, or the
            # terminal observation of a time-out, which then stands in for the dropped reset observation.
            self.observations[:, ptr] = self._store(tensor_dict["observations"], self.kept_columns)
            self.critic_observations[:, ptr] = self._store(tensor_dict["critic_observations"])
        self.actions[:, ptr] = tensor_dict["actions"]
        self.rewards[:, ptr] = tensor_dict["next"]["rewards"]
        self.dones[:, ptr] = tensor_dict["next"]["dones"]
        self.truncations[:, ptr] = tensor_dict["next"]["truncations"]
        self.valid_start[:, ptr] = ~self.after_timeout
        self.observations[:, nxt] = self._store(tensor_dict["next"]["observations"], self.kept_columns)
        self.critic_observations[:, nxt] = self._store(tensor_dict["next"]["critic_observations"])
        self.valid_start[:, nxt] = False
        self.after_timeout = tensor_dict["next"]["truncations"].bool()
        self.ptr += 1

    def _draw_starts(self, high: int, batch_size: int) -> torch.Tensor:
        starts = torch.randint(0, high, (self.n_env, batch_size), device=self.device)
        for _ in range(REDRAWS):
            redraw = torch.randint(0, high, (self.n_env, batch_size), device=self.device)
            starts = torch.where(self.valid_start.gather(1, starts), starts, redraw)
        return torch.where(self.valid_start.gather(1, starts), starts, (starts - 1) % self.buffer_size)

    def _actor_rows(self, slots: torch.Tensor) -> torch.Tensor:
        stored = self.observations.gather(1, slots.unsqueeze(-1).expand(-1, -1, self.observations.shape[-1]))
        stored = stored.reshape(-1, stored.shape[-1]).float()
        rows = stored.new_empty((stored.shape[0], self.n_obs))
        rows[:, self.kept_columns] = stored
        noise = torch.rand((stored.shape[0], self.constant_columns.numel()), device=stored.device) * 2.0 - 1.0
        rows[:, self.constant_columns] = self.constant_values + noise * self.constant_noise
        return rows

    def _critic_rows(self, slots: torch.Tensor) -> torch.Tensor:
        rows = self.critic_observations.gather(1, slots.unsqueeze(-1).expand(-1, -1, self.n_critic_obs))
        return rows.reshape(-1, self.n_critic_obs).float()

    @torch.no_grad()
    def sample(self, batch_size: int) -> TensorDict:
        """``n_env * batch_size`` transitions with n-step returns, as the core ``SimpleReplayBuffer.sample``."""
        full = self.ptr >= self.buffer_size
        newest = (self.ptr - 1) % self.buffer_size
        # As the core buffer: a sequence must not run from the newest transition into the oldest one.
        newest_truncations = self.truncations[:, newest].clone() if full else None
        if full:
            self.truncations[:, newest] = 1 - self.dones[:, newest]
        high = self.buffer_size if full else max(1, self.ptr - self.n_steps + 1)
        starts = self._draw_starts(high, batch_size)
        steps = (starts.unsqueeze(-1) + torch.arange(self.n_steps, device=self.device)) % self.buffer_size
        rewards = self.rewards.gather(1, steps.flatten(1)).view_as(steps)
        dones = self.dones.gather(1, steps.flatten(1)).view_as(steps)
        truncations = self.truncations.gather(1, steps.flatten(1)).view_as(steps)
        # A sequence ends at its first done or truncation; rewards up to and including it count.
        ends = ((dones > 0) | (truncations > 0)).float()
        alive = torch.cumprod(1.0 - torch.cat([torch.zeros_like(ends[..., :1]), ends[..., :-1]], dim=-1), dim=-1)
        discounts = self.gamma ** torch.arange(self.n_steps, device=self.device)
        last = torch.where(ends.sum(-1) > 0, ends.argmax(-1), self.n_steps - 1)
        final = steps.gather(-1, last.unsqueeze(-1)).squeeze(-1)
        out = TensorDict(
            {
                "observations": self._actor_rows(starts),
                "actions": self.actions.gather(1, starts.unsqueeze(-1).expand(-1, -1, self.n_act)).reshape(
                    -1, self.n_act
                ),
                "critic_observations": self._critic_rows(starts),
                "next": {
                    "rewards": (rewards * alive * discounts).sum(-1).reshape(-1),
                    "dones": self.dones.gather(1, final).reshape(-1),
                    "truncations": self.truncations.gather(1, final).reshape(-1),
                    "observations": self._actor_rows((final + 1) % self.buffer_size),
                    "critic_observations": self._critic_rows((final + 1) % self.buffer_size),
                    "effective_n_steps": alive.sum(-1).reshape(-1),
                },
            },
            batch_size=self.n_env * batch_size,
        )
        if newest_truncations is not None:
            self.truncations[:, newest] = newest_truncations
        return out


__all__ = ["CONSTANT_TERM_FUNCS", "CompactReplayBuffer", "constant_actor_columns"]
