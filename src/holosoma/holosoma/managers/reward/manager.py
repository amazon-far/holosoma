"""Reward manager for computing reward signals."""

from __future__ import annotations

from collections.abc import ItemsView
from typing import Any

import torch

from holosoma.config_types.reward import RewardManagerCfg, RewardTermCfg
from holosoma.managers.called_terms import CalledTerms
from holosoma.managers.utils import LegacyResetAlias

from .base import RewardTermBase


class RewardManager(LegacyResetAlias):
    """Manages reward computation as a weighted sum of individual terms.

    The reward manager computes the total reward by evaluating each configured
    reward term, multiplying by its weight and the environment's time step (dt),
    and summing the results. It tracks episodic sums for logging and supports
    both stateless (function) and stateful (class) reward terms.

    Parameters
    ----------
    cfg : RewardManagerCfg
        Configuration specifying reward terms and settings.
    env : Any
        Environment instance (typically a ``BaseTask`` subclass).
    device : str
        Device where tensors should be allocated.
    """

    def __init__(self, cfg: RewardManagerCfg, env: Any, device: str):
        self.cfg = cfg
        self.env = env
        self.device = device
        self.logger = getattr(env, "logger", None)

        # Zero-weight terms are left out.
        active = {name: term_cfg for name, term_cfg in cfg.terms.items() if term_cfg.weight != 0.0}
        self._terms = CalledTerms(active, env, term_base=RewardTermBase, context="reward term")

        # Buffers for reward tracking
        self._reward_buf = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)

        # Episode sums for each term (for logging): [scaled/raw, term, env]; the dicts hold row views.
        num_terms = len(self._terms.cfgs)
        self._episode_sums_buf = torch.zeros(2, num_terms, self.env.num_envs, dtype=torch.float, device=self.device)
        self._episode_sums: dict[str, torch.Tensor] = {}
        self._episode_sums_raw: dict[str, torch.Tensor] = {}
        for i, term_name in enumerate(self._terms.cfgs):
            self._episode_sums[term_name] = self._episode_sums_buf[0, i]
            self._episode_sums_raw[term_name] = self._episode_sums_buf[1, i]

    @property
    def active_terms(self) -> list[str]:
        """Names of active reward terms."""
        return list(self._terms.cfgs)

    @property
    def episode_sums(self) -> dict[str, torch.Tensor]:
        """Episodic sums for each reward term (scaled)."""
        return self._episode_sums

    @property
    def episode_sums_raw(self) -> dict[str, torch.Tensor]:
        """Episodic sums for each reward term (raw, unscaled)."""
        return self._episode_sums_raw

    def compute(self, dt: float) -> torch.Tensor:
        """Compute the total reward as a weighted sum of individual terms.

        Each reward term is evaluated, scaled by its configured weight and the
        environment time step, and accumulated into the total reward. Episodic
        sums are updated for logging purposes.

        Notes
        -----
        Curriculum scaling is handled by directly modifying term weights via
        :meth:`set_term_cfg`, rather than through extra scaling parameters.

        Parameters
        ----------
        dt : float
            Environment time-step interval.

        Returns
        -------
        torch.Tensor
            Net reward tensor with shape ``[num_envs]``.
        """
        # Reset computation
        self._reward_buf[:] = 0.0
        rews_scaled: list[torch.Tensor] = []
        rews_raw: list[torch.Tensor] = []

        # Iterate over all reward terms
        for term_name, term, term_cfg in self._terms:
            rew_raw = term(self.env, **term_cfg.params)

            # Validate shape
            if rew_raw.shape[0] != self.env.num_envs:
                raise ValueError(
                    f"Reward term '{term_name}' returned wrong shape. "
                    f"Expected [{self.env.num_envs}], got {rew_raw.shape}"
                )

            # Scale by weight and dt
            rew_scaled = rew_raw * term_cfg.weight * dt

            # Accumulate
            self._reward_buf += rew_scaled

            rews_scaled.append(rew_scaled)
            rews_raw.append(rew_raw)

        # Track episodic sums
        if rews_scaled:
            self._episode_sums_buf += torch.stack(rews_scaled + rews_raw).view_as(self._episode_sums_buf)

        # Optionally clip to positive
        if self.cfg.only_positive_rewards:
            self._reward_buf[:] = torch.clip(self._reward_buf, min=0.0)

        return self._reward_buf

    def on_episode_start(self, env_ids: torch.Tensor | None = None) -> dict[str, dict[str, torch.Tensor]]:
        """Reset reward tracking when episodes start in ``env_ids``, returning their episodic sums for logging.

        Parameters
        ----------
        env_ids : torch.Tensor or None, optional
            Environments starting new episodes. If ``None``, all environments.

        Returns
        -------
        dict[str, dict[str, torch.Tensor]]
            Dictionary mirroring the direct reward path structure::

                {
                    "episode": {term_name: tensor_per_reset_env},
                    "episode_all": {term_name: tensor_per_all_envs},
                    "raw_episode": {...},
                    "raw_episode_all": {...},
                }
        """
        # Resolve environment ids to operate on
        if env_ids is None:
            env_ids_tensor: torch.Tensor | None = None
        elif isinstance(env_ids, torch.Tensor):
            env_ids_tensor = env_ids.to(device=self.device, dtype=torch.long)
        else:
            env_ids_tensor = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)

        extras = self.episode_extras(env_ids_tensor)

        # Reset episodic sums for the completed environments
        if env_ids_tensor is None:
            self._episode_sums_buf.zero_()
        elif env_ids_tensor.numel():
            self._episode_sums_buf[:, :, env_ids_tensor] = 0.0

        # Reset stateful reward terms
        for instance in self._terms.instances.values():
            instance.on_episode_start(env_ids=env_ids_tensor)

        return extras

    def episode_extras(self, env_ids: torch.Tensor | None) -> dict[str, dict[str, torch.Tensor]]:
        """Return the episodic sums :meth:`reset` reports for ``env_ids``, without resetting them.

        ``None`` reports every environment as finished; an empty tensor reports none.
        """
        # Per-term entries are row views of these stacked [scaled/raw, term, env] tensors.
        rew_all = self._episode_sums_buf / self.env.max_episode_length_s
        rew_episode = rew_all if env_ids is None else rew_all[:, :, env_ids]
        extras: dict[str, dict[str, torch.Tensor]] = {
            "episode": {},
            "episode_all": {},
            "raw_episode": {},
            "raw_episode_all": {},
        }
        for i, term_name in enumerate(self._terms.cfgs):
            extras["episode_all"][f"rew_{term_name}"] = rew_all[0, i]
            extras["episode"][f"rew_{term_name}"] = rew_episode[0, i]
            extras["raw_episode_all"][f"raw_rew_{term_name}"] = rew_all[1, i]
            extras["raw_episode"][f"raw_rew_{term_name}"] = rew_episode[1, i]
        return extras

    def get_term(self, name: str) -> Any:
        """Get reward term function or instance by name.

        Parameters
        ----------
        name : str
            Name of the reward term.

        Returns
        -------
        Any
            Reward term function or instance.

        Raises
        ------
        KeyError
            If the term name is not found.
        """
        if name not in self._terms.callables:
            raise KeyError(f"Reward term '{name}' not found")
        return self._terms.callables[name]

    def iter_terms(self) -> ItemsView[str, RewardTermBase]:
        """Iterate over ``(name, instance)`` for the class terms."""
        return self._terms.instances.items()

    def get_term_cfg(self, name: str) -> RewardTermCfg:
        """Get reward term configuration by name.

        Parameters
        ----------
        name : str
            Name of the reward term.

        Returns
        -------
        RewardTermCfg
            Configuration for the specified reward term.

        Raises
        ------
        KeyError
            If the term name is not found.
        """
        if name not in self._terms.cfgs:
            raise KeyError(f"Reward term '{name}' not found")
        return self._terms.cfgs[name]

    def set_term_cfg(self, name: str, cfg: RewardTermCfg) -> None:
        """Set reward term configuration by name.

        Parameters
        ----------
        name : str
            Name of the reward term.
        cfg : RewardTermCfg
            New configuration for the term.

        Raises
        ------
        KeyError
            If the term name is not found.
        """
        if name not in self._terms.cfgs:
            raise KeyError(f"Reward term '{name}' not found")
        self._terms.cfgs[name] = cfg

    def __str__(self) -> str:
        """String representation of reward manager."""
        msg = f"<RewardManager> contains {len(self._terms.cfgs)} active terms.\n"
        msg += "Terms:\n"
        for name, cfg in self._terms.cfgs.items():
            msg += f"  - {name}: weight={cfg.weight}\n"
        return msg
