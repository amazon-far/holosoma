"""Base classes for curriculum terms."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch

    from holosoma.config_types.curriculum import CurriculumTermCfg
    from holosoma.managers.curriculum.manager import CurriculumManager


class CurriculumTermBase(ABC):
    """Base class for stateful curriculum terms.

    Curriculum terms can maintain state across episodes and adapt based on
    training progress (e.g., episode lengths, success rates). This could involve:
    - Scaling reward term weights over time
    - Adjusting environment parameters
    - Modifying observation/action ranges
    - Any adaptive curriculum logic

    Each curriculum term manages its own state and lifecycle hooks.
    """

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        own = vars(cls).keys()
        legacy = sorted({"reset", "step"} & own)
        if legacy and not {"on_episode_end", "update"} & own:
            raise TypeError(
                f"{cls.__name__} implements {' and '.join(legacy)}: curriculum terms implement "
                "on_episode_end(env_ids, lengths), called when episodes end, and update(), called once per frame."
            )

    def __init__(self, cfg: CurriculumTermCfg, env: Any):
        """Initialize curriculum term.

        Parameters
        ----------
        cfg : CurriculumTermCfg
            Configuration for this curriculum term
        env : Any
            Environment instance (typically BaseTask or subclass)
        """
        self.cfg = cfg
        self.env = env
        self.manager: CurriculumManager | None = None

    @abstractmethod
    def setup(self) -> None:
        """Setup hook called once during environment initialization.

        Override this to perform one-time setup operations like:
        - Initializing state variables
        - Storing initial environment parameters
        - Configuring adaptive schedules
        """

    @abstractmethod
    def on_episode_end(self, env_ids: torch.Tensor, lengths: torch.Tensor) -> None:
        """Called when episodes end, before their environments reset.

        Parameters
        ----------
        env_ids : torch.Tensor
            Environments whose episodes ended; never empty.
        lengths : torch.Tensor
            Length of each ended episode, in control frames.
        """

    @abstractmethod
    def update(self) -> None:
        """Called once per control frame, after the frame's resets and before metrics are collected."""

    def state_dict(self) -> dict[str, Any]:
        """Return state to persist in checkpoints; empty for stateless terms.

        Values should be CPU tensors or Python scalars so checkpoints load on any device. In multi-GPU
        training this is broadcast from rank 0 every iteration, so it should hold only state shared
        across ranks.
        """
        return {}

    def load_state_dict(self, state: dict[str, Any]) -> None:  # noqa: B027 - stateless terms have nothing to restore.
        """Restore state returned by :meth:`state_dict`."""

    def after_checkpoint_load(self) -> None:  # noqa: B027 - most terms need nothing here.
        """Called once after this term's state is restored from a checkpoint (not on multi-GPU sync)."""
