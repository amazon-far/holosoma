"""Holosoma-Local actor and critic networks.

The actor reads the 2267-D local tracker observation: a 9-frame, 50 Hz proprioceptive history (term-major, oldest frame
first) followed by the target group. The target group starts with the 320-D reference block: the reference joint
positions, joint velocities and anchor orientation (rotation 6D) at 0, 0.04, ..., 0.16 s ahead (five frames at 25 Hz).
The remaining 1110 target values are reserved inputs that the full-body tracker does not read.

An encoder maps the packed reference block (``pack_reference``) to a 64-D latent, bounded by a smooth tanh transform.
A decoder maps the latent and five history frames (t-8, t-4, t-2, t-1, t) to joint position actions. A kinematic
decoder reconstructs the packed reference block from the latent; its error is an auxiliary training loss.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn

NUM_DOFS = 29
PROPRIO_TERM_DIMS = (3, 3, NUM_DOFS, NUM_DOFS, NUM_DOFS)
"""Per-frame widths of the history terms, in concatenation order: projected gravity, base angular velocity, joint
positions, joint velocities, last actions."""
PROPRIO_FRAME_DIM = sum(PROPRIO_TERM_DIMS)
HISTORY_FRAMES_IN = 9
HISTORY_FRAME_OFFSETS = (0, 4, 6, 7, 8)
"""Buffered frames the decoder reads, oldest first. The newest frames are consecutive at 50 Hz, so an oscillation at
the 25 Hz Nyquist rate of the 25 Hz reference stays observable."""
PROPRIO_IN_DIM = PROPRIO_FRAME_DIM * HISTORY_FRAMES_IN
PROPRIO_DIM = PROPRIO_FRAME_DIM * len(HISTORY_FRAME_OFFSETS)
NUM_FUTURE_FRAMES = 5
TARGET_FRAME_DIM = 2 * NUM_DOFS + 6
REFERENCE_DIM = NUM_FUTURE_FRAMES * TARGET_FRAME_DIM
RESERVED_TARGET_DIM = 1110
TARGET_DIM = REFERENCE_DIM + RESERVED_TARGET_DIM
OBS_DIM = PROPRIO_IN_DIM + TARGET_DIM
NUM_TOKENS = 2
TOKEN_DIM = 32
LATENT_DIM = NUM_TOKENS * TOKEN_DIM
RECONSTRUCTION_LOSS_SCALE = 0.01


def build_mlp(in_dim: int, hidden: Sequence[int], out_dim: int, activation: str) -> nn.Sequential:
    """Linear layers with ``activation`` between them; no activation after the output layer."""
    act_cls = getattr(nn, activation)
    layers: list[nn.Module] = []
    previous = in_dim
    for width in hidden:
        layers.extend((nn.Linear(previous, width), act_cls()))
        previous = width
    layers.append(nn.Linear(previous, out_dim))
    return nn.Sequential(*layers)


def history_columns(frame_offsets: Sequence[int]) -> list[int]:
    """Columns of ``frame_offsets`` in the term-major history, kept term-major: all frames of term 0, then term 1."""
    columns: list[int] = []
    column0 = 0
    for term_dim in PROPRIO_TERM_DIMS:
        for frame in frame_offsets:
            start = column0 + frame * term_dim
            columns.extend(range(start, start + term_dim))
        column0 += term_dim * HISTORY_FRAMES_IN
    return columns


def pack_reference(reference: torch.Tensor) -> torch.Tensor:
    """The reference block ``[joint pos x5, joint vel x5, orientation x5]`` as the networks read it: five rows, row
    ``k`` holding values ``58k`` to ``58k + 57`` of the 290-D ``[joint pos x5, joint vel x5]`` command block followed by
    the orientation of future frame ``k``.

    A command row is not one frame's positions and velocities (row 0 holds the joint positions of frames 0 and 1); this
    packing is the input and reconstruction layout of the released checkpoints, so it must not change.
    """
    joint_pos, joint_vel, orientation = torch.split(
        reference, (NUM_DOFS * NUM_FUTURE_FRAMES, NUM_DOFS * NUM_FUTURE_FRAMES, 6 * NUM_FUTURE_FRAMES), dim=-1
    )
    command = torch.cat((joint_pos, joint_vel), dim=-1).reshape(-1, NUM_FUTURE_FRAMES, 2 * NUM_DOFS)
    frames = torch.cat((command, orientation.reshape(-1, NUM_FUTURE_FRAMES, 6)), dim=-1)
    return frames.reshape(-1, REFERENCE_DIM)


class BoundedLatent(nn.Module):
    """Smooth bound on each latent value: a shifted tanh scaled to a 32-level grid, without rounding to it."""

    def __init__(self, token_dim: int = TOKEN_DIM, levels: int = 32) -> None:
        super().__init__()
        if levels < 2:
            raise ValueError("BoundedLatent needs at least two levels")
        levels_tensor = torch.full((token_dim,), float(levels))
        half_l = (levels_tensor - 1) * (1 + 1e-3) / 2
        offset = torch.where(levels_tensor.remainder(2) == 0, 0.5, 0.0)
        self.token_dim = token_dim
        self.register_buffer("_half_l", half_l, persistent=False)
        self.register_buffer("_offset", offset, persistent=False)
        self.register_buffer("_shift", torch.atanh(offset / half_l), persistent=False)
        self.register_buffer("_half_width", levels_tensor.floor_divide(2), persistent=False)

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        half_l = self._half_l.to(dtype=latent.dtype)
        offset = self._offset.to(dtype=latent.dtype)
        shift = self._shift.to(dtype=latent.dtype)
        half_width = self._half_width.to(dtype=latent.dtype)
        return (torch.tanh(latent + shift) * half_l - offset) / half_width


class HolosomaLocalActor(nn.Module):
    """Holosoma-Local actor: MLP reference encoder, bounded 64-D latent, MLP action decoder.

    ``encoders["g1"]`` is the reference encoder, ``decoder_mlp`` the action decoder and ``kinematic_decoder_mlp`` the
    reconstruction head (the parameter names of released checkpoints).
    """

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        *,
        encoder_hidden: Sequence[int] = (2048, 1024, 512, 512),
        decoder_hidden: Sequence[int] = (2048, 2048, 1024, 1024, 512, 512),
        kinematic_decoder_hidden: Sequence[int] = (2048, 1024, 512, 512),
        activation: str = "SiLU",
    ) -> None:
        super().__init__()
        if obs_dim != OBS_DIM:
            raise ValueError(f"{type(self).__name__} expects the {OBS_DIM}-D local tracker observation, got {obs_dim}")
        self.action_dim = action_dim
        self.encoders = self._build_encoders(encoder_hidden, activation)
        self.bottleneck = BoundedLatent()
        self.decoder_mlp = build_mlp(LATENT_DIM + PROPRIO_DIM, decoder_hidden, action_dim, activation)
        self.kinematic_decoder_mlp = build_mlp(LATENT_DIM, kinematic_decoder_hidden, REFERENCE_DIM, activation)
        self.register_buffer(
            "_proprio_columns", torch.tensor(history_columns(HISTORY_FRAME_OFFSETS), dtype=torch.long), persistent=False
        )

    def _build_encoders(self, encoder_hidden: Sequence[int], activation: str) -> nn.ModuleDict:
        return nn.ModuleDict({"g1": build_mlp(REFERENCE_DIM, encoder_hidden, LATENT_DIM, activation)})

    def encode(self, reference: torch.Tensor) -> torch.Tensor:
        """The 64-D latent before the bound, shaped ``(batch, NUM_TOKENS, TOKEN_DIM)``, from the packed reference."""
        return self.encoders["g1"](reference).view(-1, NUM_TOKENS, TOKEN_DIM)

    def forward_with_aux(self, obs: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Actions and the auxiliary losses of one batch."""
        return self._forward(obs, with_aux=True)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        actions, _ = self._forward(obs, with_aux=False)
        return actions

    def _forward(self, obs: torch.Tensor, *, with_aux: bool) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if not torch.jit.is_tracing() and obs.shape[-1] != OBS_DIM:
            raise ValueError(f"expected a {OBS_DIM}-D observation, got {obs.shape[-1]}")
        leading_shape = obs.shape[:-1]
        flat_obs = obs.reshape(-1, OBS_DIM)
        proprio_in, targets = torch.split(flat_obs, (PROPRIO_IN_DIM, TARGET_DIM), dim=-1)
        proprio = torch.index_select(proprio_in, -1, self._proprio_columns)
        reference = pack_reference(targets[..., :REFERENCE_DIM])
        tokens = self.bottleneck(self.encode(reference)).flatten(start_dim=1)
        actions = self.decoder_mlp(torch.cat((tokens, proprio), dim=-1)).reshape(*leading_shape, self.action_dim)
        aux: dict[str, torch.Tensor] = {}
        if with_aux:
            reconstruction = self.kinematic_decoder_mlp(tokens)
            aux["reconstruction"] = RECONSTRUCTION_LOSS_SCALE * nn.functional.mse_loss(reconstruction, reference)
        return actions, aux


class HolosomaLocalCritic(nn.Module):
    """MLP value function on the privileged critic observation."""

    def __init__(
        self,
        obs_dim: int,
        *,
        hidden: Sequence[int] = (2048, 2048, 1024, 1024, 512, 512),
        activation: str = "SiLU",
    ) -> None:
        super().__init__()
        self.mlp = build_mlp(obs_dim, hidden, 1, activation)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        output: torch.Tensor = self.mlp(obs)
        return output


__all__ = [
    "HISTORY_FRAME_OFFSETS",
    "NUM_FUTURE_FRAMES",
    "OBS_DIM",
    "PROPRIO_DIM",
    "PROPRIO_FRAME_DIM",
    "PROPRIO_IN_DIM",
    "RECONSTRUCTION_LOSS_SCALE",
    "REFERENCE_DIM",
    "RESERVED_TARGET_DIM",
    "TARGET_DIM",
    "BoundedLatent",
    "HolosomaLocalActor",
    "HolosomaLocalCritic",
    "build_mlp",
    "history_columns",
    "pack_reference",
]
