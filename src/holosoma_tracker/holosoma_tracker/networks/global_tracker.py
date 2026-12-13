"""Holosoma-Global actor and critic networks.

The actor is a bidirectional transformer over one token sequence that mixes the robot's recent
proprioception with the reference motion it has to follow:

    [ h(t-8) h(t-6) h(t-4) h(t-2) h(t) | d(t) d(t+2) d(t+4) d(t+6) d(t+8) | s ]

- ``h`` are proprioception frames, sub-sampled to 25 Hz from the observation history.
- ``d`` are dense reference frames (joint positions, joint velocities, root-position residual
  and root orientation) over a 0.2 s horizon.
- ``s`` is one token holding sparse key-point targets.

A two-way mode one-hot at the end of the observation selects which targets drive the policy:
dense mode (``[1, 0]``) zeroes the sparse token, sparse mode (``[1, 1]``) zeroes the dense tokens.
Zeroed tokens keep their type embedding, so the sequence shape is fixed and the network exports
cleanly to ONNX. The action is read from the current proprioception token ``h(t)``.

During PPO updates the actor also returns two auxiliary losses (``forward_with_aux``, the protocol of
``holosoma_tracker.agents.modules.TrackerActor``): a reconstruction of the dense target from the pooled driving tokens,
and, on sparse rows, an alignment of the sparse embedding to the mean dense-frame embedding.

The critic is a plain MLP over the privileged critic observation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import torch
from torch import nn
from torch.distributions import Normal

from holosoma.agents.modules.teacher_policies import build_mlp
from holosoma_tracker.agents.config import TransformerConfig
from holosoma_tracker.agents.modules import TrackerActor


@dataclass(frozen=True)
class HolosomaGlobalObservationLayout:
    """Flat actor-observation layout consumed by ``HolosomaGlobalActor``.

    The flat observation is ``[proprio history | dense targets | sparse targets | mode select]``.
    The proprioception group stores ``history_frames_in`` frames per term, term-major and oldest
    first; the actor gathers every ``history_stride``-th frame.
    """

    proprio_term_dims: tuple[int, ...] = (3, 3, 29, 29, 29, 3)
    """Per-frame width of each proprioception term, in observation order."""

    history_frames_in: int = 9
    """Frames stored per proprioception term."""

    history_stride: int = 2
    """Stride used to sub-sample the proprioception history."""

    num_dofs: int = 29
    """Robot degrees of freedom (dense joint targets)."""

    num_target_frames: int = 5
    """Reference frames in the dense target window."""

    sparse_dim: int = 300
    """Width of the sparse key-point target block."""

    mode_select_dim: int = 2
    """Width of the dense/sparse mode one-hot."""

    pose_validity_dim: int = 0
    """1 to append a pose-validity flag (1 = the world-pose inputs are trusted) after the mode one-hot."""

    @property
    def proprio_frame_dim(self) -> int:
        return sum(self.proprio_term_dims)

    @property
    def proprio_dim(self) -> int:
        return self.proprio_frame_dim * self.history_frames_in

    @property
    def history_frames(self) -> int:
        return len(range(0, self.history_frames_in, self.history_stride))

    @property
    def dense_frame_dim(self) -> int:
        # joint positions + joint velocities + root-position residual (3) + root rotation (6D)
        return 2 * self.num_dofs + 3 + 6

    @property
    def dense_dim(self) -> int:
        return self.dense_frame_dim * self.num_target_frames

    @property
    def obs_dim(self) -> int:
        return self.proprio_dim + self.dense_dim + self.sparse_dim + self.mode_select_dim + self.pose_validity_dim

    def history_columns(self) -> list[int]:
        """Flat indices of the sub-sampled history, frame-major: ``(frame, term, feature)``."""
        columns: list[int] = []
        for frame in range(0, self.history_frames_in, self.history_stride):
            term_start = 0
            for term_dim in self.proprio_term_dims:
                start = term_start + frame * term_dim
                columns.extend(range(start, start + term_dim))
                term_start += term_dim * self.history_frames_in
        return columns

    def dense_columns(self) -> list[int]:
        """Flat indices regrouping ``[jp x T | jv x T | root_pos x T | root_rot x T]`` per frame."""
        frames, dofs = self.num_target_frames, self.num_dofs
        jp0, jv0 = 0, dofs * frames
        rp0 = 2 * dofs * frames
        ro0 = rp0 + 3 * frames
        columns: list[int] = []
        for frame in range(frames):
            columns.extend(range(jp0 + frame * dofs, jp0 + (frame + 1) * dofs))
            columns.extend(range(jv0 + frame * dofs, jv0 + (frame + 1) * dofs))
            columns.extend(range(rp0 + frame * 3, rp0 + (frame + 1) * 3))
            columns.extend(range(ro0 + frame * 6, ro0 + (frame + 1) * 6))
        return columns


def _init_transformer_weights(module: nn.Module) -> None:
    if isinstance(module, nn.Linear):
        nn.init.normal_(module.weight, mean=0.0, std=0.02)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.LayerNorm):
        nn.init.ones_(module.weight)
        nn.init.zeros_(module.bias)


class RoPESelfAttention(nn.Module):
    """Bidirectional multi-head self-attention with rotary position embeddings."""

    rope_cos: torch.Tensor
    rope_sin: torch.Tensor

    def __init__(self, d_model: int, n_heads: int, seq_len: int, rope_base: float = 10000.0) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model {d_model} is not divisible by n_heads {n_heads}")
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        if self.head_dim % 2 != 0:
            raise ValueError("head_dim must be even for rotary embeddings")
        self.scale = self.head_dim**-0.5
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)

        half = self.head_dim // 2
        inv_freq = 1.0 / (rope_base ** (torch.arange(0, half, dtype=torch.float32) / half))
        freqs = torch.outer(torch.arange(seq_len, dtype=torch.float32), inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        self.register_buffer("rope_cos", emb.cos(), persistent=False)
        self.register_buffer("rope_sin", emb.sin(), persistent=False)

    @staticmethod
    def _rotate_half(x: torch.Tensor) -> torch.Tensor:
        half = x.shape[-1] // 2
        return torch.cat([-x[..., half:], x[..., :half]], dim=-1)

    def _apply_rope(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.shape[-2]
        cos = self.rope_cos[:seq_len].to(x.dtype)
        sin = self.rope_sin[:seq_len].to(x.dtype)
        return x * cos + self._rotate_half(x) * sin

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, seq_len, _ = x.shape
        q, k, v = self.qkv(x).view(batch, seq_len, 3, self.n_heads, self.head_dim).unbind(dim=2)
        q = self._apply_rope(q.transpose(1, 2))
        k = self._apply_rope(k.transpose(1, 2))
        v = v.transpose(1, 2)
        if q.is_cuda and not torch.jit.is_tracing():
            out = nn.functional.scaled_dot_product_attention(q, k, v)
        else:
            # Explicit attention for CPU and ONNX export (SDPA does not decompose at low opsets).
            attn = torch.softmax((q @ k.transpose(-2, -1)) * self.scale, dim=-1)
            out = attn @ v
        return self.proj(out.transpose(1, 2).reshape(batch, seq_len, self.n_heads * self.head_dim))


class TransformerBlock(nn.Module):
    """Pre-norm transformer block: ``x + attn(ln(x))`` then ``x + mlp(ln(x))``."""

    def __init__(self, d_model: int, n_heads: int, seq_len: int, mlp_ratio: int, activation: str) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = RoPESelfAttention(d_model, n_heads, seq_len)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp: nn.Sequential = nn.Sequential(
            nn.Linear(d_model, mlp_ratio * d_model),
            getattr(nn, activation)(),
            nn.Linear(mlp_ratio * d_model, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        return x + self.mlp(self.ln2(x))


class HolosomaGlobalActor(nn.Module):
    """Transformer actor of Holosoma-Global (module docstring)."""

    _history_columns: torch.Tensor
    _dense_columns: torch.Tensor

    RECONSTRUCTION_LOSS_SCALE = 0.01
    LATENT_LOSS_SCALE = 1.0

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        transformer: TransformerConfig,
        head_hidden_dims: list[int],
        activation: str = "SiLU",
    ) -> None:
        super().__init__()
        self.layout = HolosomaGlobalObservationLayout(pose_validity_dim=int(transformer.pose_validity_input))
        if obs_dim != self.layout.obs_dim:
            raise ValueError(f"{type(self).__name__} expects a {self.layout.obs_dim}-D observation, got {obs_dim}")
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        layout = self.layout
        d_model = transformer.d_model
        self.current_token = layout.history_frames - 1
        seq_len = layout.history_frames + layout.num_target_frames + 1

        history_columns = layout.history_columns()
        dense_columns = layout.dense_columns()
        if len(history_columns) != layout.history_frames * layout.proprio_frame_dim:
            raise ValueError("proprioception history gather does not match the layout")
        self.register_buffer("_history_columns", torch.tensor(history_columns, dtype=torch.long), persistent=False)
        self.register_buffer("_dense_columns", torch.tensor(dense_columns, dtype=torch.long), persistent=False)

        self.history_embed = nn.Linear(layout.proprio_frame_dim, d_model)
        self.dense_embed = nn.Linear(layout.dense_frame_dim, d_model)
        self.sparse_embed = nn.Linear(layout.sparse_dim, d_model)
        self.type_embed = nn.Parameter(torch.zeros(3, d_model))
        blocks = [
            TransformerBlock(d_model, transformer.n_heads, seq_len, transformer.mlp_ratio, activation)
            for _ in range(transformer.n_layers)
        ]
        self.blocks = nn.ModuleList(blocks)
        self.ln_f = nn.LayerNorm(d_model)
        self.action_head = build_mlp(d_model, list(head_hidden_dims), action_dim, activation)
        self.recon_head = build_mlp(d_model, list(transformer.recon_hidden_dims), layout.dense_dim, activation)

        for module in (
            self.history_embed,
            self.dense_embed,
            self.sparse_embed,
            self.blocks,
            self.ln_f,
            self.action_head,
            self.recon_head,
        ):
            module.apply(_init_transformer_weights)
        residual_scale = (2 * transformer.n_layers) ** -0.5
        action_out = cast("nn.Linear", self.action_head[-1])
        with torch.no_grad():
            for block in blocks:
                block.attn.proj.weight.mul_(residual_scale)
                cast("nn.Linear", block.mlp[-1]).weight.mul_(residual_scale)
            action_out.weight.mul_(0.01)
            action_out.bias.zero_()

        # The pose-validity flag: a zero-initialized embedding added to every token, so a network with the flag
        # starts output-identical to one without it.
        self.validity_embed: nn.Linear | None = None
        if layout.pose_validity_dim:
            self.validity_embed = nn.Linear(layout.pose_validity_dim, d_model)
            with torch.no_grad():
                self.validity_embed.weight.zero_()
                self.validity_embed.bias.zero_()

    def _split(self, obs: torch.Tensor) -> tuple[torch.Tensor, ...]:
        layout = self.layout
        proprio, dense_target, sparse_target, mode_select, validity = torch.split(
            obs,
            [layout.proprio_dim, layout.dense_dim, layout.sparse_dim, layout.mode_select_dim, layout.pose_validity_dim],
            dim=-1,
        )
        history = proprio.index_select(-1, self._history_columns).view(
            -1, layout.history_frames, layout.proprio_frame_dim
        )
        dense_frames = dense_target.index_select(-1, self._dense_columns).view(
            -1, layout.num_target_frames, layout.dense_frame_dim
        )
        sparse_drive = (mode_select[..., 1:2] > 0.5).to(obs.dtype)
        return history, dense_frames, sparse_target, dense_target, sparse_drive, validity

    def _run(
        self,
        history: torch.Tensor,
        dense_frames: torch.Tensor,
        sparse_target: torch.Tensor,
        sparse_drive: torch.Tensor,
        validity: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        dense_drive = 1.0 - sparse_drive
        dense_embedded = self.dense_embed(dense_frames)
        sparse_embedded = self.sparse_embed(sparse_target).unsqueeze(1)
        tokens = torch.cat(
            (
                self.history_embed(history) + self.type_embed[0],
                dense_embedded * dense_drive.unsqueeze(-1) + self.type_embed[1],
                sparse_embedded * sparse_drive.unsqueeze(-1) + self.type_embed[2],
            ),
            dim=1,
        )
        if self.validity_embed is not None:
            tokens = tokens + self.validity_embed(validity).unsqueeze(1)
        for block in self.blocks:
            tokens = block(tokens)
        tokens = self.ln_f(tokens)
        action = self.action_head(tokens[:, self.current_token, :])
        first_dense = self.layout.history_frames
        dense_pool = tokens[:, first_dense : first_dense + self.layout.num_target_frames, :].mean(dim=1)
        pooled = dense_pool * dense_drive + tokens[:, -1, :] * sparse_drive
        return action, self.recon_head(pooled), dense_embedded, sparse_embedded.squeeze(1)

    def _forward(self, obs: torch.Tensor, with_aux: bool) -> tuple[torch.Tensor, dict[str, torch.Tensor] | None]:
        if not torch.jit.is_tracing() and obs.shape[-1] != self.obs_dim:
            raise ValueError(f"expected a {self.obs_dim}-D observation, got {obs.shape[-1]}")
        leading_shape = obs.shape[:-1]
        history, dense_frames, sparse_target, dense_target, sparse_drive, validity = self._split(
            obs.reshape(-1, self.obs_dim)
        )
        use_bf16 = obs.is_cuda and not torch.jit.is_tracing()
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
            action, reconstruction, dense_embedded, sparse_embedded = self._run(
                history, dense_frames, sparse_target, sparse_drive, validity
            )
        aux_losses = None
        if with_aux:
            sparse_rows = sparse_drive.float().squeeze(-1)
            alignment = (sparse_embedded.float() - dense_embedded.float().mean(dim=1)).pow(2).mean(dim=-1)
            aux_losses = {
                "dense_recon": self.RECONSTRUCTION_LOSS_SCALE
                * nn.functional.mse_loss(reconstruction.float(), dense_target.float()),
                "dense_sparse_latent": self.LATENT_LOSS_SCALE
                * (alignment * sparse_rows).sum()
                / sparse_rows.sum().clamp(min=1.0),
            }
        return action.float().reshape(*leading_shape, self.action_dim), aux_losses

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self._forward(obs, with_aux=False)[0]

    def forward_with_aux(self, obs: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """The actions and the two auxiliary losses (module docstring)."""
        action, aux_losses = self._forward(obs, with_aux=True)
        return action, cast("dict[str, torch.Tensor]", aux_losses)


class HolosomaGlobalCritic(nn.Module):
    """MLP value function; runs in bf16 autocast on CUDA."""

    def __init__(self, obs_dim: int, hidden_dims: list[int], activation: str = "SiLU") -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.mlp = build_mlp(obs_dim, list(hidden_dims), 1, activation)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=obs.is_cuda):
            return self.mlp(obs)


class HolosomaGlobalPPOActor(TrackerActor):
    """``TrackerActor`` around ``HolosomaGlobalActor``, with the core policy's unbounded standard deviation."""

    def __init__(self, network: HolosomaGlobalActor, num_actions: int, *, init_noise_std: float) -> None:
        super().__init__(network, num_actions, init_noise_std=init_noise_std, min_noise_std=None, max_noise_std=None)

    def _distribution(self, mean: torch.Tensor) -> Normal:
        return Normal(mean, mean * 0.0 + self.std)


__all__ = ["HolosomaGlobalActor", "HolosomaGlobalCritic", "HolosomaGlobalObservationLayout", "HolosomaGlobalPPOActor"]
