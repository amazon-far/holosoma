"""Keyed sampling for domain randomization (DR).

Every DR term, on every backend, draws through :class:`TermSampler`, parsing its config range value
into a :class:`DistributionSpec` (defined in :mod:`holosoma.config_types.distribution`, re-exported
here). :func:`quantiles` fills a fixed set of buckets for backends that cap the number of unique
materials (PhysX).

A draw is a hash of its coordinates with no carried state, so the same seed gives the same value
for the same coordinate regardless of which other terms exist, their order, ``num_envs``, or which
env subset is resetting.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import cast

import numpy as np
import numpy.typing as npt
import torch

# Re-exported so a term imports the spec and the sampler from one place.
from holosoma.config_types.distribution import (
    DistributionLike,
    DistributionSpec,
)

# Phi(x) = 0.5 * (1 + erf(x / sqrt(2))); Phi^{-1}(p) = sqrt(2) * erfinv(2p - 1).
_INV_SQRT2 = 1.0 / math.sqrt(2.0)
_SQRT2 = math.sqrt(2.0)
# Keep the inverse-CDF argument off the ±1 singularities of erfinv (which map to ±inf).
_P_EPS = 1e-7


def _inverse_cdf(u: torch.Tensor, spec: DistributionSpec) -> torch.Tensor:
    """Map uniforms ``u`` in [0, 1] to values of ``spec`` via its inverse CDF.

    Shared by :meth:`TermSampler.draw` and :func:`quantiles`, so a continuous draw and the bucket fill
    agree in distribution.
    """
    if spec.kind == "uniform":
        lo, hi = float(spec.low), float(spec.high)  # type: ignore[arg-type]
        return lo + (hi - lo) * u

    if spec.kind == "log_uniform":
        lo, hi = float(spec.low), float(spec.high)  # type: ignore[arg-type]
        log_lo, log_hi = math.log(lo), math.log(hi)
        return torch.exp(log_lo + (log_hi - log_lo) * u)

    # gaussian — truncated to whichever bounds are present (none / low-only / high-only / both).
    mean, std = spec.resolved_mean_std()
    bound_lo: float | None = float(spec.low) if spec.low is not None else None
    bound_hi: float | None = float(spec.high) if spec.high is not None else None

    if std == 0.0:
        # Degenerate: a point mass at ``mean``, clamped into whatever bounds exist.
        return torch.clamp(
            u * 0.0 + mean,
            min=bound_lo if bound_lo is not None else -math.inf,
            max=bound_hi if bound_hi is not None else math.inf,
        )

    if bound_lo is not None and bound_hi is not None and bound_lo == bound_hi:
        return torch.full_like(u, bound_lo)

    # Map u into the CDF sub-interval [Phi(a), Phi(b)], then invert. A missing bound contributes the
    # open end of the unit interval (Phi(-inf)=0 / Phi(+inf)=1), so this one path covers the
    # un-truncated draw (no bounds -> [0, 1]), a one-sided truncation, and a two-sided one. Phi bounds
    # are scalars computed as Python floats (Phi(x)=0.5*(1+erf(x/sqrt2))) — no per-draw tensor alloc.
    cdf_a = 0.5 * (1.0 + math.erf((bound_lo - mean) / std * _INV_SQRT2)) if bound_lo is not None else 0.0
    cdf_b = 0.5 * (1.0 + math.erf((bound_hi - mean) / std * _INV_SQRT2)) if bound_hi is not None else 1.0
    p = cdf_a + u * (cdf_b - cdf_a)
    p = torch.clamp(p, min=_P_EPS, max=1.0 - _P_EPS)
    x = mean + std * _SQRT2 * torch.erfinv(2.0 * p - 1.0)
    # Guard against any residual numerical drift past the present bound(s).
    return torch.clamp(
        x,
        min=bound_lo if bound_lo is not None else -math.inf,
        max=bound_hi if bound_hi is not None else math.inf,
    )


def quantiles(
    spec: DistributionSpec,
    n: int,
    device: str | torch.device,
    *,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Return ``n`` stratified quantile values of ``spec``, sorted (inverse CDF at ``p = (i+0.5)/n``).

    Selecting over these values with replacement reproduces ``spec`` as an ``n``-atom staircase: the
    bucket fill for backends that cap the number of unique materials. The result is deterministic and
    sorted; the caller shuffles it, normally with :meth:`TermSampler.permute`, so channels are not
    rank-aligned::

        table = quantiles(DistributionSpec(low=0.5, high=1.5), n=64, device="cpu")
        shuffled = table[sampler.permute(64, (0,))]
        picks = sampler.draw_int(0, 63, env_ids=env_ids, coords=(shape_ids[None, :],))  # [E, n_shapes]
        per_shape_friction = shuffled[picks]
    """
    i = torch.arange(n, device=device, dtype=dtype)
    u = (i + 0.5) / n  # midpoint grid in (0, 1), strictly interior
    return _inverse_cdf(u, spec)


# Counter-based keyed draws: each value is a SplitMix64 fold of its coordinates, so adding, removing or
# reordering terms, or resetting a subset of envs, never perturbs unrelated draws.

_SPLITMIX_IV = np.uint64(0x243F6A8885A308D3)  # nonzero init so all-zero coordinates don't hash to 0
_SPLITMIX_M1 = np.uint64(0xBF58476D1CE4E5B9)
_SPLITMIX_M2 = np.uint64(0x94D049BB133111EB)
_S30, _S27, _S31, _S11 = (np.uint64(s) for s in (30, 27, 31, 11))


def _term_id(name: str) -> int:
    """Stable 63-bit integer id for a term name (process-independent, unlike builtin ``hash``)."""
    return int.from_bytes(hashlib.blake2b(name.encode(), digest_size=8).digest(), "little") >> 1


def keyed_uniform(*coords: int | npt.NDArray[np.int64] | torch.Tensor) -> torch.Tensor:
    """Hash integer ``coords`` to uniforms in ``[0, 1)`` — vectorized, stateless, value = f(coords).

    Each coord is a scalar or an int64 array; NumPy broadcasting sets the output shape, so a per-env
    loop and a single vectorized call produce bit-identical values. Folds the coords through the
    SplitMix64 finalizer (a strong-avalanche bijection on 2^64) and takes the top 53 bits as an exact
    double in ``[0, 1)``.

    The hash stays CPU/numpy: uint64 wraparound is exact and platform-independent, whereas torch
    int64 ``>>`` is arithmetic (not logical), so the SplitMix shifts would need explicit masking.
    """
    arrays: list[npt.NDArray[np.uint64]] = [np.asarray(c).astype(np.int64).astype(np.uint64) for c in coords]
    shape = np.broadcast_shapes(*(a.shape for a in arrays)) if arrays else ()
    with np.errstate(over="ignore"):  # uint64 wraparound is the intended modular arithmetic
        h = np.broadcast_to(_SPLITMIX_IV, shape).copy()
        for a in arrays:
            z = h ^ a
            z = (z ^ (z >> _S30)) * _SPLITMIX_M1
            z = (z ^ (z >> _S27)) * _SPLITMIX_M2
            h = z ^ (z >> _S31)
        u = (h >> _S11).astype(np.float64) * (2.0**-53)
    return torch.as_tensor(np.ascontiguousarray(u), dtype=torch.float64).reshape(u.shape)


# Stage tags folded into the key so a term registered at two lifecycle stages can't collide.
STAGE_SETUP, STAGE_RESET, STAGE_STEP = 0, 1, 2

# Domain tag folded into permute() keys so a permutation can never alias a draw() of the same fold
# arity (draw folds (env, episode) where permute would fold (coord, index) — same-position small
# ints would otherwise hash identically).
_PERMUTE_TAG = _term_id("__permute__")


@dataclass(frozen=True)
class TermSampler:
    """Keyed sampler bound by the randomization manager to one term's seed, name, stage and episode counter.

    Draws are reproducible per (term, env, episode) and independent of other terms. The term supplies
    ``env_ids`` and optional ``coords``: each ``int`` coord is a stream tag that decorrelates draws and
    adds no dimension; each tensor coord adds a dimension and keys on its values, so a per-entity draw
    is reproducible by id, not position.

    Coordinate shaping
    ------------------
    Output axis 0 is the env axis (length ``len(env_ids)``). Give a tensor coord a leading size-1 env axis:

    ======================================  ==================================================  ============
    intent                                  ``coords=``                                         output shape
    ======================================  ==================================================  ============
    one value per env                       ``()``                                              ``[E]``
    two decorrelated per-env quantities     ``(0,)`` and ``(1,)`` in two calls                  ``[E]`` each
    one value per (env, entity)             ``(ids[None, :],)``                                 ``[E, N]``
    per (env, entity) on stream k           ``(k, ids[None, :])``                               ``[E, N]``
    a per-(env, i, j) matrix / geom-pair    ``(rows[None, :, None], cols[None, None, :])``      ``[E, I, J]``
    ======================================  ==================================================  ============

    The same id keyed as an ``int``, a 1-element tensor, or one cell of a larger tensor draws the same
    value, so a per-actor loop and one vectorized draw agree bit for bit.

    A term's coordinate scheme (which int means which quantity) is fixed once shipped: renumbering it
    changes the draws and breaks reproducibility against existing runs.

    Examples
    --------
    >>> sampler = TermSampler.bind(base_seed=42, term_name="randomize_friction", stage=STAGE_RESET)
    >>> env_ids = torch.arange(4)
    >>> sampler.draw([0.5, 1.5], env_ids=env_ids).shape
    torch.Size([4])
    >>> body_ids = torch.tensor([3, 7, 9])
    >>> sampler.draw([0.9, 1.1], env_ids=env_ids, coords=(body_ids[None, :],)).shape
    torch.Size([4, 3])
    """

    base_seed: int
    term_id: int
    stage: int
    episode: torch.Tensor | None  # per-env episode counter (CPU long), or None at startup (sentinel 0)

    @classmethod
    def bind(
        cls,
        base_seed: int | None,
        term_name: str,
        stage: int,
        episode_count: torch.Tensor | None = None,
    ) -> TermSampler:
        """Bind a sampler to one term invocation. ``episode_count`` is the env's per-env reset counter.

        Raises ``ValueError`` if ``base_seed`` is None.
        """
        if base_seed is None:
            raise ValueError(
                "TermSampler requires a base_seed (the run's DR seed); there is no unseeded/global-RNG "
                "fallback. Set the training seed (env.dr_base_seed). A seedless DR run is not reproducible."
            )
        ep = None if episode_count is None else episode_count.to(device="cpu", dtype=torch.long)
        return cls(base_seed=base_seed, term_id=_term_id(term_name), stage=stage, episode=ep)

    @staticmethod
    def _coord_array(c: int | Sequence[int] | npt.NDArray[np.int64] | torch.Tensor) -> npt.NDArray[np.int64]:
        """One caller coordinate as a CPU int64 numpy array (a Python int -> 0-d; a tensor -> its shape)."""
        if isinstance(c, torch.Tensor):
            return cast("npt.NDArray[np.int64]", c.detach().to(device="cpu", dtype=torch.long).numpy())
        return np.asarray(c, dtype=np.int64)

    def _uniforms(
        self,
        env_ids: torch.Tensor,
        coords: Sequence[int | Sequence[int] | npt.NDArray[np.int64] | torch.Tensor] = (),
    ) -> torch.Tensor:
        """Keyed float32 uniforms for this term, ``env_ids`` and ``coords``.

        ``env_ids`` and the per-env episode counter are zipped (row k keys on
        ``(env_ids[k], episode[env_ids[k]])``) into output axis 0, so a reset subset draws the same
        values as a full draw. Shapes follow the class "Coordinate shaping" table.
        """
        env_np = env_ids.to(device="cpu", dtype=torch.long).numpy()
        if self.episode is None:
            ep_np = np.zeros_like(env_np)  # startup sentinel: no episode counter yet
        else:
            ep = self.episode.numpy()
            if env_np.size and int(env_np.max()) >= ep.shape[0]:
                raise IndexError(
                    f"episode counter has length {ep.shape[0]} but env_ids reference index "
                    f"{int(env_np.max())}; the per-env episode tensor must cover every drawn env id "
                    "(env and episode are zipped into one dimension and must be the same population)."
                )
            ep_np = ep[env_np]  # gather per env-id: row k -> (env_ids[k], episode[env_ids[k]])
        coord_arrays = [self._coord_array(c) for c in coords]
        # env/episode sit on axis 0; pad with trailing singletons so their E aligns there against each
        # tensor coord's leading (size-1) env axis. Scalar-int coords (rank 0) add nothing -> stays [E].
        pad = max(0, max((a.ndim for a in coord_arrays), default=0) - 1)
        env_shape = (env_np.shape[0],) + (1,) * pad
        env_k = env_np.reshape(env_shape)
        ep_k = ep_np.reshape(env_shape)
        u = keyed_uniform(self.base_seed, self.term_id, self.stage, env_k, ep_k, *coord_arrays)
        return u.to(torch.float32)

    def draw(
        self,
        spec: DistributionLike,
        *,
        env_ids: torch.Tensor,
        coords: Sequence[int | Sequence[int] | npt.NDArray[np.int64] | torch.Tensor] = (),
        device: str | torch.device = "cpu",
    ) -> torch.Tensor:
        """Draw continuous values for one config range value.

        Parameters
        ----------
        spec : a :data:`DistributionLike` — a ``[lo, hi]`` pair (uniform), a ``{kind, low, high, mean,
            std}`` dict, or a :class:`DistributionSpec`.
        env_ids : 1-D long tensor of envs to draw for; becomes output axis 0.
        coords : extra coordinates (ints = streams, tensors = dimensions); see "Coordinate shaping".
        device : device of the returned tensor. The hash always runs on CPU.

        Returns
        -------
        torch.Tensor : float32, shape ``[E, *coord_dims]``.
        """
        parsed = DistributionSpec.parse(spec)
        u = self._uniforms(env_ids, coords).to(device)
        return _inverse_cdf(u, parsed)

    def draw_int(
        self,
        low: int,
        high: int,
        *,
        env_ids: torch.Tensor,
        coords: Sequence[int | Sequence[int] | npt.NDArray[np.int64] | torch.Tensor] = (),
    ) -> torch.Tensor:
        """Keyed integers in ``[low, high]`` inclusive, each equiprobable; same coord shaping as :meth:`draw`.

        Returns a long tensor of shape ``[E, *coord_dims]``. Raises ``ValueError`` if ``high < low``.
        """
        span = high - low + 1
        if span <= 0:
            raise ValueError(f"draw_int requires high >= low, got [{low}, {high}].")
        u = self._uniforms(env_ids, coords)
        return low + (u * span).floor().clamp(max=span - 1).to(torch.long)

    def permute(
        self, n: int, coords: Sequence[int | Sequence[int] | npt.NDArray[np.int64] | torch.Tensor] = ()
    ) -> torch.Tensor:
        """Return a keyed permutation of ``range(n)`` as a ``[n]`` long tensor.

        Reproducible per (term, stage, ``coords``). Takes no ``env_ids``: it shuffles a table shared by
        every env, such as the :func:`quantiles` buckets. Use a distinct int coord per channel so
        channel shuffles are independent.
        """
        coord_arrays = [self._coord_array(c) for c in coords]
        u = keyed_uniform(
            self.base_seed, self.term_id, self.stage, _PERMUTE_TAG, *coord_arrays, np.arange(n, dtype=np.int64)
        )
        return torch.argsort(u)
