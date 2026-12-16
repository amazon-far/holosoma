"""Small collective helpers for multi-GPU training.

A failure on one rank must reach every rank, or the others wait in their next collective until the process-group
timeout. ``raise_collective_error`` turns a rank-local exception into an error raised on all ranks.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator

import torch
import torch.distributed as dist


def is_distributed() -> bool:
    return bool(dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1)


def rank() -> int:
    return dist.get_rank() if is_distributed() else 0


def world_size() -> int:
    return dist.get_world_size() if is_distributed() else 1


def mean_across_ranks(tensor: torch.Tensor) -> torch.Tensor:
    """``tensor`` averaged over the ranks in place (an ``all_reduce`` sum divided by the world size)."""
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    tensor /= world_size()
    return tensor


def raise_collective_error(error: Exception | None, device: str | torch.device, operation: str) -> None:
    """Raise on every rank if ``error`` is set on any rank; a no-op when all ranks succeeded."""
    if not is_distributed():
        if error is not None:
            raise error
        return
    succeeded = torch.tensor(error is None, dtype=torch.int32, device=device)
    dist.all_reduce(succeeded, op=dist.ReduceOp.MIN)
    if bool(succeeded.item()):
        return
    detail = None if error is None else f"{type(error).__name__}: {error}"[:2000]
    details: list[str | None] = [None] * dist.get_world_size()
    dist.all_gather_object(details, detail)
    failures = "; ".join(f"rank {index}: {text}" for index, text in enumerate(details) if text is not None)
    collective = RuntimeError(f"{operation} failed on at least one rank" + (f"; {failures}" if failures else ""))
    if error is not None:
        raise collective from error
    raise collective


@contextlib.contextmanager
def collective_errors(device: str | torch.device, operation: str) -> Iterator[None]:
    """Run the block on every rank, then raise on every rank if it raised on any (``raise_collective_error``)."""
    error: Exception | None = None
    try:
        yield
    except Exception as caught:
        error = caught
    raise_collective_error(error, device, operation)


def require_identical(values: list[int], device: str | torch.device, what: str) -> None:
    """Raise on every rank unless all ranks hold the same integers."""
    if not is_distributed():
        return
    local = torch.tensor(values, dtype=torch.int64, device=device)
    low = local.clone()
    high = local.clone()
    dist.all_reduce(low, op=dist.ReduceOp.MIN)
    dist.all_reduce(high, op=dist.ReduceOp.MAX)
    if not torch.equal(low, high):
        raise RuntimeError(f"{what} differs across ranks: local={values}, min={low.tolist()}, max={high.tolist()}")


__all__ = [
    "collective_errors",
    "is_distributed",
    "mean_across_ranks",
    "raise_collective_error",
    "rank",
    "require_identical",
    "world_size",
]
