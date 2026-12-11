from __future__ import annotations

from collections.abc import Mapping

import torch


class TensorAverageMeter:
    def __init__(self) -> None:
        self.tensors: list[torch.Tensor] = []

    def add(self, x: torch.Tensor) -> None:
        if len(x.shape) == 0:
            x = x.unsqueeze(0)
        self.tensors.append(x)

    def mean(self) -> torch.Tensor | int:
        if len(self.tensors) == 0:
            return 0
        cat = torch.cat(self.tensors, dim=0)
        if cat.numel() == 0:
            return 0
        return cat.mean()

    def clear(self) -> None:
        self.tensors = []

    def mean_and_clear(self) -> torch.Tensor | int:
        mean = self.mean()
        self.clear()
        return mean


class TensorAverageMeterDict:
    def __init__(self) -> None:
        self.data: dict[str, TensorAverageMeter] = {}

    def add(self, data_dict: Mapping[str, torch.Tensor]) -> None:
        for k, v in data_dict.items():
            # Not a defaultdict: its lambda factory can't be pickled for DDP.
            if k not in self.data:
                self.data[k] = TensorAverageMeter()
            self.data[k].add(v)

    def mean(self) -> dict[str, torch.Tensor | int]:
        return {k: v.mean() for k, v in self.data.items()}

    def clear(self) -> None:
        self.data = {}

    def mean_and_clear(self) -> dict[str, torch.Tensor | int]:
        mean = self.mean()
        self.clear()
        return mean
