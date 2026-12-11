"""In-process stand-in for ``multiprocessing.shared_memory`` used by the depth tests."""

from __future__ import annotations

from multiprocessing import shared_memory

import pytest


class FakeSharedMemory:
    """Blocks live in ``blocks``; creating an existing name replaces it, as a restarted producer does."""

    blocks: dict[str, bytearray] = {}

    def __init__(self, *, name: str, create: bool = False, size: int = 0) -> None:
        if create:
            self.blocks[name] = bytearray(size)
        elif name not in self.blocks:
            raise FileNotFoundError(name)
        self.name = name
        self.buf = self.blocks[name]
        self.size = len(self.buf)

    def close(self) -> None:
        pass

    def unlink(self) -> None:
        if self.name not in self.blocks:
            raise FileNotFoundError(self.name)
        del self.blocks[self.name]


@pytest.fixture(autouse=True)
def fake_shared_memory(monkeypatch: pytest.MonkeyPatch):
    """Route ``shared_memory.SharedMemory`` to :class:`FakeSharedMemory` with no blocks; autouse where imported."""
    FakeSharedMemory.blocks.clear()
    monkeypatch.setattr(shared_memory, "SharedMemory", FakeSharedMemory)
    yield
    FakeSharedMemory.blocks.clear()
