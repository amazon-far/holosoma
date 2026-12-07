"""Co-simulation bases: the head's plugin, which owns its bridge, and the peer's handler.

Neither assumes what the peer is; a peer need not be a Holosoma simulator.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

import torch

from holosoma.cosim.bridge import HeadBridge, Snapshot
from holosoma.cosim.cuda import BufferSpec, FieldSpec, allocate_shared, shared_state_allocator
from holosoma.cosim.launch import ENDPOINT, PEER_EXIT_TIMEOUT_S, PeerLaunch, PeerProcess, private_endpoint
from holosoma.hooks import Phase

if TYPE_CHECKING:
    from holosoma.config_types.plugin import CosimPluginConfig
    from holosoma.envs.base_task.base_task import BaseTask
    from holosoma.hooks import HookHandle, HookRegistry


class HeadPlugin:
    """Share ``task``'s simulator state with a peer through a :class:`HeadBridge` and close it with the task.

    Subclasses choose the fields the peer writes, the handshake the peer checks, and the hooks that
    publish. Installs the shared cache allocator, so it must be built before anything reads simulator state
    (the task builds plugins before its managers); construction blocks until the peer accepts. With a ``peer``
    launch file, starts the peer first and stops it when the bridge closes.
    """

    name = "cosim"

    def __init__(self, cfg: CosimPluginConfig, task: BaseTask) -> None:
        simulator = task.simulator
        if torch.device(simulator.sim_device).type != "cuda":
            raise ValueError("Co-simulation shares state through CUDA IPC; run the head on a CUDA device")
        slot = simulator.hooks.installing_slot
        if slot is None:
            raise RuntimeError("Co-simulation plugins are constructed by the task, which names their slot")
        launch = PeerLaunch.load(cfg.peer) if cfg.peer else None
        endpoint = cfg.endpoint
        if not endpoint:
            if launch is None or ENDPOINT not in launch.command:
                raise ValueError(
                    "Set the co-simulation endpoint with --plugin.<key>.endpoint, or a peer launch file whose "
                    f"command takes {ENDPOINT} with --plugin.<key>.peer"
                )
            endpoint = private_endpoint(slot)
        self.simulator = simulator
        self.peer = None if launch is None else PeerProcess(launch, endpoint)
        try:
            self.bridge = HeadBridge(
                simulator,
                shared_state_allocator(simulator),
                endpoint=endpoint,
                writes=self.writes(),
                handshake=self.handshake(),
                peer_alive=None if self.peer is None else self.peer.alive,
            )
        except BaseException:
            if self.peer is not None:
                self.peer.stop(timeout_s=0)
            raise
        self._hooks = list(self.install(simulator.hooks))
        simulator.hooks.add(Phase.CLOSE, self.close, name=f"{self.name}.close")

    def writes(self) -> list[str]:
        """Names of the simulator's fields the peer writes: they serve the peer's memory, read in place after each
        exchange (outputs), or flush into the simulation at its next mutation (writable fields)."""
        return []

    def handshake(self) -> dict[str, Any]:
        """JSON sent to the peer when it connects; the peer checks it (``PeerHandler.accept``) before mapping state."""
        return {}

    def install(self, hooks: HookRegistry) -> Iterable[HookHandle]:
        """Register the hooks that publish; they are removed on close."""
        return ()

    def close(self) -> None:
        if self.bridge.closed:
            return
        for hook in self._hooks:
            hook.remove()
        try:
            self.bridge.close()
        finally:
            if self.peer is not None:
                # A failed bridge never told the peer to close, so it is not waited for.
                self.peer.stop(timeout_s=0 if self.bridge.failed else PEER_EXIT_TIMEOUT_S)


class PeerHandler:
    """A peer's side of the exchange: choose the head fields to read, and write the ones the head names.

    Each export is filled from its :meth:`write_source`: a tensor is moved onto the export, so writes to it
    land there; a callable is copied into the export after every :meth:`step`. Subclasses override :meth:`accept`,
    :meth:`reads`, :meth:`write_source` and :meth:`step`, and :meth:`link` and :meth:`unlink` to read the
    head's state through tensors of their own.
    """

    def __init__(self, device: str) -> None:
        self.device = device
        self.allocations: dict[str, Any] = {}
        self._exports: list[tuple[torch.Tensor, Callable[[], torch.Tensor]]] = []

    def open(
        self, fields: Sequence[BufferSpec], writes: Sequence[FieldSpec], handshake: Mapping[str, Any]
    ) -> tuple[str, ...]:
        """Accept the head and allocate one export per written field; return the shared ``fields`` to read."""
        import warp as wp

        self.accept(handshake)
        reads = self.reads({spec.name: spec for spec in fields})
        sources = [(spec, self.write_source(spec)) for spec in writes]
        for spec, source in sources:
            allocation = allocate_shared(spec.shape, spec.dtype, self.device)
            self.allocations[spec.name] = allocation
            export = wp.to_torch(allocation)
            if not isinstance(source, torch.Tensor):
                self._exports.append((export, source))
                continue
            if (source.shape, source.dtype, source.device) != (export.shape, export.dtype, export.device):
                raise ValueError(
                    f"Export source for {spec.name!r} is {source.dtype} {tuple(source.shape)} on "
                    f"{source.device}, the field is {export.dtype} {tuple(export.shape)} on {export.device}"
                )
            with torch.inference_mode(False):
                source.set_(export)
        return reads

    def process(self, snapshot: Snapshot, state: Mapping[str, torch.Tensor]) -> None:
        """Run :meth:`step`, then copy each export from its source."""
        self.step(snapshot, state)
        for export, source in self._exports:
            export.copy_(source())

    def accept(self, handshake: Mapping[str, Any]) -> None:
        """Check the head's ``handshake`` JSON; raise to refuse it."""

    def reads(self, fields: Mapping[str, BufferSpec]) -> tuple[str, ...]:
        """Names of the head's shared ``fields`` to map and receive each exchange."""
        return ()

    def link(self, imports: Mapping[str, torch.Tensor]) -> Mapping[str, torch.Tensor]:
        """Link tensors of the handler's own onto the mapped head fields ``imports``; they then serve as ``state``."""
        return {}

    def unlink(self) -> None:
        """Move what :meth:`link` linked off the mapping; called before the mapping is released."""

    def write_source(self, field: FieldSpec) -> torch.Tensor | Callable[[], torch.Tensor]:
        """Return what fills the export for the written head field ``field``; raise if it cannot be answered.

        A tensor shaped like the field is moved onto the export (``set_``), so whoever writes it writes the
        export and it keeps that memory; a callable returns the tensor to copy into the export after each step.
        """
        raise ValueError(f"Peer has no export for the head's field {field.name!r}")

    def step(self, snapshot: Snapshot, state: Mapping[str, torch.Tensor]) -> None:
        """Process the head's read-only ``state`` for ``snapshot``; it is valid only during the call."""

    @staticmethod
    def matching_fields(
        fields: Mapping[str, BufferSpec], wanted: Mapping[str, tuple[tuple[int, ...], str]]
    ) -> tuple[str, ...]:
        """The ``wanted`` fields, by name to ``(shape, dtype)``, that ``fields`` has; raise if one differs."""
        for name, (shape, dtype) in wanted.items():
            if name in fields and (fields[name].shape, fields[name].dtype) != (tuple(shape), dtype):
                spec = fields[name]
                raise ValueError(
                    f"State field {name!r} differs between simulators: "
                    f"head {spec.dtype} {spec.shape}, peer {dtype} {tuple(shape)}"
                )
        return tuple(name for name in fields if name in wanted)
