"""Fake rclpy, message modules and threads for driving the ROS2 egress plugins without a ROS install."""

from __future__ import annotations

import sys
import threading
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

from holosoma.hooks import Phase


class Time:
    def __init__(self, *, sec: int = 0, nanosec: int = 0) -> None:
        self.sec = sec
        self.nanosec = nanosec


class FakePublisher:
    """Captures every published message instead of sending it on DDS."""

    def __init__(self, msg_type: type, topic: str, qos: Any) -> None:
        self.msg_type = msg_type
        self.topic = topic
        self.qos = qos
        self.published: list[Any] = []

    def publish(self, msg: Any) -> None:
        self.published.append(msg)


class FakeNode:
    """Stand-in for an rclpy Node: records publishers, never touches DDS."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.publishers: list[FakePublisher] = []
        self.destroy_count = 0

    def create_publisher(self, msg_type: type, topic: str, qos: Any) -> FakePublisher:
        publisher = FakePublisher(msg_type, topic, qos)
        self.publishers.append(publisher)
        return publisher

    def destroy_node(self) -> None:
        self.destroy_count += 1


class NoopExecutor:
    instances: list[NoopExecutor] = []

    def __init__(self, *, context: Any = None) -> None:
        self.node: Any = None
        self.shutdown_count = 0
        self.instances.append(self)

    def add_node(self, node: Any) -> None:
        self.node = node

    def spin_once(self, timeout_sec: float | None = None) -> None:
        pass

    def shutdown(self, timeout_sec: float | None = None) -> bool:
        self.shutdown_count += 1
        return True

    def remove_node(self, node: Any) -> None:
        assert node is self.node
        self.node = None


class NoopThread:
    instances: list[NoopThread] = []

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.alive = False
        self.join_count = 0
        self.instances.append(self)

    def start(self) -> None:
        self.alive = True

    def is_alive(self) -> bool:
        return self.alive

    def join(self, timeout: float | None = None) -> None:
        self.join_count += 1
        self.alive = False


class _QoSProfile:
    def __init__(self, *, reliability: str, history: str, depth: int, durability: str | None = None) -> None:
        self.reliability = reliability
        self.history = history
        self.depth = depth
        self.durability = durability


def _module(name: str, **members: Any) -> ModuleType:
    module = ModuleType(name)
    for key, value in members.items():
        setattr(module, key, value)
    return module


def fake_ros2_runtime(simulator: Any) -> Any:
    """Stand in for get_ros2_runtime: memoise per simulator and register the context's close hook."""
    runtime = getattr(simulator, "_fake_runtime", None)
    if runtime is None:
        runtime = type("_Runtime", (), {"start": lambda _self: object()})()
        runtime.close_hook = simulator.hooks.add(Phase.CLOSE, lambda: None, name="ros2.runtime.close")
        simulator._fake_runtime = runtime
    return runtime


def install_fake_ros2(monkeypatch: pytest.MonkeyPatch, plugin_module: ModuleType, **msg_types: type) -> dict[str, Any]:
    """Install fake ROS modules in ``sys.modules`` and patch ``plugin_module.get_ros2_runtime``.

    ``msg_types`` become the members of ``sensor_msgs.msg``. Returns a holder whose ``"node"`` is
    the last node constructed and ``"node_count"`` the number constructed.
    """
    holder: dict[str, Any] = {}
    NoopExecutor.instances.clear()
    NoopThread.instances.clear()

    def _node_factory(*args: Any, **kwargs: Any) -> FakeNode:
        node = FakeNode(*args, **kwargs)
        holder["node"] = node
        holder["node_count"] = holder.get("node_count", 0) + 1
        return node

    rclpy = _module("rclpy", ok=lambda: True, init=lambda: None)
    rclpy.node = _module("rclpy.node", Node=_node_factory)  # type: ignore[attr-defined]
    rclpy.executors = _module("rclpy.executors", SingleThreadedExecutor=NoopExecutor)  # type: ignore[attr-defined]
    rclpy.qos = _module(  # type: ignore[attr-defined]
        "rclpy.qos",
        DurabilityPolicy=SimpleNamespace(TRANSIENT_LOCAL="transient_local"),
        HistoryPolicy=SimpleNamespace(KEEP_LAST="keep_last"),
        ReliabilityPolicy=SimpleNamespace(RELIABLE="reliable", BEST_EFFORT="best_effort"),
        QoSProfile=_QoSProfile,
    )
    sensor_msgs = _module("sensor_msgs")
    sensor_msgs.msg = _module("sensor_msgs.msg", **msg_types)  # type: ignore[attr-defined]
    builtin_interfaces = _module("builtin_interfaces")
    builtin_interfaces.msg = _module("builtin_interfaces.msg", Time=Time)  # type: ignore[attr-defined]
    for package in (rclpy, sensor_msgs, builtin_interfaces):
        monkeypatch.setitem(sys.modules, package.__name__, package)
        for member in vars(package).values():
            if isinstance(member, ModuleType):
                monkeypatch.setitem(sys.modules, member.__name__, member)
    monkeypatch.setattr(threading, "Thread", NoopThread)
    monkeypatch.setattr(plugin_module, "get_ros2_runtime", fake_ros2_runtime)
    return holder
