"""Unit tests for the latency tracking implementation."""

from types import SimpleNamespace

import pytest

from holosoma_inference.utils import latency
from holosoma_inference.utils.latency import LatencyTracker


def test_cycles_report_total_latency_and_fps(monkeypatch):
    ticks = iter([1.0, 1.004, 1.010, 1.016, 1.020, 1.026])
    monkeypatch.setattr(latency, "time", SimpleNamespace(perf_counter=lambda: next(ticks)))
    tracker = LatencyTracker()
    for _ in range(3):
        tracker.start_cycle()
        cycle = tracker.end_cycle()
    assert cycle["total"] == pytest.approx(6.0)
    assert tracker.get_fps() == pytest.approx(100.0)
    assert tracker.get_stats_str() == "total: 5.333±1.155ms"
