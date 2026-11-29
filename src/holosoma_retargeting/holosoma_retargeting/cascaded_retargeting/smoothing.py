"""Causal One-Euro smoothing of retargeted joint trajectories.

Per-frame IK leaves a low-amplitude tremor on the joints (acceleration sign flips on about 30% of (frame, joint)
samples) that the speed and acceleration gates do not see. The One-Euro filter (Casiez, Roussel and Vogel, CHI 2012) is
a first-order low-pass whose cutoff rises with the signal's speed: it removes the tremor on slow joints and does not lag
real fast motion. It is causal; frame 0 passes through unchanged.
"""

from __future__ import annotations

import math

import numpy as np

from holosoma_retargeting.cascaded_retargeting.bvh import Array


def _alpha(cutoff_hz: Array | float, dt: float) -> Array | float:
    tau = 1.0 / (2.0 * math.pi * cutoff_hz)
    return 1.0 / (1.0 + tau / dt)


def one_euro_filter(signal: Array, *, fps: float, mincutoff_hz: float, beta: float, dcutoff_hz: float = 1.0) -> Array:
    """Filter each column of a ``(T, D)`` trajectory."""
    values = np.asarray(signal, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError("one_euro_filter expects a (T, D) array")
    if values.shape[0] <= 1:
        return values.copy()
    dt = 1.0 / float(fps)
    alpha_derivative = _alpha(dcutoff_hz, dt)
    out = np.empty_like(values)
    out[0] = values[0]
    previous = values[0].copy()
    previous_derivative = np.zeros(values.shape[1], dtype=np.float64)
    for frame in range(1, values.shape[0]):
        derivative = (values[frame] - previous) * fps
        derivative = alpha_derivative * derivative + (1.0 - alpha_derivative) * previous_derivative
        alpha = _alpha(mincutoff_hz + beta * np.abs(derivative), dt)
        filtered = alpha * values[frame] + (1.0 - alpha) * previous
        out[frame] = filtered
        previous = filtered
        previous_derivative = derivative
    return out
