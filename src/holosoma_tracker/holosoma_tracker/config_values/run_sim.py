"""Simulator preset of the trackers' bridged sim2sim (holosoma/run_sim.py).

``mujoco_tracker_sim2sim`` (``simulator:mujoco-tracker-sim2sim``) is run_sim's MuJoCo preset with a lighter SDK bridge.
The tracker ticks at its wall-clock rate and plays one reference frame per tick, so the simulation must keep real
time. Exchanging the SDK state on every 2 kHz physics step, and publishing odometry the tracker does not read, is
what slows it down. Here the state is exchanged every 4th physics step (500 Hz); the PD torques of the received
command are still applied on every step, and no odometry is published.
"""

from __future__ import annotations

from dataclasses import replace

from holosoma.config_values.run_sim import mujoco

mujoco_tracker_sim2sim = replace(
    mujoco,
    config=replace(mujoco.config, bridge=replace(mujoco.config.bridge, transport_decimation=4, publish_odom=False)),
)

__all__ = ["mujoco_tracker_sim2sim"]
