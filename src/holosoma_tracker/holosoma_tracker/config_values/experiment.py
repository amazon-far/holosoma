"""Experiment presets of the Holosoma trackers (the package README has the full commands).

- ``holosoma-local``: the Holosoma tracking recipe (``recipe.py``) with the PPO learner, on IsaacSim; e.g. 64 GPUs
  with ``--training.num_envs=262144`` (the total over all GPUs); it runs 40,000 iterations.
- ``holosoma-local-base``: the recipe without its three low-posture parts (``recipe.as_base_recipe``).
- ``holosoma-local-fastsac``: the same tracker, environment and 2267-D interface with the FastSAC learner
  (``holosoma_tracker.agents.fast_sac``) and its 512 environments per GPU.
- ``holosoma-global``: the global tracker (world-frame tracking from the dense reference or from two, three or five
  key points) on the Model 15 plant with the explicit-torque PD drive; e.g. 32 GPUs with
  ``--training.num_envs=65536``, 35,000 iterations.
- ``holosoma-global-superodom``: the second training stage of Holosoma-Global (``global_superodom.py``): it warm-starts
  from an ``exp:holosoma-global`` checkpoint that ``holosoma-tracker-expand-pose-validity`` gave the pose-validity
  input, and trains the same recipe against an onboard odometry.
"""

from __future__ import annotations

from dataclasses import replace

from holosoma.config_types.experiment import TrainingConfig
from holosoma_tracker.config_values import algo
from holosoma_tracker.config_values.global_recipe import (
    holosoma_global_action,
    holosoma_global_command,
    holosoma_global_isaacsim,
    holosoma_global_observation,
    holosoma_global_randomization,
    holosoma_global_reward,
    holosoma_global_termination,
    holosoma_global_terrain,
)
from holosoma_tracker.config_values.global_superodom import (
    holosoma_global_superodom_observation,
    holosoma_global_superodom_ppo,
    holosoma_global_superodom_randomization,
    holosoma_global_superodom_reward,
)
from holosoma_tracker.config_values.recipe import as_base_recipe, tracking_experiment
from holosoma_tracker.config_values.robot import g1_29dof_model15

holosoma_local = tracking_experiment("holosoma_local", algo.holosoma_local_ppo)

holosoma_local_base = as_base_recipe(holosoma_local, "holosoma_local_base")

holosoma_local_fastsac = tracking_experiment("holosoma_local_fastsac", algo.holosoma_local_fast_sac, num_envs=512)

# Holosoma-Global keeps the recipe's curriculum; everything listed here replaces the recipe's.
holosoma_global = replace(
    holosoma_local,
    env_class="holosoma.envs.policy_task.PolicyTask",
    robot=g1_29dof_model15,
    terrain=holosoma_global_terrain,
    training=TrainingConfig(project="holosoma-tracker", name="holosoma_global", num_envs=4096, dr_seed_per_rank=True),
    algo=algo.holosoma_global_ppo,
    simulator=holosoma_global_isaacsim,
    observation=holosoma_global_observation,
    action=holosoma_global_action,
    termination=holosoma_global_termination,
    randomization=holosoma_global_randomization,
    command=holosoma_global_command,
    reward=holosoma_global_reward,
    nightly=None,
)

holosoma_global_superodom = replace(
    holosoma_global,
    training=replace(holosoma_global.training, name="holosoma_global_superodom"),
    algo=holosoma_global_superodom_ppo,
    observation=holosoma_global_superodom_observation,
    randomization=holosoma_global_superodom_randomization,
    reward=holosoma_global_superodom_reward,
)


__all__ = [
    "holosoma_global",
    "holosoma_global_superodom",
    "holosoma_local",
    "holosoma_local_base",
    "holosoma_local_fastsac",
]
