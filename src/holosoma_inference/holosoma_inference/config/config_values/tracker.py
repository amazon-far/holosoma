"""Holosoma motion tracker presets (Holosoma-Local and Holosoma-Global) for holosoma_inference."""

from __future__ import annotations

from dataclasses import replace

from holosoma_inference.config.config_types.inference import InferenceConfig
from holosoma_inference.config.config_types.observation import ObservationConfig
from holosoma_inference.config.config_types.tracker import TrackerTaskConfig
from holosoma_inference.config.config_values.inference import INFERENCE_REGISTRY, g1_29dof_wbt
from holosoma_inference.config.config_values.observation import OBSERVATION_REGISTRY
from holosoma_inference.config.config_values.task import TASK_REGISTRY

# The Holosoma trackers read their actor layout from the checkpoint's tracker contract. The empty
# actor_obs and actor_targets groups select the metadata-driven (host-reference) WBT policy.
holosoma_tracker = ObservationConfig(
    obs_dict={"actor_obs": [], "actor_targets": []}, obs_dims={}, obs_scales={}, history_length_dict={}
)

# Holosoma-Local motion tracker: the init command ramps to the clip's first pose over 20 s with the stiff
# startup gains, as the trackers are deployed.
holosoma_local = TrackerTaskConfig(
    model_path="",  # Must be provided by user
    ref_motion_path="",  # Must be provided by user
    rl_rate=50,
    policy_action_scale=1.0,
    use_phase=False,
    domain_id=0,
    interface="lo",
    velocity_input="keyboard",
    state_input="keyboard",
    joystick_type="xbox",
    joystick_device=0,
    init_ramp_steps=1000,
    init_ramp_gains="stiff",
)

# Holosoma-Global: the same control flow, with a world root pose from motion capture. Its trackers were trained with
# zero-filled observation history.
holosoma_global = replace(holosoma_local, root_source="mocap", wbt_history_initialization="zero_pad")

# Gains, joint order and the observation layout come from the checkpoint's tracker contract; the reference clip is
# task.ref_motion_path. The robot (with its stiff startup pose and gains) and the safety secondary are the WBT preset's.
g1_29dof_holosoma_local = InferenceConfig(
    robot=g1_29dof_wbt.robot,
    observation=holosoma_tracker,
    task=holosoma_local,
    secondary=g1_29dof_wbt.secondary,
)

# Holosoma-Global motion tracker: Holosoma-Local's preset with a world root-pose source (task.root_source).
g1_29dof_holosoma_global = InferenceConfig(
    robot=g1_29dof_wbt.robot,
    observation=holosoma_tracker,
    task=holosoma_global,
    secondary=g1_29dof_wbt.secondary,
)

OBSERVATION_REGISTRY.add("holosoma-tracker", holosoma_tracker)
TASK_REGISTRY.add("holosoma-local", holosoma_local)
TASK_REGISTRY.add("holosoma-global", holosoma_global)
INFERENCE_REGISTRY.add("g1-29dof-holosoma-local", g1_29dof_holosoma_local)
INFERENCE_REGISTRY.add("g1-29dof-holosoma-global", g1_29dof_holosoma_global)
