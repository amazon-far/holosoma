"""Motion command base of the Holosoma trackers.

``TrackerMotionCommandBase`` is the core ``MotionCommand`` with what both tracker motion commands build on:

- motions load through ``TrackerMotionLoader`` / ``TrackerMultiMotionLoader`` (``_load_motion``, a subclass hook);
- resets draw a clip and a frame (``_sample_motion_frames``), from the two-layer per-clip sampler when
  ``adaptive_phase_per_motion`` is set; evaluation plays clip ``i % num_motions`` in environment ``i`` from its first
  frame; then the reference state is written (``_initialize_reset_states``);
- with the ``motion_ends_per_clip`` termination configured, a clip holds its last frame instead of resampling;
- on an episode's first frame the motion side of the relative body targets is anchored at the reference body;
- a running reference root height (``running_ref_root_height``), and per-frame caches of the reference gathers.
"""

from __future__ import annotations

import functools
from typing import Any

import torch

from holosoma.hooks import Phase
from holosoma.managers.command.terms.wbt import FAKE_BODY_NAME_ALIASES, AdaptiveTimestepsSampler, MotionCommand
from holosoma.simulator.shared.dof_limits import soft_limits
from holosoma.simulator.shared.object_registry import ObjectType
from holosoma.utils.name_tags import expand_name_spec
from holosoma.utils.rotations import quat_apply, quat_from_euler_xyz, quat_inverse, quat_mul, yaw_quat
from holosoma.utils.simulator_config import SimulatorType
from holosoma_tracker.command.config import TrackerMotionConfigBase
from holosoma_tracker.command.loader import TrackerMotionLoader, TrackerMultiMotionLoader
from holosoma_tracker.command.two_layer import TwoLayerAdaptiveSampler

_PER_CLIP_ENDS_MODULE = "holosoma_tracker.terms.termination"


class TrackerMotionCommandBase(MotionCommand):
    """The core motion command with the tracker resets, frame hold, anchor and caches (module docstring)."""

    motion_cfg: TrackerMotionConfigBase
    motion: TrackerMotionLoader | TrackerMultiMotionLoader
    running_ref_root_height: torch.Tensor
    refresh_targets_on_reset: bool = True
    """Refresh the relative body targets at the end of ``reset``; off for a task that refreshes them itself once the
    reset scene is in place."""

    def __init__(self, cfg: Any, env: Any) -> None:
        raw = cfg.params["motion_config"]
        if isinstance(raw, dict):
            raise TypeError(f"{type(self).__name__} needs a TrackerMotionConfigBase, got a dict")
        super().__init__(cfg, env)

    def setup(self) -> None:
        if self._env.robot_config.asset.fix_base_link:
            raise ValueError(
                "MotionCommand writes the robot root pose from the motion clip and requires a floating base "
                "(robot.asset.fix_base_link=False)"
            )
        self.num_envs = self._env.num_envs
        self.device = self._env.device

        robot_body_names = self._env.simulator.body_names
        physical_root = self._env.simulator.root_body_name
        if physical_root is None:
            raise ValueError("MotionCommand needs the physical articulation root in robot.body_names.")
        if self.motion_cfg.root_body is None:
            root_names = [physical_root]
        else:
            try:
                root_names = expand_name_spec(
                    [self.motion_cfg.root_body], self._env.robot_config.body_tags, robot_body_names, kind="body"
                )
            except (TypeError, ValueError) as exc:
                raise ValueError(f"MotionConfig.root_body={self.motion_cfg.root_body!r}: {exc}") from exc
        if root_names != [physical_root]:
            raise ValueError(
                f"MotionConfig.root_body={self.motion_cfg.root_body!r} must resolve to the physical root "
                f"{physical_root!r}; got {root_names}."
            )
        self.root_body_index = robot_body_names.index(physical_root)
        robot_body_names_alias = [FAKE_BODY_NAME_ALIASES.get(bn, bn) for bn in robot_body_names]

        robot_joint_names = self._env.simulator.dof_names

        # 1. load motion data
        self.motion = self._load_motion(robot_body_names_alias, robot_joint_names)

        # Store body and joint indexes for interpolation
        self._body_indexes_in_motion = self.motion._body_indexes
        self._joint_indexes_in_motion = self.motion._joint_indexes

        # Maybe prepend interpolated transition from default pose
        self._maybe_add_default_pose_transition(prepend=True)

        # Maybe append interpolated transition back to default pose
        self._maybe_add_default_pose_transition(prepend=False)

        # 2. get the indexes of the reference frame and the tracked links
        self.ref_body_index = robot_body_names.index(self.motion_cfg.body_name_ref[0])  # int
        self.tracked_body_indexes = self._get_index_of_a_in_b(
            self.motion_cfg.body_names_to_track, robot_body_names, self.device
        )
        # Same bodies, indexed into the loader's raw (motion-file) body axis.
        self._motion_tracked_body_indexes = self._body_indexes_in_motion[self.tracked_body_indexes]
        self._motion_ref_body_index = int(self._body_indexes_in_motion[self.ref_body_index])
        self._motion_root_body_index = int(self._body_indexes_in_motion[self.root_body_index])

        # 3. get the name of the object, or indices of the object
        if self.motion.has_object:
            # Derive the object name from the registered rigid object (object names vary
            # per scene, e.g. "box").
            rigid_object_names = self._env.simulator.object_registry.get_names_by_type(ObjectType.INDIVIDUAL)
            if not rigid_object_names:
                raise RuntimeError("Set 'has_object' to true, but loaded no rigid bodies in the scene.")
            self.object_name = rigid_object_names[0]

        # 4. get the adaptive timesteps sampler
        adaptive_motion_weighting = self.motion_cfg.adaptive_motion_weighting
        if adaptive_motion_weighting not in ("uniform", "failure"):
            raise ValueError(
                f"motion_cfg.adaptive_motion_weighting must be 'uniform' or 'failure', "
                f"got {adaptive_motion_weighting!r}"
            )
        adaptive_phase_per_motion = self.motion_cfg.adaptive_phase_per_motion
        if not self.motion_cfg.use_adaptive_timesteps_sampler and (
            adaptive_motion_weighting != "uniform"
            or adaptive_phase_per_motion
            or self.motion_cfg.failure_weighted_sampler
        ):
            raise ValueError("Adaptive motion options require use_adaptive_timesteps_sampler=True")
        if self.motion_cfg.failure_weighted_sampler and (
            not adaptive_phase_per_motion or adaptive_motion_weighting != "failure"
        ):
            raise ValueError(
                "failure_weighted_sampler=True requires adaptive_phase_per_motion=True "
                "and adaptive_motion_weighting='failure'"
            )
        if self.motion_cfg.failure_counts_monotonic and not self.motion_cfg.failure_weighted_sampler:
            raise ValueError("failure_counts_monotonic=True requires failure_weighted_sampler=True")
        if adaptive_motion_weighting == "failure" and not adaptive_phase_per_motion:
            raise ValueError("adaptive_motion_weighting='failure' requires adaptive_phase_per_motion=True")

        self.two_layer_sampler: TwoLayerAdaptiveSampler | None = None
        if self.motion_cfg.use_adaptive_timesteps_sampler:
            self.adaptive_timesteps_sampler = AdaptiveTimestepsSampler(
                self.motion.time_step_total, self.device, int(1 / (self._env.dt))
            )
            if adaptive_phase_per_motion:
                self.two_layer_sampler = TwoLayerAdaptiveSampler(
                    motion_start_idx=self.motion.motion_start_idx,
                    motion_end_idx=self.motion.motion_end_idx,
                    device=self.device,
                    env_fps=int(1 / (self._env.dt)),
                    adaptive_uniform_ratio=self.motion_cfg.adaptive_uniform_ratio,
                    failure_weighted=self.motion_cfg.failure_weighted_sampler,
                    failure_rate_max_over_mean=self.motion_cfg.failure_rate_max_over_mean,
                    failure_counts_monotonic=self.motion_cfg.failure_counts_monotonic,
                    motion_weighting=adaptive_motion_weighting,
                )

        # 5. metrics
        self.metrics: dict[str, torch.Tensor] = {}

        noise_scale = self.init_pose_cfg.overall_noise_scale
        self._root_pos_noise = torch.tensor(self.init_pose_cfg.root_pos, device=self.device) * noise_scale
        self._root_rot_noise_rpy = torch.tensor(self.init_pose_cfg.root_rot, device=self.device) * noise_scale
        self._root_vel_noise = torch.tensor(self.init_pose_cfg.root_lin_vel, device=self.device) * noise_scale
        self._root_ang_vel_noise_rpy = torch.tensor(self.init_pose_cfg.root_ang_vel, device=self.device) * noise_scale
        self._obj_pos_noise = torch.tensor([self.init_pose_cfg.object_pos], device=self.device) * noise_scale

        self.init_buffers()

        # 6. visualization markers for isaacsim
        if self._env.viewer and self._env.simulator.get_simulator_type() == SimulatorType.ISAACSIM:
            self._setup_visualization_markers_for_isaacsim()

        # The termination manager clears the flags of the environments it resets before this command resets them.
        self._ended_episode = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._terminated_at_episode_end = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        hooks = getattr(self._env, "hooks", None)
        if hooks is not None:
            hooks.add(Phase.EPISODE_END, self._record_episode_ends, name="tracker_motion_command.episode_end")

    def _record_episode_ends(self, env_ids: torch.Tensor) -> None:
        """Keep the termination flags of the environments whose episode ends, for the command reset that follows."""
        self._ended_episode[env_ids] = True
        self._terminated_at_episode_end[env_ids] = self._env.termination_manager.terminated[env_ids]

    def _terminated_at_reset(self, env_ids: torch.Tensor) -> torch.Tensor:
        """Whether each environment's last episode ended in a termination (``termination_manager.terminated`` as of
        the end of the episode, for the environments whose episode just ended)."""
        terminated = self._env.termination_manager.terminated[env_ids]
        ended = getattr(self, "_ended_episode", None)
        if ended is None:
            return terminated
        return torch.where(ended[env_ids], self._terminated_at_episode_end[env_ids], terminated)

    def _load_motion(
        self, robot_body_names: list[str], robot_joint_names: list[str]
    ) -> TrackerMotionLoader | TrackerMultiMotionLoader:
        """Load the configured motion file or directory. Subclasses that choose their own clips override this."""
        if not (self.motion_cfg.motion_file or self.motion_cfg.motion_dir):
            raise ValueError("Either motion_file or motion_dir must be set in MotionConfig")
        if self.motion_cfg.motion_dir:
            return TrackerMultiMotionLoader(
                self.motion_cfg.motion_dir,
                robot_body_names,
                robot_joint_names,
                device=self.device,
                recompute_velocities_from_positions=self.motion_cfg.recompute_velocities_from_positions,
                load_workers=self.motion_cfg.motion_load_workers,
            )
        return TrackerMotionLoader(
            self.motion_cfg.motion_file,
            robot_body_names,
            robot_joint_names,
            device=self.device,
            recompute_velocities_from_positions=self.motion_cfg.recompute_velocities_from_positions,
        )

    def reset(self, env_ids: torch.Tensor | None) -> None:
        """called per reset_idx, reset timesteps and robot/object poses."""
        env_ids = self._ensure_index_tensor(env_ids)
        if env_ids.numel() == 0:
            return

        # 0. Choose the motion and frame each environment restarts from.
        self._sample_motion_frames(env_ids)
        self._initialize_reset_states(env_ids)
        ended = getattr(self, "_ended_episode", None)
        if ended is not None:
            ended[env_ids] = False

    def _sample_motion_frames(self, env_ids: torch.Tensor) -> None:
        """Set ``motion_ids`` and ``time_steps`` of the resetting environments."""
        n = env_ids.numel()
        num_motions = self.motion.num_motions

        # 0. Sample the time steps (uniform, the global-frame adaptive sampler, or the two-layer per-motion sampler).
        two_layer_sampler = self.two_layer_sampler if self.motion_cfg.use_adaptive_timesteps_sampler else None

        if self.motion_cfg.use_adaptive_timesteps_sampler:
            if not self._env.is_evaluating:
                has_previous_episode = self._env._pending_episode_lengths[env_ids] > 0
                episode_failed = self._terminated_at_reset(env_ids) & has_previous_episode
            else:
                has_previous_episode = torch.zeros_like(env_ids, dtype=torch.bool)
                episode_failed = torch.zeros_like(env_ids, dtype=torch.bool)

            if two_layer_sampler is not None and torch.any(has_previous_episode):
                credit_env_ids = env_ids[has_previous_episode]
                reset_at_time_step = self.time_steps[credit_env_ids]
                reset_motion_ids = self.motion_ids[credit_env_ids]
                reset_local_t = (reset_at_time_step - self.motion.motion_start_idx[reset_motion_ids]).clamp(min=0)
                two_layer_sampler.update_episodes_and_failures(
                    reset_motion_ids,
                    reset_local_t,
                    episode_failed[has_previous_episode],
                )

            if torch.any(episode_failed):
                failed_at_time_step = self.time_steps[env_ids][episode_failed]
                self.adaptive_timesteps_sampler.update_current_bin_failed_count(failed_at_time_step)

            # Draw a motion and phase using the configured adaptive mode.
            adaptive_global_idx = None
            if two_layer_sampler is not None:
                sampled_motion_ids, phase = two_layer_sampler.sample(n)
                self.motion_ids[env_ids] = sampled_motion_ids
            else:
                # The whole-motion sampler bins the globally concatenated frame axis.
                # Keep the sampled phase attached to the clip that owns it.
                adaptive_global_idx = self.adaptive_timesteps_sampler.sample_global_time_steps(n)
                phase = None
        else:
            adaptive_global_idx = None
            phase = torch.rand(n, device=self.device)
            self.motion_ids[env_ids] = torch.randint(0, num_motions, (n,), device=self.device)

        if self._env.is_evaluating:
            adaptive_global_idx = None
            phase = torch.zeros(n, device=self.device)
            self.motion_ids[env_ids] = env_ids % num_motions

        if adaptive_global_idx is not None:
            # Map global frame index -> (motion_id, time_step). searchsorted on the
            # per-motion end indices yields the clip whose [start, end) contains it.
            motion_ids = torch.searchsorted(self.motion.motion_end_idx, adaptive_global_idx, right=True)
            motion_ids = motion_ids.clamp_(0, num_motions - 1)
            self.motion_ids[env_ids] = motion_ids
            start_idx = self.motion.motion_start_idx[motion_ids]
            end_idx = self.motion.motion_end_idx[motion_ids]
            self.time_steps[env_ids] = adaptive_global_idx.clamp(start_idx, end_idx - 1)
        else:
            assert phase is not None
            start_idx = self.motion.motion_start_idx[self.motion_ids[env_ids]]
            end_idx = self.motion.motion_end_idx[self.motion_ids[env_ids]]
            motion_len = end_idx - start_idx
            self.time_steps[env_ids] = start_idx + (phase * (motion_len - 1).float()).long()

        # Handle start_at_timestep_zero_prob (reset to start of assigned motion)
        prob = self.motion_cfg.start_at_timestep_zero_prob
        if prob >= 1.0:
            self.time_steps[env_ids] = start_idx
        elif prob > 0.0:
            subset = self.time_steps[env_ids]
            rand_vals = torch.rand_like(subset, dtype=torch.float32)
            subset = torch.where(rand_vals < prob, start_idx, subset)
            self.time_steps[env_ids] = subset

        # If the motion is at the last timestep, set it to the second last timestep;
        # Otherwise, update_tasks_callback will advance the timestep to the next timestep -> out of bounds error.
        already_last_timestep_mask = self.time_steps[env_ids] >= end_idx - 1
        safe_second_last = torch.maximum(end_idx - 2, start_idx)
        self.time_steps[env_ids] = torch.where(already_last_timestep_mask, safe_second_last, self.time_steps[env_ids])

    def _initialize_reset_states(self, env_ids: torch.Tensor) -> None:
        """Write the (noised) reference state at the sampled frames into the simulator."""
        # 1. Get the root/body poses from the motion data
        time_steps = self.time_steps[env_ids]
        root = self._motion_root_body_index
        root_pos = self.motion._body_pos_w[time_steps, root] + self._env.simulator.scene.env_origins[env_ids]
        root_rot = self.motion._body_quat_w[time_steps, root]
        root_lin_vel = self.motion._body_lin_vel_w[time_steps, root]
        root_ang_vel = self.motion._body_ang_vel_w[time_steps, root]

        # The running reference root height restarts at the reset frame's root height.
        if hasattr(self, "running_ref_root_height"):
            self.running_ref_root_height[env_ids] = self.motion._body_pos_w[time_steps, root, 2]

        dof_pos = self.motion._joint_pos[time_steps[:, None], self._joint_indexes_in_motion]
        dof_vel = self.motion._joint_vel[time_steps[:, None], self._joint_indexes_in_motion]

        # 2. Adding noise
        # 2.1 prepare the noise scale
        dof_pos_noise = self.init_pose_cfg.dof_pos * self.init_pose_cfg.overall_noise_scale  # float
        root_pos_noise = self._root_pos_noise  # (3,)
        root_rot_noise_rpy = self._root_rot_noise_rpy  # (3,)
        root_vel_noise = self._root_vel_noise  # (3,)
        root_ang_vel_noise_rpy = self._root_ang_vel_noise_rpy  # (3,)

        # 2.2 Adding noise to dof_pos, root_pos, root_vel, root_ang_vel, root_rot
        # 1.2.1 dof_pos
        target_dof_pos = (
            dof_pos + (torch.rand(dof_pos.shape, device=self.device) - 0.5) * 2 * dof_pos_noise
        )  # (num_envs, num_dofs)
        if self._soft_dof_pos_limits is None:
            self._soft_dof_pos_limits = soft_limits(
                self._env.simulator.get_dof_limits_properties()[0], self.init_pose_cfg.soft_dof_pos_limit
            )  # (num_dofs, 2)
        target_dof_pos = torch.clip(target_dof_pos, self._soft_dof_pos_limits[:, 0], self._soft_dof_pos_limits[:, 1])

        # 1.2.2 dof_vel no noise
        target_dof_vel = dof_vel

        # 1.2.3 root_pos
        target_root_pos = root_pos + (
            torch.rand(root_pos.shape, device=self.device) - 0.5
        ) * 2 * root_pos_noise.unsqueeze(0)  # (num_envs, 3)

        # 1.2.4 root_rot
        rand_sample_rpy = (torch.rand((len(env_ids), 3), device=self.device) - 0.5) * 2 * root_rot_noise_rpy
        orientations_delta = quat_from_euler_xyz(
            rand_sample_rpy[:, 0], rand_sample_rpy[:, 1], rand_sample_rpy[:, 2]
        )  # (num_envs, 4), xyzw
        target_root_rot = quat_mul(orientations_delta, root_rot, w_last=True)  # (num_envs, 4), xyzw

        # 1.2.5 root_lin_vel
        target_root_lin_vel = root_lin_vel + (
            torch.rand(root_lin_vel.shape, device=self.device) - 0.5
        ) * 2 * root_vel_noise.unsqueeze(0)  # (num_envs, 3)

        # 1.2.6 root_ang_vel
        target_root_ang_vel = root_ang_vel + (
            torch.rand(root_ang_vel.shape, device=self.device) - 0.5
        ) * 2 * root_ang_vel_noise_rpy.unsqueeze(0)  # (num_envs, 3)

        # 3. Set the robot states in simulator
        self._env.simulator.dof_pos[env_ids] = target_dof_pos
        self._env.simulator.dof_vel[env_ids] = target_dof_vel

        self._env.simulator.robot_root_states[env_ids, :3] = target_root_pos
        self._env.simulator.robot_root_states[env_ids, 3:7] = target_root_rot
        self._env.simulator.robot_root_states[env_ids, 7:10] = target_root_lin_vel
        self._env.simulator.robot_root_states[env_ids, 10:13] = target_root_ang_vel

        # 4. Set the object states in simulator
        if self.motion.has_object:
            obj_pos = self.motion._object_pos_w[time_steps] + self._env.simulator.scene.env_origins[env_ids]
            obj_ori = self.motion._object_quat_w[time_steps]
            obj_lin_vel = self.motion._object_lin_vel_w[time_steps]

            # 4.2 add noise to the object states
            obj_pos_noise = self._obj_pos_noise  # (1, 3)
            target_obj_pos = obj_pos + (torch.rand(obj_pos.shape, device=self.device) - 0.5) * 2 * obj_pos_noise

            object_states = torch.cat(
                [target_obj_pos, obj_ori, obj_lin_vel, torch.zeros_like(obj_lin_vel)], dim=-1
            )  # (num_envs, 13): pos(3) + quat(4) + lin_vel(3) + ang_vel(3)
            # 4.3 set the object states in simulator
            self._env.simulator.set_actor_states([self.object_name], env_ids, object_states)

        # Observations, terminations and step()'s metrics read the targets before step() refreshes them.
        # A reset from inside step() is followed by that refresh; a task that refreshes them itself once the
        # reset scene is in place turns this off (refresh_targets_on_reset).
        if not self._stepping and self.refresh_targets_on_reset:
            self.update_relative_body_targets()

    @functools.cached_property
    def _motion_end_terminates(self) -> bool:
        """Whether the ``motion_ends_per_clip`` termination ends episodes on a clip's last frame (else clips
        resample)."""
        termination_manager = getattr(self._env, "termination_manager", None)
        terms = getattr(getattr(termination_manager, "cfg", None), "terms", {})
        for term_cfg in terms.values():
            func = getattr(term_cfg, "func", None)
            if func == f"{_PER_CLIP_ENDS_MODULE}:motion_ends_per_clip" or (
                getattr(func, "__module__", None) == _PER_CLIP_ENDS_MODULE
                and getattr(func, "__name__", None) == "motion_ends_per_clip"
            ):
                return True
        return False

    def _update_running_ref_root_height(self) -> None:
        ref_root_z_now = self.motion._body_pos_w[self.time_steps, self._motion_root_body_index, 2]
        self.running_ref_root_height.lerp_(ref_root_z_now, 0.1)

    def step(self) -> None:
        """Advance the clip once per control frame, after rewards and resets and before observations."""
        self.update_metrics()
        self._env.log_dict.update(self.metrics)
        # 0. update time steps, all motion joint/body poses are updated automatically with the time steps.
        advance_mask = torch.ones_like(self.time_steps, dtype=torch.bool)

        # Handle freeze_at_timestep_zero_prob: for envs at their motion's start, randomly decide whether to advance
        freeze_prob = self.motion_cfg.freeze_at_timestep_zero_prob
        if freeze_prob > 0.0:
            zero_mask = self.time_steps == self.motion.motion_start_idx[self.motion_ids]
            if zero_mask.any():
                rand_vals = torch.rand(self.num_envs, device=self.device)
                freeze_mask = (rand_vals < freeze_prob) & zero_mask
                advance_mask = advance_mask & ~freeze_mask

        if self._motion_end_terminates:
            # The motion_ends termination ends the episode on the clip's last frame: hold it there.
            self._advance_time_steps(advance_mask & ~self.motion.motion_ends[self.time_steps])
        else:
            self._advance_time_steps(advance_mask)

            # BeyondMimic-style behavior: when the clip ends, resample motion and
            # reset robot/object state without terminating the whole episode.
            per_motion_end = self.motion.motion_end_idx[self.motion_ids]
            ended_env_ids = torch.where(self.time_steps >= per_motion_end)[0]
            if ended_env_ids.numel() > 0:
                self._stepping = True
                try:
                    self.reset(ended_env_ids)
                finally:
                    self._stepping = False
                # Flush the mutated root/dof state into the simulator so that
                # rigid-body positions are up-to-date for downstream consumers
                # (termination checks, observations, rewards).
                self._env.simulator.forward_kinematics()
                # The teleport is an observation reset: re-render these envs' sensors, then drop their
                # history. It is not an episode start, so the EPISODE_START re-render does not run.
                simulator = self._env.simulator
                simulator.sensor_manager.reset_contacts(ended_env_ids)
                simulator.render_sensors(ended_env_ids, simulator.simulator_config.sim.num_rerenders_on_reset)
                self._env.observation_manager.reset(ended_env_ids)

        self._update_running_ref_root_height()
        self.update_relative_body_targets()

        ### update the adaptive timesteps sampler (training only — eval episodes
        ### must not decay/fold failure stats into the training sampler).
        if self.motion_cfg.use_adaptive_timesteps_sampler and not self._env.is_evaluating:
            self.adaptive_timesteps_sampler.update_bin_failed_count()
            tl = self.two_layer_sampler
            if tl is not None and not tl.failure_counts_monotonic:
                decay = 1.0 - tl.adaptive_alpha
                tl.motion_failed_ema *= decay
                tl.bin_failed_ema *= decay
                if tl.failure_weighted:
                    tl.bin_episode_ema *= decay

    def _advance_time_steps(self, advance_mask: torch.Tensor) -> None:
        """Advance the reference frame of every environment selected by ``advance_mask`` by one."""
        self.time_steps += advance_mask.long()

    def update_relative_body_targets(self) -> None:
        """Recompute the tracked bodies' target poses for the current motion frame and robot pose.

        Does not advance the motion clip.
        """
        # definition of body_pos/quat_relative_w:
        # If I take this motion data and adapt it to where my robot currently is
        # (accounting for position(x, y) offset and yaw difference of a reference body),
        # what should each body part's target pose be?

        ## 1.0 get the reference body poses

        # Issue:
        # ------------------------------------------------------------
        # Immediately after reset (self._env.episode_length_buf == 0), the root and DOF writes
        # update robot_root_pos_w and robot_root_quat_w, but on a backend whose body poses lag
        # until the next forward-kinematics pass, robot_body_pos_w and robot_body_quat_w still
        # hold the pre-reset poses, so robot_ref_pos_w and robot_ref_quat_w would be stale.
        # Derived body states can remain stale until the next physics update.

        # Solution:
        # ------------------------------------------------------------
        # At episode start, use robot_root on the robot side. Motion side always
        # uses the configured reference body.
        use_root = (self._env.episode_length_buf == 0).unsqueeze(1).float()
        robot_ref_pos_w = self.robot_root_pos_w * use_root + self.robot_ref_pos_w * (1 - use_root)
        robot_ref_quat_w = self.robot_root_quat_w * use_root + self.robot_ref_quat_w * (1 - use_root)

        ## 1.1 expand to match the number of body parts (no memory copy, unlike repeat)
        _nb = len(self.motion_cfg.body_names_to_track)
        ref_pos_w_repeat = self.ref_pos_w[:, None, :].expand(-1, _nb, -1)
        ref_quat_w_repeat = self.ref_quat_w[:, None, :].expand(-1, _nb, -1)
        robot_ref_pos_w_repeat = robot_ref_pos_w[:, None, :].expand(-1, _nb, -1)
        robot_ref_quat_w_repeat = robot_ref_quat_w[:, None, :].expand(-1, _nb, -1)

        ## 1.2 compute the relative body poses
        delta_quat_w = yaw_quat(
            quat_mul(robot_ref_quat_w_repeat, quat_inverse(ref_quat_w_repeat, w_last=True), w_last=True), w_last=True
        )
        ### 1.2.1 body_quat_relative_w
        self.body_quat_relative_w = quat_mul(delta_quat_w, self.body_quat_w, w_last=True)
        ### 1.2.2 body_pos_relative_w
        delta_pos_w_height = ref_pos_w_repeat - robot_ref_pos_w_repeat
        delta_pos_w_height[..., :2] = 0.0  # adjusting for height differences
        self.body_pos_relative_w = (
            robot_ref_pos_w_repeat
            + delta_pos_w_height
            + quat_apply(delta_quat_w, self.body_pos_w - ref_pos_w_repeat, w_last=True)
        )

    #########################################################################################
    ## Robot from motion data
    #########################################################################################
    @property
    def joint_pos(self) -> torch.Tensor:
        return self.motion.get_joint_pos(self.time_steps)

    @property
    def joint_vel(self) -> torch.Tensor:
        return self.motion.get_joint_vel(self.time_steps)

    # Per-step cache for the motion-frame gathers below. The same gather is requested
    # 4-8x per step (command.step, reward, observation, termination), so each result is
    # kept until the token changes. The token is sync-free: tensor identity + `_version`
    # (bumped by every in-place write, including `time_steps[env_ids] = ...` and
    # `time_steps += ...`), plus the loader identity so a pool reload invalidates it.
    @staticmethod
    def _motion_tensor_token(tensor: torch.Tensor) -> tuple[int, int | None]:
        return (id(tensor), None if torch.is_inference(tensor) else tensor._version)

    @staticmethod
    def _gather_motion_frames(
        source: torch.Tensor, time_steps: torch.Tensor, body_index: int | torch.Tensor, env_origins: torch.Tensor | None
    ) -> torch.Tensor:
        if isinstance(body_index, torch.Tensor):
            # Combined advanced indexing gathers only the tracked bodies: (num_envs, num_tracked, D)
            value = source[time_steps[:, None], body_index]
            return value if env_origins is None else value + env_origins[:, None, :]
        value = source[time_steps, body_index]
        return value if env_origins is None else value + env_origins

    def _cached_motion_gather(
        self, tensor_name: str, body_index: int | torch.Tensor, *, add_env_origins: bool = False
    ) -> torch.Tensor:
        time_steps = self.time_steps
        source = getattr(self.motion, tensor_name)
        env_origins = self._env.simulator.scene.env_origins if add_env_origins else None
        tracked = isinstance(body_index, torch.Tensor)
        if torch.is_inference(time_steps):
            # Inference tensors do not track versions, so in-place writes would be invisible; skip the cache.
            return self._gather_motion_frames(source, time_steps, body_index, env_origins)
        token = (
            id(self.motion),
            *self._motion_tensor_token(time_steps),
            *self._motion_tensor_token(source),
            *(self._motion_tensor_token(body_index) if tracked else (body_index,)),
            *(() if env_origins is None else self._motion_tensor_token(env_origins)),
        )
        key = (tensor_name, "tracked" if tracked else body_index, add_env_origins)
        cache = self.__dict__.setdefault("_motion_gather_cache", {})
        entry = cache.get(key)
        if entry is not None and entry[0] == token:
            return entry[1]
        value = self._gather_motion_frames(source, time_steps, body_index, env_origins)
        # Pin the token tensors so their ids cannot be recycled while this entry is live.
        cache[key] = (token, value, (time_steps, body_index, env_origins))
        return value

    @property
    def body_pos_w(self) -> torch.Tensor:
        return self._cached_motion_gather("_body_pos_w", self._motion_tracked_body_indexes, add_env_origins=True)

    @property
    def body_quat_w(self) -> torch.Tensor:
        return self._cached_motion_gather("_body_quat_w", self._motion_tracked_body_indexes)

    @property
    def body_lin_vel_w(self) -> torch.Tensor:
        return self._cached_motion_gather("_body_lin_vel_w", self._motion_tracked_body_indexes)

    @property
    def body_ang_vel_w(self) -> torch.Tensor:
        return self._cached_motion_gather("_body_ang_vel_w", self._motion_tracked_body_indexes)

    @property
    def ref_pos_w(self) -> torch.Tensor:
        return self._cached_motion_gather("_body_pos_w", self._motion_ref_body_index, add_env_origins=True)

    @property
    def ref_quat_w(self) -> torch.Tensor:
        return self._cached_motion_gather("_body_quat_w", self._motion_ref_body_index)

    @property
    def ref_lin_vel_w(self) -> torch.Tensor:
        return self._cached_motion_gather("_body_lin_vel_w", self._motion_ref_body_index)

    @property
    def ref_ang_vel_w(self) -> torch.Tensor:
        return self._cached_motion_gather("_body_ang_vel_w", self._motion_ref_body_index)

    @property
    def root_pos_w(self) -> torch.Tensor:
        return self._cached_motion_gather("_body_pos_w", self._motion_root_body_index, add_env_origins=True)

    @property
    def root_quat_w(self) -> torch.Tensor:
        return self._cached_motion_gather("_body_quat_w", self._motion_root_body_index)

    @property
    def root_lin_vel_w(self) -> torch.Tensor:
        return self._cached_motion_gather("_body_lin_vel_w", self._motion_root_body_index)

    @property
    def root_ang_vel_w(self) -> torch.Tensor:
        return self._cached_motion_gather("_body_ang_vel_w", self._motion_root_body_index)

    def init_buffers(self) -> None:
        super().init_buffers()
        self.running_ref_root_height = torch.full((self.num_envs,), 0.78, dtype=torch.float, device=self.device)
        if self.motion_cfg.use_adaptive_timesteps_sampler and self.two_layer_sampler is not None:
            self.two_layer_sampler.reset()

    def update_metrics(self) -> None:
        """The core metrics, then the two-layer sampler's."""
        super().update_metrics()
        tl = self.two_layer_sampler
        if self.motion_cfg.use_adaptive_timesteps_sampler and tl is not None:
            tl.get_stats()
            self.metrics["motion/two_layer_motion_entropy"] = tl.metrics["motion_sampling_entropy"]
            self.metrics["motion/two_layer_motion_top1_prob"] = tl.metrics["motion_sampling_top1_prob"]
            self.metrics["motion/two_layer_motion_top1_id"] = tl.metrics["motion_sampling_top1_id"]
            self.metrics["motion/two_layer_phase_avg_entropy"] = tl.metrics["motion_phase_avg_entropy"]


__all__ = ["TrackerMotionCommandBase"]
