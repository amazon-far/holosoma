# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.

"""Scene ground measurements and robot placement."""

from __future__ import annotations

from typing import TYPE_CHECKING

from holosoma.config_types.sensor import RaycastTargetsConfig
from holosoma.hooks import HookRef, Phase
from holosoma.simulator.shared.heightfield import HEIGHT_RAY_OFFSET, height_grid, interquartile_mean, sampling_grid
from holosoma.task_hooks import TASK_SLOT, EpisodeStart
from holosoma.utils.rotations import quat_apply_yaw
from holosoma.utils.safe_torch_import import torch
from holosoma.utils.sampler import STAGE_RESET, TermSampler

if TYPE_CHECKING:
    from holosoma.config_types.plugin import RobotInitializationConfig, SceneHeightSensorConfig
    from holosoma.envs.base_task.base_task import BaseTask


class SceneHeightSensor:
    """Measure base and foot height above selected scene geometry on demand."""

    def __init__(self, cfg: SceneHeightSensorConfig, task: BaseTask) -> None:
        self.sim = task.simulator
        self.targets = cfg.targets
        self.max_distance = cfg.max_distance
        self.grid = height_grid(cfg.base_grid_spacing, cfg.base_grid_radius, task.device)
        self.offset = torch.tensor(HEIGHT_RAY_OFFSET, device=task.device)
        self.down = torch.tensor([0.0, 0.0, -1.0], device=task.device)

        names = cfg.feet_bodies
        if names is None:
            names = ["#feet_height"] if "#feet_height" in task.robot_config.body_tags else []
        self.feet = task.robot_names.resolve_body_indices(names)

    def read_base(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return one base height per environment and the world-space ray hit points."""
        root = self.sim.robot_root_states
        quats = root[:, None, 3:7].expand(-1, self.grid.shape[0], -1)
        points = quat_apply_yaw(quats, self.grid.expand(root.shape[0], -1, -1), True) + root[:, None, :3]
        distance, hits = self._sample(points)
        heights = distance.clamp_max(self.max_distance) - HEIGHT_RAY_OFFSET[2]
        return interquartile_mean(heights, dim=1), hits

    def read_feet(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return one height and world-space ray hit point per configured foot and environment."""
        distance, hits = self._sample(self.sim.rigid_body_pos_w[:, self.feet])
        return distance - HEIGHT_RAY_OFFSET[2], hits

    def _sample(self, points: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        origins = points + self.offset
        distances = self.sim.raycast(
            origins, self.down.expand_as(origins), max_distance=self.max_distance, targets=self.targets
        )
        hits = torch.cat((origins[..., :2], (origins[..., 2] - distances).unsqueeze(-1)), dim=-1)
        return distances, hits.masked_fill(~distances.isfinite().unsqueeze(-1), float("inf"))


class RobotInitialization:
    """Place the robot above the tallest hit under its configured footprint."""

    def __init__(self, cfg: RobotInitializationConfig, task: BaseTask) -> None:
        if task.robot_config.asset.fix_base_link:
            raise ValueError("Robot initialization requires a floating-base robot.")
        if cfg.targets is None and not cfg.support_actors:
            raise ValueError("Robot initialization requires targets or one or more support_actors.")
        self.cfg = cfg
        self.task = task
        self.sim = task.simulator
        self.actors = tuple(cfg.support_actors)
        self.targets = cfg.targets or RaycastTargetsConfig(
            include=tuple(f"actor:{name}" for name in self.actors), geometry="collision"
        )
        if not self.actors:
            self.actors = tuple(
                name.partition(":")[2]
                for name in self.targets.include or ()
                if name.startswith(("actor:", "actor_root:")) and name not in self.targets.exclude
            )
        self.clearance = task.robot_config.init_state.position[2] if cfg.clearance is None else cfg.clearance
        self.grid = sampling_grid(cfg.grid_size, cfg.grid_spacing, task.device)
        self.down = torch.tensor([0.0, 0.0, -1.0], device=task.device)
        self.xy_axes = torch.arange(2)[None, :]
        self.velocity_axes = torch.arange(6)[None, :]
        task.hooks.add(
            Phase.EPISODE_START,
            self._on_episode_start,
            after=HookRef(TASK_SLOT, EpisodeStart.RANDOMIZATION),
            before=HookRef(TASK_SLOT, EpisodeStart.FORWARD_KINEMATICS),
        )

    def _on_episode_start(self, env_ids: torch.Tensor) -> None:
        if not self.task.has_explicit_robot_reset_state:
            self.reset(env_ids)

    def reset(self, env_ids: torch.Tensor) -> None:
        self.sim.forward_kinematics()
        state = self.sim.robot_root_states[env_ids].clone()
        anchors = state[:, None, :3]
        candidates = [anchors]
        evaluating = getattr(self.task, "is_evaluating", False)
        sampler = TermSampler.bind(self.task.dr_base_seed, "robot_initialization", STAGE_RESET, self.task.episode_count)
        if self.cfg.xy_jitter and not evaluating:
            span = self.cfg.xy_jitter
            offsets = sampler.draw([-span, span], env_ids=env_ids, coords=(0, self.xy_axes), device=self.task.device)
            jittered = anchors.clone()
            jittered[:, 0, :2] += offsets
            candidates.insert(0, jittered)
        if self.cfg.search_actor_origins and self.actors:
            support = self.sim.get_actor_states(list(self.actors), env_ids)
            support = support.reshape(len(self.actors), len(env_ids), -1).transpose(0, 1)[..., :3].clone()
            support[..., 2] += self.clearance
            candidates.append(support)

        positions = torch.cat(candidates, dim=1)
        xy_samples = positions[:, :, None, :2] + self.grid[:, :2]
        start_z = positions[:, :, None, 2:3] + self.cfg.ray_start_offset
        starts = torch.cat((xy_samples, start_z.expand(*xy_samples.shape[:-1], 1)), dim=-1)
        rays = starts.flatten(1, 2)
        hits = self.sim.raycast(
            rays,
            self.down.expand_as(rays),
            max_distance=self.cfg.ray_length,
            env_ids=env_ids,
            targets=self.targets,
        ).reshape(starts.shape[:-1])

        valid = hits.isfinite().all(dim=-1)
        choice = valid.long().argmax(dim=1)
        rows = torch.arange(len(env_ids), device=self.task.device)
        height = starts[rows, choice, 0, 2] - hits[rows, choice].amin(dim=-1)
        pose = torch.cat((positions[rows, choice, :2], (height + self.clearance).unsqueeze(-1)), dim=-1)
        state[:, :3] = torch.where(valid.any(dim=1, keepdim=True), pose, state[:, :3])
        if self.cfg.velocity_jitter and not evaluating:
            span = self.cfg.velocity_jitter
            state[:, 7:13] = sampler.draw(
                [-span, span], env_ids=env_ids, coords=(1, self.velocity_axes), device=self.task.device
            )
        self.sim.robot_root_states[env_ids] = state
