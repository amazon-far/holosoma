"""Latency-delayed, preprocessed depth images from any mounted depth camera.

:class:`DelayedDepthImageObsTerm` reads a camera's metric depth through ``get_camera_data``,
preprocesses it with :mod:`holosoma.utils.depth_processing`, and serves each env a frame from a
short history to model camera latency. Envs that are reset (including teleports, which reset
observations) have their history replaced by the current frame, so they never see frames from
before the reset.

By default the latency is resampled on every full read, so an env may be served an older frame
than on the previous step. ``latency_resample="episode"`` keeps it fixed for an episode.

Example term config (in a ``concatenate=False`` group)::

    ObsTermCfg(
        func="holosoma.managers.observation.terms.depth:DelayedDepthImageObsTerm",
        global_clip=False,  # an image term; the global clip only applies to 2-D observations
        params={
            "sensor": "head_depth",
            "latency_frames": [3, 4],
            "buffer_len": 6,
            "processing": {"near": 0.3, "far": 3.0, "crop_top": 2, "resize": [58, 87]},
            "augmentation": {"gaussian_noise": {"enabled": True}},
        },
    )

The ``augmentation`` effects are the term's sensor noise and need ``enable_noise`` on the group.
Subclasses add effects to the frame itself by overriding ``augment_frame``.
"""

from __future__ import annotations

from typing import Any, Literal

from holosoma.config_types.depth import DepthAugmentationConfig, DepthProcessingConfig
from holosoma.managers.observation.base import ObservationTermBase
from holosoma.utils.depth_processing import normalize_depth, processed_shape, resize_depth
from holosoma.utils.safe_torch_import import torch
from holosoma.utils.sampler import STAGE_SETUP, TermSampler


class DelayedDepthImageObsTerm(ObservationTermBase):
    """Preprocessed depth ``[N, H, W]`` from a mounted camera, delayed by a per-env latency.

    Parameters (via ``cfg.params``)
    -------------------------------
    sensor : str
        Name of a mounted camera that produces ``"depth"``.
    latency_frames : int | list[int]
        Fixed delay in control steps, or an inclusive ``[min, max]`` range sampled per env.
        Must be smaller than ``buffer_len``.
    latency_resample : "step" | "episode", optional
        When a ranged latency is drawn: on every full read (``"step"``, the default), or once
        when an env's episode starts (``"episode"``).
    buffer_len : int
        Number of past frames kept per env.
    processing : dict
        :class:`DepthProcessingConfig` fields.
    augmentation : dict, optional
        :class:`DepthAugmentationConfig` fields; every effect is off unless enabled and is
        applied by :meth:`generate_noise`. The per-env offset is drawn at startup from the env's
        randomization seed (``env.dr_base_seed``).
    """

    def __init__(self, cfg: Any, env: Any) -> None:
        super().__init__(cfg, env)
        params = cfg.params
        self.num_envs = env.num_envs
        self.device = env.device
        self.sensor: str = params["sensor"]
        self.processing = DepthProcessingConfig(**params["processing"])
        augmentation = DepthAugmentationConfig(**params.get("augmentation", {}))
        self.gaussian_noise = augmentation.gaussian_noise

        latency = params["latency_frames"]
        ranged = isinstance(latency, list | tuple)
        low, high = (int(latency[0]), int(latency[1])) if ranged else (int(latency), int(latency))
        self.latency_range = (low, high) if ranged else None
        self.buffer_len = int(params["buffer_len"])
        if not 0 <= low <= high < self.buffer_len:
            raise ValueError(f"latency_frames {latency} must lie in [0, buffer_len={self.buffer_len}) with min <= max.")
        self.latency_resample: Literal["step", "episode"] = params.get("latency_resample", "step")
        if self.latency_resample not in ("step", "episode"):
            raise ValueError(f'latency_resample must be "step" or "episode", got {self.latency_resample!r}.')

        camera = env.simulator.sensor_config[self.sensor]
        self.frame_shape = processed_shape(camera.height, camera.width, self.processing)
        self.buffer = torch.zeros(self.num_envs, self.buffer_len, *self.frame_shape, device=self.device)
        # Current latency per env; row-subset reads never change it.
        self.latency = (
            self._draw_latency(self.num_envs) if ranged else torch.full((self.num_envs,), low, device=self.device)
        )
        # Envs whose history must be replaced by the next frame; all of them before the first read.
        self.pending_refill = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        # Per-env offset in normalized units, and the rows of the latest read that it applies to.
        self._offset: torch.Tensor | None = None
        self._read_rows: torch.Tensor | None = None
        if augmentation.per_env_offset.enabled:
            sampler = TermSampler.bind(env.dr_base_seed, f"depth_offset:{self.sensor}", STAGE_SETUP)
            offset = sampler.draw(
                augmentation.per_env_offset.distribution,
                env_ids=torch.arange(self.num_envs),
                device=self.device,
            ).to(torch.float32)
            self._offset = offset / (self.processing.far - self.processing.near)

    def _draw_latency(self, count: int) -> torch.Tensor:
        assert self.latency_range is not None
        low, high = self.latency_range
        return torch.randint(low, high + 1, (count,), device=self.device)

    # ------------------------------------------------------- noise and augmentation

    def augment_frame(self, frame: torch.Tensor, env_ids: torch.Tensor | None = None) -> torch.Tensor:
        """Augment the resized metric frame before it enters the history. Returns it unchanged by default.

        Override it to simulate artifacts of the captured frame. Unlike :meth:`generate_noise` it
        runs whether or not the group enables noise.

        Args:
            frame: Metric depth ``[N, H, W]`` in meters
            env_ids: The envs the rows belong to, or None for a full read (once per frame). An
                effect whose state is shared by every env must not advance it for a row subset.
        """
        del env_ids
        return frame

    def generate_noise(self, obs: torch.Tensor, generator: torch.Generator | None) -> torch.Tensor:
        """Add the per-env offset and per-pixel Gaussian noise (meters, rescaled), then ``cfg.noise``.

        ``observe`` calls this right after :meth:`read`, so ``obs`` holds the rows that read served.
        """
        obs = super().generate_noise(obs, generator)
        if self._offset is not None:
            offset = self._offset if self._read_rows is None else self._offset[self._read_rows]
            obs = obs + offset[:, None, None]
        if self.gaussian_noise.enabled:
            std = self.gaussian_noise.std / (self.processing.far - self.processing.near)
            obs = obs + torch.randn(obs.shape, generator=generator, device=obs.device, dtype=obs.dtype) * std
        return obs

    # ----------------------------------------------------------- lifecycle

    def on_episode_start(self, env_ids: torch.Tensor | None = None) -> None:
        rows = torch.arange(self.num_envs, device=self.device) if env_ids is None else env_ids.to(self.device)
        self.pending_refill[rows] = True
        if self.latency_range is not None and self.latency_resample == "episode":
            self.latency[rows] = self._draw_latency(len(rows))

    # --------------------------------------------------------------- reads

    def _metric_frame(self, env: Any, rows: torch.Tensor | None) -> torch.Tensor:
        depth = env.simulator.get_camera_data(self.sensor, "depth")[..., 0].to(self.device)
        return resize_depth(depth if rows is None else depth[rows], self.processing)

    def _history_with(self, buffer: torch.Tensor, frame: torch.Tensor, refill: torch.Tensor) -> torch.Tensor:
        """``buffer`` after appending ``frame``, with the ``refill`` rows filled by it."""
        history = torch.cat([buffer[:, 1:], frame.unsqueeze(1)], dim=1)
        if bool(refill.any()):
            history[refill] = frame[refill].unsqueeze(1).expand(-1, self.buffer_len, -1, -1)
        return history

    def _select(self, history: torch.Tensor, latency: torch.Tensor) -> torch.Tensor:
        rows = torch.arange(history.shape[0], device=self.device)
        return history[rows, self.buffer_len - 1 - latency]

    def read(self, env: Any, env_ids: torch.Tensor | None = None, **kwargs: Any) -> torch.Tensor:
        """Capture the current frame for ``env_ids``, advance their history, and serve the delayed frame.

        A read of every env (``env_ids=None``, once per frame) resamples a per-step latency. A
        read of a row subset, such as the terminal observation of envs about to reset, advances
        only those rows and keeps their latency.
        """
        if env_ids is None:
            self._read_rows = None
            frame = normalize_depth(self.augment_frame(self._metric_frame(env, None)), self.processing)
            self.buffer = self._history_with(self.buffer, frame, self.pending_refill)
            self.pending_refill[:] = False
            if self.latency_range is not None and self.latency_resample == "step":
                self.latency = self._draw_latency(self.num_envs)
            return self._select(self.buffer, self.latency)
        if env_ids.numel() == 0:
            # How ObservationTermBase.shape sizes the term; reads no camera data.
            return self.buffer.new_zeros(0, *self.frame_shape)
        rows = env_ids.to(device=self.device, dtype=torch.long)
        self._read_rows = rows
        frame = normalize_depth(self.augment_frame(self._metric_frame(env, rows), rows), self.processing)
        history = self._history_with(self.buffer[rows], frame, self.pending_refill[rows])
        self.buffer[rows] = history
        self.pending_refill[rows] = False
        return self._select(history, self.latency[rows])
