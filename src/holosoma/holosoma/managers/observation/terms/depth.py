"""Preprocessed depth images from any mounted depth camera.

:class:`DepthImageObsTerm` reads a camera's metric depth through ``get_camera_data`` and preprocesses
it with :mod:`holosoma.utils.depth_processing`. Camera latency is the term's ``delay``, which the
observation manager applies.

Example term config (in a ``concatenate=False`` group)::

    ObsTermCfg(
        func="holosoma.managers.observation.terms.depth:DepthImageObsTerm",
        global_clip=False,  # an image term; the global clip only applies to 2-D observations
        delay=ObsDelayCfg(latency_step_range=(3, 4), buffer_len=6),
        params={
            "sensor": "head_depth",
            "processing": {"near": 0.3, "far": 3.0, "crop_top": 2, "resize": [58, 87]},
            "augmentation": {"gaussian_noise": {"enabled": True}},
        },
    )

The ``augmentation`` effects are the term's sensor noise and need ``enable_noise`` on the group.
Subclasses add artifacts to the captured frame by overriding ``augment_frame``.
"""

from __future__ import annotations

from typing import Any, ClassVar

from holosoma.config_types.depth import DepthImageTermConfig
from holosoma.managers.observation.base import ObservationTermBase
from holosoma.utils.depth_processing import normalize_depth, processed_shape, resize_depth
from holosoma.utils.safe_torch_import import torch
from holosoma.utils.sampler import STAGE_SETUP, TermSampler


class DepthImageObsTerm(ObservationTermBase):
    """Preprocessed depth ``[N, H, W]`` from a mounted camera.

    ``cfg.params`` holds the :class:`DepthImageTermConfig` fields. The per-env offset is drawn at
    startup from the env's randomization seed (``env.dr_base_seed``).
    """

    config_class: ClassVar[type[DepthImageTermConfig]] = DepthImageTermConfig
    """Type ``cfg.params`` is parsed into; a subclass with parameters of its own extends it."""

    def __init__(self, cfg: Any, env: Any) -> None:
        super().__init__(cfg, env)
        self.config = self.config_class(**cfg.params)
        self.num_envs = env.num_envs
        self.device = env.device
        self.sensor = self.config.sensor
        self.processing = self.config.processing

        camera = env.simulator.sensor_config[self.sensor]
        self.frame_shape = processed_shape(camera.height, camera.width, self.processing)
        # Per-env offset in normalized units, and the rows of the latest read that it applies to.
        self._offset: torch.Tensor | None = None
        self._read_rows: torch.Tensor | None = None
        per_env_offset = self.config.augmentation.per_env_offset
        if per_env_offset.enabled:
            sampler = TermSampler.bind(env.dr_base_seed, f"depth_offset:{self.sensor}", STAGE_SETUP)
            offset = sampler.draw(
                per_env_offset.distribution,
                env_ids=torch.arange(self.num_envs),
                device=self.device,
            ).to(torch.float32)
            self._offset = offset / (self.processing.far - self.processing.near)

    def augment_frame(self, frame: torch.Tensor, env_ids: torch.Tensor | None = None) -> torch.Tensor:
        """Augment the resized metric frame. Returns it unchanged by default.

        Override it to simulate artifacts of the captured frame. Unlike :meth:`generate_noise` it
        runs whether or not the group enables noise.

        Parameters
        ----------
        frame : torch.Tensor
            Metric depth ``[N, H, W]`` in meters.
        env_ids : torch.Tensor or None
            Envs the rows belong to, or ``None`` for a full read (once per frame). An effect whose
            state is shared by every env must not advance it for a row subset.

        Returns
        -------
        torch.Tensor
            Augmented metric depth ``[N, H, W]``.
        """
        del env_ids
        return frame

    def generate_noise(self, obs: torch.Tensor, generator: torch.Generator | None) -> torch.Tensor:
        """Add the per-env offset and per-pixel Gaussian noise (meters, rescaled), then ``cfg.noise``.

        ``observe`` calls this right after :meth:`read`, so ``obs`` holds the rows that read returned.
        """
        obs = super().generate_noise(obs, generator)
        if self._offset is not None:
            offset = self._offset if self._read_rows is None else self._offset[self._read_rows]
            obs = obs + offset[:, None, None]
        gaussian_noise = self.config.augmentation.gaussian_noise
        if gaussian_noise.enabled:
            std = gaussian_noise.std / (self.processing.far - self.processing.near)
            obs = obs + torch.randn(obs.shape, generator=generator, device=obs.device, dtype=obs.dtype) * std
        return obs

    def read(self, env: Any, env_ids: torch.Tensor | None = None, **kwargs: Any) -> torch.Tensor:
        """Capture and preprocess the current frame of ``env_ids`` (``None`` for every env)."""
        if env_ids is not None and env_ids.numel() == 0:
            # How ObservationTermBase.shape sizes the term; reads no camera data.
            return torch.zeros(0, *self.frame_shape, device=self.device)
        self._read_rows = env_ids
        depth = env.simulator.get_camera_data(self.sensor, "depth")[..., 0].to(self.device)
        frame = resize_depth(depth if env_ids is None else depth[env_ids], self.processing)
        return normalize_depth(self.augment_frame(frame, env_ids), self.processing)
