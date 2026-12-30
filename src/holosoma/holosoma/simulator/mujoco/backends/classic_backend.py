"""CPU-based single-environment MuJoCo backend implementation.

This backend wraps the standard MuJoCo CPU simulation with manual contact
force extraction. It maintains backward compatibility with existing single-
environment simulation code.
"""

from __future__ import annotations

import copy
import threading
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import mujoco
import numpy as np
import numpy.typing as npt
import torch
from loguru import logger

from holosoma.simulator.shared.sensor_manager import CameraRecord

from .base import IMujocoBackend, apply_sensor_scene_flags, holosoma_to_mj_quat, mj_to_holosoma_quat

if TYPE_CHECKING:
    from holosoma.config_types.full_sim import FullSimConfig
    from holosoma.config_types.sensor import CameraDataType
    from holosoma.simulator.shared.sensor_manager import LidarRecord


@dataclass
class ContactPairForces:
    """One solved contact snapshot shared by the body and grouped force readers."""

    geoms: npt.NDArray[np.int32]
    normal: npt.NDArray[np.float32]
    total: npt.NDArray[np.float32]
    body_forces: torch.Tensor
    """Owned CPU float32 values, independent of the native API's reusable output tensor."""

    def matrix(
        self,
        source_masks: npt.NDArray[np.int32],
        counterpart_masks: npt.NDArray[np.int32],
        *,
        force_mode: str,
    ) -> torch.Tensor:
        matrix = np.zeros((source_masks.shape[0], counterpart_masks.shape[0], 3), dtype=np.float32)
        first, second = self.geoms.T
        forces = self.normal if force_mode == "normal" else self.total
        matrix += np.einsum("sc,tc,ca->sta", source_masks[:, second], counterpart_masks[:, first], forces)
        matrix -= np.einsum("sc,tc,ca->sta", source_masks[:, first], counterpart_masks[:, second], forces)
        return torch.from_numpy(matrix).unsqueeze(0)


class ClassicBackend(IMujocoBackend):
    """CPU-based single-environment MuJoCo backend.

    This backend wraps the standard MuJoCo CPU simulation with manual contact
    force extraction. It maintains backward compatibility with existing single-
    environment simulation code.

    Key characteristics:
    - Single environment only (num_envs must be 1)
    - CPU-based computation
    - Manual contact force extraction via mj_contactForce
    - Numpy arrays with PyTorch tensor conversion
    """

    _INITIAL_CONTACT_CAPACITY = 256

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, config: FullSimConfig, device: str):
        """Initialize ClassicBackend with single-environment validation.

        Parameters
        ----------
        model : mujoco.MjModel
            Compiled MuJoCo model
        data : mujoco.MjData
            MuJoCo data structure (shared with frontend)
        config : FullSimConfig
            Full simulation configuration
        device : str
            Device string (typically 'cpu')

        Raises
        ------
        ValueError
            If num_envs > 1 (only single environment supported)
        """
        super().__init__(model, data, config, device)
        # Randomization writes the stepped model in place, so keep the configured values apart.
        self.configured_model = copy.copy(model)

        if self.num_envs > 1:
            raise ValueError(
                f"ClassicBackend only supports single environment, got {self.num_envs}. "
                f"Use WarpBackend (use_warp=True) for multi-environment simulation."
            )

        # Contact extraction storage is model-owned and survives every physics step.
        self._force_tensor = torch.zeros(1, model.nbody, 3, device=device)
        self._body_contact_forces_32 = np.zeros((model.nbody, 3), dtype=np.float32)
        self._body_contact_forces_t = torch.from_numpy(self._body_contact_forces_32)
        self._contact_wrench_64 = np.empty(6, dtype=np.float64)
        self._contact_capacity = 0
        self._grow_contact_buffers(self._INITIAL_CONTACT_CAPACITY)
        self._contact_pairs: ContactPairForces | None = None
        self._closed = False
        self._cam_ids: dict[str, int] = {}
        # A mujoco.Renderer's GL context belongs to the thread that built it, so renderers are kept
        # per (thread, camera, modality). The control loop's are built in create_renderers; another
        # thread (e.g. a plugin rendering off the physics thread) gets its own on first use.
        self._mj_renderers: dict[tuple[int, str, CameraDataType], mujoco.Renderer] = {}
        self._cam_sizes: dict[str, tuple[int, int]] = {}
        self._cam_data_types: dict[str, tuple[CameraDataType, ...]] = {}
        self._sensor_scene_option = apply_sensor_scene_flags(False)

        logger.info(f"ClassicBackend initialized: {model.nbody} bodies, device={device}")

    def configure_rigid_body_refresh(self, body_ids: list[int]) -> None:
        """Allocate robot-body extraction buffers in holosoma body order."""
        self._rigid_body_ids = np.array(body_ids, dtype=np.int32, copy=True)
        body_count = len(self._rigid_body_ids)
        self._rigid_body_positions = np.empty((body_count, 3), dtype=np.float64)
        self._rigid_body_quaternions_mj = np.empty((body_count, 4), dtype=np.float64)
        self._rigid_body_quaternions = np.empty((body_count, 4), dtype=np.float64)
        self._rigid_body_velocities = np.empty((body_count, 6), dtype=np.float64)
        self._rigid_body_state_tensors = (
            torch.from_numpy(self._rigid_body_positions).unsqueeze(0),
            torch.from_numpy(self._rigid_body_quaternions).unsqueeze(0),
            torch.from_numpy(self._rigid_body_velocities[:, 3:]).unsqueeze(0),
            torch.from_numpy(self._rigid_body_velocities[:, :3]).unsqueeze(0),
        )

    def refresh_rigid_body_states(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Refresh reusable CPU views for robot rigid-body state, running pending kinematics first."""
        self.ensure_kinematics()
        np.take(self.data.xpos, self._rigid_body_ids, axis=0, out=self._rigid_body_positions)
        np.take(self.data.xquat, self._rigid_body_ids, axis=0, out=self._rigid_body_quaternions_mj)
        self._rigid_body_quaternions[:, :3] = self._rigid_body_quaternions_mj[:, 1:]
        self._rigid_body_quaternions[:, 3] = self._rigid_body_quaternions_mj[:, 0]

        for index, body_id in enumerate(self._rigid_body_ids):
            mujoco.mj_objectVelocity(
                self.model,
                self.data,
                mujoco.mjtObj.mjOBJ_XBODY,
                int(body_id),
                self._rigid_body_velocities[index],
                0,
            )

        return self._rigid_body_state_tensors

    def _grow_contact_buffers(self, required: int) -> None:
        """Grow reusable per-contact storage geometrically."""
        capacity = max(self._contact_capacity, 1)
        while capacity < required:
            capacity *= 2
        self._contact_capacity = capacity
        # Contiguous stages avoid NumPy's buffered casts into the interleaved
        # contribution array and preserve the float64 world-frame conversion.
        self._contact_frame_forces_64 = np.empty((capacity, 3), dtype=np.float64)
        self._contact_world_forces_64 = np.empty((capacity, 3), dtype=np.float64)
        self._contact_world_forces_32 = np.empty((capacity, 3), dtype=np.float32)
        self._contact_body_ids = np.empty(capacity * 2, dtype=np.int32)
        self._contact_contributions = np.empty((capacity * 2, 3), dtype=np.float32)

    def step(self) -> None:
        """Advance simulation by one timestep using mj_step."""
        self.invalidate_contact_forces()
        mujoco.mj_step(self.model, self.data)
        self._kinematics_pending = True

    def rest_worlds(self, env_ids: torch.Tensor) -> None:
        if env_ids.numel() == 0:
            return
        self.invalidate_contact_forces()
        data = self.data
        data.qpos[:] = self.model.qpos0
        for values in (data.qvel, data.qacc, data.qacc_warmstart, data.qfrc_applied, data.act, data.xfrc_applied):
            values[:] = 0.0

    def invalidate_contact_forces(self) -> None:
        """Discard the snapshot before a native step, reset, or forward dynamics call."""
        self._contact_pairs = None

    def physics_time(self) -> float:
        """Return MuJoCo's native simulation clock."""
        return float(self.data.time)

    def forward_kinematics(self) -> None:
        """Position and velocity stages only, leaving the step's accelerations and contacts."""
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)
        mujoco.mj_camlight(self.model, self.data)
        mujoco.mj_comVel(self.model, self.data)
        self._kinematics_pending = False

    def get_render_data(self, world_id: int = 0) -> mujoco.MjData:
        """Return data for rendering (already on CPU).

        Parameters
        ----------
        world_id : int, default=0
            Ignored for ClassicBackend (single environment only)

        Returns
        -------
        mujoco.MjData
            The backend's data structure (no copy needed)
        """
        return self.data

    def set_sensor_mount_pose(
        self,
        record: CameraRecord | LidarRecord,
        native_id: int,
        env_ids: torch.Tensor,
        positions: torch.Tensor,
        orientations: torch.Tensor,
    ) -> None:
        if isinstance(record, CameraRecord):
            pos, quat = self.model.cam_pos, self.model.cam_quat
        else:
            pos, quat = self.model.site_pos, self.model.site_quat
            # Compiled identity/aligned sites skip some transforms in mj_kinematics. The
            # optimization is no longer valid once their local position or orientation changes.
            self.model.site_sameframe[native_id] = 0
        pos[native_id] = positions[0].detach().cpu().numpy()
        quat[native_id] = orientations[0].detach().cpu().numpy()
        # Refresh body/site/camera poses from the current qpos, without velocity or solver work.
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_camlight(self.model, self.data)

    def create_renderers(self, cameras: list[CameraRecord]) -> None:
        # Per-camera renderer (classic only), keyed by camera NAME:
        # mujoco.Renderer is RGB XOR depth, so depth cameras get a SEPARATE depth-enabled renderer
        # (per size); MuJoCo 3.x depth is already metric meters (image-plane), so no unit scaling.
        # Resolve each compiled <camera> id here (this backend's own name->id map); the shared
        # CameraRecord holds no handle.
        if self._closed:
            raise RuntimeError("Cannot create renderers on a closed ClassicBackend")
        if self._mj_renderers:
            raise RuntimeError("ClassicBackend renderers are already configured")
        if cameras:
            required_width = max(camera.config.width for camera in cameras)
            required_height = max(camera.config.height for camera in cameras)
            framebuffer = self.model.vis.global_
            framebuffer.offwidth = max(framebuffer.offwidth, required_width)
            framebuffer.offheight = max(framebuffer.offheight, required_height)

        for cam in cameras:
            name = cam.name
            cam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, name)
            if cam_id < 0:
                raise RuntimeError(f"Camera '{name}' not found in compiled model (expected a <camera> element).")
            self._cam_ids[name] = cam_id
            self._cam_sizes[name] = (cam.config.height, cam.config.width)
            self._cam_data_types[name] = tuple(cam.config.data_types)
            for data_type in cam.config.data_types:
                self._renderer_for(name, data_type)

    def _renderer_for(self, name: str, data_type: CameraDataType) -> mujoco.Renderer:
        """This thread's renderer for ``(name, data_type)``, built on first use."""
        if data_type not in self._cam_data_types[name]:
            raise ValueError(f"Camera '{name}' does not render modality '{data_type}'.")
        key = (threading.get_ident(), name, data_type)
        renderer = self._mj_renderers.get(key)
        if renderer is None:
            height, width = self._cam_sizes[name]
            renderer = mujoco.Renderer(self.model, height=height, width=width)
            if data_type == "depth":
                renderer.enable_depth_rendering()
            self._mj_renderers[key] = renderer
        return renderer

    def close(self) -> None:
        """Close every mounted-camera renderer while its EGL context is still valid."""
        if self._closed:
            return
        self._closed = True
        failures: list[str] = []
        for (_thread, camera, data_type), renderer in self._mj_renderers.items():
            try:
                renderer.close()
            except Exception as exc:  # noqa: PERF203 - close every renderer before reporting failures.
                failures.append(f"{camera}/{data_type}: {exc!r}")
        self._mj_renderers.clear()
        self._cam_ids.clear()
        if failures:
            raise RuntimeError(f"Failed to close MuJoCo renderer(s): {'; '.join(failures)}")

    def render_cameras(self, cameras: list[CameraRecord], env_ids: torch.Tensor | None = None) -> None:
        # per-world render via the size-shared mujoco.Renderer (num_envs==1).
        # No-hit reads the global far-clip plane (vis.map.zfar * extent, set across all cameras in
        # the simulator's _create_sensors); remap it to +inf. The far value comes back ~0.1% under
        # nominal (limited depth precision), so threshold at 0.99*far.
        far_clip = float(self.model.vis.map.zfar) * float(self.model.stat.extent)
        for sensor_record in cameras:
            name = sensor_record.name
            cam_id = self._cam_ids[name]
            for dt in sensor_record.config.data_types:
                renderer = self._renderer_for(name, dt)
                data = self.get_render_data(world_id=0)
                renderer.update_scene(data, camera=cam_id, scene_option=self._sensor_scene_option)
                with sensor_record.writing(dt) as buffer:  # [1,H,W,C]; one env, so every env_ids is the whole frame
                    on_host = buffer.device.type == "cpu"
                    # rgb: [H,W,3] uint8; depth: [H,W] float32 meters. Render straight into a host buffer.
                    frame = renderer.render(
                        out=(buffer[0] if dt == "rgb" else buffer[0, ..., 0]).numpy() if on_host else None
                    )
                    if dt == "depth":
                        frame[frame >= far_clip * 0.99] = np.inf
                    if not on_host:
                        buffer.copy_(torch.from_numpy(frame).reshape(buffer.shape))

    def get_ctrl_tensor(self) -> None:
        """Classic backend doesn't support direct tensor writes.

        Returns
        -------
        None
            Indicates that torque application must use an addressed NumPy write.
        """
        return

    def compute_contact_forces(self) -> torch.Tensor:
        """Return net per-body contact forces for ALL model bodies (CPU extraction).

        Extracts contact forces from MuJoCo's contact system using mj_contactForce
        and accumulates them per body (Newton's 3rd law). Full-model-width
        [1, model.nbody, 3]; the simulator gathers robot-only rows and records them per
        substep. (Single environment for ClassicBackend.)

        Returns
        -------
        torch.Tensor
            World-frame contact forces [1, model.nbody, 3] in reusable storage.
            ``contact_pairs().body_forces`` provides an owned CPU snapshot.
        """
        if self._contact_pairs is not None:
            return self._force_tensor
        contact_count = self.data.ncon
        if contact_count > self._contact_capacity:
            self._grow_contact_buffers(contact_count)

        self._body_contact_forces_32.fill(0.0)
        contact_frames = np.asarray(self.data.contact.frame)[:contact_count].reshape(-1, 3, 3)
        geoms = np.asarray(self.data.contact.geom)[:contact_count]
        if contact_count:
            for contact_index in range(contact_count):
                mujoco.mj_contactForce(self.model, self.data, contact_index, self._contact_wrench_64)
                self._contact_frame_forces_64[contact_index] = self._contact_wrench_64[:3]

            np.matmul(
                contact_frames.transpose(0, 2, 1),
                self._contact_frame_forces_64[:contact_count, :, None],
                out=self._contact_world_forces_64[:contact_count, :, None],
            )
            np.copyto(
                self._contact_world_forces_32[:contact_count],
                self._contact_world_forces_64[:contact_count],
                casting="unsafe",
            )
            body_ids = self._contact_body_ids[: 2 * contact_count].reshape(contact_count, 2)
            np.take(self.model.geom_bodyid, geoms, out=body_ids)
            contributions = self._contact_contributions[: 2 * contact_count]
            np.negative(self._contact_world_forces_32[:contact_count], out=contributions[::2])
            np.copyto(contributions[1::2], self._contact_world_forces_32[:contact_count])
            np.add.at(
                self._body_contact_forces_32,
                self._contact_body_ids[: 2 * contact_count],
                contributions,
            )
        self._force_tensor[0].copy_(self._body_contact_forces_t)
        rigid = (geoms >= 0).all(axis=1)
        normal = contact_frames[rigid, 0] * self._contact_frame_forces_64[:contact_count][rigid, :1]
        self._contact_pairs = ContactPairForces(
            geoms=geoms[rigid].astype(np.int32),
            normal=normal.astype(np.float32),
            total=self._contact_world_forces_32[:contact_count][rigid].copy(),
            body_forces=torch.from_numpy(self._body_contact_forces_32.copy()).unsqueeze(0),
        )
        return self._force_tensor

    def contact_pairs(self) -> ContactPairForces:
        """Read the same native extraction used by the legacy body-force tensor."""
        self.compute_contact_forces()
        assert self._contact_pairs is not None
        return self._contact_pairs

    def get_applied_forces_view(self) -> npt.NDArray[Any]:
        """Get writable view for external applied forces.

        Returns direct view of MuJoCo's xfrc_applied array for applying
        external forces and torques to bodies.

        Returns
        -------
        np.ndarray
            Writable numpy array view [num_bodies, 6]
        """
        return cast("npt.NDArray[Any]", self.data.xfrc_applied)

    def set_root_state(self, env_ids: torch.Tensor, root_states: torch.Tensor, root_addrs: dict[str, Any]) -> None:
        """Set robot root states. The robot root is an actor freejoint, so this
        delegates to set_actor_state at the robot's qpos/qvel addresses.

        root_states is [num_selected_envs, 13] in holosoma format; root_addrs carries
        'robot_qpos_addr' and 'robot_qvel_addr'.
        """
        self.set_actor_state(env_ids, root_states, root_addrs["robot_qpos_addr"], root_addrs["robot_qvel_addr"])

    def get_actor_state(self, env_ids: torch.Tensor, qpos_addr: int, qvel_addr: int) -> torch.Tensor:
        """Read an actor's freejoint state from CPU qpos/qvel (single environment)."""
        assert len(env_ids) <= 1, f"ClassicBackend only supports single environment, got {len(env_ids)}"
        if len(env_ids) == 0:
            return torch.empty(0, 13, device=self.device)

        pos = self.data.qpos[qpos_addr : qpos_addr + 3]
        quat_mj = self.data.qpos[qpos_addr + 3 : qpos_addr + 7]  # [qw, qx, qy, qz]
        lin_vel = self.data.qvel[qvel_addr : qvel_addr + 3]
        ang_vel = self.data.qvel[qvel_addr + 3 : qvel_addr + 6]  # body-local
        quat_holo = mj_to_holosoma_quat(quat_mj)  # -> [qx, qy, qz, qw]
        state = torch.tensor([*pos, *quat_holo, *lin_vel, *ang_vel], dtype=torch.float32, device=self.device)
        return state.unsqueeze(0)  # [1, 13]

    def get_actor_world_state(self, env_ids: torch.Tensor, qpos_addr: int, qvel_addr: int) -> torch.Tensor:
        """:meth:`get_actor_state` with the angular velocity rotated from body-local to world frame.

        Rotated in float64 before the float32 conversion.
        """
        assert len(env_ids) <= 1, f"ClassicBackend only supports single environment, got {len(env_ids)}"
        if len(env_ids) == 0:
            return torch.empty(0, 13, device=self.device)

        qpos, qvel = self.data.qpos, self.data.qvel
        quat_mj = qpos[qpos_addr + 3 : qpos_addr + 7]  # [qw, qx, qy, qz]
        state = np.empty(13)
        state[0:3] = qpos[qpos_addr : qpos_addr + 3]
        state[3:6] = quat_mj[1:]
        state[6] = quat_mj[0]
        state[7:10] = qvel[qvel_addr : qvel_addr + 3]
        mujoco.mju_rotVecQuat(state[10:13], qvel[qvel_addr + 3 : qvel_addr + 6], quat_mj)
        return torch.from_numpy(state.astype(np.float32)).to(self.device).unsqueeze(0)  # [1, 13]

    def set_actor_state(self, env_ids: torch.Tensor, states: torch.Tensor, qpos_addr: int, qvel_addr: int) -> None:
        """Write an actor's freejoint state into CPU qpos/qvel (single environment)."""
        assert len(env_ids) <= 1, f"ClassicBackend only supports single environment, got {len(env_ids)}"
        if len(env_ids) == 0:
            return

        state = states[0]
        pos = state[:3].detach().cpu().numpy()
        quat_holo = state[3:7].detach().cpu().numpy()  # [qx, qy, qz, qw]
        lin_vel = state[7:10].detach().cpu().numpy()
        ang_vel = state[10:13].detach().cpu().numpy()
        quat_mj = holosoma_to_mj_quat(quat_holo)

        self.data.qpos[qpos_addr : qpos_addr + 3] = pos
        self.data.qpos[qpos_addr + 3 : qpos_addr + 7] = quat_mj
        self.data.qvel[qvel_addr : qvel_addr + 3] = lin_vel
        self.data.qvel[qvel_addr + 3 : qvel_addr + 6] = ang_vel
        # Caller decides whether to mj_forward (set_actor_states_by_index does so once).

    def set_static_body_world_pose(
        self,
        body_ids: list[int],
        positions: torch.Tensor,
        quats: torch.Tensor | None = None,
        env_ids: torch.Tensor | None = None,
    ) -> None:
        """Place welded (jointless) bodies at a world pose (single environment).

        Sibling of WarpBackend.set_static_body_world_pose: a static body's pose lives in the
        model's ``body_pos``/``body_quat`` (no qpos slice). ``positions`` is
        ``[len(env_ids)=1, len(body_ids), 3]``; ``quats`` (xyzw) is the matching ``[..., 4]`` or
        ``None`` to leave orientation as compiled. ``env_ids`` is ignored (single env). Works at
        setup and mid-rollout — ``mj_forward`` re-runs collision so the next ``mj_step`` sees the
        body at its new pose.
        """
        pos = positions[0].detach().cpu().numpy()  # [len(body_ids), 3]
        for i, body_id in enumerate(body_ids):
            self.model.body_pos[body_id] = pos[i]
        if quats is not None:
            # quats is a torch.Tensor here, but holosoma_to_mj_quat's return widens to the np|torch
            # union (only mypy sees the union; when torch is unstubbed it is Any and this is a no-op).
            quat_mj = holosoma_to_mj_quat(quats[0]).detach().cpu().numpy()  # type: ignore[union-attr]  # [len(body_ids), 4] wxyz
            for i, body_id in enumerate(body_ids):
                self.model.body_quat[body_id] = quat_mj[i]
        self.invalidate_contact_forces()
        mujoco.mj_forward(self.model, self.data)  # refresh xpos/xquat from the new body_pos/quat
