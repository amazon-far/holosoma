"""GPU-accelerated batched MuJoCo backend using mujoco_warp.

This backend provides GPU-accelerated parallel simulation of multiple environments
using mujoco_warp, which leverages Warp's kernel compilation and batched execution.

Key features:
- GPU-accelerated simulation via Warp kernels
- Batched parallel environments (1 to thousands)
- Zero-copy PyTorch tensor access via wp.to_torch()
- Per-body contact force computation through the public MuJoCo Warp API
- Efficient GPU->CPU sync for rendering only when needed

Optional Dependencies
---------------------
This module requires optional dependencies that are NOT installed by default:
  - warp-lang: GPU kernel compilation framework
  - mujoco-warp: MuJoCo integration with Warp

To enable GPU acceleration, reinstall with warp support:
  bash scripts/setup_mujoco.sh --with-warp

Or install dependencies manually:
  pip install warp-lang mujoco-warp

System Requirements:
  - CUDA-capable GPU required
  - CUDA toolkit installed

If these dependencies are not available, the system will gracefully fall back
to ClassicBackend (CPU-only simulation).
"""

from __future__ import annotations

from copy import copy
from typing import TYPE_CHECKING, Any

import mujoco
import mujoco_warp as mjw
import numpy as np
import numpy.typing as npt
import torch
import warp as wp
from loguru import logger

from holosoma.simulator.mujoco.backends.native_config import (
    allocation_kwargs,
    apply_warp_model,
    validate_warp_options,
    warp_extra_inputs,
    warp_option_overrides,
)
from holosoma.simulator.mujoco.geom_groups import DEFAULT_RENDER_GEOM_GROUPS
from holosoma.simulator.mujoco.native_config import effective_options
from holosoma.simulator.shared.sensor_manager import CameraRecord

from .base import IMujocoBackend, holosoma_to_mj_quat, mj_to_holosoma_quat
from .warp_bridge import WarpBridge

if TYPE_CHECKING:
    # Graph is not importable as ``wp.Graph`` for type checkers: warp's __init__ exposes it only
    # through a runtime module __getattr__. Import its defining module directly, type-check-time
    # only, so a future move of the class across warp releases can break mypy but never runtime.
    from warp.context import Graph

    from holosoma.config_types.full_sim import FullSimConfig
    from holosoma.simulator.shared.sensor_manager import LidarRecord


# Quaternion helpers on MuJoCo-convention (wxyz, scalar-first) quaternions, reimplemented locally so
# the WarpBackend does not depend on mujoco_warp's private `_src.math` module (whose internal path
# varies across mujoco_warp revisions and breaks the optional import — see backends/__init__.py).
# These are byte-for-byte equivalent to mujoco_warp's rot_vec_quat / mul_quat.
@wp.func
def _mul_quat(u: wp.quat, v: wp.quat) -> wp.quat:
    return wp.quat(
        u[0] * v[0] - u[1] * v[1] - u[2] * v[2] - u[3] * v[3],
        u[0] * v[1] + u[1] * v[0] + u[2] * v[3] - u[3] * v[2],
        u[0] * v[2] - u[1] * v[3] + u[2] * v[0] + u[3] * v[1],
        u[0] * v[3] + u[1] * v[2] - u[2] * v[1] + u[3] * v[0],
    )


@wp.func
def _rot_vec_quat(vec: wp.vec3, quat: wp.quat) -> wp.vec3:
    s = quat[0]
    u = wp.vec3(quat[1], quat[2], quat[3])
    return 2.0 * (wp.dot(u, vec) * u) + (s * s - wp.dot(u, u)) * vec + 2.0 * s * wp.cross(u, vec)


@wp.func
def _static_geom_pose(
    worldid: int,
    geomid: int,
    geom_bodyid: wp.array(dtype=wp.int32),  # type: ignore[valid-type]
    geom_pos: wp.array2d(dtype=wp.vec3),  # type: ignore[valid-type]
    geom_quat: wp.array2d(dtype=wp.quat),  # type: ignore[valid-type]
    xpos: wp.array2d(dtype=wp.vec3),  # type: ignore[valid-type]
    xquat: wp.array2d(dtype=wp.quat),  # type: ignore[valid-type]
) -> tuple[wp.vec3, wp.quat]:
    """Compose one world geom pose from its body's pose and batched local pose."""
    bodyid = geom_bodyid[geomid]
    bquat = xquat[worldid, bodyid]
    pos = xpos[worldid, bodyid] + _rot_vec_quat(geom_pos[worldid % geom_pos.shape[0], geomid], bquat)
    quat = _mul_quat(bquat, geom_quat[worldid % geom_quat.shape[0], geomid])
    return pos, quat


@wp.kernel
def _static_geom_local_to_global(
    worlds: wp.array(dtype=wp.int32),  # type: ignore[valid-type]
    geom_ids: wp.array(dtype=wp.int32),  # type: ignore[valid-type]
    geom_bodyid: wp.array(dtype=wp.int32),  # type: ignore[valid-type]
    geom_pos: wp.array2d(dtype=wp.vec3),  # type: ignore[valid-type]
    geom_quat: wp.array2d(dtype=wp.quat),  # type: ignore[valid-type]
    xpos: wp.array2d(dtype=wp.vec3),  # type: ignore[valid-type]
    xquat: wp.array2d(dtype=wp.quat),  # type: ignore[valid-type]
    geom_xpos: wp.array2d(dtype=wp.vec3),  # type: ignore[valid-type]
    geom_xquat: wp.array2d(dtype=wp.quat),  # type: ignore[valid-type]
) -> None:
    """Compose world geom poses for the given geoms and worlds.

    The composition forward kinematics applies to a geom, restricted to the given geoms/worlds,
    using the local wxyz quaternion helpers above.
    """
    # wp.tid() returns a 2-tuple for a 2D launch, but Warp's stub types the 0-arg call as a union
    # whose first member is a scalar int, so mypy reports "int not iterable" on the unpack. A
    # comment-only ignore keeps this valid in the Warp DSL (which rejects cast()).
    wi, gi = wp.tid()  # type: ignore[misc]
    worldid = worlds[wi]
    geomid = geom_ids[gi]
    pos, quat = _static_geom_pose(worldid, geomid, geom_bodyid, geom_pos, geom_quat, xpos, xquat)
    geom_xpos[worldid, geomid] = pos
    geom_xquat[worldid, geomid] = quat


@wp.kernel
def _static_geom_local_to_global_matrix(
    worlds: wp.array(dtype=wp.int32),  # type: ignore[valid-type]
    geom_ids: wp.array(dtype=wp.int32),  # type: ignore[valid-type]
    geom_bodyid: wp.array(dtype=wp.int32),  # type: ignore[valid-type]
    geom_pos: wp.array2d(dtype=wp.vec3),  # type: ignore[valid-type]
    geom_quat: wp.array2d(dtype=wp.quat),  # type: ignore[valid-type]
    xpos: wp.array2d(dtype=wp.vec3),  # type: ignore[valid-type]
    xquat: wp.array2d(dtype=wp.quat),  # type: ignore[valid-type]
    geom_xpos: wp.array2d(dtype=wp.vec3),  # type: ignore[valid-type]
    geom_xmat: wp.array2d(dtype=wp.mat33),  # type: ignore[valid-type]
) -> None:
    """Compose legacy MJWarp geom poses, with matrix orientations."""
    wi, gi = wp.tid()  # type: ignore[misc]
    worldid = worlds[wi]
    geomid = geom_ids[gi]
    pos, quat = _static_geom_pose(worldid, geomid, geom_bodyid, geom_pos, geom_quat, xpos, xquat)
    geom_xpos[worldid, geomid] = pos
    # Warp's public conversion takes xyzw, while MuJoCo stores wxyz.
    geom_xmat[worldid, geomid] = wp.quat_to_matrix(wp.quat(quat[1], quat[2], quat[3], quat[0]))


@wp.kernel
def _accumulate_contact_forces(
    active_contact_count: wp.array(dtype=wp.int32),  # type: ignore[valid-type]
    contact_worldid: wp.array(dtype=wp.int32),  # type: ignore[valid-type]
    contact_geom: wp.array(dtype=wp.vec2i),  # type: ignore[valid-type]
    geom_bodyid: wp.array(dtype=wp.int32),  # type: ignore[valid-type]
    contact_wrenches: wp.array(dtype=wp.spatial_vector),  # type: ignore[valid-type]
    body_forces: wp.array3d(dtype=float),  # type: ignore[valid-type]
) -> None:
    """Accumulate public per-contact forces into world-frame body forces."""
    contact_id = wp.tid()
    if contact_id >= active_contact_count[0]:
        return

    world_id = contact_worldid[contact_id]
    geoms = contact_geom[contact_id]
    force = wp.spatial_top(contact_wrenches[contact_id])
    for axis in range(3):
        if geoms[0] >= 0:
            wp.atomic_sub(body_forces, world_id, geom_bodyid[geoms[0]], axis, force[axis])  # type: ignore[index]
        if geoms[1] >= 0:
            wp.atomic_add(body_forces, world_id, geom_bodyid[geoms[1]], axis, force[axis])  # type: ignore[index]


def _put_model_with_heightfield_variants(model: mujoco.MjModel, variants: dict[int, npt.NDArray[np.int32]]) -> Any:
    """Upload the native model and select one heightfield asset per world."""
    if not variants:
        return mjw.put_model(model)
    world_count = len(next(iter(variants.values())))
    warp_model = mjw.put_model(model, batch_sizes={"geom_dataid": world_count})
    data_ids = np.broadcast_to(model.geom_dataid, (world_count, model.ngeom)).copy()
    for geom, assets in variants.items():
        data_ids[:, geom] = assets
    warp_model.geom_dataid.assign(data_ids)
    return warp_model


def _populate_render_heightfields(
    model: mujoco.MjModel,
    context: Any,
    variants: dict[int, npt.NDArray[np.int32]],
    enabled_groups: list[int],
) -> None:
    """Supply BVHs for batched IDs that the render context cannot infer from the host model."""
    from mujoco_warp._src.bvh import build_hfield_bvh

    mesh_ids = context.hfield_bvh_id.numpy()
    bounds = context.hfield_bounds_size.numpy()
    for geom, assets in variants.items():
        if model.geom_group[geom] not in enabled_groups:
            continue
        for asset_id in set(assets.tolist()):
            if mesh_ids[asset_id] == 0:
                mesh, _ = build_hfield_bvh(model, asset_id, constructor="cubql")
                context.hfield_registry[mesh.id] = mesh
                mesh_ids[asset_id] = mesh.id
            # The BVH uses a box that starts at the geom's Z origin. Individual tiles can start
            # above that origin because all the terrain variants use the same height range.
            bounds[asset_id] = model.hfield_size[asset_id, :3] / (1.0, 1.0, 2.0)
    context.hfield_bvh_id.assign(mesh_ids)
    context.hfield_bounds_size.assign(bounds)


class WarpBackend(IMujocoBackend):
    """GPU-accelerated batched MuJoCo backend using mujoco_warp.

    This backend wraps mujoco_warp for GPU-accelerated parallel simulation
    of multiple environments. It provides zero-copy access to simulation
    state via PyTorch tensors that share memory with Warp arrays.

    Key characteristics:
    - Multi-environment support (1 to thousands)
    - GPU-based computation via Warp kernels
    - Per-body contact force computation through the public MuJoCo Warp API
    - Zero-copy PyTorch tensor access
    - Efficient GPU->CPU sync only for rendering

    Requirements:
    - warp-lang package
    - mujoco_warp package
    - CUDA-capable GPU
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        config: FullSimConfig,
        device: str,
        *,
        heightfield_variants: dict[int, npt.NDArray[np.int32]] | None = None,
    ):
        """Initialize WarpBackend with GPU context and batched data.

        Parameters
        ----------
        model : mujoco.MjModel
            Compiled MuJoCo model
        data : mujoco.MjData
            MuJoCo data structure (used for CPU rendering only)
        config : FullSimConfig
            Full simulation configuration
        device : str
            Device string (e.g., 'cuda:0')

        Raises
        ------
        ImportError
            If warp or mujoco_warp packages are not installed
        ValueError
            If native settings are invalid or unsupported, or device is not CUDA
        RuntimeError
            If GPU initialization fails
        """
        # Contiguous canonical addresses alias native tensors; reordered addresses need gathered views.
        self._dof_views_need_gather = False
        self._heightfield_variants = heightfield_variants or {}
        super().__init__(model, data, config, device)
        warp_config = config.simulator.sim.mujoco
        overrides = effective_options(config.simulator)
        validate_warp_options(model, overrides)
        option_inputs, allocation_inputs = warp_extra_inputs(warp_config.warp)
        options = warp_option_overrides(warp_config.warp, inputs=option_inputs)
        allocation = allocation_kwargs(model, warp_config.warp, self.num_envs, inputs=allocation_inputs)

        # Import warp packages (fail fast if not available)
        try:
            import mujoco_warp as mjw
            import warp as wp
        except ImportError as e:
            raise ImportError(
                "WarpBackend requires 'warp-lang' and 'mujoco_warp' packages. "
                "Install with: pip install warp-lang mujoco-warp"
            ) from e

        # Initialize Warp runtime
        wp.init()
        self.mjw_device = wp.get_device(device)
        self.fk_graph: Graph | None = None
        if not self.mjw_device.is_cuda:
            raise ValueError(f"device={device!r}: WarpBackend requires a CUDA device")

        logger.info(f"Initializing WarpBackend: {self.num_envs} envs on {device}")

        logger.info(f"GPU memory allocation: {allocation}")

        # Create Warp model and batched data within GPU context
        with wp.ScopedDevice(self.mjw_device):
            # Upload model to GPU
            try:
                self.mjw_model = _put_model_with_heightfield_variants(model, self._heightfield_variants)
            except (ValueError, NotImplementedError) as exc:
                raise ValueError(f"simulator.config.sim.mujoco / model attributes: {exc}") from exc
            apply_warp_model(self.mjw_model, warp_config, options)
            self._lidar_render_context: Any = None
            self._lidar_render_context_groups: tuple[int, ...] | None = None
            self._sensor_refit_graphs: dict[int, Graph] = {}
            self._sensor_refit_contexts: set[int] = set()

            # Create bridge for tensor-like access to model fields (for randomization)
            self.warp_model_bridge = WarpBridge(self.mjw_model, nworld=self.num_envs)

            # Allocate batched data for parallel environments
            # Memory allocation strategy (following mujoco_warp API):
            # - nconmax: average contacts per environment, pooled across all environments
            # - njmax: hard constraint capacity per environment
            # - naconmax: total contact pool, configured explicitly or defaulting to nconmax*num_envs
            try:
                self.mjw_data = mjw.make_data(model, **allocation)
            except (ValueError, NotImplementedError) as exc:
                raise ValueError(f"simulator.config.sim.mujoco.warp allocation: {exc}") from exc

            # Create zero-copy PyTorch tensors tethered to Warp arrays
            # These tensors share memory with the Warp arrays - no copying!
            self.qpos_t = wp.to_torch(self.mjw_data.qpos)  # [num_envs, nq]
            self.actuator_force_t: torch.Tensor = wp.to_torch(self.mjw_data.actuator_force)  # [num_envs, nu]
            self.qvel_t = wp.to_torch(self.mjw_data.qvel)  # [num_envs, nv]
            self.qacc_t = wp.to_torch(self.mjw_data.qacc)  # [num_envs, nv]
            self.ctrl_t = wp.to_torch(self.mjw_data.ctrl)  # [num_envs, nu]
            self.xfrc_applied_t = wp.to_torch(self.mjw_data.xfrc_applied)  # [num_envs, nbody, 6]
            contact_capacity = int(self.mjw_data.contact.geom.shape[0])
            self._contact_ids: wp.array[Any] = wp.array(np.arange(contact_capacity), dtype=wp.int32)
            self._contact_wrenches = wp.zeros(contact_capacity, dtype=wp.spatial_vector)
            self._body_contact_forces = wp.zeros((self.num_envs, model.nbody, 3), dtype=float)
            self._body_contact_forces_t = wp.to_torch(self._body_contact_forces)

            # Rigid body state tensors (zero-copy views of the Warp data)
            self.xpos_t = wp.to_torch(self.mjw_data.xpos)  # [num_envs, nbody, 3] - positions
            self.xquat_t = wp.to_torch(self.mjw_data.xquat)  # [num_envs, nbody, 4] - orientations [w,x,y,z]
            self.cvel_t = wp.to_torch(self.mjw_data.cvel)  # [num_envs, nbody, 6] - velocities [ang(3), lin(3)]
            self.subtree_com_t = wp.to_torch(self.mjw_data.subtree_com)  # cvel reference point per root body
            self.body_rootid_t = torch.as_tensor(model.body_rootid, dtype=torch.long, device=device)

        # Keep reference to CPU data for rendering (synced on demand)
        self.render_data = data
        self._physics_time = float(data.time)
        self._closed = False
        self._cam_ids: dict[str, int] = {}
        self._render_context: Any = None
        self._render_rgb_out: dict[int, Any] = {}
        self._render_graph: Graph | None = None
        self._torch_render_stream: torch.cuda.Stream | None = None

        # Expand the per-world model fields BEFORE capturing the step graph, so the graph (and the
        # collision kernels that read m.geom_friction / m.body_mass etc. per world) reference the
        # SAME per-world arrays the runtime writers update. expand_model_fields reallocates these
        # arrays; doing it after capture would leave the captured kernels reading the single-world
        # copy while domain-randomization / static-move writes hit the new (orphaned) array: the
        # value would read back changed but never affect the stepped dynamics. Idempotent, so the
        # later prepare_fields()/in-place writes never reallocate.
        #
        # The list = body_pos/body_quat (set_static_body_world_pose) PLUS every field a
        # @mujoco_required_field randomization term writes (geom_friction / body_mass / body_inertia
        # / body_ipos / joint dof_* and jnt_stiffness). prepare_manager_fields() runs AFTER
        # prepare_sim()/capture in the managed flow, so a DR field expanded only there would be
        # orphaned from the captured graph; pinning the full set here keeps runtime randomization
        # affecting the live simulation on Warp.
        if self.num_envs > 1:
            from .randomization import expand_model_fields

            _PER_WORLD_FIELDS = [
                "body_pos",
                "body_quat",  # set_static_body_world_pose (kinematic relocation)
                "geom_friction",
                "geom_solref",
                "geom_solimp",  # material DR (friction + solver vectors)
                "body_mass",
                "body_inertia",
                "body_ipos",
                "dof_damping",  # mass/inertia/com/damping DR
                "dof_frictionloss",
                "dof_armature",
                "jnt_stiffness",  # joint friction/armature/stiffness DR
                # cam_pos so a world-mount camera (worldbody child, cam_bodyid==0) can be placed at
                # each env's origin. The camlight kernel (inside the captured step graph) reads
                # cam_pos per world to compute cam_xpos, so it MUST be expanded before capture;
                # initialize_camera_mounts() then writes each env's origin post-capture (same pre-expand /
                # post-write pattern as body_pos + set_static_body_world_pose).
                "cam_pos",
                "cam_quat",
                "site_pos",
                "site_quat",  # runtime sensor mounting offsets; expand before graph capture
            ]
            with wp.ScopedDevice(self.mjw_device):
                expand_model_fields(self.mjw_model, nworld=self.num_envs, fields_to_expand=_PER_WORLD_FIELDS)
            self.warp_model_bridge.clear_cache()

        # Cache zero-copy views only after expansion. Runtime writes keep these array addresses
        # stable for both the physics and render graphs and reuse the native stream.
        self._camera_mount_arrays = (wp.to_torch(self.mjw_model.cam_pos), wp.to_torch(self.mjw_model.cam_quat))
        self._lidar_mount_arrays = (wp.to_torch(self.mjw_model.site_pos), wp.to_torch(self.mjw_model.site_quat))
        self.wp_stream = wp.get_stream(self.mjw_device)
        self.torch_stream = wp.stream_to_torch(self.wp_stream)
        self._last_torch_consumer = torch.cuda.current_stream(self.device)

        # Capture simulation step as CUDA graph for optimal performance
        # This eliminates per-kernel launch overhead (~20-30 kernels per step)
        # and enables GPU pipelining, providing 5-10x speedup
        logger.info("Capturing CUDA graph for simulation step...")
        with wp.ScopedStream(self.wp_stream):
            with wp.ScopedCapture(stream=self.wp_stream) as capture:
                mjw.step(self.mjw_model, self.mjw_data)
                self._body_contact_forces.zero_()
                mjw.contact_force(
                    self.mjw_model,
                    self.mjw_data,
                    self._contact_ids,
                    True,
                    self._contact_wrenches,
                )
                wp.launch(
                    _accumulate_contact_forces,
                    dim=self._contact_ids.shape[0],
                    inputs=[
                        self.mjw_data.nacon,
                        self.mjw_data.contact.worldid,
                        self.mjw_data.contact.geom,
                        self.mjw_model.geom_bodyid,
                        self._contact_wrenches,
                    ],
                    outputs=[self._body_contact_forces],
                )
            self.step_graph = capture.graph
            # Captured after the model-field expansion above, for the same reason as the step graph.
            with wp.ScopedCapture(stream=self.wp_stream) as capture:
                self._launch_forward_kinematics()
            self.fk_graph = capture.graph
        logger.info("CUDA graph captured successfully")

        logger.info(
            f"WarpBackend initialized: {model.nbody} bodies, {model.nq} qpos, {model.nv} qvel, {model.nu} actuators"
        )

    def initialize_state(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        """Initialize GPU state from CPU data after construction.

        This syncs the initial state set by _set_robot_initial_state()
        and _set_initial_joint_angles() to GPU tensors, overriding the
        default qpos0 values from the MJCF model.

        Parameters
        ----------
        model : mujoco.MjModel
            MuJoCo model (for context)
        data : mujoco.MjData
            CPU MjData with initial state to copy to GPU
        """
        import mujoco_warp as mjw
        import numpy as np
        import warp as wp

        logger.info("Syncing initial state from CPU to GPU...")

        consumer = self.wait_for_torch()
        with wp.ScopedStream(self.wp_stream):
            # Copy qpos and qvel from CPU to GPU for all environments
            # Tile the state across all environments
            qpos_cpu = np.tile(data.qpos, (self.num_envs, 1))
            qvel_cpu = np.tile(data.qvel, (self.num_envs, 1))
            time_cpu = np.full(self.num_envs, data.time, dtype=np.float32)

            wp.copy(self.mjw_data.qpos, wp.array(qpos_cpu, dtype=float))
            wp.copy(self.mjw_data.qvel, wp.array(qvel_cpu, dtype=float))
            wp.copy(self.mjw_data.time, wp.array(time_cpu, dtype=float))

            # Compute forward kinematics to update derived quantities
            # (body positions, orientations, etc.)
            mjw.forward(self.mjw_model, self.mjw_data)

        consumer.wait_stream(self.torch_stream)
        self._physics_time = float(data.time)
        logger.info("Initial state synced to GPU successfully")

    def forward_kinematics(self) -> None:
        """FK-only refresh: recompute body poses/velocities and geom/camera poses from qpos/qvel, no dynamics.

        Runs ``mjw.kinematics`` + ``com_pos`` + ``camlight`` + ``com_vel`` (body poses, the
        ``subtree_com``/``cvel`` the body-velocity read uses, and the renderer's geom/camera poses)
        rather than full ``mjw.forward`` —
        forward's solver/collision stages allocate per call and are useless without a step.
        Launched as a CUDA graph captured next to the step graph, into the same mjw_data, and ordered with
        Torch's current stream; ``mjw_data.time`` is untouched (only integrators advance it).
        """
        import warp as wp

        consumer = self.wait_for_torch()
        with wp.ScopedStream(self.wp_stream):
            if self.fk_graph is None:
                self._launch_forward_kinematics()
            else:
                wp.capture_launch(self.fk_graph, stream=self.wp_stream)
        consumer.wait_stream(self.torch_stream)
        self._kinematics_pending = False

    def _launch_forward_kinematics(self) -> None:
        mjw.kinematics(self.mjw_model, self.mjw_data)
        mjw.com_pos(self.mjw_model, self.mjw_data)
        mjw.camlight(self.mjw_model, self.mjw_data)
        mjw.com_vel(self.mjw_model, self.mjw_data)

    def wait_for_torch(self) -> torch.cuda.Stream:
        """Order native writes after current inputs and the prior consumer's queued reads."""
        consumer = torch.cuda.current_stream(self.device)
        if self._last_torch_consumer != consumer:
            self.torch_stream.wait_stream(self._last_torch_consumer)
        self.torch_stream.wait_stream(consumer)
        self._last_torch_consumer = consumer
        return consumer

    def step(self) -> None:
        """Advance batched simulation by one timestep using CUDA graph.

        Launches the pre-captured CUDA graph containing all simulation kernels.
        This eliminates per-kernel launch overhead (~20-30 kernels/step) and
        provides 5-10x speedup compared to individual kernel launches.

        Device-side waits order Torch inputs and previous shared-buffer reads with the solve.
        The host does not wait for GPU completion.
        """
        import warp as wp

        consumer = self.wait_for_torch()
        with wp.ScopedStream(self.wp_stream):
            wp.capture_launch(self.step_graph, stream=self.wp_stream)
        consumer.wait_stream(self.torch_stream)
        self._physics_time += float(self.model.opt.timestep)
        self._kinematics_pending = True

    def physics_time(self) -> float:
        """Return the logical time of the simulation steps enqueued on the GPU."""
        return self._physics_time

    def model_for_viewer(self) -> mujoco.MjModel:
        """Give the interactive viewer its own asset selection when worlds use different shapes."""
        return copy(self.model) if self._heightfield_variants else self.model

    def select_viewer_world(self, model: mujoco.MjModel, world_id: int) -> None:
        for geom, assets in self._heightfield_variants.items():
            model.geom_dataid[geom] = assets[world_id]

    def get_render_data(self, world_id: int = 0) -> mujoco.MjData:
        """Sync GPU data to CPU for rendering.

        Copies state from the specified environment from GPU to CPU for
        visualization. This is the only operation that requires GPU->CPU
        synchronization.

        CRITICAL: We must synchronize BEFORE copying GPU→CPU to ensure the
        GPU has completed all pending work. Without this, we would copy
        stale/incomplete data from a previous frame.

        Parameters
        ----------
        world_id : int, default=0
            Which environment to sync for visualization (0 to num_envs-1)

        Returns
        -------
        mujoco.MjData
            CPU MjData with state from the specified environment
        """
        import mujoco_warp as mjw
        import warp as wp

        # Validate world_id
        if world_id < 0 or world_id >= self.num_envs:
            logger.warning(f"Invalid world_id {world_id}, clamping to [0, {self.num_envs - 1}]")
            world_id = max(0, min(world_id, self.num_envs - 1))

        with wp.ScopedDevice(self.mjw_device):
            # CRITICAL: Synchronize GPU before copying to CPU
            # This ensures all GPU kernels have completed and data is ready
            wp.synchronize()

            # Now safe to copy GPU→CPU with guaranteed fresh data
            mjw.get_data_into(self.render_data, self.model, self.mjw_data, world_id=world_id)

        return self.render_data

    def begin_sensor_render(self) -> None:
        """Reset per-frame BVH refit tracking before cameras and LiDARs render."""
        self._sensor_refit_contexts.clear()

    def prepare_lidar_ray_context(self, enabled_geom_groups: list[int]) -> Any:
        """Return a current BVH shared by all due LiDAR queries."""
        with wp.ScopedDevice(self.mjw_device):
            groups = tuple(enabled_geom_groups)
            camera_context = getattr(self, "_render_context", None)
            if set(groups).issubset(DEFAULT_RENDER_GEOM_GROUPS) and camera_context is not None:
                context = camera_context
            else:
                if self._lidar_render_context is None:
                    self._lidar_render_context = self._create_render_context(
                        enabled_geom_groups=list(groups),
                        cam_active=[False] * self.model.ncam,
                        use_textures=False,
                        use_shadows=False,
                    )
                    self._lidar_render_context_groups = groups
                elif self._lidar_render_context_groups != groups:
                    raise RuntimeError("MuJoCo LiDAR geom groups changed after the render context was created.")
                context = self._lidar_render_context

            context_id = id(context)
            if context_id in self._sensor_refit_contexts:
                return context
            graph = self._sensor_refit_graphs.get(context_id)
            if graph is None:
                with wp.ScopedCapture() as capture:
                    mjw.refit_bvh(self.mjw_model, self.mjw_data, context)
                graph = capture.graph
                self._sensor_refit_graphs[context_id] = graph
            wp.capture_launch(graph)
            self._sensor_refit_contexts.add(context_id)
        return context

    def _create_render_context(self, *, enabled_geom_groups: list[int], **options: Any) -> Any:
        context = mjw.create_render_context(
            self.model, nworld=self.num_envs, enabled_geom_groups=enabled_geom_groups, **options
        )
        if self._heightfield_variants:
            _populate_render_heightfields(self.model, context, self._heightfield_variants, enabled_geom_groups)
        return context

    def create_renderers(self, cameras: list[CameraRecord]) -> None:
        if self._closed:
            raise RuntimeError("Cannot create renderers on a closed WarpBackend")

        # Appearance flags are GLOBAL to the shared render context (not per-camera);
        # validate_camera_dict already rejected any cross-camera conflict, so
        # collecting each set (non-None) value is unambiguous regardless of order. None => default.
        render_options: dict[str, Any] = {}
        for cam in cameras:
            for attr in ("use_shadows", "use_textures", "use_precomputed_rays"):
                value = getattr(cam.config.mujoco, attr)
                if value is not None:
                    render_options[attr] = value

        # Per-camera modality flags in ACTIVE-camera space. cam_active is left unset, so
        # create_render_context keeps every model camera active and the active index equals the
        # MuJoCo camera id. Resolve each compiled <camera> id here into this backend's own name->id
        # map (the shared CameraRecord holds no handle). create_render_context allocates an output
        # buffer + write address for a (camera, modality) ONLY if its flag is True at creation
        # (io.py: rgb_adr/depth_adr stay -1 otherwise). render_cameras() can then only toggle these
        # flags DOWN to the due subset, not up, so this enables the UNION of every modality each
        # camera will ever produce. render_seg stays off: holosoma cameras only produce rgb/depth.
        ncam = self.model.ncam
        self._cam_ids = {}
        rgb_flags = [False] * ncam
        depth_flags = [False] * ncam
        for cam in cameras:
            name = cam.name
            cam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, name)
            if not 0 <= cam_id < ncam:
                raise RuntimeError(
                    f"Camera '{name}' not found in compiled model (mj_name2id -> {cam_id}); "
                    "expected a <camera> element with active id in [0, ncam)."
                )
            self._cam_ids[name] = cam_id
            if "rgb" in cam.config.data_types:
                rgb_flags[cam_id] = True
            if "depth" in cam.config.data_types:
                depth_flags[cam_id] = True

        with wp.ScopedDevice(self.mjw_device):
            self._render_context = self._create_render_context(
                render_rgb=rgb_flags,
                render_depth=depth_flags,
                render_seg=False,
                enabled_geom_groups=list(DEFAULT_RENDER_GEOM_GROUPS),
                **render_options,
            )
            # Preallocate per-camera output buffers (reused each render), keyed by active id
            # (== MuJoCo cam id, from self._cam_ids). Keyed by id, not a positional list, because
            # camera ids need not be a contiguous 0..n-1 range (the model may hold non-sensor
            # cameras), and only the modalities a camera actually produces get a buffer.
            self._render_rgb_out = {
                self._cam_ids[cam.name]: wp.zeros(
                    (self.num_envs, cam.config.height, cam.config.width), dtype=wp.vec3, device=self.mjw_device
                )
                for cam in cameras
                if "rgb" in cam.config.data_types
            }
            self._depth_far = max(c.config.far for c in cameras)
            self._torch_render_stream = torch.cuda.ExternalStream(wp.get_stream(self.mjw_device).cuda_stream)
        self._render_graph = None

    def close(self) -> None:
        """Release Warp rendering ownership after pending device work completes."""
        if self._closed:
            return
        self._closed = True

        with wp.ScopedDevice(self.mjw_device):
            wp.synchronize()

        self.step_graph = None
        self.fk_graph = None
        self._render_graph = None
        self._render_rgb_out.clear()
        self._render_context = None
        self._lidar_render_context = None
        self._lidar_render_context_groups = None
        self._sensor_refit_graphs.clear()
        self._sensor_refit_contexts.clear()
        self._torch_render_stream = None
        self._cam_ids.clear()

    def render_cameras(self, cameras: list[CameraRecord], env_ids: torch.Tensor | None = None) -> None:
        assert self._torch_render_stream is not None
        consumer_stream = torch.cuda.current_stream(self.device)
        with wp.ScopedDevice(self.mjw_device):
            # Toggle the per-camera modality flags DOWN to just the cameras due this step. These are
            # device wp.array("ncam", bool) kernel inputs (NOT wp.static), so mutating their contents
            # here (outside any graph capture) makes mjw.render render a different subset with no
            # recompile. wp.array has no item/slice assignment, so build host masks and .assign().
            # Only modalities the context was CREATED with may be enabled (create_renderers enabled
            # the union); enabling one that was False at creation would write to an unallocated (-1)
            # address. Cameras absent from `due` keep their last buffer below; render() clears the
            # shared output every call (render.py), so a non-due camera's slice is wiped, not stale.
            ncam = self.model.ncam
            rgb_mask: npt.NDArray[np.bool_] = np.zeros(ncam, dtype=bool)
            depth_mask: npt.NDArray[np.bool_] = np.zeros(ncam, dtype=bool)
            for cam in cameras:
                cam_id = self._cam_ids[cam.name]
                if "rgb" in cam.config.data_types:
                    rgb_mask[cam_id] = True
                if "depth" in cam.config.data_types:
                    depth_mask[cam_id] = True
            self._render_context.render_rgb.assign(rgb_mask)
            self._render_context.render_depth.assign(depth_mask)

            # Capture refit_bvh + render into a CUDA graph once, replay thereafter.
            # Eager mjw.render rebuilds its scene-specialized megakernel closure per
            # call (~300 ms CPU of warp codegen hashing, even with a warm kernel
            # cache); graph replay skips that. The mask .assign() above mutates device
            # array contents the captured kernels read by reference, so the per-step
            # camera subset still applies.
            if self._render_graph is None:
                with wp.ScopedCapture() as capture:
                    mjw.refit_bvh(self.mjw_model, self.mjw_data, self._render_context)
                    mjw.render(self.mjw_model, self.mjw_data, self._render_context)
                self._render_graph = capture.graph
            wp.capture_launch(self._render_graph)
            self._sensor_refit_contexts.add(id(self._render_context))

            # The float render buffers are reused. Convert them on Warp's stream so the next render
            # cannot overwrite one while Torch is reading it, then hand the outputs to the caller's
            # Torch stream with a GPU-side wait rather than synchronizing the entire device. The
            # camera outputs are rewritten in place, so first wait for readers of the previous frame.
            self._torch_render_stream.wait_stream(consumer_stream)
            with torch.cuda.stream(self._torch_render_stream):
                for cam in cameras:
                    cam_id = self._cam_ids[cam.name]
                    if "rgb" in cam.config.data_types:
                        mjw.get_rgb(self._render_context, cam_id, self._render_rgb_out[cam_id])
                        rgb_f = wp.to_torch(self._render_rgb_out[cam_id])  # [N,H,W,3] float32 in [0,1]
                        with cam.writing("rgb", env_ids) as rgb:
                            if env_ids is None:
                                rgb.copy_(rgb_f.clamp_(0.0, 1.0).mul_(255.0).round_())
                            else:
                                rgb[env_ids] = rgb_f[env_ids].clamp_(0.0, 1.0).mul_(255.0).round_().to(torch.uint8)
                    if "depth" in cam.config.data_types:
                        # mjw.get_depth writes clamp(val/depth_scale, 0, 1): a normalized [0,1] image,
                        # NOT meters. Pass depth_scale=depth_far so [0,far]->[0,1], then multiply back by
                        # far to recover meters across the full range. No-hit comes back 0 ->
                        # remap to +inf (the no-hit sentinel).
                        with cam.writing("depth", env_ids) as depth:  # [N,H,W,1]
                            # A row subset renders into scratch, so other envs keep their frame.
                            target = depth if env_ids is None else torch.empty_like(depth)
                            mjw.get_depth(self._render_context, cam_id, self._depth_far, wp.from_torch(target[..., 0]))
                            target.mul_(self._depth_far).masked_fill_(target <= 0, float("inf"))
                            if env_ids is not None:
                                depth[env_ids] = target[env_ids]
        consumer_stream.wait_stream(self._torch_render_stream)

    def get_ctrl_tensor(self) -> torch.Tensor:
        """Return control tensor for direct zero-copy writing.

        Returns
        -------
        torch.Tensor
            Control tensor [num_envs, nu] sharing memory with Warp array
        """
        return self.ctrl_t

    def compute_contact_forces(self) -> torch.Tensor:
        """Return net per-body contact forces for ALL model bodies (GPU, zero-copy).

        The captured step graph extracts contacts through the public
        ``mujoco_warp.contact_force`` API and accumulates them by body. The
        simulator gathers robot-only rows and records them per substep.

        Returns
        -------
        torch.Tensor
            Contact forces [num_envs, model.nbody, 3].
        """
        self.wait_for_torch().wait_stream(self.torch_stream)
        return self._body_contact_forces_t

    def get_applied_forces_view(self) -> torch.Tensor:
        """Get writable view for external applied forces (GPU tensor).

        Returns zero-copy PyTorch tensor for applying external forces and
        torques to bodies directly on the GPU.

        Returns
        -------
        torch.Tensor
            Writable GPU tensor [num_envs, num_bodies, 6]
            - [:, :, 0:3] = forces [fx, fy, fz]
            - [:, :, 3:6] = torques [tx, ty, tz]
        """
        return self.xfrc_applied_t

    def get_rigid_body_state_views(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Get zero-copy views of rigid body states from GPU.

        Returns native PyTorch tensors that share memory with Warp arrays,
        eliminating the need for CPU↔GPU synchronization or tensor allocation
        when body state is read.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
            (positions, orientations, linear_vel, angular_vel):
            - positions: [num_envs, num_bodies, 3] - body positions
            - orientations: [num_envs, num_bodies, 4] - quaternions in [x,y,z,w] format
            - linear_vel: [num_envs, num_bodies, 3] - linear velocities
            - angular_vel: [num_envs, num_bodies, 3] - angular velocities
        """
        # Position: already in correct format
        positions = self.xpos_t  # [N, nbody, 3]

        # Orientation: convert MuJoCo [w,x,y,z] → holosoma [x,y,z,w]
        orientations = mj_to_holosoma_quat(self.xquat_t)  # [N, nbody, 4]

        # cvel is expressed in world orientation but referenced at each kinematic tree's subtree
        # COM. Translate its linear component to xpos so pose and velocity describe the same link
        # frame, matching mj_objectVelocity(..., mjOBJ_XBODY, ..., flg_local=0).
        angular_vel = self.cvel_t[..., 0:3]  # [N, nbody, 3]
        root_com = self.subtree_com_t[:, self.body_rootid_t]
        linear_vel = self.cvel_t[..., 3:6] + torch.cross(angular_vel, positions - root_com, dim=-1)

        return positions, orientations, linear_vel, angular_vel

    def set_root_state(self, env_ids: torch.Tensor, root_states: torch.Tensor, root_addrs: dict[str, Any]) -> None:
        """Set robot root states. The robot root is an actor freejoint, so this
        delegates to set_actor_state at the robot's qpos/qvel addresses.

        root_states is [num_selected_envs, 13] in holosoma format; root_addrs carries
        'robot_qpos_addr' and 'robot_qvel_addr'.
        """
        self.set_actor_state(env_ids, root_states, root_addrs["robot_qpos_addr"], root_addrs["robot_qvel_addr"])

    def _batched_slice(self, env_ids: torch.Tensor, addr: int, size: int) -> tuple[torch.Tensor, torch.Tensor]:
        """(row, col) advanced-index tensors selecting [env_ids, addr:addr+size] as [N, size]."""
        n = len(env_ids)
        rows = env_ids.unsqueeze(1).expand(n, size)
        cols = (torch.arange(size, device=env_ids.device) + addr).unsqueeze(0).expand(n, size)
        return rows, cols

    def get_actor_state(self, env_ids: torch.Tensor, qpos_addr: int, qvel_addr: int) -> torch.Tensor:
        """Read a per-env actor freejoint state from GPU storage (zero stale snapshot)."""
        pose = self.qpos_t[self._batched_slice(env_ids, qpos_addr, 7)]  # [N, 7] = [xyz, qw,qx,qy,qz]
        vel = self.qvel_t[self._batched_slice(env_ids, qvel_addr, 6)]  # [N, 6] = [v(3), w(3)] body-local ang
        quat_holo = mj_to_holosoma_quat(pose[:, 3:7])
        return torch.cat([pose[:, :3], quat_holo, vel], dim=1)  # [N, 13]

    def set_actor_state(self, env_ids: torch.Tensor, states: torch.Tensor, qpos_addr: int, qvel_addr: int) -> None:
        """Write a per-env actor freejoint state to GPU storage (not a no-op on GPU)."""
        # qpos freejoint slice is [pos(3), quat_mj(4)]; qvel is [lin(3), ang(3)], contiguous.
        pose = torch.cat([states[:, :3], holosoma_to_mj_quat(states[:, 3:7])], dim=1)  # [N, 7]
        self.qpos_t[self._batched_slice(env_ids, qpos_addr, 7)] = pose
        self.qvel_t[self._batched_slice(env_ids, qvel_addr, 6)] = states[:, 7:13]
        # No mj_forward call - next step() will handle forward kinematics

    def rest_worlds(self, env_ids: torch.Tensor) -> None:
        self.qpos_t[env_ids] = torch.as_tensor(self.model.qpos0, dtype=self.qpos_t.dtype, device=self.qpos_t.device)
        native = (self.mjw_data.qacc_warmstart, self.mjw_data.qfrc_applied, self.mjw_data.act)
        for values in (self.qvel_t, self.qacc_t, self.xfrc_applied_t, *map(wp.to_torch, native)):
            values[env_ids] = 0.0

    def set_static_body_world_pose(
        self,
        body_ids: list[int],
        positions: torch.Tensor,
        quats: torch.Tensor | None = None,
        env_ids: torch.Tensor | None = None,
    ) -> None:
        """Place welded (jointless) bodies at a per-env world pose.

        Welded bodies have no qpos slice; their world pose lives in the model's ``body_pos`` /
        ``body_quat``, expanded per-world (the mechanism randomization uses). ``positions`` is
        ``[len(env_ids), len(body_ids), 3]``; ``quats`` (xyzw) the matching ``[..., 4]`` or
        ``None`` to leave orientation as compiled; ``env_ids`` selects the worlds (default: all).

        ``body_pos``/``body_quat`` are expanded per-world in ``__init__`` before graph capture, so
        the writes here are in-place into the arrays the captured graph references.
        ``mjw.forward`` runs outside the graph, into the same data the graph uses, so the next
        ``step()`` sees the new pose. Forward kinematics does not refresh a welded geom's collision
        pose, so :meth:`_sync_static_geom_xpos` refreshes these bodies' native geom pose arrays.
        """
        import warp as wp

        from .randomization import expand_model_fields

        fields = ["body_pos"] + (["body_quat"] if quats is not None else [])
        expand_model_fields(self.mjw_model, nworld=self.num_envs, fields_to_expand=fields)
        self.warp_model_bridge.clear_cache()

        body_pos = wp.to_torch(self.mjw_model.body_pos)  # [num_envs, nbody, 3], shares GPU memory
        if env_ids is None:
            body_pos[:, body_ids, :] = positions.to(body_pos.dtype)
        else:
            # Advanced index the selected worlds: env_ids[:, None] broadcasts against body_ids.
            body_pos[env_ids.to(body_pos.device)[:, None], body_ids, :] = positions.to(body_pos.dtype)
        if quats is not None:
            body_quat = wp.to_torch(self.mjw_model.body_quat)  # [num_envs, nbody, 4] wxyz
            # quats is a torch.Tensor here, but holosoma_to_mj_quat's return widens to the np|torch
            # union (only mypy sees the union; when torch is unstubbed it is Any and this is a no-op).
            quat_mj = holosoma_to_mj_quat(quats).to(body_quat.dtype)  # type: ignore[union-attr]
            if env_ids is None:
                body_quat[:, body_ids, :] = quat_mj
            else:
                body_quat[env_ids.to(body_quat.device)[:, None], body_ids, :] = quat_mj
        with wp.ScopedDevice(self.mjw_device):
            import mujoco_warp as mjw

            mjw.forward(self.mjw_model, self.mjw_data)  # refresh xpos/xquat from the new body_pos/quat

        self._sync_static_geom_xpos(body_ids, env_ids)

    def set_sensor_mount_pose(
        self,
        record: CameraRecord | LidarRecord,
        native_id: int,
        env_ids: torch.Tensor,
        positions: torch.Tensor,
        orientations: torch.Tensor,
    ) -> None:
        """Write captured model arrays in place, with stream ordering and only the required FK.

        No array expansion/rebinding, graph recapture or device-wide synchronization. The caller
        stream waits for the native pose update so immediate rendering sees it. This is a runtime
        update outside capture; shared validation performs host checks before reaching this writer.
        """
        stream = self.torch_stream
        consumer = self.wait_for_torch()
        with torch.cuda.stream(stream), wp.ScopedStream(self.wp_stream):
            pos, quat = self._camera_mount_arrays if isinstance(record, CameraRecord) else self._lidar_mount_arrays
            pos[env_ids, native_id] = positions.to(pos)
            quat[env_ids, native_id] = orientations.to(quat)
            # A caller may have just changed qpos, or stepped the integrator. Refresh all poses
            # consistently before immediate rendering, without com_pos/com_vel or solver work.
            mjw.kinematics(self.mjw_model, self.mjw_data)
            mjw.camlight(self.mjw_model, self.mjw_data)
        consumer.wait_stream(stream)

    def _sync_static_geom_xpos(self, body_ids: list[int], env_ids: torch.Tensor | None) -> None:
        """Refresh geom poses for ``body_ids`` and their world-welded descendants, per world.

        Forward kinematics skips world-static geoms, so it never recomposes their collision pose
        from a moved body. This launches the same composition over just these geoms, reading the
        per-env ``xpos``/``xquat`` forwarded above.
        """
        import warp as wp

        geom_ids = self._geom_ids_for_bodies(body_ids)
        if geom_ids.shape[0] == 0:  # type: ignore[attr-defined]
            return
        worlds = (
            wp.from_torch(torch.arange(self.num_envs, dtype=torch.int32, device=self.device), dtype=wp.int32)
            if env_ids is None
            else wp.from_torch(env_ids.to(self.device, torch.int32).contiguous(), dtype=wp.int32)
        )
        m, d = self.mjw_model, self.mjw_data
        if hasattr(d, "geom_xquat"):
            kernel, rotation = _static_geom_local_to_global, d.geom_xquat
        else:
            kernel, rotation = _static_geom_local_to_global_matrix, d.geom_xmat
        with wp.ScopedDevice(self.mjw_device):
            wp.launch(
                kernel,
                dim=(worlds.shape[0], geom_ids.shape[0]),  # type: ignore[attr-defined]
                inputs=[worlds, geom_ids, m.geom_bodyid, m.geom_pos, m.geom_quat, d.xpos, d.xquat],
                outputs=[d.geom_xpos, rotation],
            )

    def _geom_ids_for_bodies(self, body_ids: list[int]) -> object:
        """Cached geom ids for ``body_ids`` and their world-welded descendants."""
        import warp as wp

        cache: dict[tuple[int, ...], object] | None = getattr(self, "_static_geom_id_cache", None)
        if cache is None:
            cache = {}
            self._static_geom_id_cache = cache
        key = tuple(body_ids)
        if key not in cache:
            selected_body_ids = set(body_ids)
            ids: list[int] = []
            # Native body order visits parents first. Expand only through world-welded
            # descendants: articulated geoms already receive normal forward kinematics.
            for body_id in range(self.model.nbody):
                if body_id not in selected_body_ids:
                    if (
                        self.model.body_weldid[body_id] != 0
                        or int(self.model.body_parentid[body_id]) not in selected_body_ids
                    ):
                        continue
                    selected_body_ids.add(body_id)
                adr = int(self.model.body_geomadr[body_id])
                ids.extend(range(adr, adr + int(self.model.body_geomnum[body_id])))
            with wp.ScopedDevice(self.mjw_device):
                cache[key] = wp.array(ids, dtype=wp.int32)
        return cache[key]
