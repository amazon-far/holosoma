"""MuJoCo scene manager."""

from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import blake2b
from itertools import combinations

import mujoco
import mujoco.viewer
import numpy as np
import numpy.typing as npt
import trimesh
from loguru import logger

from holosoma.config_types.robot import RobotConfig
from holosoma.config_types.scene import HeightfieldConfig, ObjectConfig, PhysicsConfig, SceneFileConfig
from holosoma.config_types.sensor import CameraSensorConfig, LidarSensorConfig
from holosoma.config_types.simulator import MujocoXMLFilterCfg, SimulatorInitConfig
from holosoma.managers.terrain.base import TerrainTermBase
from holosoma.simulator.mujoco.articulation_addressing import add_missing_dof_motors, validate_dof_joint_types
from holosoma.simulator.mujoco.geom_groups import tag_compiled_robot_geom_groups
from holosoma.simulator.mujoco.native_config import apply_fields, apply_world_config
from holosoma.simulator.mujoco.raycast import native_lidar_exclusion
from holosoma.simulator.shared.asset_format import select_asset_format
from holosoma.simulator.shared.heightfield import sample_heightfield
from holosoma.utils.path import resolve_asset_path

CAMERA_MOUNT_SITE_PREFIX = "holosoma_camera_mount_"
LIDAR_MOUNT_SITE_PREFIX = "holosoma_lidar_mount_"
LIDAR_FILTER_SITE_PREFIX = "holosoma_lidar_filter_"


@dataclass
class ActorSpecMeta:
    """Element inventory of a single actor, captured from its isolated ``MjSpec``.

    Recorded BEFORE the spec is attached/merged, when it holds only this actor's
    elements, so membership is unambiguous. Disambiguating in the merged model by
    prefix would be unsafe: an object prefix like ``"robot_decoy_"`` startswith-collides
    with the robot prefix ``"robot_"``, and object joints are indistinguishable from
    robot DOFs by name alone.

    Names are the actor's *clean* (unprefixed) names; the compiled-model name is
    ``prefix + name``. The root freejoint is excluded (it may be unnamed, e.g. t1's)
    and is resolved structurally by ``_resolve_freejoint_addrs``.
    """

    prefix: str
    root_body: str
    # Robot/actor bodies in spec (DFS) order, excluding the implicit worldbody.
    body_names: list[str] = field(default_factory=list)
    # Named, non-free joints only (the actor's actuated DOFs).
    dof_joint_names: list[str] = field(default_factory=list)
    # Named actuators.
    actuator_names: list[str] = field(default_factory=list)


class MujocoSceneManager:
    """Compositional world builder using MjSpec for MuJoCo simulations.

    This class provides a compositional approach to building MuJoCo simulation worlds
    by combining terrain, lighting, materials, and robots using the MjSpec API.
    It handles terrain generation, collision configuration, and robot integration
    while maintaining proper scene composition order.

    The scene manager supports multiple terrain types (plane, heightfield, trimesh)
    and provides automatic collision configuration based on robot self-collision settings.
    """

    def __init__(self, simulator_config: SimulatorInitConfig) -> None:
        """Initialize the scene manager with simulator configuration.

        Parameters
        ----------
        simulator_config : SimulatorConfig
            Simulator configuration containing physics and rendering parameters.
        """
        self.world_spec = mujoco.MjSpec()
        self.simulator_config = simulator_config
        self.world_spec.copy_during_attach = True
        self._setup_world_options(simulator_config)
        # Actor name -> prefixed root-body name, for resolving each actor's freejoint
        # by exact body (avoids prefix-startswith collisions like "a_" vs "a_b_").
        self.robot_root_body: str | None = None  # Set when adding robot
        # Standalone (rigid or articulated) object name -> prefixed root body name.
        self.rigid_object_root_bodies: dict[str, str] = {}
        # Per articulated object, its element inventory captured pre-attach (see ActorSpecMeta).
        self.articulated_object_meta: dict[str, ActorSpecMeta] = {}
        # Scene-file (1->N) bodies: registered name -> (prefixed root body, is_static).
        # A multi-body file is attached once (preserving inter-body relative poses); each
        # top-level body becomes its own actor, free (has freejoint) or static (jointless).
        self.scene_file_bodies: dict[str, tuple[str, bool]] = {}
        # Robot element inventory captured from its isolated spec pre-attach.
        # Single source of truth for robot element membership; see ActorSpecMeta.
        self.robot_spec_meta: ActorSpecMeta | None = None  # Set when adding robot
        self.terrain_geom_name: str | None = None
        self.ray_link_sites: dict[str, str] = {}
        # Samples are written after compilation, which would normalize each asset separately.
        self._heightfield_samples: dict[str, npt.NDArray[np.float32]] = {}
        self._heightfield_variant_names: dict[str, tuple[str, ...]] = {}

    def _setup_world_options(self, simulator_config: SimulatorInitConfig) -> None:
        """Configure world specification options from simulator config.

        Parameters
        ----------
        simulator_config : SimulatorConfig
            Simulator configuration containing physics parameters.
        """
        # TODO: expose to Mujoco-specific config
        self.world_spec.option.gravity = [0, 0, -9.81]
        self.world_spec.option.timestep = 1.0 / simulator_config.sim.fps

    def add_materials(self) -> None:
        """Add standard materials and textures to the world specification.

        Creates a chequered texture and grid material that can be applied
        to terrain and other geometric elements for visual enhancement.
        """

        self.world_spec.add_texture(
            name="skybox",
            type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
            builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
            width=512,
            height=3072,
            rgb1=[0.3, 0.5, 0.7],  # Light blue
            rgb2=[0.0, 0.0, 0.0],  # Black
        )

        # Add chequered texture
        self.world_spec.add_texture(
            name="chequered",
            type=mujoco.mjtTexture.mjTEXTURE_2D,
            builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
            mark=mujoco.mjtMark.mjMARK_EDGE,
            markrgb=[0.8, 0.8, 0.8],
            width=300,
            height=300,
            rgb1=[0.2, 0.3, 0.4],
            rgb2=[0.1, 0.2, 0.3],
        )

        grid_material = self.world_spec.add_material(name="grid", texrepeat=[5, 5], reflectance=0.2)
        grid_material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "chequered"

        # Add a solid gray material with moderate specular response for meshes without textures
        self.world_spec.add_material(
            name="solid_gray",
            rgba=[0.3, 0.3, 0.3, 1.0],
            specular=0.2,
            reflectance=0.2,
            shininess=0.2,
            metallic=0.1,
            emission=1.0,
        )

    def apply_render(self) -> None:
        """Set MuJoCo's global visual options — the camera headlight, global light orientation, and
        horizon haze."""
        headlight = self.world_spec.visual.headlight
        headlight.diffuse = [0.6, 0.6, 0.6]
        headlight.ambient = [0.4, 0.4, 0.4]
        headlight.specular = [0.0, 0.0, 0.0]
        self.world_spec.visual.global_.azimuth = -130
        self.world_spec.visual.global_.elevation = -20
        self.world_spec.visual.rgba.haze = [0.15, 0.25, 0.35, 1.0]

    def add_terrain(self, terrain_state: TerrainTermBase, num_envs: int) -> None:
        """Add terrain to the world specification with extensible dispatch.

        Creates terrain using the TerrainTermBase class and converts it to the
        appropriate MuJoCo representation (plane, heightfield, or trimesh).
        Automatically configures collision properties for robot interaction.

        Parameters
        ----------
        cfg : TerrainConfig
            Terrain configuration specifying mesh type, dimensions, and properties.
        num_envs : int
            Number of environments (affects terrain layout planning).
        """

        geom: mujoco.MjSpec.Geom | None = None
        if terrain_state.mesh_type == "plane":
            geom = self._create_ground_plane(terrain_state)
        elif terrain_state.mesh_type in ["trimesh"]:
            # Use heightfield to reduce penetrations (vs. trimesh/geom mesh)
            geom = self._create_hfield(terrain_state)
        elif terrain_state.mesh_type in ["load_obj"]:
            geom = self._create_trimesh(terrain_state)
        elif terrain_state.mesh_type is None:
            logger.info("Terrain is none")  # type: ignore[unreachable]
        else:
            raise ValueError("Terrain mesh type not recognised. Allowed types are [None, plane, heightfield, trimesh]")

        if geom is not None:
            self.terrain_geom_name = geom.name
            # Monkey-patch Mujoco geom into our terrain manager for convenience
            terrain_state.geom = geom  # type: ignore[attr-defined]

            # Set environment collision properties so robot self_collision flag works
            # Environment collision class
            terrain_state.geom.contype = 2  # type: ignore[attr-defined]
            # Only collide with robot (class 1)
            terrain_state.geom.conaffinity = 1  # type: ignore[attr-defined]

            # Hide the terrain visual while keeping its collider: zero-alpha rgba stops the geom from
            # drawing but leaves contype/conaffinity untouched. The geom's rgba overrides any
            # material/default color.
            if terrain_state.hide_visual:
                terrain_state.geom.rgba = [0.0, 0.0, 0.0, 0.0]  # type: ignore[attr-defined]

    def _create_ground_plane(self, terrain_state: TerrainTermBase) -> mujoco.MjSpec.Geom:
        """Create a ground plane terrain geometry.

        Returns
        -------
        mujoco.MjSpec.Geom
            Ground plane geometry with configured physics properties.
        """
        # Create ground plane with hardcoded parameters and physics properties
        return self.world_spec.worldbody.add_geom(
            name=terrain_state.name,
            type=mujoco.mjtGeom.mjGEOM_PLANE,
            # Size=0 is rendered infinitely. Collision plane is always infinite.
            # Note: size.z is actually the rendered spacing betweeh the grid
            #       subdivisions (to improve lighting, shadows).
            size=[0, 0, 0.05],
            pos=[0, 0, 0],
            material="grid",
            friction=[
                # Ignore terrain config until we expose Mujoco-specific parameters
                0.7,  # reasonable default
                0.005,  # reasonable default
                0.001,  # reasonable default
            ],  # [sliding, torsional, rolling]
            solimp=[0.99, 0.99, 0.01, 0.5, 2],  # 5 elements: [dmin, dmax, width, midpoint, power]
            solref=[0.001, 1],  # 2 elements: [timeconst, dampratio]
        )

    def _create_trimesh(self, terrain_state: TerrainTermBase) -> mujoco.MjSpec.Geom:
        """Create MuJoCo mesh terrain matching shared Terrain class behavior."""

        if terrain_state.mesh is None:
            raise ValueError("Terrain mesh data is required when using trimesh terrain type.")

        mesh_name = self._add_mesh(self.world_spec, "terrain", terrain_state.mesh)

        return self.world_spec.worldbody.add_geom(
            name=terrain_state.name,
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname=mesh_name,
            pos=[0.0, 0.0, 0.0],
            material="solid_gray",
            friction=[
                # Ignore terrain config until we expose Mujoco-specific parameters
                0.7,  # reasonable default
                0.005,  # reasonable default
                0.001,  # reasonable default
            ],  # [sliding, torsional, rolling]
            solimp=[0.99, 0.99, 0.01, 0.5, 2],
            solref=[0.001, 1],
        )

    @staticmethod
    def _add_mesh(spec: mujoco.MjSpec, name: str, mesh: trimesh.Trimesh) -> str:
        vertices = np.asarray(mesh.vertices, dtype=np.float32)
        faces = np.asarray(mesh.faces, dtype=np.int32)
        if not vertices.size or not faces.size:
            raise ValueError(f"Mesh {name!r} has no faces.")
        mesh_spec = spec.add_mesh(name=name)
        mesh_spec.uservert = vertices.flatten()
        mesh_spec.userface = faces.flatten()
        mesh_spec.smoothnormal = False
        return name

    def _create_hfield(self, terrain_state: TerrainTermBase) -> mujoco.MjSpec.Geom:
        """Create MuJoCo heightfield terrain from procedural terrain data.

        Converts the heightfield data from the terrain generator into a MuJoCo
        heightfield asset and geom. This avoids the convex hull simplification
        that occurs with trimesh terrain.

        Returns
        -------
        mujoco.MjSpec.Geom
            Heightfield geometry with configured physics properties.
        """
        terrain = terrain_state.terrain
        if not hasattr(terrain, "_height_field_raw"):
            raise ValueError("Terrain does not have heightfield data")

        # Get heightfield parameters from terrain
        height_data: npt.NDArray[np.float32] = np.asarray(terrain._height_field_raw, dtype=np.float32)
        vertical_scale = terrain._vertical_scale
        border_size = terrain._border_size
        total_length = terrain._total_length
        total_width = terrain._total_width

        # Apply vertical scaling to height data (convert from int16 indices to meters)
        height_data_scaled = height_data * vertical_scale

        # Handle negative heights: shift to make non-negative (MuJoCo requirement)
        min_height = height_data_scaled.min()
        z_offset = 0.0
        if min_height < 0:
            height_data_scaled = height_data_scaled - min_height + 1e-9
            z_offset = min_height
            logger.info(f"Shifted heightfield by {-min_height:.3f}m to ensure non-negative heights")

        max_height = height_data_scaled.max()
        min_height_final = height_data_scaled.min()

        # Calculate size parameters for MuJoCo hfield
        # size = [x_half, y_half, HEIGHT_RANGE, z_baseline]
        # Note: nrow/ncol are swapped for correct orientation
        height_range = max_height - min_height_final

        # Create heightfield asset
        hfield_spec = self.world_spec.add_hfield(name="terrain")
        hfield_spec.nrow = height_data.shape[1]  # swap: cols become rows
        hfield_spec.ncol = height_data.shape[0]  # swap: rows become cols
        hfield_spec.size = [0.5 * total_length, 0.5 * total_width, height_range, min_height_final]
        # MuJoCo expects raw elevation data in column-major (Fortran) order
        hfield_spec.userdata = height_data_scaled.flatten(order="F").tolist()

        logger.info(
            f"Created heightfield: {hfield_spec.nrow}x{hfield_spec.ncol},"
            f" size=[{0.5 * total_length:.2f}, {0.5 * total_width:.2f}, {height_range:.3f}, {min_height_final:.3f}]"
        )

        # Create heightfield geom, positioned to match terrain coordinate system
        return self.world_spec.worldbody.add_geom(
            name=terrain_state.name,
            type=mujoco.mjtGeom.mjGEOM_HFIELD,
            hfieldname=hfield_spec.name,
            pos=[
                0.5 * total_length - border_size,
                0.5 * total_width - border_size,
                z_offset if z_offset < 0 else 0.0,
            ],
            friction=[
                # Ignore terrain config until we expose Mujoco-specific parameters
                0.7,  # reasonable default
                0.005,  # reasonable default
                0.001,  # reasonable default
            ],  # [sliding, torsional, rolling]
            solimp=[0.99, 0.99, 0.01, 0.5, 2],
            solref=[0.001, 1],
        )

    def add_robot(
        self,
        terrain_state: TerrainTermBase | None,
        robot_config: RobotConfig,
        xml_filter: MujocoXMLFilterCfg | None = None,
        prefix: str = "robot_",
    ) -> None:
        """Add robot from XML file with namespace prefix and optional filtering.

        Loads a robot from its XML specification, applies optional filtering to
        remove scene elements (lights, ground), configures collision settings,
        and attaches it to the world with a namespace prefix.

        Parameters
        ----------
        robot_config : RobotConfig
            Robot configuration containing asset path and collision settings.
        xml_filter : MujocoXMLFilterCfg | None
            Optional XML filtering configuration to remove unwanted elements.
        prefix : str
            Namespace prefix for robot elements (default: "robot_").
        """
        robot_xml_path = resolve_asset_path(robot_config.asset.xml_file, robot_config.asset.asset_root)

        logger.info(f"Adding robot from: {robot_xml_path} with prefix: {prefix}")
        self.robot_model_path = robot_xml_path
        robot_spec = mujoco.MjSpec.from_file(robot_xml_path)

        removed_floor_names: set[str] = set()
        if xml_filter and xml_filter.enable:
            if terrain_state is None and xml_filter.remove_ground:
                removed_floor_names = {
                    geom.name
                    for geom in robot_spec.worldbody.geoms
                    if self._is_ground_geom(geom, xml_filter.ground_names)
                }
            robot_spec = self._filter_worldbody(robot_spec, xml_filter)

        if terrain_state is None:
            # Remove explicit pairs that reference a filtered or legacy floor.
            legacy_floor_names = set((xml_filter or MujocoXMLFilterCfg()).ground_names)
            floor_names = removed_floor_names | legacy_floor_names
            for pair in list(robot_spec.pairs):
                if any(
                    name in floor_names and robot_spec.geom(name) is None for name in (pair.geomname1, pair.geomname2)
                ):
                    robot_spec.delete(pair)

        if terrain_state is None or (hasattr(terrain_state, "geom") and terrain_state.geom):
            # Leave collision masks authored on the robot in legacy fake-terrain mode.
            self._apply_collision_settings(robot_spec, robot_config)

        # Resolve one physical root with mobility matching the robot configuration.
        fixed = robot_config.asset.fix_base_link
        root_body = self._ensure_single_root_body(robot_spec, robot_config.asset.robot_type, free=not fixed)
        # Every non-free joint must be a named hinge/slide (one qpos/dof address per DOF); a DOF joint
        # without a motor of its name gets one.
        validate_dof_joint_types(robot_spec, robot_config.asset.robot_type)
        add_missing_dof_motors(robot_spec, robot_config.asset.robot_type)

        # Apply the robot's shared link_physics (geom material/density) to every link body via the
        # same seam objects use, before attach/compile so it lands in root_model before put_model.
        # No-op unless link_physics/overrides are configured.
        self._apply_physics_to_links(robot_spec, robot_config.asset.link_physics, robot_config.asset.robot_type)

        # Capture the robot's element inventory before attach (see ActorSpecMeta).
        self.robot_spec_meta = self._capture_spec_meta(robot_spec, prefix, root_body)
        self.robot_config = robot_config

        # A floating robot attaches at a unit frame; its initial pose is set later via qpos. A fixed
        # robot has no qpos, so its init_state pose is baked into the attach frame (same as a fixed
        # rigid object; config orientation is wxyz, which MjSpec frames use).
        frame = self.world_spec.worldbody.add_frame()
        if fixed:
            frame.pos = list(robot_config.init_state.position)
            frame.quat = list(robot_config.init_state.orientation)  # [w, x, y, z]
        self.world_spec.attach(robot_spec, frame=frame, prefix=prefix)

        # Store the prefixed root-body name for the simulator's freejoint resolution. (Robot
        # element membership / name maps come from robot_spec_meta, captured above, not a prefix.)
        self.robot_root_body = f"{prefix}{root_body}"

    def add_object(
        self,
        name: str,
        obj_config: ObjectConfig,
        supported_formats: list[str],
        xml_filter: MujocoXMLFilterCfg | None = None,
        scene_asset_root: str | None = None,
    ) -> None:
        """Add a standalone rigid or articulated object to the world (before compile).

        A free object (``fixed=False``) gets a free joint so it can move and is
        addressed via its qpos slice. A static object (``fixed=True``) is attached to
        the world with no joint (an authored root freejoint is dropped), so it holds its
        pose; it has no qpos slice and its pose is read from xpos. The asset format is
        chosen by ``supported_formats`` preference order via ``select_asset_format``.

        An articulated object keeps the joints below its root: each must be a named hinge or slide and gets a
        torque motor as a robot DOF does, its physics applies to every link, and its element inventory is recorded in
        :attr:`articulated_object_meta` for joint addressing after compile. Its links collide with each
        other except across a joint.

        Parameters
        ----------
        name : str
            Actor name (the ObjectRegistry key); used as the attach prefix.
        obj_config : ObjectConfig
            Object configuration: asset file(s), pose, and ``fixed`` flag.
        supported_formats : list[str]
            Asset formats this backend loads, in preference order (the simulator's
            ``get_supported_scene_formats()``).
        xml_filter : MujocoXMLFilterCfg | None
            Optional worldbody filtering (lights/ground).
        scene_asset_root : str | None
            Scene-level asset root fallback for relative paths.
        """
        _, asset_rel = select_asset_format(obj_config, supported_formats)
        # Resolve under the per-object asset_root, falling back to the scene's.
        asset_path = resolve_asset_path(asset_rel, obj_config.asset_root or scene_asset_root)
        prefix = f"{name}_"

        logger.info(f"Adding object '{name}' from: {asset_path} with prefix: {prefix}")
        obj_spec = mujoco.MjSpec.from_file(asset_path)

        if xml_filter and getattr(xml_filter, "enable", False):
            # Asset files may carry their own lights/ground; strip them like the robot.
            obj_spec = self._filter_worldbody(obj_spec, xml_filter)

        # Resolve one physical root with mobility matching the object configuration.
        root_body = self._ensure_single_root_body(obj_spec, name, free=not obj_config.fixed)

        # Apply the per-object physics override (shared PhysicsConfig) before attach, while the spec
        # still holds only this object's elements.
        root = obj_spec.worldbody.bodies[0]
        articulated = bool(obj_config.dof_names)
        if articulated:
            validate_dof_joint_types(obj_spec, name)
            add_missing_dof_motors(obj_spec, name)
            self._apply_physics_to_links(obj_spec, obj_config.physics, name)
            if obj_config.fixed:
                for index, body in enumerate(obj_spec.worldbody.find_all(mujoco.mjtObj.mjOBJ_BODY)):
                    if not body.name:
                        body.name = f"link_{index}"  # contact excludes name their bodies
                # MuJoCo filters parent-child contacts except where the parent is welded to the world: the
                # root and its jointless descendants. Exclude those pairs so connected links never collide,
                # as in PhysX.
                welded = [root]
                while welded:
                    parent = welded.pop()
                    for child in parent.bodies:
                        exclude = obj_spec.add_exclude()
                        exclude.bodyname1, exclude.bodyname2 = parent.name, child.name
                        if not child.joints:
                            welded.append(child)
        else:
            self._apply_physics_to_body(root, obj_config.physics, name)
        if not obj_config.fixed:
            # A free object's configured pose is its root body's world pose (what its freejoint qpos
            # holds), so an authored root offset is cleared and qpos0 equals the configured pose.
            root.pos = [0.0, 0.0, 0.0]
            root.quat = [1.0, 0.0, 0.0, 0.0]
            root.alt.type = mujoco.mjtOrientation.mjORIENTATION_QUAT

        # Attach at the configured pose (config orientation is wxyz, which MjSpec frames use).
        # A static object has no qpos, so this is its pose; a free object's qpos0 starts here.
        frame = self.world_spec.worldbody.add_frame()
        frame.pos = list(obj_config.position)
        frame.quat = list(obj_config.orientation)  # [w, x, y, z]
        if articulated:
            self.articulated_object_meta[name] = self._capture_spec_meta(obj_spec, prefix, root_body)
        self.world_spec.attach(obj_spec, frame=frame, prefix=prefix)

        # Store the prefixed root-body name for addressing (freejoint or static pose).
        self.rigid_object_root_bodies[name] = f"{prefix}{root_body}"

    def add_heightfield(self, name: str, config: HeightfieldConfig, training_seed: int, num_envs: int) -> None:
        """Add a native heightfield actor and optional shapes for the other Warp worlds."""
        if name == "robot" or name in self.scene_file_bodies or name in self.rigid_object_root_bodies:
            raise ValueError(f"Heightfield actor name '{name}' is already in use.")

        num_variants = num_envs if config.per_environment else 1
        tile = sample_heightfield(config, name, training_seed, env_id=0)
        samples = np.empty((num_variants, tile.length * tile.width), dtype=np.float32)
        shape_indices: list[int] = []
        shape_hashes: dict[bytes, int] = {}
        unique_shapes = 0
        for env_id in range(num_variants):
            if env_id:
                tile = sample_heightfield(config, name, training_seed, env_id)
            row = tile.height_field_raw.astype(np.float32).flatten(order="F")
            digest = blake2b(row, digest_size=16).digest()
            index = shape_hashes.get(digest)
            if index is None or not np.array_equal(samples[index], row):
                index = unique_shapes
                samples[index] = row
                shape_hashes[digest] = index
                unique_shapes += 1
            shape_indices.append(index)
        samples = samples[:unique_shapes]
        samples *= config.vertical_scale
        bottom = float(samples.min())
        extent = max(float(samples.max()) - bottom, 1e-6)
        samples -= bottom
        samples /= extent

        # All shapes fit the source geometry's bounds. Only the asset ID varies by world.
        asset_names = tuple(f"{name}_heights_{index}" for index in range(unique_shapes))
        empty_samples = [0.0] * samples.shape[1]
        for asset_name, elevations in zip(asset_names, samples, strict=True):
            self.world_spec.add_hfield(
                name=asset_name,
                nrow=tile.length,
                ncol=tile.width,
                size=[config.size / 2, config.size / 2, extent, 0.1],
                userdata=empty_samples,
            )
            self._heightfield_samples[asset_name] = elevations
        body = self.world_spec.worldbody.add_body(name=f"{name}_heightfield", pos=list(config.position))
        geom = body.add_geom(
            name=f"{name}_surface",
            type=mujoco.mjtGeom.mjGEOM_HFIELD,
            hfieldname=asset_names[0],
            pos=[0.0, 0.0, bottom],
            friction=[0.7, 0.005, 0.001],
            solimp=[0.99, 0.99, 0.01, 0.5, 2],
            solref=[0.001, 1],
        )
        if not config.visible:
            geom.rgba = [0.0, 0.0, 0.0, 0.0]
        self._apply_physics_to_body(body, config.physics, name)
        self.rigid_object_root_bodies[name] = body.name
        if unique_shapes > 1:
            self._heightfield_variant_names[geom.name] = tuple(asset_names[index] for index in shape_indices)

    def heightfield_variants(self, model: mujoco.MjModel) -> dict[int, npt.NDArray[np.int32]]:
        """Return geom IDs and the corresponding heightfield asset for each world."""
        return {
            model.geom(name).id: np.asarray([model.hfield(asset).id for asset in assets], dtype=np.int32)
            for name, assets in self._heightfield_variant_names.items()
        }

    def add_scene_file(
        self,
        scene_file_name: str,
        scene_file: SceneFileConfig,
        supported_formats: list[str],
        xml_filter: MujocoXMLFilterCfg | None = None,
        scene_asset_root: str | None = None,
    ) -> None:
        """Add a multi-body scene file to the world (before compile), 1->N.

        The whole file is attached once at the file's configured world pose, so MjSpec
        composes that pose with each body's authored relative pose (preserving inter-body
        offsets) into the compiled model. Each top-level worldbody body becomes its own
        actor named ``{scene_file_name}_{body}``: a body with a free joint registers free
        (its composed world pose lives in its freejoint qpos0), a jointless body registers
        static (pose read from xpos). The per-body classification comes from the file's own
        structure, never from config.

        Parameters
        ----------
        scene_file_name : str
            File-scope namespace (the SceneConfig.scene_files key); registered bodies are
            ``{scene_file_name}_{body}``.
        scene_file : SceneFileConfig
            Scene-file config: asset path(s) and world pose.
        supported_formats : list[str]
            Asset formats this backend loads, in preference order (the simulator's
            ``get_supported_scene_formats()``).
        xml_filter : MujocoXMLFilterCfg | None
            Optional worldbody filtering (lights/ground).
        scene_asset_root : str | None
            Scene-level asset root fallback for relative paths.
        """
        fmt, asset_rel = select_asset_format(scene_file, supported_formats)
        asset_path = resolve_asset_path(asset_rel, scene_file.asset_root or scene_asset_root)
        prefix = f"{scene_file_name}_"

        logger.info(f"Adding scene file '{scene_file_name}' from: {asset_path} ({fmt}) with prefix: {prefix}")
        spec = mujoco.MjSpec.from_file(asset_path)
        if xml_filter and getattr(xml_filter, "enable", False):
            spec = self._filter_worldbody(spec, xml_filter)

        bodies = list(spec.worldbody.bodies)
        if not bodies:
            raise ValueError(f"Scene file '{scene_file_name}' ({asset_path}) has no top-level bodies.")

        # Apply the include/exclude subset filter (shared SceneFileConfig.should_include, identical
        # on every backend). A dropped body is deleted from the spec before attach so it never
        # reaches the compiled model (the whole file is attached at once, so there's no per-body
        # skip after attach). Bodies that pass continue to classification below.
        included = [b for b in bodies if scene_file.should_include(b.name)]
        for body in bodies:
            if body not in included:
                spec.delete(body)
        if not included:
            raise ValueError(
                f"Scene file '{scene_file_name}' ({asset_path}): include/exclude patterns selected "
                f"no bodies (include={scene_file.include_patterns}, "
                f"exclude={scene_file.exclude_patterns}; candidates={[b.name for b in bodies]})."
            )

        # Per-object mobility overrides take precedence over the authored root-joint structure.
        body_is_static: dict[str, bool] = {}
        for body in included:
            if body.name in body_is_static:
                raise ValueError(
                    f"Scene file '{scene_file_name}' has duplicate top-level body '{body.name}'; "
                    "body names must be unique within a file."
                )
            has_freejoint = any(j.type == mujoco.mjtJoint.mjJNT_FREE for j in body.joints)
            is_static = scene_file.resolve_fixed(body.name, structural_default=not has_freejoint)
            self._set_root_joint(spec, body, free=not is_static)
            # Apply per-body physics before attaching the scene file.
            self._apply_physics_to_body(body, scene_file.resolve_physics(body.name), f"{scene_file_name}_{body.name}")
            # Per-body world-frame position offset. body.pos is relative to the attach frame, so
            # rotate the world offset into the frame's local space (conjugate of the file
            # orientation) before adding. Identity orientation => a plain add.
            offset = scene_file.resolve_position_offset(body.name)
            if offset is not None:
                local_offset = np.zeros(3)
                conj_quat: npt.NDArray[np.float64] = np.array(scene_file.orientation, dtype=float)  # wxyz
                mujoco.mju_negQuat(conj_quat, conj_quat)
                mujoco.mju_rotVecQuat(local_offset, np.array(offset, dtype=float), conj_quat)
                body.pos = [body.pos[0] + local_offset[0], body.pos[1] + local_offset[1], body.pos[2] + local_offset[2]]
            body_is_static[body.name] = is_static

        # Attach the whole file once at its world pose; MjSpec composes the frame pose
        # with each body's relative pose (free bodies' composed pose lands in qpos0).
        frame = self.world_spec.worldbody.add_frame()
        frame.pos = list(scene_file.position)
        frame.quat = list(scene_file.orientation)  # [w, x, y, z]
        self.world_spec.attach(spec, frame=frame, prefix=prefix)

        for body_name, is_static in body_is_static.items():
            actor_name = f"{scene_file_name}_{body_name}"
            self.scene_file_bodies[actor_name] = (f"{prefix}{body_name}", is_static)

    def add_cameras(
        self,
        cameras: dict[str, CameraSensorConfig],
        robot_prefix: str | None = None,
    ) -> None:
        """Add mounted cameras to the world spec as ``<camera>`` children, before compile.

        A camera is a child of its mount body, so MuJoCo's kinematics follow that body
        natively. MuJoCo's camera optical frame is ``-Z`` forward, ``+Y`` up, matching
        holosoma's convention, and MjSpec quaternions are ``[w,x,y,z]`` (w-first), matching
        the config-layer convention, so the mount offset applies with no conversion here.

        Call after the robot/scene bodies are attached and before ``compile()``.

        Parameters
        ----------
        cameras : dict[str, CameraSensorConfig]
            Camera configs to create, keyed by sensor name (the --sensor dict keys).
        robot_prefix : str | None
            Deprecated compatibility argument. When set, it must match the robot prefix captured
            during composition; sensor resolution always uses the captured metadata.
        """
        for cam_name, cam in cameras.items():
            mount = cam.mount
            if mount.target_kind == "world":
                # Free-floating: child of the worldbody, so pos/quat are the pose in the env frame.
                body = self.world_spec.worldbody
            else:
                if (
                    mount.target_kind == "robot_link"
                    and robot_prefix is not None
                    and self.robot_spec_meta is not None
                    and robot_prefix != self.robot_spec_meta.prefix
                ):
                    raise ValueError(
                        f"Camera '{cam_name}' received robot_prefix='{robot_prefix}', but the composed "
                        f"robot uses '{self.robot_spec_meta.prefix}'."
                    )
                body_name = self.resolve_sensor_body_name(mount.target_kind, mount.target)
                body = self.world_spec.body(body_name)
                if body is None:
                    raise ValueError(
                        f"Camera '{cam_name}' mounts on body '{body_name}' (kind={mount.target_kind}, "
                        f"target='{mount.target}') which is not present in the compiled scene."
                    )
            # MjSpec camera: child of the mount body, fovy in degrees, resolution [W,H].
            # pos is the mount-frame offset; quat is the w-first mount orientation as-is.
            camera = body.add_camera(
                name=cam_name,
                pos=list(mount.position),
                quat=list(mount.orientation),  # [w,x,y,z], applied directly (MjSpec is w-first)
                fovy=cam.vertical_fov,  # MuJoCo's fovy is the vertical FOV in degrees
                resolution=[cam.width, cam.height],
                mode=mujoco.mjtCamLight.mjCAMLIGHT_FIXED,
            )
            if cam.intrinsics is not None:
                # A nonzero sensor size switches MuJoCo from fovy to intrinsics.
                focal, principal, sensor_size = cam.intrinsics.to_mujoco(cam.width, cam.height)
                camera.sensor_size = list(sensor_size)
                camera.focal_pixel = list(focal)
                camera.principal_pixel = list(principal)
            # A site's transform survives fixed-body fusion, including on MuJoCo versions whose
            # camera fusion drops the child-frame transform. Keep a compile-time reference for
            # runtime mount updates in the originally configured link/actor frame.
            body.add_site(
                name=f"{CAMERA_MOUNT_SITE_PREFIX}{cam_name}",
                pos=list(mount.position),
                quat=list(mount.orientation),
                size=[0.001, 0.001, 0.001],
                rgba=[0.0, 0.0, 0.0, 0.0],
            )

    def add_lidar_sites(self, lidars: dict[str, LidarSensorConfig]) -> None:
        """Add mount frames and compile-time body-owner markers for native MuJoCo LiDARs."""
        for lidar_name, lidar in lidars.items():
            mount = lidar.mount
            if mount.target_kind == "world":
                body = self.world_spec.worldbody
            else:
                body_name = self.resolve_sensor_body_name(mount.target_kind, mount.target)
                body = self.world_spec.body(body_name)
                if body is None:
                    raise ValueError(
                        f"LiDAR '{lidar_name}' mounts on body '{body_name}' (kind={mount.target_kind}, "
                        f"target='{mount.target}') which is not present in the compiled scene."
                    )
            body.add_site(
                name=f"{LIDAR_MOUNT_SITE_PREFIX}{lidar_name}",
                pos=list(mount.position),
                quat=list(mount.orientation),
                type=mujoco.mjtGeom.mjGEOM_SPHERE,
                size=[0.001, 0.0, 0.0],
                rgba=[0.0, 0.0, 0.0, 0.0],
            )

            selector = native_lidar_exclusion(lidar.ray_targets("mujoco"))
            kind, _, target = (selector or "").partition(":")
            if kind in ("robot_link", "actor_root"):
                filter_body_name = self.resolve_sensor_body_name("actor" if kind == "actor_root" else kind, target)
                filter_body = self.world_spec.body(filter_body_name)
                if filter_body is None:
                    raise ValueError(
                        f"LiDAR '{lidar_name}' filters body '{filter_body_name}' "
                        f"(kind={kind}, target='{target}') "
                        "which is not present in the composed scene."
                    )
                filter_body.add_site(
                    name=f"{LIDAR_FILTER_SITE_PREFIX}{lidar_name}",
                    type=mujoco.mjtGeom.mjGEOM_SPHERE,
                    size=[0.001, 0.0, 0.0],
                    rgba=[0.0, 0.0, 0.0, 0.0],
                )

    def resolve_sensor_body_name(self, target_kind: str, target: str) -> str:
        """Resolve a sensor body reference to its composed-spec body name.

        ``robot_link`` -> a prefixed robot link (name the root link to mount on the base);
        ``actor`` -> a registered rigid-object / scene-file body. Robot-link membership is
        checked against the robot's captured element inventory so a bad link name fails loud.
        """
        if target_kind == "robot_link":
            meta = self.robot_spec_meta
            if meta is None:
                raise ValueError(f"Sensor mount target_kind='robot_link' (link '{target}') but no robot was added.")
            from holosoma.utils.articulation_names import validate_asset_names

            validate_asset_names([target], meta.body_names, kind="body")
            return f"{meta.prefix}{target}"
        if target_kind == "actor":
            if target in self.rigid_object_root_bodies:
                return self.rigid_object_root_bodies[target]
            if target in self.scene_file_bodies:
                return self.scene_file_bodies[target][0]
            raise ValueError(
                f"Sensor mount actor '{target}' is not a registered scene object. "
                f"Known actors: {[*self.rigid_object_root_bodies, *self.scene_file_bodies]}."
            )
        raise ValueError(f"Unknown sensor mount target_kind '{target_kind}'.")

    def _apply_physics_to_body(
        self, body: mujoco.MjSpec.Body, physics: PhysicsConfig | None, name: str, *, apply_mass: bool = True
    ) -> None:
        """Apply a ``PhysicsConfig`` onto an MjSpec body before compile. Shared by scene objects
        and robot links.

        Applies the cross-backend core (``density`` kg/m³, and ``mass`` kg when ``apply_mass``) plus
        MuJoCo's own geom-level sub-config (``physics.mujoco``: friction/solref/solimp/condim). The
        other engines' sub-configs (``physx``/``isaacsim``) do not apply to MuJoCo and
        are ignored.

        ``mass`` sets the body's explicit mass (``explicitinertial`` so MuJoCo keeps it rather than
        recomputing from geom density); ``density`` and contact props apply to every geom.
        Collision-mask overrides skip visual-only geoms. ``None`` keeps authored values.

        ``apply_mass=False`` skips the ``mass`` write. It is passed when applying the whole-robot
        ``link_physics`` default to every link, where one mass on every link is meaningless (the
        config validator forbids ``mass`` on that default; this is the matching guard at the apply
        site). A per-link override that sets ``mass`` is applied with the default ``apply_mass=True``
        on its single target body.
        """
        if physics is None:
            return

        if apply_mass and physics.mass is not None:
            body.mass = physics.mass
            body.explicitinertial = True
            logger.debug(f"Set explicit mass={physics.mass} on '{name}'")

        mj = physics.mujoco
        for geom in body.geoms:
            if physics.density is not None:
                geom.density = physics.density
            if mj is not None:
                apply_fields(geom, mj, f"physics.{name}.mujoco")

    def _apply_physics_to_links(self, spec: mujoco.MjSpec, physics: PhysicsConfig | None, label: str) -> None:
        """Apply ``physics`` to every link body of an articulation's spec (a robot or an object), before attach.

        ``physics`` applies to all links, so it is applied with ``apply_mass=False``: one mass on every link is
        meaningless (the configs reject ``mass`` here; this is the matching guard at the apply site). Runs
        pre-compile, so it is baked into ``root_model`` before ``WarpBackend.put_model`` and the captured step graph.
        """
        for body in spec.worldbody.find_all(mujoco.mjtObj.mjOBJ_BODY):
            self._apply_physics_to_body(body, physics, f"{label}/{body.name or '<unnamed>'}", apply_mass=False)

    def _validate_robot_collision_masks(self, model: mujoco.MjModel, root_body_id: int) -> None:
        """Reject mask overrides that permit self-contact after native body filtering."""
        asset = self.robot_config.asset
        native = asset.link_physics.mujoco if asset.link_physics is not None else None
        if asset.enable_self_collisions or native is None or (native.contype is None and native.conaffinity is None):
            return
        # Compiled body IDs follow tree order; retained worldbody geoms are environment.
        bodies = {root_body_id}
        for body in range(root_body_id + 1, model.nbody):
            if int(model.body_parentid[body]) in bodies:
                bodies.add(body)
        exclusions = set(map(int, model.exclude_signature))
        filter_parent = not (model.opt.disableflags & mujoco.mjtDisableBit.mjDSBL_FILTERPARENT)
        for left, right in combinations(sorted(bodies), 2):
            weld_left, weld_right = int(model.body_weldid[left]), int(model.body_weldid[right])
            if weld_left == weld_right or (left << 16) + right in exclusions:
                continue
            if filter_parent and weld_left != 0 and weld_right != 0:
                parent_left = int(model.body_weldid[model.body_parentid[weld_left]])
                parent_right = int(model.body_weldid[model.body_parentid[weld_right]])
                if weld_left == parent_right or weld_right == parent_left:
                    continue
            if (int(model.body_contype[left]) & int(model.body_conaffinity[right])) or (
                int(model.body_contype[right]) & int(model.body_conaffinity[left])
            ):
                raise ValueError(
                    "robot.asset.link_physics.mujoco: collision masks allow self-collision while "
                    "robot.asset.enable_self_collisions=False; restrict the masks or enable self-collisions"
                )

    @staticmethod
    def _ensure_single_root_body(spec: mujoco.MjSpec, name: str, *, free: bool) -> str:
        """Require a single top-level body, set its root joint via :meth:`_set_root_joint`, return its name.

        Every single-body actor (robot or rigid object) is modelled as one top-level body; raises if
        the asset has several.

        Parameters
        ----------
        spec : mujoco.MjSpec
            The asset spec (mutated by ``_set_root_joint``).
        name : str
            Actor name, for error messages.
        free : bool
            Free body (freejoint) vs. welded body (jointless root).

        Returns
        -------
        str
            The root body's name (unprefixed, as defined in the asset).
        """
        root_bodies = list(spec.worldbody.bodies)
        if len(root_bodies) != 1:
            raise ValueError(f"Actor '{name}' asset has {len(root_bodies)} top-level bodies; exactly one is supported.")
        root_body = root_bodies[0]
        MujocoSceneManager._set_root_joint(spec, root_body, free=free)
        return str(root_body.name)

    @staticmethod
    def _set_root_joint(spec: mujoco.MjSpec, body: mujoco.MjSpec.Body, *, free: bool) -> None:
        """Keep or create one freejoint for free roots.

        For welded roots, remove the freejoint if present.
        If a freejoint is removed, delete keyframes with the obsolete qpos layout.
        """
        freejoint = next((j for j in body.joints if j.type == mujoco.mjtJoint.mjJNT_FREE), None)
        if free and freejoint is None:
            body.add_freejoint()
        elif not free and freejoint is not None:
            spec.delete(freejoint)
            # An authored keyframe's qpos counts the deleted freejoint's 7 entries and would fail to
            # compile; holosoma never reads MJCF keyframes.
            for key in list(spec.keys):
                spec.delete(key)

    def _capture_spec_meta(self, spec: mujoco.MjSpec, prefix: str, root_body: str) -> ActorSpecMeta:
        """Record an actor's named element inventory from its isolated (pre-attach) spec.

        Excludes the implicit worldbody and the root freejoint; see ``ActorSpecMeta``
        for why capture happens before attach. ``spec`` is the actor's own MjSpec,
        ``prefix`` its attach-time namespace, ``root_body`` its unprefixed root body.
        """
        worldbody_name = spec.worldbody.name
        body_names = [b.name for b in spec.bodies if b.name and b.name != worldbody_name]
        dof_joint_names = [j.name for j in spec.joints if j.name and j.type != mujoco.mjtJoint.mjJNT_FREE]
        actuator_names = [a.name for a in spec.actuators if a.name]
        return ActorSpecMeta(
            prefix=prefix,
            root_body=root_body,
            body_names=body_names,
            dof_joint_names=dof_joint_names,
            actuator_names=actuator_names,
        )

    def _apply_collision_settings(self, robot_spec: mujoco.MjSpec, robot_config: RobotConfig) -> None:
        """Apply collision settings based on unified self_collisions configuration.

        This matches IsaacSim behavior programmatically by configuring
        MuJoCo collision classes based on the robot's self_collisions setting.

        Parameters
        ----------
        robot_spec : mujoco.MjSpec
            Robot specification to modify collision settings for.
        robot_config : RobotConfig
            Robot configuration containing self_collisions setting.
        """
        self._configure_robot_collisions(robot_spec, robot_config.asset.enable_self_collisions)

    def _configure_robot_collisions(self, robot_spec: mujoco.MjSpec, enable_self_collisions: bool) -> None:
        """Configure robot collision behavior using MuJoCo collision classes.

        Parameters
        ----------
        robot_spec : mujoco.MjSpec
            Robot specification to configure collisions for.
        enable_self_collisions : bool
            If True, robot parts collide with each other + environment.
            If False, robot parts only collide with environment.

        Notes
        -----
        Collision class system:
        - Robot parts: contype=1
        - Environment: contype=2, conaffinity=1
        - Robot conaffinity: 3 (both) if self_collisions, 2 (env only) if not
        """
        if enable_self_collisions:
            robot_conaffinity = 3  # Collide with robot (1) + environment (2) = 3
            collision_mode = "self + environment"
        else:
            robot_conaffinity = 2  # Only collide with environment (2)
            collision_mode = "environment only"

        bodies_processed = 0
        geoms_processed = 0

        # Apply collision settings to all robot bodies
        for body in robot_spec.bodies:
            if not body.name:
                # Skip unnamed bodies
                continue

            bodies_processed += 1
            for geom in body.geoms:
                # Skip geoms that have been explicitly configured away from defaults
                # Visual meshes typically have contype=0, conaffinity=0
                if geom.contype == 0 or geom.conaffinity == 0:
                    continue  # Skip visual/disabled collision geoms

                # Apply collision settings to geoms using default collision behavior
                # (contype=1, conaffinity=1 are MuJoCo defaults)
                if geom.contype == 1 and geom.conaffinity == 1:
                    geom.conaffinity = robot_conaffinity  # Configurable based on self_collisions
                    geoms_processed += 1
                    logger.debug(f"Set {body.name} geom: contype=1, conaffinity={robot_conaffinity} ({collision_mode})")

        logger.info(f"Applied collision settings to {geoms_processed} geoms across {bodies_processed} bodies")

    def _filter_worldbody(self, spec: mujoco.MjSpec, cfg: MujocoXMLFilterCfg) -> mujoco.MjSpec:
        """Remove lights and ground elements from an asset spec's worldbody.

        Helper work-around while asset XMLs (robot or object) contain scene
        elements that should be managed by the scene manager instead.

        Parameters
        ----------
        spec : mujoco.MjSpec
            Asset specification to filter (robot or rigid object).
        cfg : MujocoXMLFilterCfg
            Filtering configuration specifying what to remove.

        Returns
        -------
        mujoco.MjSpec
            Filtered specification.
        """
        # Remove lights if configured
        if cfg.remove_lights:
            for light in spec.worldbody.lights:
                spec.delete(light)

        # Remove ground geoms if configured
        if cfg.remove_ground:
            for geom in spec.worldbody.geoms:
                if self._is_ground_geom(geom, cfg.ground_names):
                    spec.delete(geom)

        return spec

    def _is_ground_geom(self, geom: mujoco.MjSpec.Geom, ground_names: list[str]) -> bool:
        """Determine if a geometry represents ground/floor.

        Parameters
        ----------
        geom : mujoco.MjSpec.Geom
            Geometry to check.
        ground_names : List[str]
            List of names that indicate ground geometries.

        Returns
        -------
        bool
            True if the geometry represents ground/floor.
        """
        # Check by name
        if geom.name and any(name in geom.name.lower() for name in ground_names):
            return True

        return bool(geom.type == mujoco.mjtGeom.mjGEOM_PLANE)

    def _add_ray_link_sites(self, meta: ActorSpecMeta) -> None:
        """Retain native owner IDs for fixed robot links that MuJoCo can fuse."""
        for index, link in enumerate(meta.body_names):
            if link == meta.root_body or link in self.ray_link_sites:
                continue
            body = self.world_spec.body(f"{meta.prefix}{link}")
            if body is None or body.joints:
                continue
            name = f"holosoma_ray_owner_{index}"
            if self.world_spec.site(name) is not None:
                raise ValueError(f"Ray owner marker {name!r} conflicts with an authored site.")
            body.add_site(name=name, size=[0.001, 0.001, 0.001], rgba=[0, 0, 0, 0])
            self.ray_link_sites[link] = name

    def compile(self) -> mujoco.MjModel:
        """Compile the final world model from the specification.

        Returns
        -------
        mujoco.MjModel
            Compiled MuJoCo model ready for simulation.
        """
        logger.info("Compiling world model using MjSpec")
        apply_world_config(self.world_spec, self.simulator_config)
        if self.world_spec.compiler.fusestatic and self.robot_spec_meta is not None:
            self._add_ray_link_sites(self.robot_spec_meta)
        model = self.world_spec.compile()
        for name, samples in self._heightfield_samples.items():
            offset = model.hfield(name).adr[0]
            model.hfield_data[offset : offset + samples.size] = samples

        meta = self.robot_spec_meta
        if meta is None:
            # Groups 4/5 are global reservations even in a robot-free model.
            tag_compiled_robot_geom_groups(model, None)
            return model

        root_body_name = f"{meta.prefix}{meta.root_body}"
        root_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, root_body_name)
        if root_body_id < 0:
            raise RuntimeError(f"Compiled MuJoCo model is missing robot root body '{root_body_name}'.")

        self._validate_robot_collision_masks(model, root_body_id)
        tag_compiled_robot_geom_groups(model, root_body_id)
        return model
