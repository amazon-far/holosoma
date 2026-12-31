# Ground in a scene

Pass `terrain:off` to skip the legacy terrain term and its generated fixtures.
A scene can supply a floor, a generated heightfield, or a mesh from a simulator asset.
A heightfield stores surface heights on a grid.

## Terrain features

| Existing configuration or term | Scene configuration or term |
| --- | --- |
| `terrain_locomotion_plane` | Use `scene:flat-ground` for a floor centered in each environment. The floor is 19 m wide. |
| `terrain_locomotion_mix` | Use `scene:generated-heightfield`. Its choice generator picks flat, rough, or low obstacles by weight. |
| `terrain_load_obj` | Use an MJCF XML or USD asset to load the mesh as a fixed actor. The `scene:slope-ground` preset uses the bundled slope. |
| Tile and origin selection | Each environment can have its own shape. The robot initialization plugin finds support under the robot after the scene resets. |
| `randomize_spawn` and footprint sampling | Configure the robot initialization plugin for XY jitter, velocity jitter, and placement. Its rays find the highest point under the footprint. |
| Ground friction and restitution | Set the actor's `PhysicsConfig`, the same configuration used for other rigid objects. |
| `query_terrain_heights` and the Isaac height scanner | Use `sim.raycast` with downward rays and named collision actors. |
| `feet_phase` and `base_height` rewards | With terrain off, both rewards read the only installed `scene-height` plugin. Set `height_plugin` to a slot name to choose a specific plugin. |
| Contact targets of kind `terrain` | Select a named actor with `ContactTargetConfig(target_kind="actor", target="ground")`. |
| `hide_visual` | Set `visible=False` on a heightfield. Collision and height queries still use it. |

Use `terrain:off scene:empty` for a world without scene fixtures.
For a policy in this world, disable ground placement and set the weight of each reward that needs ground height to zero.
For example, run the default G1 experiment without ground.

```bash
python -m holosoma.train_agent exp:g1-29dof scene:empty \
    plugin.placement:none plugin.heights:none --reward.terms.feet-phase.weight=0
```

The old terrain move-up and move-down ratios have no caller.
The heightfield sampler uses the training seed, actor name, and environment ID to choose the shape.
The shape stays in place through episode resets. A reset term can move or rotate the actor each episode.
The default generated field is 8 m wide and has finite edges.
To set the flat terrain weight to 0.4, pass `--scene.heightfields.ground.generator.choices.0.weight=0.4`.
Set `per_environment=False` to reuse the same shape in separate worlds.

## Select ray targets

Use `RaycastTargetsConfig` with `sim.raycast(targets=...)`, the `scene-height` and `robot-initialization` plugins, LiDAR, or the Isaac Sim ray-cast depth camera.
The same include and exclude rules apply to each.
If you omit both include lists for the active backend, the ray cast discovers all eligible geometry.
If you set either list, the ray cast selects the matches from both lists. An empty list adds no matches.
Use `include=("all",)` to add the geometry from normal discovery to an explicit selection.
Exclusions take precedence when a target appears in both lists.

Use `actor:ground` for a scene actor and its parts.
Use `actor_root:ground` or `robot_link:pelvis` to select a single rigid body.
Use `robot` for the whole robot and `terrain` for the legacy ground.
On a mounted sensor, `mount` selects the rigid body that carries it. A world-mounted sensor has no attachment.

The default `geometry="visual"` selects visible geometry.
Use `geometry="collision"` for collision shapes, including invisible floors.
For example, pass `RaycastTargetsConfig(include=("actor:ground",), geometry="collision")` to measure only ground.
By default, the `scene-height` plugin measures collision shapes and excludes the robot.
On MuJoCo, `targets.mujoco.geom_groups` replaces the shared geometry mode when you supply a mask.
Set `targets.mujoco.exclude` to replace the shared exclude list on MuJoCo.
On Isaac Sim, use `targets.isaacsim.include_prim_paths` to select exact meshes, subtrees, or path expressions.
Use `targets.isaacsim.exclude_prim_paths` to remove matches from either include list.
Shared exclusions also remove geometry that an explicit path includes.
Python constructors accept the old sensor arguments and store the selection in `targets`.
Use `targets` on the command line.
Set `isaacsim.targets` on the camera to select geometry for the Isaac Sim ray-cast depth renderer.
In Python, an old `mesh_prim_paths` constructor argument replaces the target selection for that camera.
Native camera renderers use scene visibility. This includes the D435i preset in MuJoCo.

This command adds a downward LiDAR that reads the scene floor's collision shape.

```bash
python -m holosoma.run_sim simulator:mujoco terrain:off scene:flat-ground \
    sensor.scan:custom-lidar sensor.scan.targets:raycast-targets-config \
    --sensor.scan.targets.include '("actor:ground",)' \
    --sensor.scan.targets.geometry collision
```

## Read scene heights

Use the plugin slot name to find the sensor. For `plugin.heights:scene-height`, read `task.installed_plugins["heights"]`.
Call `read_base()` or `read_feet()` on that plugin. Each method returns heights in meters and ray hit points in world coordinates.
To publish these readings through ROS, subclass `SceneHeightSensor` and read the measurements from a lifecycle hook such as `Phase.FRAME_END`.

## Pick a heightfield generator

Set `HeightfieldConfig.generator` in a Python scene preset.
Each generator defines its own shape parameters.
The ten existing shapes are available alongside waves and Perlin noise, which adds smooth random height variations.
`ChoiceHeightfieldGeneratorConfig` selects one generator by weight and draws a difficulty value for it.
`ComposedHeightfieldGeneratorConfig` scales each layer's heights and adds them at each grid point.

```python
from holosoma.config_types.heightfield import (
    ComposedHeightfieldGeneratorConfig,
    HeightfieldLayer,
    PerlinHeightfieldGeneratorConfig,
    WaveHeightfieldGeneratorConfig,
)
from holosoma.config_types.scene import HeightfieldConfig

ground = HeightfieldConfig(
    generator=ComposedHeightfieldGeneratorConfig(
        layers=(
            HeightfieldLayer(WaveHeightfieldGeneratorConfig(amplitude=0.12)),
            HeightfieldLayer(PerlinHeightfieldGeneratorConfig(), scale=0.3),
        )
    )
)
```

To add a shape, subclass `HeightfieldGeneratorConfig` in your preset or extension.
Define it as a dataclass and implement `generate`.
The checkpoint saves the full Python class name for each generator.
If a checkpoint uses a generator from a preset file, pass that file with `--import-file` when you evaluate it.

## Robot placement

The robot initialization plugin reads the scene after reset terms run.
If the floor moved outside the requested footprint, the plugin can try the current position of the floor actor.
Evaluation uses the configured seed and disables the plugin's jitter.
A reset with explicit robot state skips this placement.
Use `ray_start_offset` and `ray_length` for support surfaces outside the default ray range.

## Training workflows

The G1 and T1 locomotion presets and the G1 whole-body tracking presets use scene ground by default.
This applies to PPO and FastSAC.

```bash
python -m holosoma.train_agent exp:g1-29dof
```

The locomotion presets use `scene:generated-heightfield` and select `actor:ground` for height rewards and robot placement.
The reset randomization term still jitters robot velocity.
Whole-body tracking uses a floor actor in each environment. Its motion command still sets the reference reset.
The object-tracking presets also include the tracked object.
To train the crawl motion, use `exp:g1-29dof-wbt scene:slope-ground` and select `motion_crawl_slope.npz`.

`base_height_below_threshold` measures world Z.
Checkpoint evaluation restores the saved scene and plugins.
Add `-legacy-terrain` to the experiment name to use its terrain-manager configuration.
For example, use `exp:g1-29dof-legacy-terrain` to train on the shared terrain map.

## Backend behavior

MuJoCo uses native heightfields. MuJoCo Warp selects an asset for each world.
Worlds can reuse identical mesh data. Each world has its own actor pose.
To use an OBJ mesh in MuJoCo, reference it from the MJCF asset.
For a nonconvex mesh, define separate convex collision shapes in MJCF.
For Isaac Sim, author the mesh and its collision shapes in USD.

Isaac Sim uses triangle mesh colliders for generated heightfields.
Independent geometry disables Isaac physics replication for that scene.
The ray sensors reuse one shape for ordinary cloned actors.
Collider rays in Isaac Sim support primitives, triangle meshes, and convex hulls.
