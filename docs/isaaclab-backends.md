# Isaac Lab backends

Backend names identify the Isaac Lab version.

| Preset | Runtime |
| --- | --- |
| `simulator:isaaclab2` | Isaac Sim 5.1 / Isaac Lab 2.3.2 |
| `simulator:isaaclab3` | Isaac Sim 6.2 / Isaac Lab 3.0.0 |

`simulator:isaacsim` remains an alias for `simulator:isaaclab2` in training, evaluation and `run_sim.py`.
The released Lab 2 script names also remain available.
Existing experiments and saved configurations keep their physics configuration.
The installed runtime must match the selected backend.

## Setup and rendering

The Isaac Lab 3 image contains Kit and the standalone backends.
Standalone backends run without Kit, the application runtime for Isaac Sim.
Activation exposes Kit packages only when the selected workflow requires them.
Select the backend before Python imports Isaac Lab.

Use `scripts/setup_isaaclab3.sh` and `scripts/source_isaaclab3_setup.sh` for Lab 3.
Use `scripts/setup_isaaclab2.sh` and `scripts/source_isaaclab2_setup.sh` for Lab 2.
The Dockerfiles are `docker/isaaclab3.Dockerfile` and `docker/isaaclab2.Dockerfile`.

Select physics with `sim.isaaclab3.physics_backend` and rendering with `sim.isaaclab3.renderer`.
Each physics engine supports all three renderers.
Changing the physics engine can change policy performance.

| Physics | Behavior |
| --- | --- |
| `physx` (default) | Uses Isaac Sim PhysX with Kit and OVPhysX without Kit. |
| `newton` | Uses Newton MJWarp. Standalone runs do not load Kit or PhysX bindings. |

| Renderer | Behavior | Limit |
| --- | --- | --- |
| `isaac_rtx` (default) | RTX lighting and materials through Isaac Sim. | Active cameras, movies and the default viewer require Kit. |
| `newton_warp` | Native Warp RGB and depth rendering. | Pinhole cameras only. |
| `ovrtx` | RTX lighting and materials without Kit. | Cannot share a process with Kit. |

Headless runs without cameras or movies leave the renderer inactive.
LiDAR does not activate a camera renderer.
Leave Kit presets and `kit_args` unset for standalone runs.
Use `sim.isaaclab3.require_kit=True` for integrations that require Kit, such as live USD damping randomization.

For example, this command trains with Newton, OVRTX and an active head camera:

```bash
bash scripts/setup_isaaclab3.sh
source scripts/source_isaaclab3_setup.sh
python src/holosoma/holosoma/train_agent.py \
    exp:g1-29dof-fast-sac simulator:isaaclab3 logger:disabled \
    sensor.head:g1-head \
    --simulator.config.sim.isaaclab3.physics-backend=newton \
    --simulator.config.sim.isaaclab3.renderer=ovrtx
```

## Shared configuration

Keep solver configuration in `sim.mujoco` and `sim.mujoco.warp` for Newton MJWarp.
PhysX uses `sim.physx`, and both engines use `sim.substeps`.
Newton collision controls use `sim.isaaclab3.newton`.

Objects and robot links use `PhysicsConfig` and `robot.asset.link_physics`.
Newton reads friction and contact parameters from `PhysicsConfig.mujoco`.
`PhysicsConfig.newton` supplies contact springs and mesh collision properties.
Joint gains and limits use the controller and asset configuration.

Camera `update_decimation` controls observation updates.
At a 50 Hz control rate, `1` updates at 50 Hz and `"10Hz"` updates at 10 Hz.
Isaac RTX and OVRTX render every camera when any camera observation or movie needs a frame.
Only due observations change, so a 10 Hz observation holds between updates even beside a 50 Hz camera.
Warp renders due cameras independently.
Rendering does not advance physics.

`viewer_update_decimation` controls viewer updates.
Observation rates above the control rate and asynchronous observations are unsupported.
The per-camera `isaacsim.renderer="raycast"` depth mode supports Lab 2 only.
Lab 3 rejects this mode before SDK startup and supports native depth through its selected renderer.
Runtime edits to local camera and LiDAR mount offsets support Lab 2 only.
Lab 3 tracks moving mount bodies with their configured offsets.

## Known limits

Newton uses one friction coefficient for contact resistance.
It maps `static_friction` to that coefficient and ignores paired `dynamic_friction`.
Dynamic-only friction randomization is rejected.
PhysX material-combine modes and body-damping behavior have no tested Newton equivalent.

For Newton, `fixed=True` attaches the object to world with zero dynamic degrees of freedom, which are independent motion coordinates.
Explicit pose updates relocate fixed objects without integrating their motion.
Authored kinematic objects retain separate pose-driven behavior.
The pinned Newton SDK cannot initialize the tested dynamic URDF rigid object.
Fixed URDF objects and URDF robot articulations are supported.
Detailed imported prop meshes can retain small contact oscillations.

The pinned Lab 3 SDK cannot load the tested rigid object with a nested disabled rigid-body child.
PhysX counts both APIs during view creation, and Newton imports the child as a disconnected body.
LiDAR owner lookup leaves authored physics schemas unchanged.

OVRTX advances its native snapshot clock by `1/60` per capture, independently of physics time.
Its temporal reconstruction, which combines information from earlier frames, can retain old material colors or silhouettes after abrupt changes.
A faster camera changes the capture history of every camera in the shared batch.
Depth must reflect the current geometry.

Renderer appearance differs between backends.
Kit rendering presets apply to `isaac_rtx`, and `renderer_options` controls Warp features.
Camera `far` and `depth_clipping_behavior` apply to all three renderers.
Segmentation, native GUI controls and distributed execution are outside the tested coverage.
