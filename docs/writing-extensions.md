# Adding Config Values to Holosoma

Two ways to add a preset (robot, reward, simulator, inference policy, …): a **`--import-file`** for local/one-off use, or a packaged **entry point** for anything you ship. Both land in the same menu and work across `run_sim`, `train_agent`, `eval_agent`, `replay`, `run_policy`.

Each config family is a `ConfigRegistry` with an entry-point group. Presets are type-checked on the way in; a wrong type or a broken plugin is skipped.

## `--import-file` — no packaging

A plain `.py` file that calls `REGISTRY.add(...)`:

```python
# my_presets.py  (anywhere on disk)
from dataclasses import replace
from holosoma.config_values.action import ACTION_REGISTRY
from holosoma.config_values.loco.g1.action import g1_29dof_joint_pos

joint_control = g1_29dof_joint_pos.terms["joint_control"]
ACTION_REGISTRY.add(
    "g1-small-actions",
    replace(
        g1_29dof_joint_pos,
        terms={**g1_29dof_joint_pos.terms, "joint_control": replace(joint_control, scale=0.1)},
    ),
)
```

```bash
python -m holosoma.run_sim --import-file my_presets.py action:g1-small-actions
```

`.add(name, value)` type-checks `value` and returns it, so `x = REGISTRY.add(...)` also keeps a normal module attribute.

## Entry point — packaged extension

The value must be a config instance of the family's type. Compose higher-level presets from lower-level ones:

```python
# holosoma_inference_ext_quadruped/config_values/robot.py
from holosoma_inference.config.config_types.robot import RobotConfig
go2_12dof = RobotConfig(robot_type="go2_12dof", robot="go2", num_motors=12, num_joints=12)  # ...

# holosoma_inference_ext_quadruped/config_values/inference.py
from holosoma_inference.config.config_types.inference import InferenceConfig
from holosoma_inference.config.config_values import task          # reuse core presets
from holosoma_inference_ext_quadruped.config_values import observation, robot
go2_12dof_loco = InferenceConfig(robot=robot.go2_12dof, observation=observation.loco_go2_12dof, task=task.locomotion)
```

Declare one entry point per preset — `<name> = "<module>:<attr>"`, group picks the registry:

```toml
# pyproject.toml
[project]
dependencies = ["holosoma_inference"]        # or "holosoma" for training-side presets
[tool.setuptools.packages.find]
include = ["holosoma_inference_ext_quadruped*"]   # ship your config_values modules

[project.entry-points."holosoma.config.robot"]
go2-12dof = "holosoma_inference_ext_quadruped.config_values.robot:go2_12dof"
[project.entry-points."holosoma.config.inference"]
go2-12dof-loco = "holosoma_inference_ext_quadruped.config_values.inference:go2_12dof_loco"
```

```bash
pip install -e .
python -m holosoma_inference.run_policy inference:go2-12dof-loco   # discovered automatically, no registration code
```

## Adding a preset in the core repo

Edit the family's `config_values` module and register with `.add()`:

```python
# holosoma/config_values/robot.py
my_robot = ROBOT_REGISTRY.add("my_robot", RobotConfig(...))
```

## Adding a robot (`RobotConfig`)

Start with [`RobotConfig`](../src/holosoma/holosoma/config_types/robot.py) and the
[G1, T1 and YAM presets](../src/holosoma/holosoma/config_values/robot.py). Export a `RobotConfig` instance
from your extension module and declare it as a packaged entry point:

```toml
[project.entry-points."holosoma.config.robot"]
my-robot = "my_extension.config_values.robot:my_robot"
```

Install the extension with `pip install -e .`, then select `robot:my-robot`. The registry discovers the
entry point automatically. Importing the preset validates names, tags, defaults and physical overrides;
then run it on each backend you intend to support.

`dof_names` defines canonical joint order and `body_names` defines body-observation order. Every DOF must be a named
one-dimensional hinge/revolute or slide/prismatic joint. Names must match the asset exactly; the asset may
enumerate them differently. Tags select these names to express common behavior across robots, for example
`joint_tags={"#waist": {"waist_pitch_joint"}}`.

`#all` is reserved and always selects every current body or DOF in canonical order.
Use it in selections or assignment keys, including inside another tag.
Do not declare it in `body_tags` or `joint_tags`.
Saved configurations omit its membership list, and checkpoint loading discards older stored definitions.

Use exact names or tags in default positions and physical-property maps:

```python
init_state=RobotInitState(position=[0, 0, 0.8], default_joint_positions={"#knees": 0.5})
dof_effort_limits={"#knees": 100.0}
dof_pos_limits={"waist_pitch_joint": (-0.4, 0.4)}
```

Unspecified default positions are zero. Unspecified physical properties keep the asset's values. Positions are
radians for hinges and metres for slides. `robot.default_dof_positions()` returns a validated exact-name map in
canonical order without expanding the stored map in place. Controller gains, action scaling and action clipping
belong to the action term or plugin that applies them.

Tags are sets of names or references to other tags. Repeated members collapse automatically.
Declaration order has no meaning. Selections return unique names in canonical robot order.
Assignment maps reject overlap between keys, even for equal values. Resolve selections with
[`name_tags.py`](../src/holosoma/holosoma/utils/name_tags.py) and physical properties with
[`robot_properties.py`](../src/holosoma/holosoma/utils/robot_properties.py).
Task terms can use `env.robot_names.resolve_body_indices(...)` and the corresponding name/joint methods.

Symmetry uses explicit joint pairs or discovers pair tags through `JointSymmetryConfig.mirror_tag_pattern`.
The default regex, `mirror_.*`, matches full tag names after removing the leading `#`.
Every matched tag must expand to exactly two distinct joints. A joint can appear in only one mirror pair.
Unknown joints, invalid regex syntax, and overlapping pairs fail validation.

```python
joint_tags={"#mirror_knees": {"left_knee_joint", "right_knee_joint"}}

# Discover mirror tags with the default pattern.
symmetry=JointSymmetryConfig()

# Explicit pairs take precedence over tag discovery.
symmetry=JointSymmetryConfig(pairs=[("left_knee_joint", "right_knee_joint")])
```

`flip_sign` selects joints whose values negate. Its default uses `#symmetry_flip_sign` when that tag exists.
Use `flip_sign=[]` to disable sign changes. A mirrored pair must include both members or neither member in the sign selection.
Unpaired joints keep their indices and can still receive a sign change.
CLI tag overrides use set literals, for example `--robot.joint-tags.#knees "{'left_knee_joint', 'right_knee_joint'}"`.
Saved JSON and YAML use sorted arrays, which load as sets.

For Unitree and Booster, `bridge.controlled_dof_names` must give SDK motor order. Their wire messages contain
unnamed motor slots, so reordering policy actions must not reorder the hardware protocol. Other bridges may use
canonical order minus `excluded_dof_names`; an explicit controlled tuple takes precedence. When renaming joints,
audit inherited tags, maps and bridge names. Reordering names alone does not require reordering maps.

Set `asset.fix_base_link=True` for a welded base. Root velocity stays zero. MuJoCo and IsaacSim support fixed-root pose changes.
Push randomization requires a floating base. For motion tracking, `MotionConfig.root_body=None` discovers the physical root from the loaded
articulation. Include that body in observations and motion data; an explicit selection must identify the same
root. `body_name_ref` independently selects the tracking reference.

For existing presets and saved checkpoints, follow [the migration guide](robotconfig-migration.md).

## Naming

Register hyphen-case (`go2-12dof`). The CLI token is `<field>:<key>` and accepts both forms — `robot:g1_29dof` and `robot:g1-29dof` both work.

## Extension paths

Resolve path specifications only at the I/O boundary:

- `resolve_path(value)` returns one absolute local path.
- `resolve_paths(value)` returns a one-shot iterator of zero or more absolute local paths.
- `resolve_asset_path(asset_file, asset_root)` handles an asset file that may be relative to an asset root.

Configs can then store portable values such as `@my_ext/data/robot.urdf`, while file-opening code receives a local
path.

For files shipped inside a Python package, use `PackagePathLoader`:

```python
# my_ext/paths.py
from holosoma.utils.package_path_loader import PackagePathLoader

path_loader = PackagePathLoader("my_ext", "@my_ext", multiple=False)
paths_loader = PackagePathLoader("my_ext", "@my_ext", multiple=True)
```

```toml
[project.entry-points."holosoma.path_loader"]
package-data = "my_ext.paths:path_loader"

[project.entry-points."holosoma.paths_loader"]
package-data = "my_ext.paths:paths_loader"
```

Register singular and plural loaders independently. Entry-point keys such as `package-data` are labels only.

Write a custom loader only when a value cannot name a file inside an installed package, such as an asset-service
reference or object-store URI:

```python
class AssetServicePathLoader:
    def matches(self, value: str) -> bool:
        return value.startswith("asset://")

    def load(self, value: str) -> str:
        return download_to_local_cache(value)


path_loader = AssetServicePathLoader()
```

The loader contract is strict:

1. `matches()` inspects only the string and returns `bool`.
2. Exactly one loader must match.
3. `load()` performs I/O and returns local paths.
4. A plural loader owns matching, loading, and glob behavior for its values; Holosoma does not compose it with a
   singular loader.

Built-in plural loaders provide standard Python glob behavior for local, Holosoma-package, and S3 paths. Remote
results are cached locally. A loader may opt into joining relative asset files to `asset_root` by implementing
`accepts_asset_root(value)`.

## Config families

Publish an entry point under the group whose config type matches your preset. Training and inference share some group names on purpose — the type check routes each preset to the right registry.

**Training (`holosoma`)** — `robot` `RobotConfig` · `simulator` `SimulatorConfig` · `run_sim` `SimulatorConfig` · `terrain` `TerrainManagerCfg` · `scene` `SceneConfig` · `algo` `PPOAlgoConfig`/`FastSACAlgoConfig` · `observation` `ObservationManagerCfg` · `action` `ActionManagerCfg` · `reward` `RewardManagerCfg` · `termination` `TerminationManagerCfg` · `randomization` `RandomizationManagerCfg` · `command` `CommandManagerCfg` · `curriculum` `CurriculumManagerCfg` · `logger` `DisabledLoggerConfig`/`WandbLoggerConfig` · `plugin` `PluginConfig` · `experiment` `ExperimentConfig` (top-level `exp:`)

The `plugin` family runs custom per-step behavior — see [Plugins](#plugins) below.

A trainer that extends its algorithm config declares it on the class (`config: MyPPOConfig`); a saved run then reloads its `algo.config` as that type.

**Inference (`holosoma_inference`)** — `robot` `RobotConfig` · `observation` `ObservationConfig` · `task` `TaskConfig` · `inference` `InferenceConfig` (top-level `inference:`)

Group string is `holosoma.config.<family>`, registry var is `<FAMILY>_REGISTRY` (e.g. `holosoma.config.reward` → `REWARD_REGISTRY`).

## Plugins — custom per-step behavior

A **plugin** is a bundle of behavior — a set of lifecycle hooks plus whatever state they need — that runs your code at points in the task's control loop, without subclassing the task or a backend. It's built on the hook system (`task.hooks`, `Phase`) and can use the task's simulator (`task.simulator`: state, the virtual gantry, the clock, …). Write a class taking `(cfg, task)` that registers hooks in `__init__`, and pair it with a `PluginConfig` (its CLI-visible knobs). There is no base class to inherit.

```python
# my_plugins.py — log the robot's height, sampled at a fixed rate
from dataclasses import dataclass
from loguru import logger
from holosoma.config_types.plugin import PluginConfig
from holosoma.config_values.plugin import PLUGIN_REGISTRY
from holosoma.hooks import Phase

@dataclass(frozen=True)
class LogHeightPluginConfig(PluginConfig):
    every: str = "2Hz"                       # int decimation or frequency string
    def get_cls(self):
        return LogHeightPlugin               # import lazily here if the impl is heavy

class LogHeightPlugin:
    def __init__(self, cfg: LogHeightPluginConfig, task):
        self.cfg, self.simulator = cfg, task.simulator
        # register one hook per phase you care about:
        task.hooks.add(Phase.FRAME_END, self.log, name="log_height", every=cfg.every)

    def log(self):                           # signature = the phase's payload (below)
        logger.info(f"height = {self.simulator.robot_root_states[0, 2]:.3f}")

PLUGIN_REGISTRY.add("log_height", LogHeightPluginConfig())
```

```bash
python -m holosoma.run_sim --import-file my_plugins.py plugin.h:log_height --plugin.h.every=5Hz
```

Select plugins as the dynamic-dict `plugin.<key>:<preset>` (per-key leaf overrides via `--plugin.<key>.<field>=…`); each is constructed once, when the simulator is ready and before the task's managers are built, so it can choose how simulator state is stored; read managers in hooks, not at construction. Ship them packaged via the `holosoma.config.plugin` entry-point group like any other preset.

### Phases

A plugin's hooks attach to lifecycle phases via `add(phase, callback, *, name=None, every=1, key=None, after=(), before=())`, which returns the `HookHandle` others order themselves against. `name` labels the hook in diagnostics and defaults to the callback's qualname. Per control frame they fire in this order; the simulator emits the per-substep phases around each physics step, and the task emits the rest:

| Phase | Emitted by | When | Callback args | Cadence |
|---|---|---|---|---|
| `FRAME_BEGIN` | task | before the physics substeps (push commands to the sim here) | — | control rate |
| `PRE_STEP` | simulator | before each physics substep | — | physics `fps` |
| `POST_STEP` | simulator | after each physics substep (freshest sim time) | — | physics `fps` |
| `FRAME_END` | task | after the frame's last substep (read state here) | — | control rate |
| `EPISODE_END` | task (motion playback also emits it at clip boundaries) | when episodes end, before their environments reset; the task reports the ended episodes' reward sums and commands record how they ended, without resetting anything | `env_ids` (long tensor) | per batch |
| `EPISODE_START` | task (motion playback also emits it at clip boundaries) | when episodes start, as environments reset; the task's state writes, each manager's `on_episode_start`, the kinematics refresh, contact reset, sensor re-render and observation reset run first, then the phase's other hooks | `env_ids` (long tensor) | per batch |
| `CLOSE` | task | teardown (release resources); `before`/`after` describe execution here too, and ties go to the latest registered | — | once |

### Ordering

Within a phase, hooks run in registration order, which for plugins means the order their slots were selected — so declare what you need with `after` / `before`. Unconstrained hooks keep their order relative to each other.

**Depend on the handle `add` returns.** The framework keeps the ones others follow: `task.simulator.sensor_render_hook` (camera buffers are final after it; a hook that fills buffers itself orders after `task.simulator.sensor_capture_hook` and before `sensor_render_hook`), the bridge's `transport_hook`, and `close_hook` on the shared ROS2 runtime. Keep your own on a public attribute if other code should be able to follow you.

```python
task.hooks.add(
    Phase.FRAME_END, self.publish, name="my_plugin.publish", after=task.simulator.sensor_render_hook,
)
```

For physics in one process and camera rendering in another, the `cosim-render` plugin
(`plugin.<key>:cosim-render`) shares state with a renderer process; see
[GPU co-simulation](cosim.md).

**To follow a provider you can't hold**, it publishes a member of its own `Enum` from its constructor and you reference that plus the slot it runs in, which resolves once every plugin is installed:

```python
task.hooks.add(Phase.FRAME_END, self._publish, name="my_camera.publish", key=CameraHook.PUBLISH)

task.hooks.add(                                         # a separately constructed consumer
    Phase.FRAME_END, self._inspect, name="my_inspector.read",
    after=[HookRef(self.cfg.follows, CameraHook.PUBLISH)],
)
```

Take the slot through your own config, as sensor routes do; slot keys belong to whoever launches the run. A slot your package fixes in code, as the task fixes `TASK_SLOT`, is namespaced `<org>/<package>/<slot>` so it cannot collide with another package's.

`after` / `before` each take one dependency or a list of them. **Targets are required**, so wrap the ones a run may lack in `if_present(...)`. A disabled target satisfies the reference but contributes no edge, so ordering reflects only the hooks that fire.

**`hooks.validate()` runs at the end of task setup**, after every plugin is built, resolving every phase without calling anything, so a cycle or an unresolved target stops the run before the first step. Hooks registered later are checked when their phase next resolves. `hooks.names(phase)` returns the resolved order.

**`CLOSE` sorts like every other phase** but breaks ties toward the latest registered, so teardown reverses construction while `before`/`after` still describe execution: a node's cleanup declares `before=[runtime.close_hook]`. It is one pass that stops at the first failing callback.

### Ordering against the task's steps

The task runs its own work as hooks published under the reserved slot `"far/holosoma/task"` (`TASK_SLOT`), keyed by one enum per phase (`PreStep`, `FrameEnd`, `EpisodeEnd`, `EpisodeStart`): applying actions first on `PRE_STEP`; on `FRAME_END`, after the phase's other hooks, termination, reward, resetting completed environments, the manager steps, metrics and observations; on `EPISODE_END`, after the phase's other hooks, the episode reward sums and the commands' record of the ended episodes; and on `EPISODE_START`, before the phase's other hooks, the state writes, each manager's `on_episode_start`, the kinematics refresh, then the contact reset, sensor re-render and observation reset. Each enum lists its phase's steps in run order, a member named after a manager (`EpisodeStart.COMMANDS`) is that manager's work in the phase, and a step is named `task.<phase>.<member>` (`task.episode_start.commands`); `task.hooks.names(phase)` shows the resolved order of a running task.

Order against a step with a `HookRef`. One edge only places your hook somewhere after (or before) the step; among hooks that are free to run, the earliest registered goes first. Plugins register before the task's steps, so a plugin hook that declares only `after=` a step runs right after it, and one that declares only `before=` a step runs as early as the phase allows. The `EPISODE_START` steps register before everything else, so there a hook with only `before=` a step runs right before it. A hook added once the task is built registers after the task's steps, so with only `after=` it runs after the rest of them. Name both neighbours to fix the position either way:

```python
task.hooks.add(
    Phase.FRAME_END, self.shape_reward, name="my_plugin.shape_reward",
    after=HookRef(TASK_SLOT, FrameEnd.REWARDS), before=HookRef(TASK_SLOT, FrameEnd.UPDATE_LOG_DICT),
)
```

A scene reset that writes state goes on `EPISODE_START` `after=HookRef(TASK_SLOT, EpisodeStart.WRITE_STATE)` and `before=HookRef(TASK_SLOT, EpisodeStart.FORWARD_KINEMATICS)`, so the task's robot and object reset does not overwrite it; a hook that changes only what sensors see (lighting, materials) goes `before=HookRef(TASK_SLOT, EpisodeStart.RERENDER_SENSORS)`, so the first observation of the episode shows it. An `EPISODE_START` hook that declares no order runs after the task's steps, on the reset state.

### Cadence

`every` sub-samples a phase: an int runs the callback every Nth emission; a frequency string (`"100Hz"`, `">100Hz"`, `"<100Hz"`) is resolved against the phase's base rate (`fps` for the per-substep `*_STEP` phases, `fps/control_decimation` for the per-frame `FRAME_*` phases). Frequency strings are periodic-phases only; `CLOSE` always fires once. The registry sub-samples natively — hooks never write their own counters.

Built-ins to copy: the dependency-free `none` no-op in `holosoma/simulator/shared/builtin_plugins.py`; `clock_publish` / `gantry_control` / `odometry` (ROS2, `rclpy` imported lazily so core stays ROS-free) in `ros2_plugins.py`. Sensor egress ships as plugins too: `ros2-image` / `ros2-stereo` / `ros2-waist-depth*` publish rendered cameras, `ros2-pointcloud` publishes LiDAR XYZ returns, `viz` / `viz-record` tile cameras into a live window or an mp4, and `lidar-viz` / `lidar-viz-save` / `lidar-viz-record` inspect fresh LiDAR scans as 3D point clouds. Their implementations live in `holosoma/simulator/plugins/` and consume fresh data through `CameraConsumerPlugin` or `LidarConsumerPlugin`. Select `plugin.<key>:none` to disable a slot.

## Don't

```python
# ❌ Snapshot merge — misses presets registered later; visible only via this module.
DEFAULTS = {**CORE_DEFAULTS, "x1_25dof": x1_25dof}
# ❌ In-place mutation — import-side-effect global; bypasses the type check.
CORE_DEFAULTS.update({"elf3_29dof": elf3_29dof})
# ❌ Hand-rolled ep loop — no error isolation; one bad plugin crashes the CLI.
for ep in entry_points(group="holosoma.config.inference"): all_defaults[ep.name] = ep.load()
```

`module.DEFAULTS` / `get_defaults()` still work but warn. Use an entry point, or `.add()` / `--import-file`.

## Ending episodes and their reasons

Termination terms and plugins end episodes through one request, `task.request_episode_end(env_ids, reasons=...)`.
`env_ids` is a `[num_envs]` bool mask, env ids, or `None` for every env; the requested episodes end at this frame's
reset boundary, after `FRAME_END`. A termination term picks each episode's reason by returning a dict from reason to
bool mask instead of one mask, for example `{"success": reached, "failure": fell}`; a plain mask ends episodes without
a reason. `TerminationTermCfg(..., is_timeout=True)` adds `TIMEOUT_REASON` (`"timeout"`, in
`holosoma.managers.termination.base`) to every episode the term ends.
Reasons don't change whether an episode ends, and consumers decide what each one means.
After a step, `task.episode_end_mask_for("success")` returns the envs whose episode ended this frame with that reason,
and `task.episode_end_reason_masks` holds every reason's mask.
Timeout reads alias that query: `task.time_out_buf` is `episode_end_mask_for(TIMEOUT_REASON)`,
`termination_manager.time_outs` is the same mask and `termination_manager.terminated` the ended episodes without
`TIMEOUT_REASON`; the manager's two leave out envs that already reset since the frame's check.

## Resetting every env together

Set `simulator.config.sim.all_envs_reset_together` to start every episode in one batch.
An env whose episode ends is held until no episode is open, then every env resets in one `reset_envs_idx()` call.
Per-reset-call costs, such as re-rendering every world, are then paid once per batch.
Held envs keep stepping and get zero reward. They keep reporting `done`, with the reasons their episode ended with,
until the batch reset; `EPISODE_END` fires once, on the frame the episode ends.
An episode's length, reward sums and failure frame are taken when it ends, so the held frames count toward none of them.
Training algorithms reject the setting, because held frames are not transitions to learn from.
With the `PhysicsDiverged` termination term, an env whose physics diverges is put at rest at its start pose
and held like any other ended env.

## Tasks with explicit episode resets

An external application can control episode resets through a `PolicyTask` subclass.
The task still uses `step()` for the ordinary action, physics, reward, and observation sequence.
The application calls `reset_envs_idx(env_ids)` when it requests a reset.

To defer the resets of completed episodes, override both hooks:

```python
class ExternallyResetTask(PolicyTask):
    def _reset_completed_envs(self, env_ids: torch.Tensor) -> None:
        self._end_episodes(env_ids[self._episode_open[env_ids]])

    def _capture_timeout_observations(self) -> None:
        pass
```

`_reset_completed_envs(env_ids)` ends the completed episodes once, without resetting native state.
Termination is re-evaluated every frame, so filtering on `_episode_open` emits each `EPISODE_END` once.
The default implementation calls `reset_envs_idx(env_ids)`, which keeps automatic training resets.
A completion flag does not freeze the row: it runs every part of `step()` until the application resets it.
`done` is recomputed each frame and can clear for terminations other than timeouts, so the application must latch completions itself.
Command terms keep stepping too, and a motion command that reaches its clip end restarts the clip without an `EPISODE_START`.
A row whose physics diverges would keep stepping a non-finite state; add the
`holosoma.managers.termination.terms.common:PhysicsDiverged` termination term, or the
`termination:physics-diverged` preset. It ends the row's episode with `PHYSICS_DIVERGED_REASON` (`"physics_diverged"`)
and puts the row at rest at its start pose: the task's robot and object reset writes, with zero velocities.
Plugins' episode-start logic does not re-run.

`_capture_timeout_observations()` must also be overridden to defer timeouts.
The default observes timed-out rows with `step_terminal()`, which requires those rows to reset before the next observation step.
With the empty override, the ordinary observation step returns the terminal frame and advances history once.

After an explicit reset, call `compute_reset_observations(env_ids)` for the selected rows.
It observes their reset state without advancing other rows' observation terms or history, and returns a new dict.
Sensors show the reset state when `sim.num_rerenders_on_reset` is above 0, because `reset_envs_idx()` re-renders the starting rows.
Call it between control frames, after `reset_envs_idx()` returns.
Use `compute_reset_observations()` without an argument for the existing full-frame behavior.

An episode's bookkeeping closes when it ends, on the completion frame, not at the explicit reset.
That frame's `task.extras["episode"]` holds the episode reward sums, and a whole-body tracking command records a failure at that frame's time step.
Rewards from the frames held between completion and the explicit reset are cleared at the reset and not reported.
The command manager is not stepped between the reset and `compute_reset_observations(env_ids)`.
A motion command is therefore observed at its reset frame, one frame earlier than after an automatic reset.

## Task settings

A custom task can take settings of its own through an `EnvConfig` subclass.
Subclass `ExperimentConfig` with the same extra fields and point it at the env config:

```python
from pydantic.dataclasses import dataclass

from holosoma.config_types.env import EnvConfig
from holosoma.config_types.experiment import ExperimentConfig


@dataclass(frozen=True)
class ServedEnvConfig(EnvConfig):
    address: str = "127.0.0.1:50051"


@dataclass(frozen=True)
class ServedExperimentConfig(ExperimentConfig):
    env_class: str = "my_extension.task.ServedTask"
    env_config_class = ServedEnvConfig
    address: str = "127.0.0.1:50051"
```

The experiment's extra fields are CLI flags (`--address`), and `get_tyro_env_config()` copies them into the `EnvConfig` subclass, so the task reads `self.config.address`.
Saved configs record the experiment class, so evaluating a checkpoint rebuilds the subclass with its settings.
This needs the class in an importable module, such as an installed package; a class from an `--import-file` reloads as `ExperimentConfig`.
