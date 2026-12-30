# Holosoma Inference (C++)

A native C++ runtime for the [`holosoma_inference`](../README.md) policies. It
reads the same presets, accepts the same command line and implements the same control state
machine as `run_policy.py`, without Python in the control loop.

| Robot      | Locomotion | WBT |
|:----------:|:----------:|:---:|
| Unitree G1 | ✅         | ✅  |
| Booster T1 | ❌         | ❌  |

It talks to the robot through Unitree SDK2 (DDS), so the same binary drives the real G1 and the
holosoma MuJoCo simulator bridge (`run_sim.py`).

## Build

Linux x86_64 or aarch64 (e.g. the G1 Jetson), CMake 3.16+ and a C++17 compiler. ONNX Runtime,
Unitree SDK2, yaml-cpp, nlohmann_json, tinyxml2 and GoogleTest are taken from the system when
installed and are otherwise downloaded at pinned versions.

```bash
cd src/holosoma_inference/holosoma_cpp
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

Use `-DONNXRUNTIME_ROOT=/path/to/onnxruntime` for a local ONNX Runtime and
`-DHOLOSOMA_FETCH_DEPENDENCIES=OFF` to forbid downloads. On macOS only the core library and the
tests build (Unitree SDK2 ships Linux binaries only).

The ONNX Runtime download comes from GitHub release assets, which have returned 404 since
2026-11-17. CI uses a mirror instead: `scripts/fetch_onnxruntime.sh DEST` unpacks it (this needs
read access to the holosoma assets bucket), and `ONNXRUNTIME_ROOT=DEST` points the build at it.
Without that access, set `ONNXRUNTIME_ROOT` to any ONNX Runtime 1.30.0 SDK with `include/` and
`lib/`.

### ExecuTorch backend (optional)

A `.pte` model runs on ExecuTorch, PyTorch's solution for deploying models on devices. Write one with
`holosoma.utils.inference_helpers.export_policy_as_pte` and pass it like an `.onnx`, for example with
`--task.model-path policy.pte`. Only a C++ build from this directory with `-DHOLOSOMA_WITH_EXECUTORCH=ON` runs it: the
option is off by default, also in the Python package. Where a `.pte` runs is chosen when it is exported:
`backend="xnnpack"` runs on the CPU, and `backend="tensorrt"` runs on the GPU, where TensorRT runs what it supports
and ExecuTorch's CUDA backend runs the rest (its weights go to a `.ptd` file that must stay beside the `.pte`, with the
same name). So `--runtime.backend` and `--runtime.intra-op-threads` only apply to `.onnx` models, such as the preset's
safety secondary, and `--runtime.profile-prefix` refuses a `.pte`. Like a TensorRT engine, a TensorRT program only runs
on the GPU model and TensorRT version it was exported with.

A `.pte` carries the input and output names and the metadata (gains, joint names), so no `.onnx` is needed beside
it. The exporter writes one `actor_obs` input and one `action` output, like `export_policy_as_onnx`, so it covers
those policies and not the whole-body tracking exports. Inference runs on one thread. A `.pte` can carry native
code that runs in this process (ExecuTorch's CUDA backend stores a compiled library in it), so only load programs
from a source you trust.

The backend needs ExecuTorch 1.6 or newer. That needs Python 3.11 or newer, numpy 2 and its own version of torch,
while `holosoma` pins numpy below 2, so export in a separate environment. Install `holosoma` there without its
dependencies, plus what its imports need. For a PPO checkpoint, `teacher_from_checkpoint` rebuilds the actor and
its observation normalizer as PPO runs them, with no simulator. Export that with the metadata of the `.onnx` that
training wrote. Other agents need their own rebuild. Check that both files give the same actions before deploying.

```bash
# from the repository root
pip install "torch_tensorrt[executorch]>=2.15"  # "executorch>=1.6" is enough for XNNPACK
pip install --no-deps -e src/holosoma
pip install onnx loguru pydantic
```

```python
import json

import onnx
import torch
from holosoma.agents.modules.teacher_policies import teacher_from_checkpoint
from holosoma.utils.inference_helpers import export_policy_as_pte

reference = onnx.load("policy.onnx")
metadata = {p.key: json.loads(p.value) for p in reference.metadata_props}
obs_dim = reference.graph.input[0].type.tensor_type.shape.dim[-1].dim_value
num_actions = reference.graph.output[0].type.tensor_type.shape.dim[-1].dim_value
checkpoint = torch.load("model.pt", map_location="cpu")
policy = teacher_from_checkpoint(checkpoint, num_obs=obs_dim, num_actions=num_actions).eval()
export_policy_as_pte(policy, "policy.pte", {"actor_obs": torch.zeros(1, obs_dim)}, metadata)
```

The C++ package ships in the wheels (CMake 3.28+). Build in that environment, from this directory, so the test
fixtures can be exported too. The installed library still loads ExecuTorch from that environment, also when it only
runs `.onnx` models, so keep the environment:

```bash
SITE=$(python -c "import sysconfig; print(sysconfig.get_paths()['platlib'])")
cmake -S . -B build -DHOLOSOMA_WITH_EXECUTORCH=ON -DPython_EXECUTABLE="$(which python)" \
    -DCMAKE_PREFIX_PATH="$SITE/executorch;$SITE/torch_tensorrt_executorch_runtime"
```

TensorRT `.pte` programs need ExecuTorch's TensorRT delegate, which is not linked when the TensorRT backend is
also enabled (2 TensorRT libraries in one process clash). On a host with a system TensorRT, add
`-DHOLOSOMA_WITH_TENSORRT=OFF` to run them. In a build with both backends, a TensorRT SDK outside the system library
path needs its `lib` directory on `LD_LIBRARY_PATH`, as NVIDIA's tar install asks.

## Run

The binary takes the Python presets and flags (`inference:<preset>`, `--task.*`, `--robot.*`,
`--secondary.*`, `--secondary none`).

Sim-to-sim whole-body tracking (start `python src/holosoma/holosoma/run_sim.py robot:g1-29dof` first):

```bash
src/holosoma_inference/holosoma_cpp/build/holosoma_run_policy inference:g1-29dof-wbt \
    --task.model-path src/holosoma_inference/holosoma_inference/models/wbt/fastsac_g1_29dof_dancing.onnx \
    --task.no-action-scales-by-effort-limit-over-p-gain --task.policy-action-scale 1.0 \
    --task.use-sim-time \
    --task.interface lo
```

Real robot (Unitree wireless controller, robot on `eth0`):

```bash
src/holosoma_inference/holosoma_cpp/build/holosoma_run_policy inference:g1-29dof-wbt \
    --task.model-path src/holosoma_inference/holosoma_inference/models/wbt/fastsac_g1_29dof_dancing.onnx \
    --task.no-action-scales-by-effort-limit-over-p-gain --task.policy-action-scale 1.0 \
    --task.use-joystick \
    --task.interface eth0
```

`fastsac_g1_29dof_dancing.onnx` has no `action_scale` metadata, so without the two action-scale flags the
preset falls back to `robot.default_per_joint_action_scale`, and this model then falls in simulation. The
same applies to the Python runtime.

Locomotion uses `inference:g1-29dof-loco`. Keyboard and joystick controls, the stiff-hold prompt,
dual mode (`x` / X switches to the FastSAC locomotion policy) and model switching (`1`-`9`,
Select) are the same as in the [Python runtime](../README.md#policy-controls).

## Performance

### Contextual policy library

An optional `contextual` configuration section selects the depth-conditioned policy through `holosoma::Policy`. It uses the same `OnnxModel`, provider setup, buffers, profiling and factory as the other native policies. Configure `task.use_phase: false`, the runtime joint names/defaults/gains, and the contextual depth geometry. Models use float32 `obs` and `depth_image`, optional `time_step`, named `actions`, and optional `climb_pred` outputs. The contextual policy supplies zero for the legacy `time_step` input.

The existing API is preserved: locomotion and WBT callers still construct `Policy(config)` or `Policy(preset, checkpoint)` and call `step(robot_state)`. WBT's `set_reference(...)`, commands, reset and `JointCommand` output remain unchanged. Contextual inference adds the overload below; existing callers do not need to supply a `ContextualInput`. Passing the depth and command events together with the robot state keeps them scoped to one tick, including failed or inactive ticks, rather than leaving a pending sensor frame behind a separate setter.

```cpp
holosoma::Policy policy(config);
holosoma::ContextualInput input;
input.monotonic_time = now_seconds;
input.depth = normalized_depth_frame;
input.velocity = std::array<double, 3>{vx, vy, yaw_rate};
const auto& command = policy.step(robot_state, input);
```

Each inference tick requires its own input. Optional command fields are events: omitting them retains the current command rather than resetting a pending transition. Missing depth inserts one zero frame; the caller owns freshness and any startup gate (the Python `NativeContextualRunner` stops an engaged policy once its newest frame is older than `contextual.max_depth_age_s`, 0.25 s by default, and refuses a start until frames return). Climb arbitration can evaluate twice using the same observation/history tick. Reset clears temporal policy state. A zero or non-finite orientation is rejected with the same strict state validation as every other policy kind.

Gravity is computed in the IMU body frame, either from the orientation or from the optional corrected gravity in `RobotState::projected_gravity` (the same IMU-frame quantity the other policies read), and then rotated through the joint chain `contextual.imu_to_obs_joint_chain` (each joint's current angle about its axis, in order from the IMU's link) into the observation frame the model was trained on. Unset, the chain is the command interface's own frame: the G1 waist (`waist_yaw_joint` z, `waist_roll_joint` x, `waist_pitch_joint` y, torso-frame gravity from the pelvis IMU) for primitive commands, and the IMU frame for a continuous velocity command. Set `[]` for IMU-frame gravity, or the chain for another robot. Every listed joint must be a runtime joint.

#### Command interfaces

`contextual.discretizer` selects how a velocity request reaches the model, behind the one `contextual::Policy` front door:

- A discretizer (`simple`, `nearest_primitive`) maps it onto one of 15 one-hot primitive commands, for a model with `obs`/`depth_image` inputs and an optional climb head, as above. Set `require_climb_head: true` to refuse a primitive model without one.
- `null` (`None` in Python, and the default when the key is absent) feeds the clamped velocity itself to a model trained on a continuous velocity command. That model has one flattened input (the proprioceptive terms its metadata names, in order, then the depth frame) and one action output, and declares its contract in ONNX metadata: `policy_kind: hybrid_velocity`, `actor_observation_terms` with `actor_observation_term_dims` and optional `actor_observation_scales` (terms `actions`, `base_ang_vel`, `dof_pos`, `dof_vel`, `fixed_arm_flag`, `projected_gravity`, `velocity_command`), `dof_names`, `default_dof_angles`, `action_scale`, `kp`, `kd`, `command_ranges` (all three axes), and optional `actor_observation_history_length` (1), `actor_policy_input_dim`, `actor_observation_dim`, `depth_policy_shape_hw`, `depth_observation_dim`, `actor_policy_input_groups`, `velocity_command_frame` (`heading`) and `velocity_command_projection` (embedded in the graph, no deadband). Every declared width is checked against what the term assembles for the robot, and every key is validated at construction: a present but malformed key is refused by name rather than treated as absent. The stance and gains are the model's own (configured gains are refused), the command is clamped to the trained ranges with no deadzone, and `effective_command()` reports `contextual::kNoPrimitive`. Primitive-only calls (`SetCommand`, keys, speed modes, `dz`) and options (`require_climb_head`, climb rules, `velocity_primitives`) are refused. The export must also declare its depth preprocessing: `depth_clip_m` (`[near, far]`) and `depth_observation_params.invalid_fill` (`near` or `far`, the plane a pixel with no reading takes), with optional `depth_raw_shape_hw` and `depth_resize` (`bicubic_antialias`), and with `depth_normalization`, `depth_sim_out_of_range`, `depth_definition` (`distance_to_image_plane`) and any crop (all zero) checked against the one preprocessing holosoma implements. The depth frame is fed as supplied, so matching that preprocessing is the transport's job: `contextual::Policy::depth_contract()` (Python: `NativePolicy.depth_contract`) returns the active model's declared near, far, fill, raw frame size, resize and contract name, nullopt for a primitive export. The Python runner's `--depth-topic` applies the active model's contract to every frame, so a policy switch brings its own; it refuses an export that does not declare `depth_raw_shape_hw` and `depth_resize`, and drops a frame of any other size, so the policy's depth goes stale and it stops.

Contextual and live WBT share a ±20 raw-action ceiling before action scaling and previous-action feedback; live WBT can retain a tighter checkpoint limit. Observation clipping and research-policy behavior are independent. Nearest-primitive calibration is caller-supplied through `velocity_primitives`, distance scales and an optional in-place yaw threshold. Metadata joint permutations and configured-gain precedence are retained.

The generic Python `Policy` binding accepts the same `ContextualInput`, and `NativePolicy.step_contextual` forwards to it. There is no Python contextual inference implementation. The standalone SDK runner does not acquire depth frames: transports embed this API and supply their own sensor input, engagement lifecycle and command publication. Existing performance figures below concern the named research policies, not contextual deployment latency.

Measured in sim-to-sim with the MuJoCo bridge on a c6i.4xlarge (Intel Xeon 8375C), using the runtimes' own
per-tick latency reports:

| Model | Python, per tick | C++, per tick | CPU while running (Python / C++) |
|:--|--:|--:|--:|
| `fastsac_g1_29dof_dancing.onnx` (WBT) | 1.12 ms | 0.21 ms | 2.2 / 0.11 cores |
| `fastsac_g1_29dof.onnx` (locomotion) | 0.76 ms | 0.17 ms | 2.2 / 0.11 cores |

Both runtimes track the full dance clip equally well (mean joint error 0.125 vs 0.126 rad, with the action-scale
flags above) and follow the same locomotion commands (0.41 m/s for a 0.5 m/s forward command, over 5 runs each).

## Differences from the Python runtime

- **Inputs:** keyboard and the Unitree wireless controller. USB gamepads (evdev), ROS 2 inputs,
  depth sensors and `wandb://` model paths are not supported. Download models first.
- **Sim time:** `--task.use-sim-time` reads the simulator clock from `LowState.tick`, which the
  simulator bridge sets to the simulation time, instead of the ZMQ clock.
- **Startup:** the runtime waits for the first `LowState` before sending any command.
- **Safety:** if robot state is older than `--runtime.state-timeout-s` (default 0.5 s, 0
  disables), or a command would be non-finite, the runtime damps the robot
  (`kp = 0`, `kd = --runtime.damping-kd`) and exits. On exit (Ctrl-C, L1+R1) it damps for 0.5 s.
- **Model checks:** a model whose ONNX `dof_names` differ from `robot.dof_names` is rejected.
  Each model loaded with `--task.model-path` keeps its own gains when you switch between them.
- **kp level:** the operator kp level cannot go below 0.

## Keeping parity with Python

- `config/inference/*.yaml` is generated from the Python preset registry. After changing a Python
  preset, run `python src/holosoma_inference/holosoma_cpp/scripts/export_presets.py`. A no-sim test fails
  while the files are stale.
- `tests/golden/*.json` are reference runs of the Python policies: commands, observations and
  motion timesteps, tick by tick, for scripted robot states and operator input. The C++ tests
  replay them. Regenerate them from the repository root with
  `python src/holosoma_inference/holosoma_cpp/tests/gen_golden.py` in the `holosoma_inference` environment.
