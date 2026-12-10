# Sim-to-Sim Holosoma Motion Tracking (Local and Global)

> **See also:** [Sim-to-Sim Whole Body Tracking](sim-to-sim-wbt.md) for the shared MuJoCo controls, [Native inference library](../native-library.md) for the live WBT API, and [Native library](#native-library) below for how it runs a tracker contract

This guide runs a Holosoma-Local tracker checkpoint (`holosoma_local.onnx`) on a reference clip, against the Unitree G1 Model 15 plant in MuJoCo. The last section runs Holosoma-Global the same way.

## Overview

The checkpoint carries its tracker contract in its ONNX metadata: joint order, gains, action scales, default pose and observation layout. The inference preset `inference:g1-29dof-holosoma-local` reads all of it from there; you supply the checkpoint and a reference clip. The native engine builds the observation and runs the policy; the Python runner hands it the reference frames at the checkpoint's lookahead offsets every control tick.

A reference clip is a holosoma motion NPZ at the control rate, 50 Hz: `fps`, `joint_names`, `joint_pos` (with or without the 7-value root pose prefix), `body_names` and `body_quat_w`, which must contain the `pelvis`. `src/holosoma/holosoma/data/motions/g1_29dof/whole_body_tracking/sub3_largebox_003_mj.npz` is one. Resample other clips to 50 Hz first, and split a clip of several concatenated motions (`motion_ends`) into one clip per motion.

## Prerequisites

- MuJoCo environment (`scripts/source_mujoco_setup.sh`) with `holosoma_tracker` installed (`bash scripts/setup_tracker.sh`), for the Model 15 plant
- Holosoma inference environment (`scripts/source_inference_setup.sh`)
- A Holosoma-Local ONNX checkpoint and a 50 Hz reference clip. The released checkpoints download with
  `holosoma-tracker-fetch-checkpoints holosoma_local holosoma_global_mocap holosoma_global_superodom --dest .` (see the
  [model card](../../../holosoma_tracker/MODEL_CARD.md#download)); any local path works with `--task.model-path`.

Use `--task.interface lo` (loopback) when inference and MuJoCo run on the same machine.

## 1. Start MuJoCo with the Model 15 plant

```bash
source scripts/source_mujoco_setup.sh
python src/holosoma/holosoma/run_sim.py simulator:mujoco-tracker-sim2sim robot:g1-29dof-model15
```

`robot:g1-29dof-model15` is the Model 15 plant the trackers train on; under run_sim its joints are torque-driven: the SDK bridge applies the PD torques of the commands it receives, as the robot's motor drivers do. The bridge presents the motors in the G1 motor order, whatever the plant's joint order, so the robot-side joint mapping is the same as on hardware. The robot spawns hanging from the gantry.

`simulator:mujoco-tracker-sim2sim` is run_sim's bridged MuJoCo simulator (`simulator:mujoco`) with a lighter bridge, so that the simulation keeps real time on more machines (see "Keep the simulation in real time" below). The SDK state is exchanged every 4th physics step, 500 Hz at the 2 kHz MuJoCo physics, and no odometry is published. The joint PD torques are still computed on every physics step. When something reads the odometry topic (`rt/odommodestate`, for example a motion-capture root source fed from the simulator), restore the full bridge:

```bash
python src/holosoma/holosoma/run_sim.py simulator:mujoco-tracker-sim2sim robot:g1-29dof-model15 \
    --simulator.config.bridge.transport-decimation 1 --simulator.config.bridge.publish-odom True
```

### IsaacSim

The same plant runs on IsaacSim with torque-driven joints and the physics at 1 kHz:

```bash
source scripts/source_isaacsim_setup.sh
python src/holosoma/holosoma/run_sim.py simulator:isaacsim robot:g1-29dof-model15 --simulator.config.sim.fps 1000
```

Keep the 1 kHz physics. The bridge recomputes its PD torques once per physics step, and at the default 200 Hz the robot collapses under the stiff startup gains within seconds of leaving the gantry, before the policy starts. This happens with the core `robot:g1-29dof` as well.

## 2. Launch the tracker

```bash
source scripts/source_inference_setup.sh
python3 src/holosoma_inference/holosoma_inference/run_policy.py inference:g1-29dof-holosoma-local \
    --task.model-path holosoma_local.onnx \
    --task.ref-motion-path src/holosoma/holosoma/data/motions/g1_29dof/whole_body_tracking/sub3_largebox_003_mj.npz \
    --task.no-use-joystick \
    --task.use-sim-time \
    --task.interface lo
```

`--task.use-sim-time` reads the simulator's clock, so the runner can warn when the simulation falls behind real time (see below). On a robot, leave it off.

## Keep the simulation in real time

Bridged sim-to-sim has to run at real time. The tracker ticks at 50 Hz of wall-clock time and plays one reference frame per tick, so a simulator running at 0.5x real time plays the clip twice as fast in sim time, and lets the policy act twice as often per simulated second. Fast motions then fail on slow machines.

Check the simulator's log line, which should read `1.00x`:

```
Simulation performance: 0.40x real time (0.50 sim s / 1.26 wall s) | 793.6 physics steps/s | 198.4 control steps/s
```

With `--task.use-sim-time`, the runner also warns once the simulation has stayed below 0.9x for more than 2 s.

`simulator:mujoco-tracker-sim2sim` already lightens the bridge: it exchanges the SDK state every 4th physics step and publishes no odometry, the same as `--simulator.config.bridge.transport-decimation 4 --simulator.config.bridge.publish-odom False` on `simulator:mujoco`. If the simulator still falls behind, use a faster CPU.

On current server CPUs the full bridge (`simulator:mujoco`) runs at about 0.4-0.6x real time, and the robot fell on a dance clip on the slower ones; the lighter bridge (`simulator:mujoco-tracker-sim2sim`) runs at about 0.9-1.0x and tracked it without falls.

## 3. Run the clip

1. In the policy terminal, press `Enter` when prompted: the robot holds the stiff startup pose, still hanging from the gantry.
2. Press `i`: the robot moves to the clip's first pose over 20 s with the stiff gains (`--task.init-ramp-steps` sets the duration). Wait for it to finish.
3. In the MuJoCo window, press `8` until the feet touch the ground.
4. In the policy terminal, press `]`: the policy and the clip start together. Then press `9` in the MuJoCo window to remove the gantry. The clip's last frame is held when it ends.
5. Press `m` to restart the clip from its first frame, and `o` to stop: the robot holds the pose the policy last commanded, with the stiff gains.

Run the init ramp while the robot hangs. A clip's first pose is not necessarily balanced under the stiff gains alone, and ramping into it on the ground can topple the robot before the policy starts.

When the runner exits, on a kill command, an error, Ctrl-C or SIGTERM, it holds a damping command (zero stiffness, `--task.damping-kd` damping) for 0.5 s before it closes, as the C++ runner does.

A start from the stopped state and every restart (`m`) begin a fresh episode: the observation history, the last action and the captured headings are reset, so the robot tracks the clip's motion from wherever it faces. A start while the tracker runs is ignored.

## Holosoma-Global

Holosoma-Global also tracks the reference's root translation, so it needs a world root pose: the robot's pelvis position in the world, which a robot's own sensors do not report. Run it with `inference:g1-29dof-holosoma-global`, which has the Holosoma-Local preset's control flow and runs the checkpoint with the zero-filled observation history it was trained with. `--task.root-source` selects where the root pose comes from:

- `mocap` (the preset's default): a motion-capture rigid body on the pelvis, published as ROS 2 `geometry_msgs/PoseStamped` on `--task.mocap-pose-topic`. The root linear velocity is a finite difference of the recent positions. When the tracker starts, the heading offset between the rigid body and the IMU is captured, and the positions and velocities are rotated by it into the IMU's yaw frame.
- `sim`: the bridged simulator's ground-truth base odometry on `rt/odommodestate`, for sim-to-sim.
- `local`: none. The root translation residual and the root linear velocity read zero, and a pose-validity input reads 0, so the tracker follows the clip's joints and heading but not its translation.

`holosoma_global_mocap.onnx` (1501-D) was trained with a root pose; run it with `mocap` or `sim`. `holosoma_global_superodom.onnx` (1502-D) has a pose-validity input and runs with `mocap`, `sim` or `local`.

The clip also needs `body_pos_w` with the pelvis position. When the policy starts, the clip is aligned onto the robot: rotated by the heading difference and moved so that its current root sits on the robot's root, so it plays from wherever the robot stands. A start waits for the first root sample, and a start with a sample older than `--task.root-state-max-age-s` (0.5 s) is refused. While it tracks, such a stale sample is a fault: the runner holds the damping command and exits.

In sim-to-sim, the simulator has to publish its odometry, which `simulator:mujoco-tracker-sim2sim` turns off. Turn it back on and keep the lighter bridge's transport decimation (4). Publishing the odometry costs speed: expect about 0.6-1.0x real time on current server CPUs, so check the "Simulation performance" line and the runner's real-time warning (see "Keep the simulation in real time"):

```bash
source scripts/source_mujoco_setup.sh
python src/holosoma/holosoma/run_sim.py simulator:mujoco-tracker-sim2sim robot:g1-29dof-model15 \
    --simulator.config.bridge.publish-odom True
```

```bash
source scripts/source_inference_setup.sh
python3 src/holosoma_inference/holosoma_inference/run_policy.py inference:g1-29dof-holosoma-global \
    --task.model-path holosoma_global_mocap.onnx \
    --task.ref-motion-path src/holosoma/holosoma/data/motions/g1_29dof/whole_body_tracking/sub3_largebox_003_mj.npz \
    --task.root-source sim \
    --task.no-use-joystick \
    --task.use-sim-time \
    --task.interface lo
```

Run the clip with the keys of "Run the clip" above.

## Native library

A checkpoint that carries a Holosoma tracker contract (the `holosoma_tracker_*` metadata that `holosoma_cpp/src/tracker_contract.cpp` reads and the tracker package's exporter, `holosoma_tracker.contract`, writes) runs on the live WBT API of the [native inference library](../native-library.md), as `HolosomaTrackerPolicy` (`holosoma_cpp/tracker_policy.hpp`), which `Policy` selects for such a checkpoint. The contract describes the observation layout, gains, action scales, default pose and joint order, and the graph may have a single `obs` input. Its joints are matched to `robot.dof_names` by name, so state, reference, command and gain arrays still follow `robot.dof_names`. `task.rl_rate` must equal the contract's control rate. A START from the stopped state and every START_MOTION_CLIP begin a fresh episode: history, action feedback and both headings are reset, as the trackers were trained.

The contract's `holosoma_tracker_history_initialization` is part of the trained observation, so it replaces `task.wbt_history_initialization`, and the load log names the mode that runs: Holosoma-Local declares `repeat_first`, the Holosoma-Global trackers `zero`. The contract's action clip bounds the raw actions, as a declared clip does for other live checkpoints.

The Holosoma-Local contract has seven reserved, zero-filled inputs (1,107 values, `zeros` terms of the deploy spec in `holosoma_tracker.tools.tracker_specs`) that the network does not read. The input after them is the constant `[1, 0, 0]`.

A global tracker contract (Holosoma-Global) runs in its full-body mode: its sparse key-point inputs are `zeros` terms and its encoder select the constant `[1, 0]`. It also reads the root's world position and linear velocity. Call `set_root_pose_valid(True)` when the states the policy steps carry a live world root pose in `base_pos` and `base_lin_vel` (world frame; from motion capture or a simulator), and give each reference slot the anchor's world position in `ReferenceWindow.pos` (`PolicyReferenceFrame.pos` for an explicit current frame). At the first observation of an episode the clip is aligned onto the robot (the yaw and translation that map the reference's current root onto the robot's root), and the policy tracks the aligned anchor positions in the robot's base frame. Without a valid root pose, which is the default because a robot SDK reports none, the root translation residual and the root linear velocity read zero, and a pose-validity input reads 0 (1 with a root pose). In C++, the live core `WbtPolicy` takes the same root pose as `RobotObservation::base_pos_w` and `base_lin_vel_w`, and the anchor positions as `WbtReferenceFrame::root_pos_w`.

The INIT command ramps to its target over `task.init_ramp_steps` ticks (500 by default) with the policy's gains (`task.init_ramp_gains: policy`, scaled by `robot.interp_gain_scale`). With `task.init_ramp_gains: stiff`, as the tracker presets set, it uses `robot.stiff_startup_kp`/`kd`; while stopped, the tracker then also holds the pose it last commanded (before any, the stiff startup pose) at those gains, ramps from that hold to the reference's current frame, and ignores INIT while the policy runs. Only the tracker task config sets these two fields; other policies ramp over 500 ticks with the policy's gains.
