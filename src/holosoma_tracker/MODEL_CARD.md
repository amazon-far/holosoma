# Holosoma-Tracker checkpoints

Whole-body motion trackers for the Unitree G1 (29 DoF), released with the Holosoma-Tracker technical report. Each ONNX
file maps one observation vector to 29 joint position targets at 50 Hz and carries its deployment contract
(`holosoma_inference.tracking.contract`) in its metadata: joint order, PD gains, action scales, default pose,
observation layout and history initialization.

| File | Model | Observation | Root pose source |
|---|---|---|---|
| `holosoma_local.onnx` | Holosoma-Local | 2267-D | none (`local`) |
| `holosoma_local_fastsac.onnx` | Holosoma-FastSAC (experimental) | 2267-D | none (`local`) |
| `holosoma_global_mocap.onnx` | Holosoma-Global | 1501-D | motion capture (`mocap`) or the simulator (`sim`) |
| `holosoma_global_superodom.onnx` | Holosoma-Global, Super Odometry variant | 1502-D | `mocap`, `sim` or none (`local`) |

## Download

The files are assets of the GitHub release `holosoma-tracker-v1.0`. With holosoma-tracker installed:

    holosoma-tracker-fetch-checkpoints all --dest checkpoints   # or: holosoma_local holosoma_global_mocap ...

Each file is checked against the sha256 in [Checksums](#checksums). `--tag` / `HOLOSOMA_CHECKPOINTS_TAG` and
`--base-url` / `HOLOSOMA_CHECKPOINTS_BASE_URL` select another release or a mirror.

## Models

- **Holosoma-Local** tracks the reference in the robot's heading frame, so its root drifts over long clips. Trained
  with `exp:holosoma-local` (PPO, IsaacSim, the Model 15 plant) for 40,000 iterations on 64 GPUs, on 174,753 public G1
  clips (about 850 hours) described in the [dataset card](holosoma_tracker/data/DATASET_CARD.md).
- **Holosoma-FastSAC** is the same tracker trained with off-policy FastSAC (`exp:holosoma-local-fastsac`), iteration
  100,000. It runs wherever `holosoma_local.onnx` runs.
- **Holosoma-Global** tracks the reference in the world frame given the robot's root pose: from motion capture
  (`holosoma_global_mocap.onnx`), or from [Super Odometry](https://github.com/superxslam/SuperOdom)
  (`holosoma_global_superodom.onnx`, which adds a pose-validity input and keeps tracking as a local tracker when no pose
  is available). Its training recipe is in the [package README](README.md). The released inference code runs the dense
  full-body mode.

## Simulation results

The technical report's MuJoCo evaluation (seed 0, full horizon), reproduced by the
[evaluation kit](holosoma_tracker/eval/README.md): MotionDecode body / wrist position error (mm), Locomotion endpoint
root error (m) and success (%), and HumanTracker's 2,500-clip test split (success %, joint MPJPE in rad, HumanScore).
The Super Odometry model is evaluated on the robot.

| Model | Locomotion body / wrist / root / succ | Manipulation body / wrist / succ | Ground succ | Dance body / wrist / succ | HumanTracker succ / MPJPE / HS |
|---|---|---|---|---|---|
| Holosoma-Local | 26.81 / 27.48 / 0.749 / 100.0 | 33.85 / 41.88 / 100.0 | 78.3 | 43.39 / 52.93 / 95.0 | 90.3 / 0.075 / 51.2 |
| Holosoma-FastSAC | 36.71 / 37.69 / 2.581 / 93.8 | 41.34 / 52.60 / 97.9 | 0.0 | 49.33 / 61.63 / 37.5 | 78.8 / 0.158 / 40.6 |
| Holosoma-Global (motion capture) | 27.88 / 33.24 / 0.030 / 100.0 | 28.54 / 32.41 / 100.0 | 86.7 | 43.17 / 55.69 / 92.5 | 82.9 / 0.077 / 30.3 |

## Limitations

- Hardware behavior depends on the robot's plant, the latency and the pose source.
- The trackers follow the reference they are given and do not check it for feasibility or collisions.

## License and attribution

The code is released under Apache-2.0. License of the checkpoints: to be announced. They are trained on third-party
motion data whose terms also apply:

- "Training data includes Motion Data by Bones Studio (https://bones.studio/). Use of the underlying dataset is
  subject to the BONES Motion Capture Dataset License Agreement."
- HiPHI by Noitom Robotics, revision `58f3b6d`, https://huggingface.co/datasets/noitomrobotics/HiPHI, used under the
  ModalityNet Open Research License v1.0 (non-commercial use only).
- AMASS (https://amass.is.tue.mpg.de/), non-commercial research use only.
- The 100STYLE Dataset by Ian Mason (https://www.ianxmason.com/100style/), CC BY 4.0; retargeted to the G1.
- OMOMO (SIGGRAPH Asia 2023, https://github.com/lijiaman/omomo_release).

## Checksums

| File | sha256 |
|---|---|
| `holosoma_local.onnx` | `dca29de543a9b9f5804573531297cca0ffe7523738558064b7d4d62f0e4ba053` |
| `holosoma_local_fastsac.onnx` | `60da9bc2a20e8f3c3f561b7a3e8c36d4e1aaf21b725a3409b9d52b6e416a0aee` |
| `holosoma_global_mocap.onnx` | `b056983f8e109903d36f32266ac313c41243299993c9e8285a57f3b82809874a` |
| `holosoma_global_superodom.onnx` | `12fbe3ce71a911f2781051596d6aa4a777eac3f550b169c9a0886784e81d038e` |
