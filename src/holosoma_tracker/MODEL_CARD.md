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

`--tag` / `HOLOSOMA_CHECKPOINTS_TAG` and `--base-url` / `HOLOSOMA_CHECKPOINTS_BASE_URL` select another release or a
mirror.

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

## Training checkpoints

Holosoma-Local and the two Holosoma-Global policies are released together with their training checkpoints, as assets of
the same release: `holosoma_local.pt`, `holosoma_global_mocap.pt` and `holosoma_global_superodom.pt`, with the
conversion script `to_trainer_checkpoint.py`. Each checkpoint holds the actor and critic weights and the mean and
variance of the observation normalizers, and a small config: the experiment preset it loads into
(`exp:holosoma-local`, `exp:holosoma-global` or `exp:holosoma-global-superodom`), the observation and action sizes, the
joint order and the control constants of the policy (default pose, joint gains, action scales, clips, control rate), as
in the ONNX contract. There is no optimizer state and no training state. The files hold only plain tensors and a plain
config and load with `torch.load(path, weights_only=True)`; the ONNX exported from a checkpoint gives the same actions
as the released ONNX file.

To train a policy further, convert its checkpoint into the file the trainer loads, then pass that file to the trainer:

    python to_trainer_checkpoint.py holosoma_local.pt holosoma_local_trainer.pt
    python -m holosoma.train_agent exp:holosoma-local --training.checkpoint=holosoma_local_trainer.pt \
        --algo.config.load_optimizer=False --command.setup_terms.motion_command.params.motion_config.motion_dir=<corpus>

The Holosoma-Global checkpoints load the same way with `exp:holosoma-global` and `exp:holosoma-global-superodom`.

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

The code is released under Apache-2.0. The checkpoints are released under CC BY-NC 4.0
(https://creativecommons.org/licenses/by-nc/4.0/). They are trained on third-party motion data whose terms also apply:

- "Training data includes Motion Data by Bones Studio (https://bones.studio/). Use of the underlying dataset is
  subject to the BONES Motion Capture Dataset License Agreement."
- HiPHI by Noitom Robotics, revision `58f3b6d`, https://huggingface.co/datasets/noitomrobotics/HiPHI, used under the
  ModalityNet Open Research License v1.0 (non-commercial use only).
- AMASS (https://amass.is.tue.mpg.de/), non-commercial research use only.
- The 100STYLE Dataset by Ian Mason (https://www.ianxmason.com/100style/), CC BY 4.0; retargeted to the G1.
- OMOMO (SIGGRAPH Asia 2023, https://github.com/lijiaman/omomo_release).
