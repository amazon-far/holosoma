# Holosoma-Tracker checkpoints

Whole-body motion trackers for the Unitree G1 (29 DoF), released with the Holosoma technical report. Each ONNX file
maps one observation vector to 29 joint position targets at 50 Hz and carries the Holosoma tracker contract
(`holosoma_inference.tracking.contract`): joint order, PD gains, action scales, default pose, observation layout and
history initialization. A runtime reads everything it needs to deploy a checkpoint from that metadata. The released
checkpoints reproduce their rows of the technical report's tables with the
[evaluation kit](holosoma_tracker/eval/README.md).

| File | Model | Observation | Root pose source | PD gains |
|---|---|---|---|---|
| `holosoma_local.onnx` | Holosoma-Local | 2267-D | none (`local`) | Unitree G1 Model 15 |
| `holosoma_local_fastsac.onnx` | Holosoma-FastSAC | 2267-D | none (`local`) | Unitree G1 Model 15 |
| `holosoma_global_mocap.onnx` | Holosoma-Global | 1501-D | motion capture (`mocap`) or the simulator (`sim`) | wrist pitch/yaw kp 16.778 |
| `holosoma_global_superodom.onnx` | Holosoma-Global, Super Odometry variant | 1502-D | motion capture (`mocap`), the simulator (`sim`) or none (`local`) | wrist pitch/yaw kp 8.6 |

Checksums are listed in [Checksums](#checksums). The PD gains and action scales of each file are in its metadata, so
the ONNX files can run on the same robot. The training checkpoints (`.pt`) are not released yet.

## Download

The released files are attached to a GitHub release of this repository. From a checkout of this repository, with
holosoma-tracker installed (`bash scripts/setup_tracker.sh` in a Holosoma environment):

    holosoma-tracker-fetch-checkpoints all --dest checkpoints   # or: holosoma_local holosoma_global_mocap ...

It downloads each file flat into `--dest`, checks it against the sha256 of [Checksums](#checksums) (the package's
`holosoma_tracker/SHA256SUMS`) and prints its local path. It downloads from
`https://github.com/amazon-far/holosoma/releases/download/<tag>/<file>`, by default from the release this package
expects (`holosoma-tracker-v1.0`, not published yet: until it is, the tool says so). `--tag` or
`HOLOSOMA_CHECKPOINTS_TAG` selects another release, and `--base-url` or `HOLOSOMA_CHECKPOINTS_BASE_URL` a mirror with
the same `<tag>/<file>` layout. Every tool takes a local path to a checkpoint, so files obtained any other way work the
same. The release's assets are listed in [RELEASING.md](RELEASING.md).

## Holosoma-Local

- **What it does:** tracks a G1 reference motion in the robot's heading frame. It sees no world position, so the
  root drifts over long clips.
- **Interface:** nine 50 Hz proprioception frames (five of them read by the policy) and the reference 0, 0.04, ...,
  0.16 s ahead; the history starts as copies of the first frame.
- **Training:** the `exp:holosoma-local` recipe of this package (PPO on IsaacSim, the Model 15 plant
  `holosoma_tracker/robots/g1_model15.yaml`), trained from scratch on the released public catalog, 64 L40S GPUs with
  4,096 environments each. The recipe runs 40,000 iterations, which for the released checkpoint took 93 hours, about
  6,000 GPU-hours and 2.5e11 environment steps. Its training checkpoint is not released;
  `holosoma-tracker-convert-checkpoint` converts a training checkpoint of your own into a release checkpoint, and
  `--training.checkpoint` resumes from either.
- **Training data:** 174,753 G1 clips (851.1 hours at 50 Hz, mirrors included) from Bones-seed, HiPHI, AMASS, 100STYLE
  and OMOMO, described in the [dataset card](holosoma_tracker/data/DATASET_CARD.md). The release ships the catalog and
  the SHA-256 of every clip, not the clips. They are rebuilt from the sources: the Bones-seed G1 retargets that pass the
  SONIC robot filter, and HiPHI retargeted with the released pipeline. The AMASS (with its CMU subset), 100STYLE and
  OMOMO clips come from public G1 retargets.

## Holosoma-FastSAC

- **What it does:** the Holosoma-Local tracker trained with FastSAC (off-policy soft actor-critic) instead of PPO;
  like Holosoma-Local, it tracks a G1 reference motion in the robot's heading frame without world-position feedback.
- **Interface:** the same as Holosoma-Local (2267-D input, the same tracker contract); it runs wherever
  `holosoma_local.onnx` runs.
- **Training:** `exp:holosoma-local-fastsac` (see the package README): the Holosoma-Local recipe (environment, rewards,
  randomization, motion sampler and observations) with the FastSAC learner, on the Model 15 plant and the Holosoma-Local
  training data; 64 L40S GPUs (8 nodes x 8) with 512 environments each. The released checkpoint is iteration 100,000.
  Its training checkpoint is not released.

## Holosoma-Global

- **What it does:** tracks the reference in the world frame, given an estimate of the robot's root pose. The
  motion-capture model takes the pose from motion capture (or, in sim-to-sim, the simulator). The Super Odometry variant
  also reads a pose-validity input and keeps tracking, as a local tracker, when no pose is available.
- **Interface:** the reference 0, 0.04, ..., 0.16 s ahead, with root-position targets relative to the estimated
  root pose; zero-filled history. Both ONNX files also contain the sparse keypoint encoder (their metadata lists the
  five-, three- and two-point modes), but the released inference code runs only the dense full-body mode. The pose
  source is chosen at deployment.
- **Training:** two stages on the Model 15 plant, `exp:holosoma-global` from scratch, then the Super Odometry stage
  `exp:holosoma-global-superodom` (see the package README).

## Simulation results

Measured in the technical report's MuJoCo evaluation (seed 0, full horizon, one rollout per clip): MotionDecode body and
wrist position error (mm), Locomotion endpoint root error (m) and success (%, failure = pelvis-height error above 0.30
m), and HumanTracker's 2,500-clip test split (success %, joint MPJPE in rad, HumanScore). The Super Odometry model is
evaluated on the robot only.

| Model | Locomotion body / wrist / root / succ | Manipulation body / wrist / succ | Ground succ | Dance body / wrist / succ | HumanTracker succ / MPJPE / HS |
|---|---|---|---|---|---|
| Holosoma-Local | 26.81 / 27.48 / 0.749 / 100.0 | 33.85 / 41.88 / 100.0 | 78.3 | 43.39 / 52.93 / 95.0 | 90.3 / 0.075 / 51.2 |
| Holosoma-FastSAC | 36.71 / 37.69 / 2.581 / 93.8 | 41.34 / 52.60 / 97.9 | 0.0 | 49.33 / 61.63 / 37.5 | 78.8 / 0.158 / 40.6 |
| Holosoma-Global (motion capture) | 27.88 / 33.24 / 0.030 / 100.0 | 28.54 / 32.41 / 100.0 | 86.7 | 43.17 / 55.69 / 92.5 | 82.9 / 0.077 / 30.3 |

## Limitations

- Results are from simulation; hardware behavior depends on the robot's plant, the latency and the pose source.
- The trackers follow the reference they are given. They do not check it for feasibility or collisions with the
  scene.

## License and attribution

The code in this repository is released under Apache-2.0. License of the checkpoints: to be announced. The
checkpoints are trained on third-party motion data with their own terms, so their use is subject to those terms in
addition to the checkpoint license:

- "Training data includes Motion Data by Bones Studio (https://bones.studio/). Use of the underlying dataset is
  subject to the BONES Motion Capture Dataset License Agreement."
- HiPHI by Noitom Robotics, revision `58f3b6d`, https://huggingface.co/datasets/noitomrobotics/HiPHI, used under the
  ModalityNet Open Research License v1.0 (non-commercial use only).
- AMASS (https://amass.is.tue.mpg.de/), non-commercial research use only.
- The 100STYLE Dataset by Ian Mason (https://www.ianxmason.com/100style/), CC BY 4.0; retargeted to the G1.
- OMOMO (SIGGRAPH Asia 2023, https://github.com/lijiaman/omomo_release).

The [dataset card](holosoma_tracker/data/DATASET_CARD.md) lists the terms of every source.

## Checksums

sha256 of the released files:

| File | sha256 |
|---|---|
| `holosoma_local.onnx` | `dca29de543a9b9f5804573531297cca0ffe7523738558064b7d4d62f0e4ba053` |
| `holosoma_local_fastsac.onnx` | `60da9bc2a20e8f3c3f561b7a3e8c36d4e1aaf21b725a3409b9d52b6e416a0aee` |
| `holosoma_global_mocap.onnx` | `b056983f8e109903d36f32266ac313c41243299993c9e8285a57f3b82809874a` |
| `holosoma_global_superodom.onnx` | `12fbe3ce71a911f2781051596d6aa4a777eac3f550b169c9a0886784e81d038e` |
