# holosoma-tracker

Holosoma-Tracker: whole-body motion trackers for the Unitree G1, built on Holosoma.

- The Holosoma-Local training recipe: the preset `exp:holosoma-local`, the Model 15 robot preset
  `robot:g1-29dof-model15`, and its networks, PPO variant, terms and motion pool.
- The Holosoma-Global training recipe: the preset `exp:holosoma-global`, its PPO variant, transformer actor, motion
  command and terms, and its Super Odometry training stage, `exp:holosoma-global-superodom`.
- `holosoma_tracker.data`: `holosoma-tracker-data`, which builds, verifies, expands and rebuilds releases of
  the Holosoma-Local training corpus; its composition, format and licenses are in the
  [dataset card](holosoma_tracker/data/DATASET_CARD.md).
- The released checkpoints, Holosoma-Local, Holosoma-FastSAC and Holosoma-Global, are described in the
  [model card](MODEL_CARD.md), with their download (`holosoma-tracker-fetch-checkpoints`).
- `holosoma_tracker.eval`: the [evaluation kit](holosoma_tracker/eval/README.md) that reproduces the technical report's
  MotionDecode and HumanTracker results of the released checkpoints.

Every exported checkpoint carries the Holosoma tracker contract (`holosoma_inference.tracking.contract`), which a
runtime reads to deploy it.

## Training Holosoma-Local

On a Linux cluster, activate the IsaacSim environment and install the matching packages from this checkout:

    source scripts/source_isaacsim_setup.sh
    bash scripts/setup_tracker.sh

Tracker requires Python >=3.10. The setup script installs core, inference, tracker, and its data extra into the
active environment. Fresh IsaacSim and MuJoCo setup scripts also install it; rerun `setup_tracker.sh`
when updating an existing environment.

`exp:holosoma-local` is the recipe of the released Holosoma-Local checkpoint: an MLP command encoder with a bounded
64-D latent, the 2267-D observation of the deployed ONNX (nine 50 Hz proprioception frames and the reference 0, 0.04,
..., 0.16 s ahead), PPO on IsaacSim with the Unitree G1 Model 15 plant (`holosoma_tracker/robots/g1_model15.yaml`).
Three parts of it are for low-posture motions:

- An undesired contact is not penalized where the reference motion itself puts that body on the ground (its lowest
  collision point within 2 cm of the ground), so kneeling, sitting, lying and crawling are not penalized for tracking
  the reference.
- The pelvis / hip_roll self-collision pairs are filtered: their collision primitives interpenetrate once hip
  flexion passes about 83 degrees, in every deep squat and sit.
- Low-posture and reach clips are drawn 10 times as often into the motion pools
  (`command.setup_terms.motion_command.params.motion_config.oversample_spec`, the package's
  `low_posture_oversample.json`). The spec belongs to the released corpus catalog; on another corpus set it to `''` or
  to a spec of that corpus (`holosoma_tracker/command/oversample.py`).

`exp:holosoma-local-base` is the same recipe without these three.

The current public corpus release contains hashes only: rebuild the clips from licensed sources first (see the dataset
card). `expand` below requires a compact release containing clip files; it rejects hashes-only catalogs. The released
checkpoints reproduce their evaluation-kit rows. The recipe runs 40,000 iterations; the released checkpoint was
trained with it on 64 GPUs (8 nodes x 8) with 4,096 environments each:

    holosoma-tracker-data expand <release> <corpus> --workers 0
    source scripts/source_isaacsim_setup.sh
    torchrun --nnodes 8 --nproc_per_node 8 --node_rank <node> --master_addr <host> --master_port 29500 \
        -m holosoma.train_agent exp:holosoma-local logger:wandb \
        --training.num_envs=262144 \
        --command.setup_terms.motion_command.params.motion_config.motion_dir=<corpus>

- `--training.num_envs` is the total over all ranks. Each rank seeds its environments with `training.seed + rank`.
- `holosoma.train_agent` writes the run's resolved configuration, every hyperparameter included, to
  `holosoma_config.yaml` in its log directory.
- `logger:wandb` records videos by default, and encoding them needs `ffmpeg` on `PATH`. Known issue: without it,
  training stops at the first recorded video; install ffmpeg or pass `--logger.video.enabled False`.
- Every rank reads the whole corpus directory (`motion_catalog=<file>` restricts it to the `<clip>.npz` names listed
  in a file). Each rank trains on a pool of 1,024 clips drawn from the whole corpus by a failure-adaptive sampler.
  The pool turns over completely every 250 iterations, without resetting environments.
- Load-time augmentations: a quarter of the locomotion, standing, squatting and balance clips get the upper body of
  another clip, a tenth of the clips freeze from a random frame, and velocities are recomputed from the augmented
  poses.
- Checkpoints (`model_<iteration>.pt`) and actor ONNX exports are written every 500 iterations.
  `--training.checkpoint=<model_N.pt>` resumes at iteration N + 1 with the sampler counters of the checkpoint.
  `--algo.config.num_learning_iterations` sets the number of iterations to run.
- For a single-GPU run, use `python -m holosoma.train_agent exp:holosoma-local` with the same options and a smaller
  `--training.num_envs`.

### FastSAC

`exp:holosoma-local-fastsac` trains the same tracker with FastSAC: the environment, rewards, randomization, motion
sampler, observations and the exported 2267-D interface are those of `exp:holosoma-local`; only the learner differs.
It runs 512 environments per GPU (`--training.num_envs=32768` on 64 GPUs); the reported checkpoint is iteration
100,000. Relative to the core FastSAC (`holosoma_tracker/agents/fast_sac.py`):

- the tanh bound of a joint reaches its furthest limit through the per-joint action scale, plus effort / kp on the hip
  (pitch, roll, yaw), knee and ankle-pitch joints;
- the motion sampler does its end-of-iteration work every 24 environment steps, the PPO recipe's iteration;
- timed-out transitions bootstrap from their terminal observations.

Checkpoints (`model_<step>.pt`) and ONNX exports carry the same tracker contract as the PPO exports. Every
hyperparameter is in the preset, `holosoma_local_fast_sac` in `holosoma_tracker/config_values/algo.py`
(a `TrackerFastSACConfig`, `holosoma_tracker/agents/config.py`, over the core `FastSACConfig` defaults).

### Exports and release checkpoints

- Every `model_<iteration>.onnx` carries the Holosoma tracker contract (`holosoma_inference.tracking.contract`): the
  `holosoma-local` deploy spec, the repeat-first history and the robot preset `g1-29dof-model15`, plus the policy's
  joint order, gains, action scales, default pose and observation terms.
  `--algo.config.export_spec` and `--algo.config.export_robot` choose the spec and the recorded robot preset.
- `holosoma-tracker-convert-checkpoint model_<N>.pt release.pt` turns a training checkpoint into a release
  checkpoint: the actor and critic weights, the observation normalizers, the optimizer state and the iteration, with
  the run's environment state and other keys dropped. `--training.checkpoint=release.pt` resumes from it (the motion
  sampler starts from fresh counters). The training checkpoint of the released Holosoma-Local is not released; this
  applies to your own runs.
- `holosoma-tracker-expand-pose-validity model_<N>.pt stage2_init.pt` gives a Holosoma-Global checkpoint the
  pose-validity input, as the warm start of its Super Odometry stage (see below).
- The MuJoCo scene of the Model 15 plant is registered as `g1-29dof-model15` in the `holosoma.sim2sim.mujoco_scenes`
  entry points, for sim-to-sim runners that simulate the plant an export records.

## Training Holosoma-Global

The package trains Holosoma-Global in two stages on the Model 15 plant with an explicit-torque PD drive:
`exp:holosoma-global` from scratch, then the Super Odometry stage `exp:holosoma-global-superodom` (below). It tracks
the reference in the world frame:

- Actor: a 4-layer bidirectional transformer (width 384, 6 heads) over 11 tokens: five 25 Hz proprioception frames,
  five dense reference frames 0, 0.04, ..., 0.16 s ahead (joint positions and velocities, root position relative to
  the robot root, root rotation) and one sparse key-point token. The 1501-D input ends with two tracking-mode bits.
  Each episode draws a tracking mode, dense or five, three or two key points; the sparse modes mask the dense tokens.
  During PPO updates the actor adds a reconstruction loss of the dense reference and, on sparse rows, an alignment of
  the sparse token to the dense ones. Critic: an MLP over privileged observations.
- Rewards: root, body and wrist poses and velocities in the world frame, body poses re-anchored on the robot root,
  end-effector points in the anchor frames, and regularizers.
- Episodes end at the end of their clip, or when a tracked body is more than 0.5 m from its reference in the world
  frame.
- Resets come from a failure-adaptive sampler over 1 s bins of every clip in `motion_dir`, 200 frames before the drawn
  frame at most. Each rank holds an active pool of 1,024 clips drawn from the whole corpus and redrawn every 250
  iterations; only the pool's clips are in memory. Half of the failed environments restart 0.5 s before their failure
  frame, playback speed is drawn from U[1.0, 1.35], and 10% of the clips freeze from a random frame.
- Domain randomization: contact materials, base center of mass, joint position bias, torso and wrist mass x0.8-1.5,
  pushes every 4-6 s, on 1-5 mm rough terrain.

Stage 1, `exp:holosoma-global`, runs 35,000 iterations, for example on 32 GPUs (4 nodes x 8) with 2,048
environments each:

    source scripts/source_isaacsim_setup.sh
    torchrun --nnodes 4 --nproc_per_node 8 --node_rank <node> --master_addr <host> --master_port 29500 \
        -m holosoma.train_agent exp:holosoma-global logger:wandb \
        --training.num_envs=65536 \
        --command.setup_terms.motion_command.params.motion_config.motion_dir=<corpus>

- `--training.checkpoint=<model_N.pt> --algo.config.checkpoint_load_mode=warm_start` starts a fine-tuning stage from a
  checkpoint: it loads the networks, the observation normalizers and the optimizer moments, restarts the iteration
  count at 0 and trains at the configured learning rates (`--algo.config.load_optimizer=False` also resets the
  optimizer). Without `checkpoint_load_mode`, `--training.checkpoint` resumes the run.
- Stage 1's `model_<iteration>.onnx` holds the policy and its observation normalizer (1501-D input) and carries the
  Holosoma tracker contract of the `holosoma-global` deploy spec, which the deploy runtimes read; stage 2 exports the
  1502-D `holosoma-global-pose-validity` spec (below).
- Stage 2, the Super Odometry variant `exp:holosoma-global-superodom`, warm-starts from a stage-1 checkpoint given
  the pose-validity input (the expanded actor's actions equal the original's):

      holosoma-tracker-expand-pose-validity <exp:holosoma-global run>/model_<N>.pt stage2_init.pt
      torchrun --nnodes 4 --nproc_per_node 8 --node_rank <node> --master_addr <host> --master_port 29500 \
          -m holosoma.train_agent exp:holosoma-global-superodom logger:wandb \
          --training.num_envs=65536 \
          --command.setup_terms.motion_command.params.motion_config.motion_dir=<corpus> \
          --training.checkpoint=stage2_init.pt --algo.config.checkpoint_load_mode=warm_start \
          --algo.config.load_optimizer=False

  It adds the pose-validity input (1502-D, exported with the `holosoma-global-pose-validity` deploy spec), reads the
  world pose and base velocity through the odometry terms (`holosoma_tracker.terms.global_odometry`) with the measured
  error process and pose-dropout windows (`OdometryCorruption`), and weights the local end effectors 2.0
  (`holosoma_tracker.config_values.global_superodom`).
