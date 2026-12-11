# holosoma-tracker

Whole-body motion trackers for the Unitree G1 (29 DoF), built on Holosoma:

- **Holosoma-Local** tracks the reference in its own heading frame, from teleoperation or recorded motion.
- **Holosoma-Global** also observes the robot's world pose, from motion capture or
  [Super Odometry](https://github.com/superxslam/SuperOdom), and tracks the reference in the world frame.
- **Holosoma-FastSAC** is an experimental recipe: the Holosoma-Local tracker trained with off-policy FastSAC.

Paper: https://arxiv.org/abs/2611.40248 · Project page: https://amazon-far.github.io/holosoma-tracker/

## Install

In an IsaacSim environment of this checkout:

    source scripts/source_isaacsim_setup.sh
    bash scripts/setup_tracker.sh

## Checkpoints

    holosoma-tracker-fetch-checkpoints all --dest checkpoints

Downloads and verifies the released ONNX files. See the [model card](MODEL_CARD.md).

## Train

The training corpus is rebuilt from its public sources with `holosoma-tracker-data`; see the
[dataset card](holosoma_tracker/data/DATASET_CARD.md). `<corpus>` below is its motion directory. Each command shows the
multi-node setup of the released checkpoint. For a single GPU, run `python -m holosoma_tracker.train <preset> ...` with
a smaller `--training.num_envs`. Checkpoints and ONNX exports, which carry their deployment contract, are written to
the run's log directory.

Holosoma-Local (40,000 iterations, 64 GPUs):

    torchrun --nnodes 8 --nproc_per_node 8 --node_rank <node> --master_addr <host> --master_port 29500 \
        -m holosoma_tracker.train exp:holosoma-local logger:wandb --training.num_envs=262144 \
        --command.setup_terms.motion_command.params.motion_config.motion_dir=<corpus>

Holosoma-FastSAC: the same command with `exp:holosoma-local-fastsac` and `--training.num_envs=32768`. The released
checkpoint is iteration 100,000.

Holosoma-Global trains in two stages. Stage 1 trains a motion-capture tracker from scratch (35,000 iterations, 32 GPUs):

    torchrun --nnodes 4 --nproc_per_node 8 --node_rank <node> --master_addr <host> --master_port 29500 \
        -m holosoma_tracker.train exp:holosoma-global logger:wandb --training.num_envs=65536 \
        --command.setup_terms.motion_command.params.motion_config.motion_dir=<corpus>

Stage 2 fine-tunes it for lidar-inertial odometry, starting from a stage-1 checkpoint with an added pose-validity input:

    holosoma-tracker-expand-pose-validity <stage-1 run>/model_<N>.pt stage2_init.pt
    torchrun --nnodes 4 --nproc_per_node 8 --node_rank <node> --master_addr <host> --master_port 29500 \
        -m holosoma_tracker.train exp:holosoma-global-superodom logger:wandb --training.num_envs=65536 \
        --command.setup_terms.motion_command.params.motion_config.motion_dir=<corpus> \
        --training.checkpoint=stage2_init.pt --algo.config.checkpoint_load_mode=warm_start \
        --algo.config.load_optimizer=False

`holosoma_tracker.train` writes every hyperparameter of a run to `holosoma_config.yaml` in its log directory.

## Deploy

Sim-to-sim and on-robot deployment: [Holosoma tracker workflow](../holosoma_inference/docs/workflows/sim-to-sim-holosoma-tracker.md).

## Evaluate

The [evaluation kit](holosoma_tracker/eval/README.md) runs the technical report's MotionDecode and HumanTracker
benchmarks on the released checkpoints.

## Citation

```bibtex
@misc{cao2026holosomatracker,
  title         = {Holosoma-Tracker: Open, Reproducible, and Deployable Humanoid Whole-body Tracking},
  author        = {Cao, Jinkun and Zhao, Shibo and Setapen, Adam and Shi, Guanya and Liu, Karen and Abbeel, Pieter and Duan, Rocky and Sferrazza, Carmelo},
  year          = {2026},
  eprint        = {2611.40248},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url           = {https://arxiv.org/abs/2611.40248}
}
```
