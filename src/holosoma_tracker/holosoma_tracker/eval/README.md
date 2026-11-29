# Holosoma tracker evaluation kit

This kit reproduces the simulation results of the Holosoma technical report from the released checkpoints, using
public code and data plus the edits, patches, adapters and pins in this directory:

- **MotionDecode (MD):** four held-out splits, Locomotion-80, Manipulation-48, Ground-60 and Dance-40 (228 clips),
  rolled out in the sim2real tracking harness on the Unitree G1 Model 15 plant. Reported per split: body and wrist
  position error (mm), success (%) and, on Locomotion, the endpoint root error (m).
- **HumanTracker (HT):** the benchmark's full 2,500-clip test split in its own MuJoCo harness, scene and whole-body
  termination rule. Reported per motion family and overall: success (%), joint MPJPE (rad) and HumanScore (0-100).

Everything runs on CPU. The expected values were recorded on x86-64 CPUs, where a rerun reproduced every clip bit for
bit; see [Expected numbers and tolerances](#expected-numbers-and-tolerances).

| Directory | Contents |
|---|---|
| `motiondecode/` | `setup_harness.sh`, the harness edits `sim2real_7fb055e_edits.json` and their applier `apply_harness_edits.py`, `suites.json` (harness, plant and split pins with a sha256 for every clip), `fetch.py`, `stage_policies.py` + `baselines.json` (policy bundles), `policies/` (our two policy yamls), `run_md.sh`, `score.py`, `expected.json` |
| `humantracker/` | `setup_humantracker.sh`, the backends patch `humantracker_79d637da.patch`, `holosoma_contract.py` (the policy-contract reader the backends use; the patch carries an identical copy), `contract.json` (pins), `aggregate.py`, `expected.json` |

## Checkpoints

| Model | File | sha256 | MD | HT |
|---|---|---|---|---|
| Holosoma-Local | `holosoma_local.onnx` | `dca29de543a9b9f5804573531297cca0ffe7523738558064b7d4d62f0e4ba053` | yes | yes |
| Holosoma-FastSAC | `holosoma_local_fastsac.onnx` | `60da9bc2a20e8f3c3f561b7a3e8c36d4e1aaf21b725a3409b9d52b6e416a0aee` | yes | yes |
| Holosoma-Global, motion capture | `holosoma_global_mocap.onnx` | `b056983f8e109903d36f32266ac313c41243299993c9e8285a57f3b82809874a` | yes (full body) | yes (full body) |
| Holosoma-Global, Super Odometry | `holosoma_global_superodom.onnx` | `12fbe3ce71a911f2781051596d6aa4a777eac3f550b169c9a0886784e81d038e` | hardware only | hardware only |

`holosoma-tracker-fetch-checkpoints` downloads the released files (see the [model card](../../MODEL_CARD.md#download));
every command below takes a local path, so any copy works.

Each released file carries the Holosoma tracker contract, which the MotionDecode bundles and the HumanTracker backends
read. Holosoma-FastSAC carries the tracker contract of `holosoma_local.onnx` (the same observation, joint order, gains
and action scales), so it runs with the Holosoma-Local bundle yaml and HumanTracker backend. `holosoma_local.onnx` and
Holosoma-FastSAC have a single `obs` input. Both harnesses accept graphs with or without an unused `time_step` input:
the sim2real harness binds ONNX inputs by the graph's own input names, and the HumanTracker backends feed `time_step`
only when the graph declares it.

The released inference code and the kit run only the dense (full-body) command mode of Holosoma-Global. The ONNX files
also contain the sparse keypoint encoder, but the kit has no configuration for the keypoint modes.

## MotionDecode

### Data

`setup_harness.sh` downloads the four splits from the Hugging Face Hub at the revisions pinned in
`motiondecode/suites.json`, into `MD_DATA` (default: `md_data` next to the harness directory), and `fetch.py` checks
the clip list and every clip against its sha256 there before it installs a split into the harness. An interrupted
download resumes where it stopped. Unauthenticated downloads can hit the Hub's rate limit (HTTP 429), which the
download retries with backoff; set `HF_TOKEN` to a Hugging Face access token to avoid it. With `MD_DATA` set to splits
you already have, the script uses them as they are and downloads nothing.

### Setup

Linux x86-64, `git`, `uv`, `curl` and `python3`. From the repository root:

    KIT=$PWD/src/holosoma_tracker/holosoma_tracker/eval/motiondecode
    BASELINES=all \
      HOLOSOMA_LOCAL=/path/to/holosoma_local.onnx HOLOSOMA_LOCAL_FASTSAC=/path/to/holosoma_local_fastsac.onnx \
      HOLOSOMA_GLOBAL_MOCAP=/path/to/holosoma_global_mocap.onnx \
      bash $KIT/setup_harness.sh ~/eval/sim2real

`setup_harness.sh` builds the harness that produced the report's numbers, checking every pinned file by sha256:

1. [github.com/EGalahad/sim2real](https://github.com/EGalahad/sim2real) at `7fb055ebe9bf0d96bc79f92fcec94739224d588e`;
2. from commit `73b3bec1d4a95c49ed61888a6cf6d59263243f6b` of the same repository: `sim2real/utils/root_metrics.py`
   (endpoint root error), `scripts/tracking_experiment/manifests/motiondecode.json` (the split manifest), and its
   scorer `compute_tracking_metrics.py`, copied to `compute_tracking_metrics_md.py`;
3. our `sim2real_7fb055e_edits.json`, applied by `apply_harness_edits.py` (its `about` field lists every change;
   each edit names a range of upstream lines by number and the lines we put there, so the file carries only our
   text, and every file is checked by sha256 before and after): the `g1-model15` robot (the Model 15 limits,
   armature and friction of `holosoma_tracker/robots/g1_model15.yaml`, which the script copies in, with the plant
   MJCF pinned to `hf://elijahgalahad/g1_xmls@a57ffbdfc0a9379a781f37f4513a82b92ea93591/g1-mode_13_15.xml`), the
   Holosoma-Local and Holosoma-Global observation adapters, the scorer switch `WBT_MD_ORI_TERMINATION`, and the
   trajectory fields the scorer reads;
4. `uv sync --frozen --extra inference-cpu` on the harness's own lock file;
5. `fetch.py`: the four splits, downloaded into `MD_DATA` (see [Data](#data)), each clip checked against
   `suites.json`, installed into the harness.
   The split manifests name their reference FK model at a moving revision (`g1_xmls@main`); `fetch.py` pins it to
   `dfa690ab283816a180f66ce892541ad99bf81d7d`, the revision the published runs resolved;
6. `stage_policies.py`: our bundles (`checkpoints/holosoma/<name>/policy.{yaml,onnx}`; Holosoma-FastSAC uses the
   Holosoma-Local yaml, and each file staged with it must have the Holosoma-Local tracker contract) and the SONIC
   bundles (`BASELINES=all`, or a comma list of the names in `baselines.json`; default: the SONIC release control
   only).

The SONIC bundles (the release, the MotionDecode control, and v1.1) come from the harness's public artifacts folder,
each file checked by sha256.

### Run

Protocol: `--robot g1-model15`, seed 0, the full horizon of every clip (failure is decided afterwards by the
scorer), initial pause 0, one thread per rollout. `run_md.sh` adds the SONIC release control row to every
invocation unless `NO_CONTROL=1`; separate invocations into the same output directory accumulate.

    H=~/eval/sim2real; OUT=~/eval/md
    POLICIES="holosoma_local=checkpoints/holosoma/holosoma_local/policy.yaml \
              holosoma_local_fastsac=checkpoints/holosoma/holosoma_local_fastsac/policy.yaml \
              holosoma_global_mocap=checkpoints/holosoma/holosoma_global_mocap/policy.yaml" \
      bash $KIT/run_md.sh $H $OUT
    POLICIES="sonic_v1_1=checkpoints/sonic/v1_1/g1/policy.yaml" NO_CONTROL=1 bash $KIT/run_md.sh $H $OUT

### Score

    python -m holosoma_tracker.eval.motiondecode.score $OUT --check
    # or, without installing this package:  python3 $KIT/score.py $OUT --check

Per split, every value is the unweighted mean over its clips of the scorer's per-clip CSV
(`md_<split>/md_metrics_mdonly.csv`, written with `WBT_MD_ORI_TERMINATION=0`): failure = pelvis-height error above
0.30 m, MotionDecode's own rule (the harness's additional gravity-direction rule is off). Success = clips that never
fail; the error columns are the scorer's per-clip errors; the endpoint root error is reported for Locomotion only.
`score.py` also prints MD-168, the clip-weighted mean of Locomotion-80, Manipulation-48 and Dance-40.

## HumanTracker

### Setup

Linux x86-64 with the EGL/GL runtime libraries (`libegl1 libgl1 libglib2.0-0`), `git`, `uv`, `python3`:

    HTKIT=$PWD/src/holosoma_tracker/holosoma_tracker/eval/humantracker
    bash $HTKIT/setup_humantracker.sh ~/eval/HumanTracker

The test split is 2,501 files from the Hugging Face Hub; unauthenticated downloads can hit its rate limit (HTTP 429 or
502). Set `HF_TOKEN` to a Hugging Face access token, or rerun the script after a few minutes: every step is skipped
when its output is already in place and checked.

`setup_humantracker.sh`:

1. [github.com/GalaxyGeneralRobotics/HumanTracker](https://github.com/GalaxyGeneralRobotics/HumanTracker) at
   `79d637da5e07b8e2c588ca613d3254f9d8acc0f7` plus `humantracker_79d637da.patch` (Apache-2.0 upstream; the patch
   header lists every change): the `holosoma_local` and `holosoma_global` backends, one ONNX Runtime thread per
   worker in the `sonic` backend, and the runner `run_holosoma_benchmark.py`;
2. `uv sync --frozen` on the upstream lock file;
3. the test split of the HumanTracker dataset at revision `e93959fe6d898fbe91da0e9000cffd5c71c2c5f0`, with
   `test.json` (sha256 `fdfb77ef7fce280658f61070722c1a241df1d84ec214a58a4dcb006a743364d2`, 2,500 clips), the scene
   and robot MJCF and the HumanScore weights `storage/checkpoints/reward_model/best.pt` checked by sha256;
4. the SONIC release and v1.1 encoder/decoder pairs from `nvidia/GEAR-SONIC` at
   `9c0ff22b4ffec27c5392e8e284eb2f2df7a5b4e2`, checked by sha256.

### Run

Every row uses `--termination_metric whole_body --device cpu --rm_device cpu --max_trajs 0` (the runner adds them).
From `~/eval/HumanTracker`:

    export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
    POLICIES="holosoma_local=holosoma_local:/path/to/holosoma_local.onnx \
              holosoma_local_fastsac=holosoma_local:/path/to/holosoma_local_fastsac.onnx \
              holosoma_global_mocap=holosoma_global:/path/to/holosoma_global_mocap.onnx:--root_source=global,--tracking_mode=dense_29dof \
              sonic_release=sonic:checkpoints/sonic/release sonic_v1_1=sonic:checkpoints/sonic/v1_1" \
      .venv/bin/python run_holosoma_benchmark.py --out outputs/board

### Score

    python -m holosoma_tracker.eval.humantracker.aggregate outputs/board --check
    # or, without installing this package:  python3 $HTKIT/aggregate.py outputs/board --check

Per family and overall: Succ = valid clips that reach the clip's end (`length_ratio >= 1`) / all clips; MPJPE =
joint position error weighted by each valid clip's frames; HumanScore = 100 x the reward-model score weighted by scored
frames. A clip is valid when its error is finite. These are the harness's own summary rules; `aggregate.py`
recomputes them from `per_trajectory`.

## Expected numbers and tolerances

`score.py` and `aggregate.py` compare every row they find with `expected.json` and print a verdict per row:

- `exact`: every value matches the published value to a relative 1e-9.
- `table`: every value matches to the printed precision of the report's tables (MD: 0.005 mm, Ground 0.05 mm, 0.0005 m,
  0.05 points; HT: 0.05 points, 0.0005 rad, 0.05).
- `differs` / `incomplete`: a value is off by more, or a split is missing clips.

Read the controls first: the SONIC release control checks the platform, and rows are compared among runs on the same
platform.

### Controls

- **SONIC release, MotionDecode** (run on every `run_md.sh` invocation): `score.py` prints the difference of its body
  error from the value pinned for each split (`controls` in `motiondecode/expected.json`).
- **HumanTracker:** SONIC v1.1 must reproduce the row that the benchmark's README publishes at the pinned commit,
  within 0.3 points of success per motion family; `aggregate.py` checks it with the tolerances of `published_checks`
  in `humantracker/contract.json`.

### MotionDecode (MD-only failure rule)

Body / wrist position error (mm), Locomotion endpoint root error (m), success (%).

| Label | Model | Loco body | Loco wrist | Loco root | Loco succ | Manip body | Manip wrist | Manip succ | Ground body | Ground wrist | Ground succ | Dance body | Dance wrist | Dance succ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `holosoma_local` | Holosoma-Local | 26.81 | 27.48 | 0.749 | 100.0 | 33.85 | 41.88 | 100.0 | 75.1 | 82.8 | 78.3 | 43.39 | 52.93 | 95.0 |
| `holosoma_local_fastsac` | Holosoma-FastSAC | 36.71 | 37.69 | 2.581 | 93.8 | 41.34 | 52.60 | 97.9 | 149.1 | 174.3 | 0.0 | 49.33 | 61.63 | 37.5 |
| `holosoma_global_mocap` | Holosoma-Global (motion capture, full body) | 27.88 | 33.24 | 0.030 | 100.0 | 28.54 | 32.41 | 100.0 | 69.2 | 80.1 | 86.7 | 43.17 | 55.69 | 92.5 |
| `sonic_release` | SONIC | 29.73 | 30.61 | 0.527 | 100.0 | 45.62 | 56.78 | 100.0 | 78.2 | 89.6 | 66.7 | 48.52 | 63.46 | 97.5 |
| `sonic_v1_1` | SONIC v1.1 | 30.42 | 32.47 | 0.691 | 100.0 | 40.71 | 44.85 | 100.0 | 124.3 | 140.9 | 20.0 | 52.88 | 70.72 | 95.0 |

### HumanTracker (2,500-clip test split)

Success (%) / joint MPJPE (rad) / HumanScore.

| Label | Model | Daily | Highly Dynamic | Interaction | Ground | Overall |
|---|---|---|---|---|---|---|
| `holosoma_local` | Holosoma-Local | 96.3 / 0.067 / 48.0 | 84.7 / 0.082 / 43.7 | 97.0 / 0.076 / 59.4 | 18.9 / 0.196 / 32.8 | 90.3 / 0.075 / 51.2 |
| `holosoma_local_fastsac` | Holosoma-FastSAC | 81.7 / 0.138 / 36.1 | 49.6 / 0.207 / 33.6 | 94.4 / 0.163 / 49.6 | 4.3 / 0.352 / 31.9 | 78.8 / 0.158 / 40.6 |
| `holosoma_global_mocap` | Holosoma-Global (motion capture, full body) | 87.1 / 0.073 / 23.1 | 53.4 / 0.095 / 28.1 | 96.2 / 0.073 / 43.0 | 18.3 / 0.172 / 21.7 | 82.9 / 0.077 / 30.3 |
| `sonic_release` | SONIC | 93.6 / 0.103 / 49.5 | 84.0 / 0.118 / 40.8 | 97.5 / 0.126 / 54.9 | 19.5 / 0.232 / 27.1 | 89.4 / 0.116 / 50.2 |
| `sonic_v1_1` | SONIC v1.1 | 94.1 / 0.093 / 43.7 | 84.7 / 0.108 / 38.6 | 97.9 / 0.109 / 48.8 | 13.4 / 0.198 / 34.1 | 89.5 / 0.103 / 44.9 |

## What the kit does not cover

- **Holosoma-Global keypoint modes and the Super Odometry model:** the released code runs only the dense mode, and the
  Super Odometry model is evaluated on hardware only.
- **Held-out audit artifacts** (the content-overlap search between the benchmarks and the training corpora) are not
  part of the kit.
- **Hardware experiments** of the report are not part of the kit.
- **Retraining:** reproducing the checkpoints themselves is covered by the training recipe (see the package README),
  not by this kit.

## Third-party code

| Upstream | License | What the kit contains |
|---|---|---|
| [EGalahad/sim2real](https://github.com/EGalahad/sim2real) | none published | nothing copied; `setup_harness.sh` fetches it at the pinned commits on your machine, and `sim2real_7fb055e_edits.json` holds only our changes: our new files and, for upstream files, line numbers and our lines (no upstream lines) |
| [GalaxyGeneralRobotics/HumanTracker](https://github.com/GalaxyGeneralRobotics/HumanTracker) | Apache-2.0 | `humantracker_79d637da.patch`: changes to two upstream files, and backends adapted from the upstream `sonic.py` / `twist2.py` backends (attribution in the patch header and in THIRD_PARTY_LICENSES) |
| SONIC, the MotionDecode / HumanTracker datasets | their own terms | nothing; fetched at pinned revisions (the MotionDecode data, see [Data](#data)) and checked by sha256 (see below) |

The kit downloads, and does not include, the following; each stays under its own terms:

- SONIC (nvidia/GEAR-SONIC): model weights licensed by NVIDIA Corporation under the NVIDIA Open Model License; code
  under Apache-2.0. https://huggingface.co/nvidia/GEAR-SONIC/blob/9c0ff22b4ffec27c5392e8e284eb2f2df7a5b4e2/LICENSE
- The SONIC bundles fetched from the sim2real artifacts folder
  (https://drive.google.com/drive/folders/1lrPyiiy7anyG3P4wHNIQQQlydboLPd9e) are conversions by the sim2real author;
  the folder states no license, and the original model's terms apply.
- G1 MJCF (https://huggingface.co/elijahgalahad/g1_xmls): no license published; derived from Unitree's G1 description
  (BSD-3-Clause, Unitree Robotics).
- MotionDecode splits (downloaded by `setup_harness.sh`, see [Data](#data)): data source ChingMu
  (https://huggingface.co/datasets/CMRobot/MotionDecode), ChingMu Dataset Access Terms: non-commercial research use,
  attribution required.
- HumanTracker dataset and HumanScore weights: Apache-2.0.
- The sim2real harness (https://github.com/EGalahad/sim2real): no license published; you fetch it yourself at the
  pinned commits, and the kit ships only our edits to it.
