# Holosoma-Local training corpus

The Unitree G1 motion corpus that Holosoma-Local was trained on: 174,753 clips, 851.1 hours at 50 Hz, for the
29-DoF G1 with 30 tracked bodies. The clips are the training files themselves; each one is pinned by the sha256
of the file the training run loaded.

> **The release carries no clips.** It carries the catalog and its hashes (`build --hashes-only`), and holders of a
> licensed copy of a source regenerate the clips with `holosoma-tracker-data rebuild` and check them against those
> hashes ([Rebuilding from the sources](#rebuilding-from-the-sources)). The terms of every source are in
> [Licenses and attribution](#licenses-and-attribution).

## Composition

| Source | Title | License |
|---|---|---|
| `bones` | Bones-seed | BONES-SEED agreement |
| `hiphi` | HiPHI | ModalityNet Open Research License 1.0 |
| `amass` | AMASS | AMASS (non-commercial) |
| `amass_hard` | AMASS (CMU) | AMASS (non-commercial) |
| `hundredstyle` | 100STYLE | CC BY 4.0 |
| `omomo_suitcase` | OMOMO | code MIT, no data license stated |

HiPHI contributes 30,652 of the 174,753 clips (532 of the 851.1 hours). The counts include mirrored clips: Bones-seed
names ending in `_M` and HiPHI names ending in `__mirror` are left-right mirrors of another clip. AMASS-family clip
names end in `__<start>_<end>`, the source frame window of a longer recording.

## How the clips were made

- **Bones-seed**: the robot-filtered G1 retargets released with SONIC (GR00T-WholeBodyControl at `c374bae`), with
  forward kinematics re-run through the release's own interpolation to 50 Hz.
- **HiPHI**: retargeted from the human motion by the cascaded retargeting pipeline,
  `holosoma_retargeting.cascaded_retargeting` (GMR inverse kinematics with collision avoidance, smoothing, bounded
  repairs and admission gates): 29,623 clips. The other 1,029 come from a SoMA-based fallback solver for clips that
  fail the gates; they are listed in `hiphi_soma_clips.txt`.
- **AMASS, 100STYLE and OMOMO**: public G1 retargets of the upstream motions (robot only), put through MuJoCo
  forward kinematics on Holosoma's G1 model; the 30 Hz OMOMO sequences are resampled to 50 Hz with linear interpolation of
  positions and joints and slerp of the root rotation.
- Every source is reduced to the same 30 bodies (the two helper foot-contact bodies are dropped) and to one frame
  rate.

## Format

A release directory holds `release.json` (format, totals per source, hashes), `catalog.jsonl` (one row per clip),
`sources.json` (this card's license table, machine-readable), this card, and one directory of clips per source.
Each `catalog.jsonl` row has the clip id `<source>--<clip>`, its path, frames, fps, the sha256 and size of the
released file, the sha256 and size of the training file it was made from, the license id, a content hash of the
training file (`training_content_sha256`: names, dtypes, shapes and bytes of its arrays, independent of the NPZ
container, which embeds its write time), a four-number `joint_pos_signature` of it (see below) and, for compact
releases, the largest position and rotation error of re-expansion. A `--hashes-only` build writes all of this
without the clip files.

**Compact clips** (the default) keep what the training arrays are computed from:

| Key | Shape | Content |
|---|---|---|
| `fps` | scalar | 50 |
| `joint_pos` | (T, 36) float32 | root position (m), root quaternion (w, x, y, z), 29 joint angles (rad); the training file's array, byte for byte |
| `body_quat_flip` | (T, 4) uint8 | one bit per frame and body (`numpy.packbits` over the 30 bodies): the training file stores that body quaternion with the opposite sign of MuJoCo's |
| `joint_names`, `body_names` | (29,), (30,) | joint and body order |

`holosoma-tracker-data expand` turns them into Holosoma motion NPZs (`fps`, `joint_pos`, `joint_vel`, `body_pos_w`,
`body_quat_w`, `body_lin_vel_w`, `body_ang_vel_w`, `joint_names`, `body_names`), the format of
`holosoma.managers.command.terms.wbt.MotionLoader`:

- Body poses are MuJoCo forward kinematics of `joint_pos` on Holosoma's `data/robots/g1/g1_29dof.xml`. The release
  records a fingerprint of that model's kinematic tree, and `expand` refuses a model that differs.
- Quaternion signs follow `body_quat_flip`. Bones-seed stores each quaternion with its largest component positive,
  the other sources with MuJoCo's sign.
- Velocities are re-derived from the float32 positions per clip with the convention the tracker trained with: joint
  velocities by forward differences (the last frame repeats the second-to-last difference); body linear velocities
  by central differences (one-sided at the ends) followed by a Gaussian filter in time (sigma 2 frames, radius 8,
  edge values repeated); body angular velocities from the rotation between consecutive frames as stored, zero on
  the last frame, filtered the same way. The root columns of `joint_vel` repeat the pelvis velocities.

The velocities stored in the original training files are not shipped: each source computed them its own way, and
the training run discarded them and re-derived velocities as above.

**Dense clips** (`build --format dense`) are the training files themselves, copied unchanged unless they carry keys
beyond the nine above.

**Fidelity** (a sample of clips from every source, expanded and compared with the training files as the training loader
read them): `joint_pos` identical, quaternion signs exact, body poses and re-derived velocities equal to the training
view up to floating-point rounding. Every compact build re-checks each clip (limits 0.1 mm and 1e-4 rad) and records
its errors in the catalog. Compact clips are an order of magnitude smaller than dense ones.

## Using the release

    # from a checkout of this repository, in an activated Holosoma environment (scripts/setup_mujoco.sh installs it)
    bash scripts/setup_tracker.sh
    holosoma-tracker-data verify <release>
    # one <source>--<clip>.npz per clip, ready for MotionLoader / MultiMotionLoader
    holosoma-tracker-data expand <release> <motions> --workers 0
    holosoma-tracker-data expand <release> <motions> --only <clip list>

Building a release from local copies of the training files:

    holosoma-tracker-data build --catalog catalog.txt --artifacts motions.sha256.tsv \
        --source-dir bones=<dir> --source-dir hiphi=<dir> ... --output <release> --workers 0 \
        --hashes-only

This produces the published catalog-only release; the clips themselves are not redistributed. It cannot be passed
directly to `expand`: holders of licensed sources must first rebuild the clips. Depending on the CPU, a rebuild
reproduces the Bones-seed clips exactly or within float32 rounding. The AMASS (with its CMU subset), 100STYLE and
OMOMO clips come from public G1 retargets.
`rebuild` reports each rebuilt HiPHI clip against the catalog (see [HiPHI](#rebuilding-from-the-sources)); the release
rebuilds the clips of the GMR solve, and the 1,029 fallback-solver clips are listed in `hiphi_soma_clips.txt`. The
released checkpoints reproduce their evaluation-kit rows. Clips are for license holders; a build grants no
redistribution rights.

`--only <list>` builds part of the catalog, and `--resume` continues or extends an earlier build in the same
directory, so a large build can run one source at a time.

## Rebuilding from the sources

`holosoma-tracker-data rebuild --source <name> --input <dir> --output <dir> --release <release>` regenerates one
source's training files from its public release and compares each with the catalog: `match` when the content hash
(and, for a compact release, the compact clip's sha256) is equal; `within tolerance` when only the
`joint_pos_signature` agrees (mean, root mean square and two fixed projections of `joint_pos`, within 1e-6), which
covers float32 rounding; `differs` otherwise, which fails the
command. `--format compact` writes compact clips instead of training files, and `rebuild.jsonl` records the input
file, its sha256 and every hash of every clip. The upstream revisions are pinned in `sources.json`.

**AMASS, 100STYLE, OMOMO.** These clips (AMASS with its CMU subset, 100STYLE and OMOMO) come from public G1 retargets of
the upstream motions. `rebuild` turns G1 robot-only trajectories into training clips: one NPZ per clip with the G1
`qpos` (root position, root quaternion w x y z, 29 joints) and its frame rate, as an `fps` array in each NPZ or in a
`manifest.json` beside a `motions/` directory of NPZs. The robot-only outputs of `holosoma_retargeting` on the upstream
motions (`examples/parallel_robot_retarget.py --task-type robot_only`, see `src/holosoma_retargeting/README.md`) are
such trajectories, but they are different clips from the corpus'. Clip names are the file names; for AMASS, the path
under the input directory joined with `__`. The rebuild normalizes the root quaternion and makes it sign-continuous,
resamples other frame rates to 50 Hz with linear interpolation of the root position and joints and slerp of the root
rotation on `round(T * 50 / fps)` evenly spaced source positions, keeps the 36 robot columns of OMOMO (`qpos_slice`, for
outputs that also store the object pose), computes bodies with MuJoCo forward kinematics on Holosoma's G1 model, and
velocities with second-order finite differences (angular ones from the rotation between neighbouring frames), all in
float64 before storing float32. With `--release` each clip is compared with the catalog and reported as `match` or
`differs`, and the command fails on `differs` (as it does for clips of another retargeting run); without `--release` the
clips are written without a comparison.

    holosoma-tracker-data rebuild --source amass --input retargeted/amass --output rebuilt

**Bones-seed.** Input: the robot PKLs that SONIC's release makes from the Bones-SEED G1 CSVs (licensed from Bones
Studio, https://huggingface.co/datasets/bones-studio/seed at revision `2f59b2077b9da34dd4e43618e705c7cb962c9a66`,
`g1.tar.gz` with sha256 `52580ea8bced72ea9e2ff1e7b68f01c51c7f1099581e9a46b7c87e1dec106d8a`, extracted), produced with
the two documented steps of GR00T-WholeBodyControl at `c374bae5b9039cd0ee71377e654d11ce1bc69e1d`:

    python gear_sonic/data_process/convert_soma_csv_to_motion_lib.py --input <bones_seed>/g1/csv/ \
        --output data/motion_lib_bones_seed/robot --fps 30 --fps_source 120 --individual --num_workers 16
    python gear_sonic/data_process/filter_and_copy_bones_data.py \
        --source data/motion_lib_bones_seed/robot --dest data/motion_lib_bones_seed/robot_filtered
    holosoma-tracker-data rebuild --source bones --input data/motion_lib_bones_seed/robot_filtered \
        --groot-wbc <GR00T-WholeBodyControl> --output rebuilt --release <release>

The rebuild runs that checkout's `Humanoid_Batch.fk_batch` (PyTorch, float32, one thread) with its interpolation to
50 Hz, after checking the sha256 of the files it loads, and packs the result as the training files: body poses and
SONIC's velocities from the release, the root pose from the pelvis, the joint angles from its axis-angle sum.
Clip names are the PKL names with spaces replaced by `_`; the catalog lists the 129,785 clips used.

Attribution: the Bones-seed rebuild imports NVIDIA's `gear_sonic` code (Apache License 2.0) at run time from the
user's checkout of https://github.com/NVlabs/GR00T-WholeBodyControl at commit
`c374bae5b9039cd0ee71377e654d11ce1bc69e1d`; none of it is copied into this package.

**HiPHI.** Input: HiPHI at revision `58f3b6d655d2c4c4b67a287b02577733dc5104d6` (Noitom Robotics, gated,
https://huggingface.co/datasets/noitomrobotics/HiPHI) with its archives extracted. The cascaded retargeting pipeline
retargets every motion package, HiPHI's own `__mirror` packages included, with the settings the corpus was made with
and writes the clips that pass its gates; `rebuild` then checks them against the catalog:

    # in a separate Python >= 3.10 environment: holosoma_retargeting pins NumPy 2.3.5, the Holosoma environment NumPy < 2
    pip install -e "src/holosoma_retargeting[cascaded]"
    bash src/holosoma_retargeting/holosoma_retargeting/cascaded_retargeting/setup_soma.sh /opt/soma-retargeter
    holosoma-retarget-cascaded --input HiPHI/data --output hiphi_g1 --workers 32 --soma-retargeter /opt/soma-retargeter
    # back in the Holosoma environment
    holosoma-tracker-data rebuild --source hiphi --input hiphi_g1 --output rebuilt --release <release>

Each BVH package is put on a common 50 Hz timeline (the joint translation channels used as complete local translations,
one static orientation calibration per skeleton against the joint frames of soma-retargeter's zero pose) and retargeted
to the G1 with GMR (https://github.com/YanjieZe/GMR at `bb1bbe40774794fceb2a7c579a3464a28e68c844`, on mink 1.1 with
collision bounds expressed per solver step rather than as velocities), using the G1 IK map, scales and offsets of NVIDIA
soma-retargeter (https://github.com/NVIDIA/soma-retargeter at `b3ef2708d84bfd1314ddb52d0db6c9c211df1f57`, read from an
unmodified checkout): ten initialization steps on the first frame and self- and ground-collision avoidance including the
pelvis. The output gets a causal One-Euro filter on the 29 joints (minimum cutoff 1.2 Hz, beta 0.4, derivative cutoff
1 Hz), bounded repairs (isolated spikes bridged with up to 12 extra frames on each side and at most 10% of a clip; a
root-height support projection of at most 25 cm), and admission gates against the G1's collision geometry: ground
penetration (5 mm), self-collision (30 mm, or 10 mm on more than 1% of frames), floating feet while the human is in
contact, joint limits, root speeds and accelerations (12 m/s and 20 rad/s, 120 m/s² and 250 rad/s²), joint speeds and
accelerations (25 rad/s, 500 rad/s²), and acceleration sign flips on at most 25% of (frame, joint) samples. Clip names are the HiPHI motion ids. `settings/corpus.json` of the cascaded
retargeting package (`src/holosoma_retargeting/holosoma_retargeting/cascaded_retargeting/`) lists every setting.

`rebuild` rebuilds the clips of the GMR solve; the 1,029 clips of the fallback solver are listed by name in
`hiphi_soma_clips.txt` of this package, and `rebuild` counts them apart from missing inputs.

The pipeline retargets on Holosoma's G1 without meshes, with a torso mass of 8.8665 kg (its default scene).
`rebuild` compares each clip with the catalog by content hash and `joint_pos_signature` and reports it as `within
tolerance`, `differs` or, for a clip that `hiphi_gmr_differences.tsv` of this package lists as a known difference,
`listed difference` (`match` needs every stored array bit-identical, and the stored velocities and body poses agree to
float32 rounding), and exits with an error only when a clip that the table does not list `differs`.
`hiphi_gmr_rejected.tsv` lists the corpus clips that the pipeline rejects on rebuild; packages that the pipeline admits
but the catalog does not list are left out.

Not rebuilt:

- The 1,029 HiPHI clips of the fallback solver, listed in `hiphi_soma_clips.txt` of this package: `rebuild` counts
  the ones its input lacks as `fallback_not_rebuilt_count` instead of missing inputs; the clips of
  `hiphi_gmr_rejected.tsv` count as `rejected_not_rebuilt_count`.

The cascaded retargeting of the full HiPHI release takes about 190 CPU-hours (5 to 7 ms of one CPU core per 50 Hz
frame).

## Evaluation suites and overlap

The evaluation kit runs MotionDecode (Locomotion-80, Manipulation-48, Ground-60, Dance-40) and HumanTracker's test
split, neither of which shares clips with this corpus. Known overlaps:

- **MotionDecode**: no shared clips; 13 of the 80 Locomotion clips contain a 3.5 to 17 s stretch of walking or
  jogging that matches clips of this corpus closely.
- **HumanTracker**: 126 test clips contain stretches of steady walking that match this corpus; the benchmark scores
  all 2,500 clips.

## Known issues

The AMASS and 100STYLE clips sit about 3 cm into the floor; the corpus is used as built.

## Licenses and attribution

Every source keeps its own terms; `sources.json` in the release lists them per source.

- **Bones-seed**: motion capture by Bones Studio. The release does not redistribute it: the catalog lists the clips
  by name and hash only, and license holders rebuild them; the public BONES-SEED license
  (https://bones.studio/info/seed-license) forbids redistribution and public mirrors. Required credit: "Motion Data by Bones Studio" with
  https://bones.studio/. Models trained on it must state: "Training data includes Motion Data by Bones Studio
  (https://bones.studio/). Use of the underlying dataset is subject to the BONES Motion Capture Dataset License
  Agreement."
- **HiPHI**: HiPHI by Noitom Robotics (https://huggingface.co/datasets/noitomrobotics/HiPHI,
  revision `58f3b6d`) under the ModalityNet Open Research License v1.0 (https://modalitynet.com/Open-Research-License):
  non-commercial use only, no redistribution or public mirrors. Attribution: the dataset name and version, Noitom
  Robotics as the source, the dataset page and the license.
- **AMASS** and **AMASS (CMU)**: AMASS (https://amass.is.tue.mpg.de/license.html), non-commercial
  research only, no distribution to third parties without written permission; each AMASS sub-dataset (the first
  token of the clip name) may carry its own terms. Cite AMASS and the sub-datasets.
- **100STYLE**: The 100STYLE Dataset - Ian Mason, CC BY 4.0 (https://www.ianxmason.com/100style/); this
  release changes it by retargeting to the G1.
- **OMOMO**: OMOMO (SIGGRAPH Asia 2023); its code is MIT, its data states no license.

## Checksums

- `sources.json` of this package: `b61a6721fd5d09086a6bb253caf06896929f0e2f979b36efc275c2aa8f15dd6e`
- The hashes-only catalog of the full corpus (`catalog.jsonl` of a compact `--hashes-only` release, 174,753 rows,
  every row with `training_content_sha256` and `joint_pos_signature`):
  `1afb0a31ff42041452a6dc31de3dd8e32953a041eb63eca32739669066a687d3`
- Each release's `release.json` records the sha256 of its `catalog.jsonl`, and every catalog row the sha256 of its
  file.
