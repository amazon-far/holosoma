# Cascaded retargeting to the Unitree G1

This pipeline turns human motion packages (a six-channel BVH and a `metadata.json` per motion) into 50 Hz motion clips
for the 29-DoF Unitree G1 in the Holosoma motion format: a calibrated GMR solve with collision avoidance, smoothing,
bounded repairs and admission gates. We used it to retarget HiPHI (Noitom Robotics) for the Holosoma-Local training
data; no HiPHI data is part of this repository. 29,623 of the corpus' 30,652 HiPHI clips come from this pipeline; the
other 1,029 come from a SoMA-based fallback solver for clips that fail the gates (listed in `holosoma_tracker`'s
`data/hiphi_soma_clips.txt`).

The GMR solve reads the G1 IK map and the human-to-G1 joint scales and offsets of NVIDIA soma-retargeter
(https://github.com/NVIDIA/soma-retargeter, Apache License 2.0) from an unmodified upstream checkout at a pinned
commit, fetched by `setup_soma.sh`; only the joint frames of its zero pose, computed by us, ship with this package.

## Stages

1. **Source.** Each package (`<motion_id>/motion_actor.bvh` and `metadata.json`) is read with a strict BVH reader:
   six channels per joint, all with the same rotation order, and translation channels holding the full local
   translation (they are not added to `OFFSET`). The source is resampled to a 50 Hz timeline that starts at the
   first frame and ends at or before the last one (linear for positions, slerp for rotations), then converted from
   Y-up centimetres to Z-up metres.
2. **Calibration.** The source's joint rotations are kept. One static rotation per joint maps the source's rest
   skeleton onto the joint frames of soma-retargeter's zero pose, the frames its G1 effector table expects. The
   rotation is computed from limb directions in the rest pose, never frame by frame.
3. **GMR.** Per-frame IK on the G1 with mink. It tracks 14 bodies with soma-retargeter's position and orientation
   weights and effector offsets. Self-collision and ground-collision avoidance cover every pair of group-3 collision
   geoms and the ground, including the pairs between the ground and the floating root, with the bound in the units of
   the QP variable. A posture task holds each frame near the previous one. The first frame is solved ten times
   before it is emitted.
4. **Smoothing.** A causal One-Euro filter on the 29 joint angles removes the IK's frame-to-frame tremor.
5. **Repairs.** Isolated kinematic spikes are bridged with quintic segments; a clip that needs too many frames
   rewritten is rejected. The root height is then lifted until the lowest collision geometry clears the ground. The
   lift is capped by every body that the human has on the ground (feet, knees, hands, pelvis, chest), so it never
   raises a supporting body until it floats; larger needs are rejected.
6. **Admission.** The clip is converted to the Holosoma schema (MuJoCo forward kinematics, backward-difference
   velocities, float32) and must pass every contact, self-collision and kinematic gate on its stored values. Pose
   deviation from the human is reported, never gated. Packages that fail a gate are dropped.

[`docs/QUALITY_GATES.md`](docs/QUALITY_GATES.md) lists every gate and repair with its threshold.

## Running it

```bash
# from the repository root, Python >= 3.10; git for setup_soma.sh
pip install -e "src/holosoma_retargeting[cascaded]"
bash src/holosoma_retargeting/holosoma_retargeting/cascaded_retargeting/setup_soma.sh /opt/soma-retargeter
holosoma-retarget-cascaded --input <packages> --output g1_clips --workers 32 --soma-retargeter /opt/soma-retargeter
```

`--input` is one package or any directory above packages. `--soma-retargeter` can also be given as the
`HOLOSOMA_SOMA_RETARGETER` environment variable. The output directory receives:

- `<motion_id>.npz` for every admitted clip. The keys are `fps`, `joint_pos`, `joint_vel`, `body_pos_w`,
  `body_quat_w`, `body_lin_vel_w`, `body_ang_vel_w`, `joint_names` and `body_names`, with 30 bodies: the format of
  `holosoma.managers.command.terms.wbt.MotionLoader` and of the corpus' training files.
- `qc/<motion_id>.json` for every package: the verdict, every failure reason and the metrics behind each gate.
- `retarget.jsonl` (one row per package) and `retarget.json` (totals, the full settings and the soma-retargeter
  commit).

Useful options:
- `--write-rejected` also writes failing clips under `rejected/`.
- `--skip-existing` resumes an interrupted run.
- `--scene-xml` selects another G1 collision model. The default, `assets/scenes/scene_g1_29dof_corpus.xml`, is
  Holosoma's G1 without meshes and with a torso mass of 8.8665 kg. It is a retargeting model only; the training plant
  is unchanged.
- Every setting of `settings/corpus.json` is a flag, for example `--pipeline.gmr.pelvis-position-scale 0.2`.

To rebuild a whole corpus, run the command over the source tree with one worker per core (`--workers 0`);
`--skip-existing` resumes a run that stopped. To spread the work over several machines, give each one part of the
source tree (for example a set of its top-level directories) and its own output directory, then merge the outputs:

```bash
holosoma-retarget-cascaded --input HiPHI/data --output hiphi_g1 --workers 0 --skip-existing \
    --soma-retargeter /opt/soma-retargeter
```

The pipeline runs on CPU, one clip per worker process, at 5 to 7 ms per 50 Hz frame on one recent x86 server core.
Install this package in its own environment: it pins NumPy 2.3.5, while the Holosoma environment that runs
`holosoma-tracker-data` pins NumPy < 2.

The joint frames of soma-retargeter's zero pose ship as package data (`zero_pose_frames.py`). We computed them from its
zero-pose file at the pinned commit with its own BVH importer, so every rebuild uses the same frames.

## Settings of the corpus preset

The corpus settings are the defaults of `holosoma_retargeting.cascaded_retargeting.config.PipelineConfig`;
[`settings/corpus.json`](settings/corpus.json) lists every field with its value (a test checks the two agree). The
smoothing, repair and gate values are also in [`docs/QUALITY_GATES.md`](docs/QUALITY_GATES.md).

## Not included

- **Source data.** No motion data is part of this package; you need your own licensed copy of the source.
- **LAFAN1 code.** Nothing here derives from the LAFAN1 code or data (CC BY-NC-ND 4.0). The BVH reader is our own.

## Attribution

- `gmr.py` adapts the IK of GMR, General Motion Retargeting (https://github.com/YanjieZe/GMR), MIT License, and
  `mink.CollisionAvoidanceLimit` of mink 1.1.0 (https://github.com/kevinzakka/mink), Apache License 2.0.
- `soma_assets.py` reads the G1 IK map and the human-to-G1 scaler of NVIDIA soma-retargeter
  (https://github.com/NVIDIA/soma-retargeter, Apache License 2.0) from an upstream checkout at
  `b3ef2708d84bfd1314ddb52d0db6c9c211df1f57`; `setup_soma.sh` fetches it under its own license.
  `zero_pose_frames.py` holds joint frames we computed from its zero-pose file at that commit.
- The license texts are in the repository's `THIRD_PARTY_LICENSES`.
