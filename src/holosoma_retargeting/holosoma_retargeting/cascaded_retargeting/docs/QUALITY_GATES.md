# Admission gates

A clip is admitted only if it passes every gate below. Each `qc/<motion_id>.json` records the verdict, every failure
reason and the metric behind each gate, so every admission and every rejection can be explained. The thresholds are
fields of `config.GateConfig` (flags `--pipeline.gates.<field>`); the values below are the corpus preset, which
`settings/corpus.json` records.

## Policy

Contact and collision errors are not tolerated; pose error is. A clip that tracks the human a little less closely but
never puts a hand inside a thigh or a knee through the ground is worth more to a tracker than a faithful clip that
does. Pose deviation from the source is therefore reported, never gated. The repairs (below) may move the root
height and bridge isolated spikes, but they never reshape the motion.

The gates are evaluated after the conversion to the Holosoma schema. Collision, ground penetration and joint limits
are measured on the stored float32 values, so the verdict describes the file a trainer reads.

## Structural gates

A clip that fails any of these is rejected (`structural_pass: false`).

| Reason in the QC record | Measure | Setting | Corpus value |
|---|---|---|---|
| `joint_limit` | largest joint-limit violation of the G1 model | `max_joint_limit_violation_rad` | 1e-5 rad |
| `nonfoot_ground_penetration` | depth of any non-foot collision geom below the ground | `max_nonfoot_ground_depth_m` | 5 mm |
| `left_foot_ground_penetration`, `right_foot_ground_penetration` | lowest point of each foot | `min_foot_ground_z_m` | -5 mm |
| `severe_self_collision_depth` | deepest self-penetration of group-3 collision geoms | `max_self_collision_depth_m` | 30 mm |
| `persistent_self_collision` | fraction of frames with self-penetration deeper than `self_collision_report_depth_m` | `max_self_collision_report_fraction` | 1% of frames at 10 mm |

Frames where the source has a hand resting on a thigh or knee (kneeling, sitting) do not count toward the persistence
gate. The G1's thick thighs turn that genuine contact into some self-collision; the depth cap still applies to those
frames.

A package whose processing fails (an unreadable source, a solver error) is rejected with its status as the
structural reason.

## Quality gates

A clip that fails any of these is rejected too (`quality_pass: false`).

| Reason in the QC record | Measure | Setting | Corpus value |
|---|---|---|---|
| `left_foot_floating_fraction`, `right_foot_floating_fraction`, `LeftShin_floating_fraction`, `RightShin_floating_fraction` | fraction of the frames on which the source has the body on the ground while the G1's body is higher than `floating_foot_height_m` | `max_floating_contact_fraction` | 5% at 5 cm |
| `..._floating_run` (same bodies) | longest run of such frames | `max_floating_consecutive_frames` | 5 frames |
| `root_linear_speed_m_s`, `root_angular_speed_rad_s` | peak root speeds | `max_root_linear_speed_m_s`, `max_root_angular_speed_rad_s` | 12 m/s, 20 rad/s |
| `actuated_joint_speed_rad_s` | peak joint speed | `max_actuated_joint_speed_rad_s` | 25 rad/s |
| `root_linear_acceleration_m_s2`, `root_angular_acceleration_rad_s2` | peak root accelerations | `max_root_linear_acceleration_m_s2`, `max_root_angular_acceleration_rad_s2` | 120 m/s², 250 rad/s² |
| `actuated_joint_acceleration_rad_s2` | peak joint acceleration | `max_actuated_joint_acceleration_rad_s2` | 500 rad/s² |
| `actuated_joint_accel_oscillation` | fraction of (frame, joint) samples whose acceleration flips sign against the previous frame; accelerations below `accel_sign_flip_deadband_rad_s2` count as static | `max_accel_sign_flip_fraction` | 0.25 at a 1.0 rad/s² deadband |
| `actuated_joint_jerk_p99` | 99th percentile of the joint jerk | `max_actuated_joint_jerk_p99_rad_s3` | 0: recorded, not gated |
| `spike_repair_fraction` | fraction of frames that the spike repair rewrote | `max_repaired_frame_fraction` | 10% |

The oscillation gate exists because the magnitude gates cannot see tremor below their thresholds. The IK solves each
frame on its own, so joints can flip acceleration sign every frame while the peak acceleration stays well under
500 rad/s², and that reads as jitter in a video and in a tracker's reference. Compare sign-flip fractions only when
they are measured with the same deadband.

## Bounded repairs

These run before the gates. They may fix ground placement and isolated glitches, never the shape of the motion.

| Repair | Bound | Settings (`config.RepairConfig`) |
|---|---|---|
| Spike repair: isolated speed or acceleration violations are bridged with quintic segments | up to 12 extra frames on each side of a spike; a clip with more than 10% of its frames rewritten is rejected (`spike_repair_fraction`) | `spike_repair`, `spike_repair_max_extension_frames` |
| Root-height lift until the lowest collision geom clears the ground by 3 mm, capped by every body the source has on the ground (feet, knees, hands, pelvis, chest), so a supporting body is never raised until it floats | 25 cm, 3 m/s, 150 m/s² | `ground_clearance_m`, `airborne_clearance_m`, `max_root_z_correction_*` |
| One-Euro smoothing of the 29 joint angles (the root pose is not filtered) | causal; 1.2 Hz minimum cutoff, beta 0.4, 1.0 Hz derivative cutoff | `config.SmoothingConfig` |

`--pipeline.smoothing.guard` keeps the unsmoothed clip when smoothing makes it fail a gate that the unsmoothed clip
passes. It is off in the corpus preset: the corpus kept the smoothed clip and its verdict.
