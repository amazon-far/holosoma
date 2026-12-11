"""Tracker contract specs of the released Holosoma trackers, for the exporter and ``restamp_tracker_onnx``.

A spec is the checkpoint-independent part of a tracker contract: the tracker kind, the clip and history settings, and
the observation layout as groups of term kinds. Term names, joint order, gains, action scales and default joint
positions are taken from the checkpoint. Each spec term stands for one observation term of the checkpoint, in order;
a term with ``parts`` splits it into consecutive contract terms named ``<name><suffix>``. All released trackers read
the reference 0.2 s ahead: five frames at 25 Hz of a 50 Hz clip. A spec may also name the robot plant the checkpoint
was trained on (``robot``, a robot preset name); the restamp tool's ``--robot`` option sets it per checkpoint.
"""

from __future__ import annotations

from typing import Any

FUTURE_FRAMES_0P2S = [0, 2, 4, 6, 8]

_PROPRIOCEPTION = [
    {"kind": "projected_gravity"},
    {"kind": "base_ang_vel"},
    {"kind": "joint_pos"},
    {"kind": "joint_vel"},
    {"kind": "last_action"},
]

_COMMON: dict[str, Any] = {
    "anchor_body": "pelvis",
    "control_rate_hz": 50.0,
    "observation_clip": 100.0,
    "action_clip": 20.0,
    "reference_joint_velocity": "forward_difference",
}

# Holosoma-Local: 2267-D. The reference joint, joint-velocity and anchor-orientation targets drive the actor; the
# remaining target inputs are unused by the deployed full-body tracker and fixed. Its training filled the observation
# history with the first frame after each reset.
HOLOSOMA_LOCAL: dict[str, Any] = {
    "kind": "local",
    **_COMMON,
    "history_initialization": "repeat_first",
    "groups": [
        {"name": "actor_obs", "history_length": 9, "terms": _PROPRIOCEPTION},
        {
            "name": "actor_targets",
            "history_length": 1,
            "terms": [
                {"kind": "ref_joint_pos", "frames": FUTURE_FRAMES_0P2S},
                {"kind": "ref_joint_vel", "frames": FUTURE_FRAMES_0P2S},
                {"kind": "ref_anchor_ori_6d", "frames": FUTURE_FRAMES_0P2S},
                {"kind": "zeros", "dim": 240},
                {"kind": "zeros", "dim": 9},
                {"kind": "zeros", "dim": 12},
                {"kind": "zeros", "dim": 6},
                {"kind": "zeros", "dim": 720},
                {"kind": "zeros", "dim": 60},
                {"kind": "zeros", "dim": 60},
                {"kind": "constant", "value": [1.0, 0.0, 0.0]},
            ],
        },
    ],
}

# Holosoma-Global: 1501-D encoder-decoder tracker with the root linear velocity in its proprioception and the
# reference anchor translation in its targets. Its reference joint term holds the joint positions of every frame, then
# their velocities. The deployed tracker runs in its full-body mode: the sparse key-point poses (9 values for each of
# six key points and five frames) and their masks read zero, and the encoder select reads [1, 0], the dense encoder
# alone. Its training zero-filled the observation history after each reset.
HOLOSOMA_GLOBAL: dict[str, Any] = {
    "kind": "global",
    **_COMMON,
    "history_initialization": "zero",
    "tracking_modes": ["full_body", "five_point", "three_point", "two_point"],
    "groups": [
        {"name": "actor_obs", "history_length": 9, "terms": [*_PROPRIOCEPTION, {"kind": "base_lin_vel"}]},
        {
            "name": "actor_targets",
            "history_length": 1,
            "terms": [
                {
                    "parts": [
                        {"suffix": "_pos", "kind": "ref_joint_pos", "frames": FUTURE_FRAMES_0P2S},
                        {"suffix": "_vel", "kind": "ref_joint_vel", "frames": FUTURE_FRAMES_0P2S},
                    ]
                },
                {"kind": "ref_anchor_pos_delta", "frames": FUTURE_FRAMES_0P2S},
                {"kind": "ref_anchor_ori_6d", "frames": FUTURE_FRAMES_0P2S},
                {"kind": "zeros", "dim": 270},
                {"kind": "zeros", "dim": 30},
                {"kind": "constant", "value": [1.0, 0.0]},
            ],
        },
    ],
}

# Holosoma-Global with a pose-validity input: 1502-D, the 1501-D layout plus one trailing target that reads 1 while a
# world root pose is consumed and 0 without one. Its training dropped the root pose at random, so the same checkpoint
# tracks with a root pose source and without one.
HOLOSOMA_GLOBAL_POSE_VALIDITY: dict[str, Any] = {
    **HOLOSOMA_GLOBAL,
    "groups": [
        HOLOSOMA_GLOBAL["groups"][0],
        {
            **HOLOSOMA_GLOBAL["groups"][1],
            "terms": [*HOLOSOMA_GLOBAL["groups"][1]["terms"], {"kind": "pose_validity"}],
        },
    ],
}

SPECS: dict[str, dict[str, Any]] = {
    "holosoma-local": HOLOSOMA_LOCAL,
    "holosoma-global": HOLOSOMA_GLOBAL,
    "holosoma-global-pose-validity": HOLOSOMA_GLOBAL_POSE_VALIDITY,
}
