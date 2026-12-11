"""Holosoma's device-free inference API.

Robot transport is initialized only by the explicit run_policy entry point.
"""

from holosoma_inference.native import (
    InferenceConfig,
    LocomotionPolicy,
    WholeBodyTrackingPolicy,
    get_config,
    get_policy_from_preset,
)

__all__ = [
    "ContextualInput",
    "InferenceConfig",
    "JointCommand",
    "LiveRobotObservation",
    "LiveWbtPolicy",
    "LocomotionPolicy",
    "Policy",
    "PolicyReferenceFrame",
    "ReferenceFrame",
    "ReferenceSequence",
    "ReferenceWindow",
    "RobotState",
    "WholeBodyTrackingPolicy",
    "get_config",
    "get_policy_from_preset",
]

# Names in __all__ not imported above resolve lazily from the native extension.
_LIVE_TYPES = set(__all__) - set(globals())


def __getattr__(name):
    if name in _LIVE_TYPES:
        from holosoma_inference import _native

        return getattr(_native, name)
    raise AttributeError(name)
