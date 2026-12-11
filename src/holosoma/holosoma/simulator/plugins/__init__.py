"""Simulator plugins: runtime plugin classes selected on the CLI as ``plugin.<key>:<variant>``."""

from holosoma.simulator.plugins.camera_consumer import (
    CameraConsumerPlugin,
    CameraIntrinsics,
    FramePacket,
)

__all__ = ["CameraConsumerPlugin", "CameraIntrinsics", "FramePacket"]
