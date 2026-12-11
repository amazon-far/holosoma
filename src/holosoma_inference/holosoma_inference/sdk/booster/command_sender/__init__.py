from holosoma_inference.config.config_types.robot import RobotConfig

from .base import BasicCommandSender


def create_command_sender(config: RobotConfig):
    """
    Factory function to create the appropriate command sender based on configuration.

    Args:
        config: Robot configuration dictionary

    Returns:
        An instance of the appropriate command sender class
    """
    sdk_type = config.sdk_type

    if sdk_type == "booster":
        from .booster import BoosterCommandSender

        return BoosterCommandSender(config)
    raise ValueError(f"Unsupported SDK type: {sdk_type}. Only 'booster' is supported for command_sender.")


__all__ = [
    "BasicCommandSender",
    "BoosterCommandSender",
    "create_command_sender",
]
