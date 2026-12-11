"""Virtual gantry system (simulator-agnostic)

This module provides an 'elastic band' that implements a virtual gantry system for supporting robots.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
from loguru import logger

from holosoma.config_types.simulator import VirtualGantryCfg
from holosoma.hooks import Phase
from holosoma.utils.name_tags import resolve_single_name_spec
from holosoma.utils.safe_torch_import import torch

if TYPE_CHECKING:
    from holosoma.hooks import HookRegistry


class GantryCommand(Enum):
    """Virtual gantry control commands"""

    LENGTH_ADJUST = "gantry_length_adjust"
    TOGGLE = "gantry_toggle"
    FORCE_ADJUST = "gantry_force_adjust"
    FORCE_SIGN_TOGGLE = "gantry_force_sign_toggle"


@dataclass
class GantryCommandData:
    """Command with optional parameters"""

    command: GantryCommand
    parameters: dict[str, Any] = field(default_factory=dict)


class VirtualGantry:
    """Virtual gantry system for whole body tracking.

    Provides elastic band support that can be attached to a robot body.
    The band applies forces based on distance from a target point and
    can be controlled via keyboard inputs.

    Reference: https://github.com/unitreerobotics/unitree_mujoco
    """

    def __init__(
        self,
        sim: Any,
        body_link_id: int,
        enable: bool = True,
        cfg: VirtualGantryCfg | None = None,
    ) -> None:
        """Initialize the virtual gantry system.

        Parameters
        ----------
        sim : Any
            Simulator instance with robot state access and force application methods.
        body_link_id : int
            ID of the rigid body to attach the gantry to.
        enable : bool, default=True
            Whether the gantry should be initially enabled.
        cfg : VirtualGantryCfg | None, default=None
            Configuration parameters. If None, uses default configuration.

        Raises
        ------
        RuntimeError
            If simulator has more than one environment (only single env supported).
        """
        if cfg is None:
            cfg = VirtualGantryCfg()

        self.sim = sim
        self.body_link_id = body_link_id
        self.stiffness = cfg.stiffness
        self.damping = cfg.damping
        self.height = cfg.height

        if cfg.point is not None:
            self.point = np.array(cfg.point)
        else:
            self.point = np.array([0.0, 0.0, self.height])

        self.length = cfg.length
        self.apply_force = cfg.apply_force
        self.apply_force_sign = cfg.apply_force_sign

        self._enabled: bool = enable
        self.set_enable(enable)

    def register_hooks(self, hooks: HookRegistry) -> None:
        """Register virtual gantry lifecycle hooks with the simulator loop.

        step() is PRE_STEP: gantry forces must be applied before the substep so they act within it,
        not reactively after.
        """
        hooks.add(Phase.PRE_STEP, self.step, name="virtual_gantry.step")
        hooks.add(Phase.EPISODE_START, self.on_episode_start, name="virtual_gantry.on_episode_start")

    @property
    def enabled(self) -> bool:
        """Whether the virtual gantry is currently enabled.

        Returns
        -------
        bool
            True if gantry is enabled and applying forces, False otherwise.
        """
        return self._enabled

    def set_enable(self, enable: bool | None = None) -> None:
        """Enable or disable the virtual gantry system.

        Parameters
        ----------
        enable : bool | None, default=None
            If None, toggles current state. If True/False, sets state explicitly.

        Raises
        ------
        RuntimeError
            If trying to enable gantry with multiple environments (not supported).
        """
        self._enabled = enable if enable is not None else not self._enabled

        if self.enabled and self.sim.num_envs != 1:
            raise RuntimeError("Virtual gantry supports num_envs=1 only")

        # No explicit clearing on disable: apply_external_force auto-zeroes each step, so the
        # `not self.enabled` early-return in step() drops the gantry force on the next substep.

    def set_position_to_robot(self) -> None:
        """Reset gantry anchor point to current robot position.

        Updates the gantry anchor point to the current X,Y position of the robot
        while maintaining the configured height. This is useful for repositioning
        the gantry during runtime.
        """
        env_id = 0
        x, y = self.sim.robot_root_states[env_id, :3].detach().cpu().numpy()[:2]
        self.point = np.array([x, y, self.height])
        logger.debug("Virtual gantry position reset to '{}'", self.point)

    def on_episode_start(self, env_ids: torch.Tensor) -> None:
        """Reset the gantry anchor when the tracked environment starts."""
        if 0 in env_ids.tolist():
            self.set_position_to_robot()

    def handle_command(self, command_data: GantryCommandData | GantryCommand) -> bool:
        """Handle gantry commands with optional parameters.

        Parameters
        ----------
        command_data : Union[GantryCommandData, GantryCommand]
            Command to execute, either as enum or command data with parameters

        Returns
        -------
        bool
            True if command was handled, False otherwise
        """
        if isinstance(command_data, GantryCommand):
            command_data = GantryCommandData(command_data)

        command = command_data.command
        params = command_data.parameters

        if command == GantryCommand.LENGTH_ADJUST:
            amount = params.get("amount", 0.1)
            self.length += amount
            logger.info(f"Gantry length adjusted by {amount} to {self.length:.2f}")
            return True

        if command == GantryCommand.TOGGLE:
            self.set_enable(params.get("enabled"))
            status = "enabled" if self.enabled else "disabled"
            logger.info(f"Gantry {status}")
            return True

        if command == GantryCommand.FORCE_ADJUST:
            amount = params.get("amount", 10 * self.apply_force_sign)
            self.apply_force += amount
            self.apply_force = np.clip(self.apply_force, -100, 100)
            logger.info(f"Gantry apply_force adjusted by {amount} to {self.apply_force}")
            return True

        if command == GantryCommand.FORCE_SIGN_TOGGLE:
            self.apply_force_sign *= -1
            logger.info(f"Gantry force sign toggled to {self.apply_force_sign}")
            return True

        return False  # type: ignore[unreachable]  # Command not handled

    def step(self) -> None:
        """Execute one simulation step of the virtual gantry system.

        Calculates and applies elastic band forces based on current robot state.
        This method should be called once per simulation timestep when the gantry
        is enabled.

        The force calculation uses a spring-damper model where:
        - Spring force is proportional to distance from rest length
        - Damping force opposes velocity in the direction of the band
        """
        if not self.enabled:
            return

        robot_state = self.sim.robot_root_states[0].detach().cpu().numpy()

        gantry_force = self._advance(robot_state[:3], robot_state[7:10])

        # Re-applied every PRE_STEP (this method) since the accumulator auto-zeros each substep.
        # apply_external_force addresses by name; body_link_id is a holosoma body index.
        force_world = torch.as_tensor(gantry_force, dtype=torch.float32, device=self.sim.device)
        self.sim.apply_external_force(
            "robot",
            forces=force_world,
            body_names=[self.sim.body_names[self.body_link_id]],
            env_ids=None,  # env 0: an enabled gantry has num_envs == 1
        )

    def draw_debug(self) -> None:
        """Draw gantry visualization for debugging purposes.

        Renders visual elements to help debug and visualize the gantry system:
        - Red sphere at the gantry anchor point
        - Blue line connecting anchor point to robot position

        Only draws when gantry is enabled. Requires the simulator to support
        the draw utilities from holosoma.utils.draw.
        """
        if not self.enabled:
            return

        from holosoma.utils.draw import draw_line, draw_sphere

        anchor_pos = torch.from_numpy(self.point).float()
        red_color = (1.0, 0.0, 0.0)
        draw_sphere(self.sim, anchor_pos, 0.1, color=red_color, env_id=0)

        env_id = 0
        robot_pos = self.sim.robot_root_states[env_id, :3].to(self.sim.device)
        blue_color = (0.0, 0.0, 1.0)
        draw_line(self.sim, anchor_pos, robot_pos, color=blue_color, env_id=0)

    def _advance(self, x: npt.NDArray[np.float64], vx: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Calculate elastic band force based on current position and velocity.

        Implements a spring-damper model for the virtual gantry elastic band.
        The force is calculated as: F = k*(d - L) - c*v_radial
        where k is stiffness, d is distance, L is rest length, c is damping,
        and v_radial is velocity component along the band direction.

        Parameters
        ----------
        x : npt.NDArray[np.float64]
            Current position [x, y, z] in world coordinates.
        vx : npt.NDArray[np.float64]
            Current velocity [vx, vy, vz] in world coordinates.

        Returns
        -------
        npt.NDArray[np.float64]
            Force vector [fx, fy, fz] to apply to the attached body.
        """
        dx = self.point - x
        distance = np.linalg.norm(dx)
        direction = dx / distance
        v = np.dot(vx, direction)
        force: npt.NDArray[np.float64] = (self.stiffness * (distance - self.length) - self.damping * v) * direction
        return force


def create_virtual_gantry(
    sim: Any,
    enable: bool = False,
    attachment_body_names: list[str] | None = None,
    cfg: VirtualGantryCfg | None = None,
) -> VirtualGantry:
    """Create a virtual gantry attached through an exact body name or semantic tag.

    Attempts each configured body selector in order. A selector can be an exact
    body name or a tag that resolves to exactly one body.

    Parameters
    ----------
    sim : Any
        Simulator instance with `find_rigid_body_indice()` method for body lookup.
    enable : bool, default=False
        Whether gantry should be initially enabled.
    attachment_body_names : list[str] | None, default=None
        Exact body names or single-body tags to try in preference order.
        If None, uses ``cfg.attachment_body_names`` (``["#base"]`` by default).
    cfg : VirtualGantryCfg | None, default=None
        Configuration parameters for the gantry. If None, uses default configuration.

    Returns
    -------
    VirtualGantry
        Configured virtual gantry instance attached to the first found body.

    Raises
    ------
    RuntimeError
        If no suitable attachment body is found from the provided selectors.

    Examples
    --------
    >>> # Basic usage with default settings
    >>> gantry = create_virtual_gantry(sim, enable=True)

    >>> # With custom configuration
    >>> cfg = VirtualGantryCfg(stiffness=300.0, damping=150.0)
    >>> gantry = create_virtual_gantry(sim, cfg=cfg, enable=True)

    >>> # With specific body names
    >>> gantry = create_virtual_gantry(
    ...     sim,
    ...     attachment_body_names=["torso", "base_link"],
    ...     enable=True
    ... )
    """
    if cfg is None:
        cfg = VirtualGantryCfg()

    # A disabled gantry reads no body, so it attaches to body 0 without requiring an attachment body.
    if enable and sim.robot_config.asset.fix_base_link:
        logger.info("Virtual gantry disabled: the robot base is fixed (asset.fix_base_link=True).")
        enable = False
    if not enable:
        logger.info("Virtual gantry disabled; skipping attachment-body resolution.")
        return VirtualGantry(sim=sim, enable=False, body_link_id=0, cfg=cfg)

    if attachment_body_names is None:
        attachment_body_names = list(cfg.attachment_body_names)

    logger.info("=== Setting up virtual gantry system ===")

    # Only the body lookup is guarded, so VirtualGantry construction errors are not reported as a missing body.
    body_id = None
    body_name = ""
    for body_spec in attachment_body_names:
        try:
            body_name = resolve_single_name_spec(
                body_spec,
                sim.robot_config.body_tags,
                sim.body_names,
                kind="body",
            )
            body_id = sim.find_rigid_body_indice(body_name)
        except (RuntimeError, TypeError, ValueError):
            continue
        if body_id >= 0:
            break
    else:
        raise RuntimeError(
            f"Could not resolve a gantry attachment body from {attachment_body_names}. "
            f"Available bodies: {sim.body_names}"
        )

    logger.info(f"Virtual gantry attached through {body_spec!r} to body {body_name!r} (ID: {body_id})")
    gantry = VirtualGantry(sim=sim, enable=enable, body_link_id=body_id, cfg=cfg)
    logger.info("=== Virtual gantry system setup completed ===")
    return gantry
