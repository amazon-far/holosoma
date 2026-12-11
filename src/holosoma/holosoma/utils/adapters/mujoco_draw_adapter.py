from __future__ import annotations

from typing import TYPE_CHECKING, Any

import mujoco
import numpy as np
import numpy.typing as npt

from holosoma.utils.adapters.draw_utils import convert_to_numpy
from holosoma.utils.safe_torch_import import torch

if TYPE_CHECKING:
    from holosoma.simulator.mujoco.mujoco import MuJoCo


def clear_lines(simulator: MuJoCo) -> None:
    """Clear all debug visualization by resetting user_scn geoms.

    Parameters
    ----------
    simulator : MuJoCo
        MuJoCo simulator instance with viewer.
    """
    if simulator.viewer is None:
        return

    # Reset the number of user geoms to 0
    # This effectively clears all debug objects
    simulator.viewer.user_scn.ngeom = 0


def draw_sphere(
    simulator: MuJoCo,
    pos: list[float] | tuple[float, float, float] | npt.NDArray[Any] | torch.Tensor,
    radius: float,
    color: list[float] | tuple[float, float, float] | torch.Tensor,
    env_id: int,
    num_lats: int = 4,  # Ignored for MuJoCo
    num_lons: int = 4,  # Ignored for MuJoCo
    pos_id: int | None = None,
) -> None:
    """Draw a sphere using MuJoCo's user_scn API.

    Parameters
    ----------
    simulator : MuJoCo
        MuJoCo simulator instance with viewer.
    pos : list[float] | tuple[float, float, float] | np.ndarray | torch.Tensor
        Position [x, y, z] where to draw the sphere.
    radius : float
        Radius of the sphere.
    color : list[float] | tuple[float, float, float]
        RGB color tuple (0-1 range).
    env_id : int
        Environment ID (ignored for MuJoCo single env).
    num_lats : int, default=4
        Number of latitude lines (ignored for MuJoCo).
    num_lons : int, default=4
        Number of longitude lines (ignored for MuJoCo).
    pos_id : int | None, default=None
        Position ID (optional, ignored for MuJoCo).
    """
    if simulator.viewer is None:
        return

    # Get current number of user geoms
    current_geoms = simulator.viewer.user_scn.ngeom

    # Check if we have space for another geom
    if current_geoms >= simulator.viewer.user_scn.maxgeom:
        return  # No space for more debug objects

    # Convert position to numpy array if needed
    pos_array = convert_to_numpy(pos)

    # Convert color to numpy array with alpha
    color_array: npt.NDArray[np.float32] = np.array([color[0], color[1], color[2], 0.7], dtype=np.float32)

    # Initialize the geometry using MuJoCo's official API
    mujoco.mjv_initGeom(
        simulator.viewer.user_scn.geoms[current_geoms],
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        size=[radius, 0, 0],
        pos=pos_array,
        mat=np.eye(3).flatten(),  # Identity rotation matrix
        rgba=color_array,
    )

    # Increment the geom count
    simulator.viewer.user_scn.ngeom += 1


def draw_line(
    simulator: MuJoCo,
    start_point: list[float] | tuple[float, float, float] | npt.NDArray[Any] | torch.Tensor,
    end_point: list[float] | tuple[float, float, float] | npt.NDArray[Any] | torch.Tensor,
    color: list[float] | tuple[float, float, float] | torch.Tensor,
    env_id: int,
) -> None:
    """Draw a line using MuJoCo's capsule geometry with very small radius.

    Parameters
    ----------
    simulator : MuJoCo
        MuJoCo simulator instance with viewer.
    start_point : list[float] | tuple[float, float, float] | np.ndarray | torch.Tensor
        Starting point [x, y, z] of the line.
    end_point : list[float] | tuple[float, float, float] | np.ndarray | torch.Tensor
        Ending point [x, y, z] of the line.
    color : list[float] | tuple[float, float, float]
        RGB color tuple (0-1 range).
    env_id : int
        Environment ID (ignored for MuJoCo single env).
    """
    if simulator.viewer is None:
        return

    # Get current number of user geoms
    current_geoms = simulator.viewer.user_scn.ngeom

    # Check if we have space for another geom
    if current_geoms >= simulator.viewer.user_scn.maxgeom:
        return  # No space for more debug objects

    # Convert points to numpy arrays if needed
    start_array = convert_to_numpy(start_point)
    end_array = convert_to_numpy(end_point)

    # Calculate line properties
    midpoint = (start_array + end_array) / 2.0
    direction = end_array - start_array
    length = np.linalg.norm(direction)

    if length < 1e-6:  # Avoid degenerate lines
        return

    # Normalize direction vector
    direction = direction / length

    # Create rotation matrix to align capsule with line direction
    # MuJoCo capsules are aligned along Z-axis by default
    z_axis = np.array([0, 0, 1])

    # Handle the case where direction is parallel to z-axis
    if np.abs(np.dot(direction, z_axis)) > 0.999:
        # Use identity or 180-degree rotation
        if direction[2] > 0:
            rotation_matrix = np.eye(3)
        else:
            rotation_matrix = np.array([[-1, 0, 0], [0, -1, 0], [0, 0, -1]])
    else:
        # Create rotation matrix using cross product
        axis = np.cross(z_axis, direction)
        axis = axis / np.linalg.norm(axis)
        angle = np.arccos(np.clip(np.dot(z_axis, direction), -1.0, 1.0))

        # Rodrigues' rotation formula
        cos_angle = np.cos(angle)
        sin_angle = np.sin(angle)
        cross_matrix = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
        rotation_matrix = cos_angle * np.eye(3) + sin_angle * cross_matrix + (1 - cos_angle) * np.outer(axis, axis)

    # Convert color to numpy array with alpha
    color_array: npt.NDArray[np.float32] = np.array([color[0], color[1], color[2], 0.8], dtype=np.float32)

    # Initialize the capsule geometry
    mujoco.mjv_initGeom(
        simulator.viewer.user_scn.geoms[current_geoms],
        type=mujoco.mjtGeom.mjGEOM_CAPSULE,
        size=[0.002, length / 2, 0],  # Small radius, half-length, unused
        pos=midpoint,
        mat=rotation_matrix.flatten(),
        rgba=color_array,
    )

    # Increment the geom count
    simulator.viewer.user_scn.ngeom += 1
