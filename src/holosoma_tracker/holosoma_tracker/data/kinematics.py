"""MuJoCo forward kinematics of the G1 and the reference-velocity convention of the Holosoma-Local recipe.

``expand`` turns a compact clip into the Holosoma motion NPZ the tracker trained on: body poses come from MuJoCo
forward kinematics of the stored root pose and joint positions on Holosoma's G1 model, and velocities are re-derived
from those positions per clip, as the training loader does:

- joint velocities: forward differences, the last frame repeating the second-to-last difference;
- body linear velocities: central differences (one-sided at the ends), then a Gaussian filter in time;
- body angular velocities: the rotation from each frame to the next as axis times angle (zero on the last frame,
  quaternion signs as stored), then the same Gaussian filter.

The Gaussian has sigma = 2 frames and radius 8 frames, with edge values repeated (``scipy.ndimage.gaussian_filter1d``
with ``mode="nearest"``). The root columns of ``joint_vel`` repeat the pelvis velocities.
"""

from __future__ import annotations

import hashlib
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

import holosoma
from holosoma_tracker.data.motion import (
    BODY_NAMES,
    FPS,
    JOINT_NAMES,
    QPOS_DIMS,
    QVEL_DIMS,
    ROOT_DIMS,
    Array,
    unpack_flips,
    validate_compact,
)

VELOCITY_CONVENTION = "forward-joint_central-body-linear_forward-body-angular_gaussian-sigma2-radius8_v1"
GAUSSIAN_SIGMA_FRAMES = 2.0
GAUSSIAN_RADIUS_FRAMES = 8
MODEL_RELATIVE_PATH = "data/robots/g1/g1_29dof.xml"


def default_model_path() -> Path:
    return Path(holosoma.__file__).resolve().parent / MODEL_RELATIVE_PATH


def _kinematic_xml(path: Path) -> str:
    """The model without meshes, mesh geoms and contact pairs; body kinematics are unchanged."""
    # The model is a repository asset or a path the user passes on purpose.
    root = ET.parse(path).getroot()  # noqa: S314
    compiler = root.find("compiler")
    if compiler is not None:
        compiler.attrib.pop("meshdir", None)
    contact = root.find("contact")
    if contact is not None:
        root.remove(contact)
    for parent in root.iter():
        for child in list(parent):
            if child.tag == "mesh" or (child.tag == "geom" and ("mesh" in child.attrib or child.get("type") == "mesh")):
                parent.remove(child)
    return ET.tostring(root, encoding="unicode")


class G1Kinematics:
    """Forward kinematics of the 30 released G1 bodies from (root position, root wxyz quaternion, 29 joints)."""

    def __init__(self, model_path: Path | None = None) -> None:
        self.model_path = default_model_path() if model_path is None else model_path
        self._model = mujoco.MjModel.from_xml_string(_kinematic_xml(self.model_path))
        self._data = mujoco.MjData(self._model)
        if (self._model.nq, self._model.nv) != (QPOS_DIMS, QVEL_DIMS):
            raise RuntimeError(f"{self.model_path}: expected nq={QPOS_DIMS}, nv={QVEL_DIMS}")
        if int(self._model.jnt_type[0]) != int(mujoco.mjtJoint.mjJNT_FREE):
            raise RuntimeError(f"{self.model_path}: the first joint must be the floating base")
        joints = tuple(
            mujoco.mj_id2name(self._model, mujoco.mjtObj.mjOBJ_JOINT, joint) for joint in range(1, self._model.njnt)
        )
        if joints != JOINT_NAMES:
            raise RuntimeError(f"{self.model_path}: joint order differs from the corpus joint list")
        body_ids = [mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_BODY, name) for name in BODY_NAMES]
        missing = [name for name, body in zip(BODY_NAMES, body_ids, strict=False) if body < 0]
        if missing:
            raise RuntimeError(f"{self.model_path}: missing bodies {missing}")
        self._body_ids = np.asarray(body_ids, dtype=np.int64)
        self.fingerprint = self._fingerprint()

    def _fingerprint(self) -> str:
        """Hash of the kinematic tree of the released bodies (offsets, joint axes), not of the model file."""
        model = self._model
        lines = []
        for name, body in zip(BODY_NAMES, self._body_ids.tolist(), strict=False):
            parent = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(model.body_parentid[body]))
            values = [*model.body_pos[body], *model.body_quat[body]]
            first = int(model.body_jntadr[body])
            for joint in range(first, first + int(model.body_jntnum[body])):
                values += [float(model.jnt_type[joint]), *model.jnt_axis[joint], *model.jnt_pos[joint]]
            lines.append(f"{name} {parent} " + " ".join(f"{float(value):.9f}" for value in values))
        return hashlib.sha256("\n".join(lines).encode()).hexdigest()

    def forward(self, qpos: Array) -> tuple[Array, Array]:
        """World positions (frames, 30, 3) and MuJoCo wxyz quaternions (frames, 30, 4) of the bodies, in float64."""
        qpos = np.asarray(qpos, dtype=np.float64)
        if qpos.ndim != 2 or qpos.shape[1] != QPOS_DIMS:
            raise RuntimeError(f"qpos must be (frames, {QPOS_DIMS}), got {qpos.shape}")
        frames = qpos.shape[0]
        positions = np.empty((frames, len(BODY_NAMES), 3))
        quaternions = np.empty((frames, len(BODY_NAMES), 4))
        for frame in range(frames):
            self._data.qpos[:] = qpos[frame]
            mujoco.mj_kinematics(self._model, self._data)
            positions[frame] = self._data.xpos[self._body_ids]
            quaternions[frame] = self._data.xquat[self._body_ids]
        return positions, quaternions


def gaussian_filter_time(values: Array) -> Array:
    """Gaussian filter along axis 0 (sigma 2 frames, radius 8, edge values repeated)."""
    offsets = np.arange(-GAUSSIAN_RADIUS_FRAMES, GAUSSIAN_RADIUS_FRAMES + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (offsets / GAUSSIAN_SIGMA_FRAMES) ** 2)
    kernel /= kernel.sum()
    padded = np.concatenate(
        (
            np.repeat(values[:1], GAUSSIAN_RADIUS_FRAMES, axis=0),
            values,
            np.repeat(values[-1:], GAUSSIAN_RADIUS_FRAMES, axis=0),
        ),
        axis=0,
    )
    frames = values.shape[0]
    filtered = np.zeros(values.shape, dtype=np.float64)
    for index, weight in enumerate(kernel):
        filtered += weight * padded[index : index + frames]
    return filtered


def joint_velocity(joint_pos: Array, fps: float) -> Array:
    differences = np.diff(np.asarray(joint_pos, dtype=np.float64), axis=0) * fps
    terminal = differences[-2:-1] if differences.shape[0] > 1 else differences[-1:]
    return np.concatenate((differences, terminal), axis=0)


def linear_velocity(positions: Array, fps: float) -> Array:
    positions = np.asarray(positions, dtype=np.float64)
    velocity = np.zeros_like(positions)
    velocity[0] = (positions[1] - positions[0]) * fps
    velocity[-1] = (positions[-1] - positions[-2]) * fps
    if positions.shape[0] > 2:
        velocity[1:-1] = (positions[2:] - positions[:-2]) * (fps / 2.0)
    return gaussian_filter_time(velocity)


def quaternion_multiply(left: Array, right: Array) -> Array:
    lw, lx, ly, lz = np.moveaxis(left, -1, 0)
    rw, rx, ry, rz = np.moveaxis(right, -1, 0)
    return np.stack(
        (
            lw * rw - lx * rx - ly * ry - lz * rz,
            lw * rx + lx * rw + ly * rz - lz * ry,
            lw * ry - lx * rz + ly * rw + lz * rx,
            lw * rz + lx * ry - ly * rx + lz * rw,
        ),
        axis=-1,
    )


def angular_velocity(quaternions: Array, fps: float) -> Array:
    """World angular velocity from wxyz quaternions; a sign change between frames flips that frame's axis."""
    quaternions = np.asarray(quaternions, dtype=np.float64)
    conjugate = quaternions[:-1] * np.array([1.0, -1.0, -1.0, -1.0])
    relative = quaternion_multiply(quaternions[1:], conjugate)
    relative /= np.maximum(np.linalg.norm(relative, axis=-1, keepdims=True), np.finfo(np.float32).eps)
    angle = np.arccos(np.clip(2.0 * relative[..., 0] ** 2 - 1.0, -1.0, 1.0))
    axis = relative[..., 1:] / np.maximum(np.linalg.norm(relative[..., 1:], axis=-1, keepdims=True), 1e-9)
    velocity = np.zeros((*quaternions.shape[:-1], 3))
    velocity[:-1] = axis * angle[..., None] * fps
    return gaussian_filter_time(velocity)


def body_quaternions(kinematic_quaternions: Array, flips: Array) -> Array:
    return np.where(np.asarray(flips, dtype=bool)[..., None], -kinematic_quaternions, kinematic_quaternions)


def dense_arrays(joint_pos: Array, body_pos: Array, body_quat: Array) -> dict[str, Array]:
    """A Holosoma motion with velocities derived from float32 positions, as the training loader sees them."""
    joint_pos = np.ascontiguousarray(joint_pos, dtype=np.float32)
    body_pos = np.ascontiguousarray(body_pos, dtype=np.float32)
    body_quat = np.ascontiguousarray(body_quat, dtype=np.float32)
    body_lin_vel = linear_velocity(body_pos, FPS)
    body_ang_vel = angular_velocity(body_quat, FPS)
    joint_vel = np.concatenate(
        (body_lin_vel[:, 0], body_ang_vel[:, 0], joint_velocity(joint_pos[:, ROOT_DIMS:], FPS)), axis=1
    )
    return {
        "fps": np.asarray(FPS, dtype=np.float32),
        "joint_pos": joint_pos,
        "joint_vel": joint_vel.astype(np.float32),
        "body_pos_w": body_pos,
        "body_quat_w": body_quat,
        "body_lin_vel_w": body_lin_vel.astype(np.float32),
        "body_ang_vel_w": body_ang_vel.astype(np.float32),
        "joint_names": np.asarray(JOINT_NAMES),
        "body_names": np.asarray(BODY_NAMES),
    }


def expand(compact: dict[str, Array], kinematics: G1Kinematics, *, name: str = "<clip>") -> dict[str, Array]:
    """Compact clip -> Holosoma motion NPZ arrays."""
    validate_compact(compact, name=name)
    joint_pos = compact["joint_pos"]
    positions, quaternions = kinematics.forward(joint_pos)
    return dense_arrays(joint_pos, positions, body_quaternions(quaternions, unpack_flips(compact["body_quat_flip"])))
