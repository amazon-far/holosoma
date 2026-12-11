"""MuJoCo scene of the Unitree G1 Model 15 plant, for the tracker sim2sim runners.

The scene is Holosoma's G1 29-DoF plane scene with every joint's range, reflected armature, joint friction and
torque limit (``actuatorfrcrange`` and the motor ``ctrlrange``) taken from ``g1_model15.yaml``; bodies, inertias,
collisions and the ankle linkage are Holosoma's. It is registered as ``g1-29dof-model15`` in the
``holosoma.sim2sim.mujoco_scenes`` entry points, the robot preset the Holosoma-Local exports record, and written once
per plant revision to the temporary directory.
"""

from __future__ import annotations

import hashlib
import importlib.util
import os
import shutil
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

from holosoma_tracker.robots.g1_model15 import G1_MODEL15_PATH, load_g1_model15

ROBOT_PRESET = "g1-29dof-model15"
SCENE_NAME = "scene_g1_29dof_model15.xml"
ROBOT_NAME = "g1_29dof_model15.xml"
_G1_DIR = ("data", "robots", "g1")
_G1_SCENE = ("scenes", "scene_g1_29dof_wbt_plane.xml")
_G1_ROBOT = ("g1_29dof.xml",)


def _g1_dir() -> Path:
    spec = importlib.util.find_spec("holosoma")
    if spec is None or not spec.submodule_search_locations:
        raise FileNotFoundError("The G1 MuJoCo model comes with the holosoma package, which is not installed")
    return Path(next(iter(spec.submodule_search_locations))).joinpath(*_G1_DIR)


def _limits(low: float, high: float) -> str:
    return f"{low:.9g} {high:.9g}"


def write_g1_29dof_model15_scene(directory: Path) -> Path:
    """Write the Model 15 robot and scene MJCF into ``directory``; returns the scene file."""
    g1_dir = _g1_dir()
    meshes = str(g1_dir / "meshes") + os.sep
    plant = load_g1_model15()
    joints = {joint["name"]: joint for joint in plant["joints"]}
    friction = float(plant["simulation"]["joint_friction"])

    robot = ET.parse(g1_dir.joinpath(*_G1_ROBOT))  # noqa: S314  (the installed holosoma package's model)
    for compiler in robot.getroot().iter("compiler"):
        compiler.set("meshdir", meshes)
    seen_joints: set[str] = set()
    for element in robot.getroot().iter("joint"):
        name = element.get("name")
        if name is None or name not in joints:
            continue
        joint = joints[name]
        effort = float(joint["effort_limit"])
        element.set("range", _limits(float(joint["range"][0]), float(joint["range"][1])))
        element.set("armature", f"{float(joint['armature']):.9g}")
        element.set("frictionloss", f"{friction:.9g}")
        element.set("actuatorfrcrange", _limits(-effort, effort))
        seen_joints.add(name)
    seen_motors: set[str] = set()
    for element in robot.getroot().iter("motor"):
        name = element.get("joint")
        if name is not None and name in joints:
            effort = float(joints[name]["effort_limit"])
            element.set("ctrlrange", _limits(-effort, effort))
            seen_motors.add(name)
    if seen_joints != set(joints) or seen_motors != set(joints):
        missing = sorted((set(joints) - seen_joints) | (set(joints) - seen_motors))
        raise ValueError(f"The G1 MuJoCo model lacks the joints or motors {missing}")

    scene = ET.parse(g1_dir.joinpath(*_G1_SCENE))  # noqa: S314
    includes = list(scene.getroot().iter("include"))
    if len(includes) != 1:
        raise ValueError("The G1 scene must include exactly one robot model")
    includes[0].set("file", ROBOT_NAME)
    for compiler in scene.getroot().iter("compiler"):
        compiler.set("meshdir", meshes)
    scene.getroot().set("model", "g1_29dof_model15 scene")

    directory.mkdir(parents=True, exist_ok=True)
    robot.write(directory / ROBOT_NAME, encoding="unicode")
    scene.write(directory / SCENE_NAME, encoding="unicode")
    return directory / SCENE_NAME


def g1_29dof_model15_scene() -> Path:
    """The Model 15 scene, written on first use to a directory keyed by the plant and model files."""
    g1_dir = _g1_dir()
    digest = hashlib.sha256()
    for path in (G1_MODEL15_PATH, g1_dir.joinpath(*_G1_ROBOT), g1_dir.joinpath(*_G1_SCENE)):
        digest.update(path.read_bytes())
    directory = Path(tempfile.gettempdir()) / "holosoma_tracker" / f"g1_29dof_model15_{digest.hexdigest()[:12]}"
    scene = directory / SCENE_NAME
    if not scene.is_file():
        directory.parent.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix=".g1_29dof_model15.", dir=directory.parent))
        write_g1_29dof_model15_scene(staging)
        try:
            staging.rename(directory)
        except OSError:
            # Another process wrote the same scene first.
            shutil.rmtree(staging, ignore_errors=True)
            if not scene.is_file():
                raise
    return scene


__all__ = ["ROBOT_PRESET", "g1_29dof_model15_scene", "write_g1_29dof_model15_scene"]
