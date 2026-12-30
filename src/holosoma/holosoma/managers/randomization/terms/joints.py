"""Startup randomization of joint properties: damping, friction, armature and spring stiffness.

Each term targets the robot (``target="robot"``) or an articulated object by name, and optionally a subset of its
joints, given by name or ``#tag``. One value is drawn per (environment, joint). MuJoCo writes the model field
through ``randomize_field``; Isaac Sim writes the articulation's joint property. Friction follows each backend's
convention, as :attr:`RobotConfig.dof_joint_friction` does: friction loss on MuJoCo, a dimensionless coefficient on
Isaac Sim.

``operation="abs"`` writes the drawn value. ``operation="scale_default"`` writes the drawn factor times the joint's
configured value, unlike ``"scale"`` elsewhere in randomization, which multiplies the current value. It does not
compound, so it can also run as a reset term.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

import torch

from holosoma.managers.randomization.exceptions import RandomizerNotSupportedError
from holosoma.managers.randomization.terms._shared import _ensure_env_ids_tensor
from holosoma.simulator import mujoco_required_field
from holosoma.utils.name_tags import expand_name_spec
from holosoma.utils.sampler import DistributionLike, TermSampler
from holosoma.utils.simulator_config import SimulatorType

Operation = Literal["abs", "scale_default"]

# Isaac Sim writer, Isaac Sim configured-value attribute and whether MuJoCo indexes the field by joint (else by DOF
# address), per MuJoCo field.
_PROPERTIES = {
    "dof_damping": ("write_joint_damping_to_sim", "default_joint_damping", False),
    "dof_frictionloss": ("write_joint_friction_coefficient_to_sim", "default_joint_friction_coeff", False),
    "dof_armature": ("write_joint_armature_to_sim", "default_joint_armature", False),
    "jnt_stiffness": ("write_joint_stiffness_to_sim", "default_joint_stiffness", True),
}
# Isaac Sim holds a robot's damping in its actuator model, not the joint, and robots take no springs.
_OBJECT_ONLY = {"dof_damping", "jnt_stiffness"}


def _randomize_joint_property(
    env: Any,
    env_ids: Sequence[int] | torch.Tensor | None,
    sampler: TermSampler,
    *,
    field: str,
    value_range: DistributionLike,
    target: str,
    joints: Sequence[str] | None,
    operation: Operation,
) -> None:
    """Draw ``field`` for ``target``'s ``joints`` (all by default) in environments ``env_ids`` and write it."""
    if target == "robot" and field in _OBJECT_ONLY:
        raise ValueError(f"Randomizing {field} targets articulated objects, not the robot.")
    if operation not in ("abs", "scale_default"):
        raise ValueError(f"Unknown joint randomization operation {operation!r}; expected 'abs' or 'scale_default'.")
    idx = _ensure_env_ids_tensor(env, env_ids)
    if idx.numel() == 0:
        return
    simulator = env.simulator
    dof_names = simulator.articulation_dof_names(target)
    joint_tags = simulator.articulation_config(target).joint_tags
    names = dof_names if joints is None else expand_name_spec(joints, joint_tags, dof_names, kind="joint")
    columns = [dof_names.index(name) for name in names]
    writer, default_attr, by_joint = _PROPERTIES[field]

    sim_type = simulator.get_simulator_type()
    if sim_type == SimulatorType.MUJOCO:
        from holosoma.simulator.mujoco.backends.randomization import _field_view, randomize_field

        joint_ids, dof_addrs = simulator.joint_model_ids(target)
        ids = joint_ids if by_joint else dof_addrs
        model_ids = [ids[c] for c in columns]
        entity_ids = torch.tensor(model_ids, device=simulator.sim_device, dtype=torch.long)
        if operation == "scale_default":
            view = _field_view(simulator, field)
            configured = torch.as_tensor(getattr(simulator.backend.configured_model, field)[model_ids])
            view[idx.to(view.device)[:, None], entity_ids.to(view.device)] = configured.to(view.device, view.dtype)
        randomize_field(
            simulator,
            field=field,
            ranges=value_range,
            sampler=sampler,
            env_ids=idx,
            entity_ids=entity_ids,
            operation="abs" if operation == "abs" else "scale",
        )
        return
    if sim_type == SimulatorType.ISAACSIM:
        articulation, joint_ids = simulator.joint_handle(target)
        values = sampler.draw(
            value_range, env_ids=idx, coords=(torch.tensor(columns)[None, :],), device=simulator.sim_device
        )
        target_ids = [joint_ids[c] for c in columns]
        if operation == "scale_default":
            configured = getattr(articulation.data, default_attr)[:, target_ids]
            values = values * configured[idx]
        getattr(articulation, writer)(values, joint_ids=target_ids, env_ids=idx)
        return
    raise RandomizerNotSupportedError(f"Joint {field} randomization does not support {type(simulator).__name__}.")


@mujoco_required_field("dof_damping")
def randomize_joint_damping_startup(
    env: Any,
    env_ids: Sequence[int] | torch.Tensor | None = None,
    *,
    sampler: TermSampler,
    damping_range: DistributionLike,
    target: str,
    joints: Sequence[str] | None = None,
    operation: Operation = "abs",
    **_: Any,
) -> None:
    """Randomize an articulated object's passive joint damping (N m s/rad for hinges, N s/m for slides)."""
    _randomize_joint_property(
        env,
        env_ids,
        sampler,
        field="dof_damping",
        value_range=damping_range,
        target=target,
        joints=joints,
        operation=operation,
    )


@mujoco_required_field("dof_frictionloss")
def randomize_joint_friction_startup(
    env: Any,
    env_ids: Sequence[int] | torch.Tensor | None = None,
    *,
    sampler: TermSampler,
    friction_range: DistributionLike,
    target: str = "robot",
    joints: Sequence[str] | None = None,
    operation: Operation = "abs",
    **_: Any,
) -> None:
    """Randomize joint friction of the robot or an articulated object (see the module docstring for units)."""
    _randomize_joint_property(
        env,
        env_ids,
        sampler,
        field="dof_frictionloss",
        value_range=friction_range,
        target=target,
        joints=joints,
        operation=operation,
    )


@mujoco_required_field("dof_armature")
def randomize_joint_armature_startup(
    env: Any,
    env_ids: Sequence[int] | torch.Tensor | None = None,
    *,
    sampler: TermSampler,
    armature_range: DistributionLike,
    target: str = "robot",
    joints: Sequence[str] | None = None,
    operation: Operation = "abs",
    **_: Any,
) -> None:
    """Randomize joint armature of the robot or an articulated object."""
    _randomize_joint_property(
        env,
        env_ids,
        sampler,
        field="dof_armature",
        value_range=armature_range,
        target=target,
        joints=joints,
        operation=operation,
    )


@mujoco_required_field("jnt_stiffness")
def randomize_joint_stiffness_startup(
    env: Any,
    env_ids: Sequence[int] | torch.Tensor | None = None,
    *,
    sampler: TermSampler,
    stiffness_range: DistributionLike,
    target: str,
    joints: Sequence[str] | None = None,
    operation: Operation = "abs",
    **_: Any,
) -> None:
    """Randomize an articulated object's joint spring stiffness about its default positions (N m/rad, N/m)."""
    _randomize_joint_property(
        env,
        env_ids,
        sampler,
        field="jnt_stiffness",
        value_range=stiffness_range,
        target=target,
        joints=joints,
        operation=operation,
    )
