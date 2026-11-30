"""The released checkpoints: the release actor against its training export, and the release export.

Drop the training checkpoint and the ONNX exported with it into ``fixtures/checkpoints/`` as ``holosoma_local.pt``
and ``holosoma_local.onnx`` (never checked in); the tests are skipped while either file is missing.

- The release actor, loaded strictly from the checkpoint, gives the training export's actions on random and
  realistic observations. The export bakes in no normalization or clipping (the actor reads raw observations and the
  clips are applied outside the policy), so the release forward is the actor alone.
- Both read the same observation columns: the five history frames and the reference block, nothing reserved.
- A release export of the same weights carries the contract ``restamp_tracker_onnx`` gives the training export,
  gives bit-identical actions, and is accepted as exported by the deploy policy.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import pytest
import torch

import holosoma
from holosoma.config_types.experiment import ExperimentConfig
from holosoma.managers.command.terms.wbt import FAKE_BODY_NAME_ALIASES
from holosoma.utils.rotations import quat_apply, quat_conjugate, quat_mul, quaternion_to_matrix
from holosoma_tracker.agents.config import TrackerPPOConfig
from holosoma_tracker.agents.modules import TrackerActor
from holosoma_tracker.agents.ppo import build_actor_network
from holosoma_tracker.command.augmentation import recompute_velocities
from holosoma_tracker.command.loader import TrackerMotionLoader as MotionLoader
from holosoma_tracker.config_values.experiment import holosoma_local
from holosoma_tracker.config_values.recipe import holosoma_local_action
from holosoma_tracker.config_values.robot import G1_MODEL15_BODY_NAMES, G1_MODEL15_DOF_NAMES
from holosoma_tracker.export import configured_action_scales, export_tracker_onnx, tracker_contract_metadata
from holosoma_tracker.networks import local
from holosoma_tracker.terms.observation import FUTURE_FRAMES

CHECKPOINTS = Path(__file__).resolve().parent / "fixtures" / "checkpoints"
VARIANTS = {"holosoma_local": holosoma_local}
"""Checkpoint file name -> the preset it trained with."""
MOTION = Path(holosoma.__file__).resolve().parent / "data/motions/g1_29dof/whole_body_tracking/sub3_largebox_003_mj.npz"
ROBOT_PRESET = "g1-29dof-model15"

ort = pytest.importorskip("onnxruntime")


@dataclasses.dataclass(frozen=True)
class Release:
    name: str
    experiment: ExperimentConfig

    @property
    def checkpoint(self) -> Path:
        return CHECKPOINTS / f"{self.name}.pt"

    @property
    def export(self) -> Path:
        return CHECKPOINTS / f"{self.name}.onnx"

    @property
    def config(self) -> TrackerPPOConfig:
        config = self.experiment.algo.config
        assert isinstance(config, TrackerPPOConfig)
        return config


@pytest.fixture(scope="module", params=sorted(VARIANTS))
def release(request: pytest.FixtureRequest) -> Release:
    found = Release(request.param, VARIANTS[request.param])
    if not (found.checkpoint.is_file() and found.export.is_file()):
        pytest.skip(f"no {found.name} checkpoint and training export in {CHECKPOINTS}")
    return found


@pytest.fixture(scope="module")
def checkpoint(release: Release) -> dict[str, Any]:
    loaded: dict[str, Any] = torch.load(release.checkpoint, map_location="cpu", weights_only=False)
    return loaded


@pytest.fixture(scope="module")
def actor(release: Release, checkpoint: dict[str, Any]) -> TrackerActor:
    config = release.config
    loaded = TrackerActor(
        build_actor_network(config.module_dict.actor, local.OBS_DIM, 29),
        29,
        init_noise_std=config.init_noise_std,
        min_noise_std=config.module_dict.actor.min_noise_std,
        max_noise_std=config.max_noise_std,
    )
    loaded.load_state_dict(checkpoint["actor_model_state_dict"], strict=True)
    return loaded.eval()


def _realistic_observations(samples_per_frame: int = 4) -> torch.Tensor:
    """Observations of the actor tracking a G1 clip: the robot near the reference, in the training layout."""
    rng = np.random.default_rng(0)
    body_names = [FAKE_BODY_NAME_ALIASES.get(name, name) for name in G1_MODEL15_BODY_NAMES]
    motion = MotionLoader(str(MOTION), body_names, list(G1_MODEL15_DOF_NAMES), device="cpu")
    recompute_velocities(motion)
    joint_pos = motion._joint_pos[:, motion._joint_indexes]
    joint_vel = motion._joint_vel[:, motion._joint_indexes]
    pelvis = int(motion._body_indexes[0])
    pelvis_quat = motion._body_quat_w[:, pelvis]
    pelvis_ang_vel = motion._body_ang_vel_w[:, pelvis]
    robot = holosoma_local.robot
    defaults = robot.default_dof_positions()
    default = torch.tensor([defaults[name] for name in G1_MODEL15_DOF_NAMES])
    action_scale = torch.tensor(holosoma_local_action.terms["joint_control"].scale)
    gravity = torch.tensor([[0.0, 0.0, -1.0]])

    def body_frame(quat: torch.Tensor, vector: torch.Tensor) -> torch.Tensor:
        return quat_apply(quat_conjugate(quat, w_last=True), vector, w_last=True)[0]

    rows = []
    for t in range(8, int(joint_pos.shape[0]) - 9):
        history = range(t - 8, t + 1)
        future = [t + offset for offset in FUTURE_FRAMES]
        relative = quat_mul(
            quat_conjugate(pelvis_quat[t : t + 1], w_last=True).expand(len(future), 4), pelvis_quat[future], w_last=True
        )
        reference = torch.cat(
            (
                joint_pos[future].reshape(-1),
                joint_vel[future].reshape(-1),
                quaternion_to_matrix(relative, w_last=True)[..., :2].reshape(-1),
            )
        )
        reserved = torch.zeros(local.RESERVED_TARGET_DIM)
        reserved[-3] = 1.0
        for _ in range(samples_per_frame):
            noise = float(rng.choice([0.0, 0.02, 0.1]))
            terms = [
                [body_frame(pelvis_quat[k : k + 1], gravity) for k in history],
                [body_frame(pelvis_quat[k : k + 1], pelvis_ang_vel[k : k + 1]) for k in history],
                [joint_pos[k] - default for k in history],
                [joint_vel[k] for k in history],
                [(joint_pos[k + 1] - default) / action_scale for k in history],
            ]
            proprio = torch.cat([value for frames in terms for value in frames])
            proprio = proprio + noise * torch.from_numpy(rng.standard_normal(proprio.shape[0])).float()
            rows.append(torch.cat((proprio, reference, reserved)))
    return torch.stack(rows)


@pytest.fixture(scope="module")
def observations() -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(0)
    contract_inputs = 0.3 * torch.randn(512, local.OBS_DIM, generator=generator)
    contract_inputs[:, local.PROPRIO_IN_DIM + local.REFERENCE_DIM :] = 0.0
    contract_inputs[:, -3] = 1.0
    return {
        "realistic": _realistic_observations(),
        "random": torch.cat((torch.randn(512, local.OBS_DIM, generator=generator), contract_inputs)),
    }


def _onnx_actions(path: Path, obs: torch.Tensor) -> np.ndarray:
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    inputs = {value.name for value in session.get_inputs()}
    rows = []
    for row in obs.numpy():
        feed = {"obs": row[None]}
        if "time_step" in inputs:
            feed["time_step"] = np.zeros((1, 1), dtype=np.float32)
        rows.append(session.run(["actions"], feed)[0])
    return np.concatenate(rows)


def _release_actions(actor: TrackerActor, obs: torch.Tensor) -> np.ndarray:
    with torch.no_grad():
        actions: np.ndarray = actor.act_inference({"actor_obs": obs}).numpy()
    return actions


def _assert_same_actions(ours: np.ndarray, theirs: np.ndarray, *, relative: bool) -> None:
    error = np.abs(ours - theirs)
    if relative:
        error = error / np.maximum(1.0, np.abs(theirs))
    # Float32 rounding: absolute on realistic actions, relative to the action size on random, out-of-range inputs.
    assert float(error.max()) < 1e-4, float(error.max())


def test_release_actor_gives_the_training_export_actions(
    release: Release, checkpoint: dict[str, Any], actor: TrackerActor, observations: dict[str, torch.Tensor]
) -> None:
    assert not checkpoint.get("actor_obs_normalizer_state_dict")
    model = onnx.load(str(release.export))
    assert not [init.name for init in model.graph.initializer if local.OBS_DIM in init.dims]
    assert not [node.op_type for node in model.graph.node if node.op_type in ("Clip", "Max", "Min")]
    assert len(observations["realistic"]) >= 1000
    for name, obs in observations.items():
        _assert_same_actions(
            _release_actions(actor, obs), _onnx_actions(release.export, obs), relative=name == "random"
        )


def _live_columns(actions: np.ndarray, unperturbed: np.ndarray) -> set[int]:
    """Columns whose unit perturbation (rows 1..) moves the actions of the same batch row left unperturbed.

    Each row is compared with the unperturbed row at the same batch position: a CPU GEMM may round rows in
    different positions of a batch differently, so comparing every row with row 0 can flag columns the network
    never reads.
    """
    return set(np.nonzero(np.abs(actions[1:] - unperturbed[1:]).max(axis=1) > 0.0)[0].tolist())


def test_release_actor_reads_the_columns_the_training_export_reads(
    release: Release, actor: TrackerActor, observations: dict[str, torch.Tensor]
) -> None:
    base = observations["realistic"][len(observations["realistic"]) // 2]
    unperturbed = base.repeat(local.OBS_DIM + 1, 1)
    rows = unperturbed.clone()
    rows[1:] += torch.eye(local.OBS_DIM)
    reference = range(local.PROPRIO_IN_DIM, local.PROPRIO_IN_DIM + local.REFERENCE_DIM)
    expected = set(local.history_columns(local.HISTORY_FRAME_OFFSETS)) | set(reference)
    assert len(expected) == 785
    onnx_live = _live_columns(_onnx_actions(release.export, rows), _onnx_actions(release.export, unperturbed))
    assert onnx_live == expected
    assert _live_columns(_release_actions(actor, rows), _release_actions(actor, unperturbed)) == expected


def _metadata(path: Path) -> dict[str, str]:
    return {entry.key: entry.value for entry in onnx.load(str(path)).metadata_props}


def _release_export(release: Release, actor: TrackerActor, path: Path) -> Path:
    experiment = release.experiment
    assert experiment.observation is not None and experiment.action is not None
    metadata = tracker_contract_metadata(
        spec_name=release.config.export_spec,
        robot_preset=release.config.export_robot,
        robot=experiment.robot,
        action=experiment.action,
        observation=experiment.observation,
        actor_obs_keys=release.config.module_dict.actor.input_dim,
        action_scale=configured_action_scales(experiment.robot, experiment.action),
    )
    export_tracker_onnx(actor.actor_module, path, metadata, observation_dim=local.OBS_DIM, action_dim=29)
    return path


def test_release_export_needs_no_restamp(
    release: Release, actor: TrackerActor, observations: dict[str, torch.Tensor], tmp_path: Path
) -> None:
    from holosoma_inference.tools.restamp_tracker_onnx import restamp_tracker_onnx
    from holosoma_inference.tools.tracker_specs import SPECS

    ours = _release_export(release, actor, tmp_path / "release.onnx")
    restamped = tmp_path / "restamped.onnx"
    restamp_tracker_onnx(release.export, restamped, SPECS["holosoma-local"], robot=ROBOT_PRESET)
    assert _metadata(ours) == _metadata(restamped)
    assert _metadata(ours)["holosoma_tracker_robot"] == ROBOT_PRESET
    assert _metadata(ours)["holosoma_tracker_history_initialization"] == "repeat_first"
    for obs in observations.values():
        np.testing.assert_array_equal(_onnx_actions(ours, obs), _onnx_actions(restamped, obs))
