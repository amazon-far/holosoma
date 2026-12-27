"""Frame rate of the AMASS SMPL-X prep output, on synthetic clips and a stand-in body model."""

import importlib
import sys
import types

import numpy as np
import pytest

pytest.importorskip("holosoma_retargeting")

SPEED = 1.0  # m/s along x
SECONDS = 2.0
NUM_JOINTS = 22


@pytest.fixture
def prep(monkeypatch):
    """The prep script, with SMPL-X forward kinematics replaced: every joint sits at the root translation."""
    # human_body_prior holds the license-gated SMPL-X body model and is not a dependency.
    for name in ("human_body_prior", "human_body_prior.body_model", "human_body_prior.body_model.body_model"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    sys.modules["human_body_prior.body_model.body_model"].BodyModel = object
    monkeypatch.delitem(sys.modules, "holosoma_retargeting.data_utils.prep_amass_smplx_for_rt", raising=False)
    module = importlib.import_module("holosoma_retargeting.data_utils.prep_amass_smplx_for_rt")

    def root_only_joints(root_trans, **_):
        return root_trans[:, :, None, :].repeat(1, 1, NUM_JOINTS, 1), None, None

    monkeypatch.setattr(module, "prep_smplx_model", lambda *_: {})
    monkeypatch.setattr(module, "run_smplx_model", root_only_joints)
    monkeypatch.setattr(module, "compute_height", lambda *_, **__: 1.7)
    return module


def write_clip(folder, mocap_fps):
    """An AMASS stageii file whose root moves along x at SPEED, so x / SPEED is each frame's capture time."""
    frames = int(SECONDS * mocap_fps) + 1
    trans = np.zeros((frames, 3))
    trans[:, 0] = SPEED * np.arange(frames) / mocap_fps
    poses = np.zeros((frames, 165))
    folder.mkdir(parents=True)
    np.savez(
        folder / "walk_stageii.npz",
        gender="neutral",
        mocap_frame_rate=mocap_fps,
        trans=trans,
        poses=poses,
        betas=np.zeros(16),
        num_betas=16,
        root_orient=poses[:, :3],
        pose_body=poses[:, 3:66],
        pose_jaw=poses[:, 66:69],
        pose_eye=poses[:, 69:75],
        pose_hand=poses[:, 75:],
    )
    return trans


@pytest.mark.parametrize("mocap_fps", [120.0, 60.0, 100.0, 250.0, 59.94, 25.0])
def test_processed_frames_are_30_hz_apart(prep, tmp_path, mocap_fps):
    trans = write_clip(tmp_path / "amass" / "KIT" / "3", mocap_fps)

    prep.main(
        prep.Config(
            amass_root_folder=str(tmp_path / "amass"),
            output_folder=str(tmp_path / "out"),
            model_root_folder=str(tmp_path),
        )
    )

    with np.load(tmp_path / "out" / "KIT_3_walk_stageii.npz") as processed:
        joints = processed["global_joint_positions"]
    assert joints.shape[1:] == (NUM_JOINTS, 3)
    capture_times = joints[:, 0, 0] / SPEED
    # The retargeter saves its result as 30 Hz, so that is the spacing these frames are replayed at.
    np.testing.assert_allclose(capture_times, np.arange(len(joints)) / 30.0, atol=1e-5)
    assert SECONDS - 2 / 30 < capture_times[-1] <= SECONDS + 1e-5  # the clip is not cut short
    if mocap_fps % 30 == 0:
        # A whole-frame stride already lands on 30 Hz: the captured frames go through unchanged.
        np.testing.assert_array_equal(joints[:, 0], trans[:: int(mocap_fps / 30)].astype(np.float32))
