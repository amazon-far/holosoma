from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mujoco", reason="the corpus tools need MuJoCo (holosoma-tracker[data])")

from holosoma_tracker.data import cli, kinematics, motion, rebuild
from holosoma_tracker.data.corpus import SOURCES_PATH, ClipRecord, load_sources, read_catalog, read_clip_list


def _yaw_quaternions(yaw: motion.Array) -> motion.Array:
    return np.stack((np.cos(yaw / 2), np.zeros_like(yaw), np.zeros_like(yaw), np.sin(yaw / 2)), axis=-1)


def _qpos(frames: int, seed: int, fps: float) -> motion.Array:
    rng = np.random.default_rng(seed)
    time = np.arange(frames) / fps
    qpos = np.zeros((frames, motion.QPOS_DIMS))
    qpos[:, :3] = np.array([0.2, 0.1, 0.78]) + 0.03 * np.sin(time[:, None] * np.array([1.0, 2.0, 3.0]))
    quaternions = _yaw_quaternions(2.0 * time + rng.uniform(-1, 1))
    quaternions[1::2] *= -1.0  # sign flips the rebuild must remove
    qpos[:, 3:7] = 1.01 * quaternions  # and a norm it must restore
    qpos[:, 7:] = 0.2 * np.sin(2 * np.pi * 0.5 * time[:, None] + rng.uniform(0, 2 * np.pi, len(motion.JOINT_NAMES)))
    return qpos


def _retargeted_snapshot(root: Path, fps: float, clips: dict[str, int]) -> None:
    """Robot-only retargeting outputs: one NPZ per clip with the G1 qpos trajectory and its frame rate."""
    for seed, (relative, frames) in enumerate(clips.items()):
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, qpos=_qpos(frames, seed, fps).astype(np.float32), fps=fps, cost=np.zeros(frames))


def _training_release(tmp_path: Path, clips_dir: Path, source: str) -> Path:
    """A hashes-only release built from rebuilt clips, as if they were the training files."""
    paths = sorted(clips_dir.glob("*.npz"))
    catalog = tmp_path / "catalog.txt"
    catalog.write_text("".join(f"{source}--{path.name}\n" for path in paths))
    artifacts = tmp_path / "artifacts.tsv"
    artifacts.write_text("".join(f"{motion.sha256_file(p)}\t{p.stat().st_size}\t{p.name}\n" for p in paths))
    output = tmp_path / "reference"
    cli.main([
        "build", "--catalog", str(catalog), "--artifacts", str(artifacts), "--source-dir", f"{source}={clips_dir}",
        "--output", str(output), "--hashes-only",
    ])  # fmt: skip
    return output


def test_qpos_rebuild_writes_training_clips_and_compares_them_with_the_catalog(tmp_path: Path) -> None:
    snapshot = tmp_path / "retargeted-omomo"
    _retargeted_snapshot(snapshot, 30.0, {"walk-a.npz": 61, "kneel-b.npz": 47})
    first = tmp_path / "first"
    cli.main(["rebuild", "--source", "omomo_suitcase", "--input", str(snapshot), "--output", str(first)])
    clips = sorted((first / "omomo_suitcase").glob("*.npz"))
    assert [path.name for path in clips] == ["kneel-b.npz", "walk-a.npz"]
    arrays = motion.load_npz(first / "omomo_suitcase" / "walk-a.npz")
    assert motion.validate_dense(arrays, name="walk-a") == round(61 * 50 / 30)
    root = arrays["joint_pos"][:, 3:7].astype(np.float64)
    np.testing.assert_allclose(np.linalg.norm(root, axis=-1), 1.0, atol=1e-6)
    assert np.all(np.sum(root[1:] * root[:-1], axis=-1) > 0), "the root quaternion is sign-continuous"
    positions, _ = kinematics.G1Kinematics().forward(arrays["joint_pos"])
    np.testing.assert_allclose(positions, arrays["body_pos_w"], atol=1e-5)
    np.testing.assert_allclose(
        arrays["body_lin_vel_w"],
        np.gradient(arrays["body_pos_w"].astype(np.float64), 0.02, axis=0, edge_order=2),
        atol=1e-4,
    )

    # a release catalog is compared: here it was built from the same trajectories, so every clip matches
    reference = _training_release(tmp_path, first / "omomo_suitcase", "omomo_suitcase")
    second = tmp_path / "second"
    args = ["rebuild", "--source", "omomo_suitcase", "--input", str(snapshot), "--release", str(reference)]
    cli.main([*args, "--output", str(second), "--format", "compact", "--workers", "2"])
    summary = json.loads((second / "rebuild.json").read_text())
    assert summary["catalog"] == {"match": 2} and summary["method"] == "robot-qpos"
    for line in (second / "rebuild.jsonl").read_text().splitlines():
        row = json.loads(line)
        assert row["compact_sha256"] == motion.sha256_file(second / row["path"])


def test_qpos_rebuild_reads_a_dataset_directory(tmp_path: Path) -> None:
    """The corpus' G1 retargets: manifest.json with the frame rate, motions/**.npz with only qpos."""
    dataset = tmp_path / "g1-omomo"
    (dataset / "motions").mkdir(parents=True)
    qpos_names = ["x", "y", "z", "qw", "qx", "qy", "qz", *motion.JOINT_NAMES]
    manifest = {"format_version": 2, "timestep": 1.0 / 30.0, "qpos_names": qpos_names}
    (dataset / "manifest.json").write_text(json.dumps(manifest))
    np.savez(dataset / "motions" / "walk-a.npz", qpos=_qpos(61, 0, 30.0).astype(np.float32))
    plain = tmp_path / "plain"
    plain.mkdir()
    np.savez(plain / "walk-a.npz", qpos=_qpos(61, 0, 30.0).astype(np.float32), fps=30.0)
    for name, root in (("dataset", dataset), ("plain", plain)):
        cli.main(["rebuild", "--source", "omomo_suitcase", "--input", str(root), "--output", str(tmp_path / name)])
    first = motion.load_npz(tmp_path / "dataset" / "omomo_suitcase" / "walk-a.npz")
    second = motion.load_npz(tmp_path / "plain" / "omomo_suitcase" / "walk-a.npz")
    assert all(np.array_equal(first[key], second[key]) for key in motion.DENSE_KEYS)
    (dataset / "manifest.json").write_text(json.dumps({**manifest, "timestep": 0.02}))
    with pytest.raises(SystemExit, match="50 Hz, but omomo_suitcase is a 30 Hz source"):
        cli.main(["rebuild", "--source", "omomo_suitcase", "--input", str(dataset), "--output", str(tmp_path / "x")])


def test_rebuild_inputs_follow_the_source_spec(tmp_path: Path) -> None:
    snapshot = tmp_path / "retargeted-amass"
    _retargeted_snapshot(snapshot, 50.0, {"KIT/3/walk_stageii__000000_000040.npz": 40})
    items = rebuild.qpos_inputs(load_sources()["amass"], snapshot)
    assert [item.clip_id for item in items] == ["amass--KIT__3__walk_stageii__000000_000040"]
    with pytest.raises(SystemExit, match="no retargeted .npz clips"):
        cli.main(["rebuild", "--source", "hiphi", "--input", str(snapshot), "--output", str(tmp_path / "h")])
    with pytest.raises(SystemExit, match="pass --groot-wbc"):
        cli.main(["rebuild", "--source", "bones", "--input", str(snapshot), "--output", str(tmp_path / "b")])
    with pytest.raises(SystemExit, match="Unknown source"):
        cli.main(["rebuild", "--source", "extra", "--input", str(snapshot), "--output", str(tmp_path / "x")])
    with pytest.raises(RuntimeError, match="differs from https://github.com/NVlabs/GR00T-WholeBodyControl"):
        rebuild.check_checkout(load_sources()["bones"], tmp_path)


def test_qpos_rebuild_keeps_the_robot_columns(tmp_path: Path) -> None:
    qpos = np.concatenate((_qpos(30, 3, 30.0), np.ones((30, 7))), axis=1)
    arrays = rebuild.qpos_training_arrays(
        qpos, source_fps=30.0, qpos_slice=36, model=kinematics.G1Kinematics(), name="o"
    )
    assert arrays["joint_pos"].shape == (50, motion.QPOS_DIMS)
    with pytest.raises(RuntimeError, match="qpos must be finite"):
        rebuild.qpos_training_arrays(qpos, source_fps=30.0, qpos_slice=0, model=kinematics.G1Kinematics(), name="x")


def test_groot_release_rebuild_packs_the_release_kinematics(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("torch")
    joblib = pytest.importorskip("joblib")
    checkout = tmp_path / "GR00T-WholeBodyControl"
    module = checkout / "gear_sonic" / "utils" / "motion_lib"
    module.mkdir(parents=True)
    for package in (checkout / "gear_sonic", checkout / "gear_sonic" / "utils", module):
        (package / "__init__.py").write_text("")
    # A stand-in for the release's FK: world positions/rotations are functions of the inputs we can check.
    (module / "torch_humanoid_batch.py").write_text(
        "import types, torch\n"
        f"NAMES = {list(motion.BODY_NAMES)!r}\n"
        "class Humanoid_Batch:\n"
        "    def __init__(self, cfg, device):\n"
        "        self.body_names = list(NAMES)\n"
        "        self.load_mesh()\n"
        "    def load_mesh(self):\n"
        "        raise RuntimeError('meshes must not be loaded')\n"
        "    def fk_batch(self, pose, trans, return_full, fps, target_fps, interpolate_data, use_parallel_fk):\n"
        "        b, t = pose.shape[:2]\n"
        "        xyzw = torch.zeros(b, t, 30, 4); xyzw[..., 3] = 1.0; xyzw[..., 2] = pose[..., 0] * 0.0 + 0.5\n"
        "        xyzw = xyzw / xyzw.norm(dim=-1, keepdim=True)\n"
        "        pos = trans[:, :, None, :] + torch.arange(30.0)[None, None, :, None] * 0.01\n"
        "        return types.SimpleNamespace(global_translation=pos, global_rotation=xyzw,\n"
        "            global_velocity=torch.zeros(b, t, 30, 3), global_angular_velocity=torch.zeros(b, t, 30, 3),\n"
        "            dof_pos=pose.sum(-1)[..., 1:], dof_vels=torch.zeros(b, t, 29))\n"
    )
    monkeypatch.setattr(rebuild, "check_checkout", lambda *_: None)
    frames = 12
    pose = np.zeros((frames, 30, 3), dtype=np.float32)
    pose[:, 1:, 1] = np.linspace(0, 0.3, frames)[:, None]
    translation = np.tile(np.array([[0.0, 0.0, 0.8]], dtype=np.float32), (frames, 1))
    pkl_dir = tmp_path / "robot_filtered" / "210531"
    pkl_dir.mkdir(parents=True)
    joblib.dump({"walk one": {"pose_aa": pose, "root_trans_offset": translation, "fps": 50}}, pkl_dir / "walk one.pkl")

    fk = rebuild.GrootReleaseForwardKinematics(load_sources()["bones"], checkout)
    arrays = fk.training_arrays(pkl_dir / "walk one.pkl", name="bones--walk_one")
    assert motion.validate_dense(arrays, name="walk") == frames
    np.testing.assert_allclose(arrays["joint_pos"][:, :3], translation)
    np.testing.assert_allclose(arrays["joint_pos"][:, 3:7], arrays["body_quat_w"][:, 0])
    np.testing.assert_allclose(arrays["body_quat_w"][0, 0], [1 / np.sqrt(1.25), 0, 0, 0.5 / np.sqrt(1.25)], atol=1e-6)
    np.testing.assert_allclose(arrays["joint_pos"][:, 7:], pose[:, 1:, 1])
    assert arrays["fps"].dtype == np.int64
    assert [item.clip_id for item in rebuild.groot_release_inputs(load_sources()["bones"], tmp_path)] == [
        "bones--walk_one"
    ]


def test_retargeted_hiphi_clips_are_hashed_and_compared(tmp_path: Path) -> None:
    clips = tmp_path / "retargeted"
    clips.mkdir()
    soma_clip = "Body_movement-kneel_0037"  # in hiphi_soma_clips.txt: a fallback-solver clip, not rebuilt
    removed_clip = "Gesture-wave_0003"
    for seed, name in enumerate(("Gesture-wave_0001", "Gesture-wave_0001__mirror", soma_clip, removed_clip)):
        arrays = rebuild.qpos_training_arrays(
            _qpos(40, seed, 50.0), source_fps=50.0, qpos_slice=0, model=kinematics.G1Kinematics(), name=name
        )
        np.savez_compressed(clips / f"{name}.npz", **arrays)
    (clips / "rejected").mkdir()
    np.savez_compressed(clips / "rejected" / "Gesture-wave_0002.npz", **arrays)
    reference = _training_release(tmp_path, clips, "hiphi")
    (clips / f"{soma_clip}.npz").unlink()
    (clips / f"{removed_clip}.npz").unlink()
    args = ["rebuild", "--source", "hiphi", "--input", str(clips), "--release", str(reference), "--format", "compact"]
    cli.main([*args, "--output", str(tmp_path / "first")])
    summary = json.loads((tmp_path / "first" / "rebuild.json").read_text())
    assert summary["catalog"] == {"match": 2} and summary["method"] == "holosoma-retargeting"
    assert summary["missing_inputs"] == [f"hiphi--{removed_clip}"] and summary["fallback_not_rebuilt_count"] == 1

    # One float32 ulp on a few entries (another CPU's rounding) is within tolerance; another clip is not.
    arrays = motion.load_npz(clips / "Gesture-wave_0001.npz")
    arrays["joint_pos"][::7, 9] = np.nextafter(arrays["joint_pos"][::7, 9], np.float32(np.inf))
    np.savez_compressed(clips / "Gesture-wave_0001.npz", **arrays)
    cli.main([*args, "--output", str(tmp_path / "second")])
    summary = json.loads((tmp_path / "second" / "rebuild.json").read_text())
    assert summary["catalog"] == {"match": 1, "within tolerance": 1}
    other = rebuild.qpos_training_arrays(
        _qpos(40, 9, 50.0), source_fps=50.0, qpos_slice=0, model=kinematics.G1Kinematics(), name="other"
    )
    np.savez_compressed(clips / "Gesture-wave_0001.npz", **other)
    with pytest.raises(SystemExit, match="1 rebuilt clips differ"):
        cli.main([*args, "--output", str(tmp_path / "third")])
    np.savez_compressed(clips / "Gesture-wave_0001.npz", fps=other["fps"], joint_pos=other["joint_pos"])
    with pytest.raises(RuntimeError, match="expected"):
        rebuild.rebuild(source="hiphi", input_dir=clips, output=tmp_path / "fourth")


def test_compare_reports_match_tolerance_and_differences() -> None:
    joint_pos = np.random.default_rng(0).normal(size=(100, motion.QPOS_DIMS)).astype(np.float32)
    signature = motion.joint_pos_signature(joint_pos)
    record = ClipRecord(
        clip_id="bones--a", source="bones", path="bones/a.npz", frames=100, fps=50, sha256="1" * 64, bytes=1,
        training_sha256="2" * 64, training_bytes=1, license="x", training_content_sha256="3" * 64,
        joint_pos_signature=signature,
    )  # fmt: skip
    row = {"frames": 100, "training_content_sha256": "3" * 64, "compact_sha256": "1" * 64}
    assert rebuild.compare({**row, "joint_pos_signature": signature}, record, "compact") == "match"
    rounded = joint_pos + np.float32(2e-7) * np.sign(joint_pos)
    near = {**row, "training_content_sha256": "4" * 64, "joint_pos_signature": motion.joint_pos_signature(rounded)}
    assert rebuild.compare(near, record, "compact") == "within tolerance"
    shifted = {**near, "joint_pos_signature": motion.joint_pos_signature(np.roll(joint_pos, 1, axis=0))}
    assert rebuild.compare(shifted, record, "compact") == "differs: joint_pos_signature"
    assert rebuild.compare({**near, "frames": 99}, record, "compact") == "differs: frames"


def test_hashes_only_release_has_no_clip_files(tmp_path: Path) -> None:
    snapshot = tmp_path / "retargeted-omomo"
    _retargeted_snapshot(snapshot, 30.0, {"walk-a.npz": 31})
    cli.main(["rebuild", "--source", "omomo_suitcase", "--input", str(snapshot), "--output", str(tmp_path / "clips")])
    reference = _training_release(tmp_path, tmp_path / "clips" / "omomo_suitcase", "omomo_suitcase")
    assert not list(reference.glob("*/*.npz"))
    assert json.loads((reference / "release.json").read_text())["clip_files"] is False
    cli.main(["verify", str(reference)])
    with pytest.raises(SystemExit, match="carries hashes only"):
        cli.main(["expand", str(reference), str(tmp_path / "motions")])
    record = read_catalog(reference / "catalog.jsonl")[0]
    assert record.training_content_sha256 and record.joint_pos_signature and len(record.joint_pos_signature) == 4


def test_rebuild_specs_pin_every_rebuildable_source() -> None:
    sources = load_sources()
    for source in sources.values():
        if source.rebuild.method in ("groot-wbc-release", "holosoma-retargeting"):
            assert source.rebuild.revision and source.rebuild.repository.startswith("https://")
    assert sources["bones"].rebuild.mjcf in sources["bones"].rebuild.files
    assert sources["hiphi"].rebuild.method == "holosoma-retargeting"
    soma_clips = read_clip_list(SOURCES_PATH.parent / sources["hiphi"].rebuild.fallback_clips)
    assert len(soma_clips) == 1029 and soma_clips == sorted(soma_clips)
    assert all(clip_id.startswith("hiphi--") for clip_id in soma_clips)
    assert {sources[label].rebuild.method for label in ("amass", "amass_hard", "hundredstyle", "omomo_suitcase")} == {
        "robot-qpos"
    }
    assert sources["omomo_suitcase"].rebuild.qpos_slice == 36 and sources["amass"].rebuild.names == "relpath"


def test_listed_differences_do_not_fail_the_rebuild(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model = kinematics.G1Kinematics()

    def write_clip(path: Path, seed: int) -> None:
        qpos = _qpos(60, seed, 50.0)
        arrays = rebuild.qpos_training_arrays(qpos, source_fps=50.0, qpos_slice=0, model=model, name="x")
        motion.write_atomic(path, motion.npz_bytes({key: arrays[key] for key in motion.DENSE_KEYS}))

    clips = tmp_path / "hiphi_g1"
    clips.mkdir()
    write_clip(clips / "walk-a.npz", 0)
    write_clip(clips / "kneel-b.npz", 1)
    reference = _training_release(tmp_path, clips, "hiphi")
    write_clip(clips / "kneel-b.npz", 7)  # a different solution of the same package
    args = ["rebuild", "--source", "hiphi", "--input", str(clips), "--release", str(reference)]
    with pytest.raises(SystemExit, match="1 rebuilt clips differ"):
        cli.main([*args, "--output", str(tmp_path / "strict")])
    table = tmp_path / "known.tsv"
    table.write_text("# clip_id\tmax_joint_rad\nhiphi--kneel-b.npz\t0.5\n")
    spec = load_sources()["hiphi"]
    listed = dataclasses.replace(spec, rebuild=dataclasses.replace(spec.rebuild, known_differences=str(table)))
    monkeypatch.setattr(rebuild, "load_sources", lambda: {**load_sources(), "hiphi": listed})
    cli.main([*args, "--output", str(tmp_path / "listed")])
    summary = json.loads((tmp_path / "listed" / "rebuild.json").read_text())
    assert summary["catalog"] == {"listed difference": 1, "match": 1} and summary["mismatched"] == []


def test_the_known_hiphi_differences_are_corpus_gmr_clips() -> None:
    spec = load_sources()["hiphi"].rebuild
    listed = set(read_clip_list(SOURCES_PATH.parent / spec.known_differences))
    soma = set(read_clip_list(SOURCES_PATH.parent / spec.fallback_clips))
    assert soma and all(clip_id.startswith("hiphi--") for clip_id in soma)
    assert listed and all(clip_id.startswith("hiphi--") for clip_id in listed) and not listed & soma
    rejected = set(read_clip_list(SOURCES_PATH.parent / spec.known_rejections))
    assert rejected and all(clip_id.startswith("hiphi--") for clip_id in rejected)
    assert not rejected & soma and not rejected & listed
