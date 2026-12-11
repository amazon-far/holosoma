from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter1d

import holosoma_tracker.data
from holosoma_tracker.data import cli, kinematics, motion, release
from holosoma_tracker.data.corpus import load_sources, read_catalog

DATA_DIR = Path(holosoma_tracker.data.__file__).resolve().parent


@pytest.fixture(scope="module")
def g1() -> kinematics.G1Kinematics:
    return kinematics.G1Kinematics()


def _quat_from_yaw_pitch(yaw: motion.Array, pitch: motion.Array) -> motion.Array:
    qz = np.stack((np.cos(yaw / 2), np.zeros_like(yaw), np.zeros_like(yaw), np.sin(yaw / 2)), axis=-1)
    qy = np.stack((np.cos(pitch / 2), np.zeros_like(pitch), np.sin(pitch / 2), np.zeros_like(pitch)), axis=-1)
    return kinematics.quaternion_multiply(qz, qy)


def _largest_component_positive(quaternions: motion.Array) -> motion.Array:
    index = np.argmax(np.abs(quaternions), axis=-1)[..., None]
    return np.where(np.take_along_axis(quaternions, index, axis=-1) < 0, -quaternions, quaternions)


def _training_clip(
    g1: kinematics.G1Kinematics, frames: int, seed: int, *, largest_positive: bool = False
) -> dict[str, motion.Array]:
    """A training-format clip: FK body poses, arbitrary stored velocities, optionally re-signed quaternions."""
    rng = np.random.default_rng(seed)
    time = np.arange(frames) / motion.FPS
    qpos = np.zeros((frames, motion.QPOS_DIMS))
    qpos[:, :3] = np.array([0.3, -0.2, 0.78]) + 0.05 * np.sin(time[:, None] * np.array([1.0, 2.0, 3.0]))
    qpos[:, 3:7] = _quat_from_yaw_pitch(rng.uniform(-np.pi, np.pi) + 2.5 * time, 0.1 * np.sin(time))
    phases = rng.uniform(0, 2 * np.pi, len(motion.JOINT_NAMES))
    qpos[:, 7:] = 0.25 * np.sin(2 * np.pi * 0.7 * time[:, None] + phases)
    joint_pos = qpos.astype(np.float32)
    positions, quaternions = g1.forward(joint_pos)
    if largest_positive:
        quaternions = _largest_component_positive(quaternions)
    arrays = kinematics.dense_arrays(joint_pos, positions, quaternions)
    for key in ("joint_vel", "body_lin_vel_w", "body_ang_vel_w"):
        arrays[key] = rng.normal(size=arrays[key].shape).astype(np.float32)
    arrays["fps"] = np.asarray(motion.FPS, dtype=np.int64)
    return arrays


def _corpus(tmp_path: Path, g1: kinematics.G1Kinematics) -> tuple[Path, Path, list[str]]:
    """Training catalog, checksum manifest and per-source directories for three synthetic sources."""
    clips = {
        "bones": [("walk_forward_001__A001", True), ("walk_forward_001__A001_M", True), ("jump_up_002__A007", True)],
        "hiphi": [("Adjusting-adjust_0001", False), ("Adjusting-adjust_0001__mirror", False)],
        "hundredstyle": [("Aeroplane_FW__000000_000300", False), ("Aeroplane_FW__000300_000600", False)],
    }
    rows: list[str] = []
    manifest: list[str] = []
    for seed, (source, names) in enumerate(clips.items()):
        for index, (name, largest) in enumerate(names):
            path = tmp_path / "training" / source / f"{name}.npz"
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(path, **_training_clip(g1, 60 + 7 * index, 10 * seed + index, largest_positive=largest))
            rows.append(f"{source}--{name}.npz")
            manifest.append(f"{motion.sha256_file(path)}\t{path.stat().st_size}\t{name}.npz")
    catalog = tmp_path / "catalog.txt"
    catalog.write_text("".join(f"{row}\n" for row in sorted(rows)))
    artifacts = tmp_path / "motions.sha256.tsv"
    artifacts.write_text("".join(f"{line}\n" for line in sorted(manifest, key=lambda line: line.split("\t")[2])))
    return catalog, artifacts, sorted(rows)


def _build_args(tmp_path: Path, catalog: Path, artifacts: Path, output: Path, *extra: str) -> list[str]:
    args = ["build", "--catalog", str(catalog), "--artifacts", str(artifacts), "--output", str(output)]
    for source in ("bones", "hiphi", "hundredstyle"):
        args += ["--source-dir", f"{source}={tmp_path / 'training' / source}"]
    return [*args, *extra]


def test_the_corpus_joint_list_is_the_core_g1_dof_list() -> None:
    from holosoma.config_values.robot import g1_29dof

    assert tuple(g1_29dof.dof_names) == motion.JOINT_NAMES


def test_kinematics_root_and_fingerprint(g1: kinematics.G1Kinematics) -> None:
    qpos = np.zeros((3, motion.QPOS_DIMS))
    qpos[:, :3] = [[0.0, 0.0, 0.8], [1.0, 2.0, 0.7], [-3.0, 0.5, 0.75]]
    qpos[:, 3:7] = _quat_from_yaw_pitch(np.array([0.0, 1.0, -2.0]), np.array([0.0, 0.2, -0.1]))
    positions, quaternions = g1.forward(qpos)
    np.testing.assert_allclose(positions[:, 0], qpos[:, :3], atol=1e-12)
    np.testing.assert_allclose(quaternions[:, 0], qpos[:, 3:7], atol=1e-12)
    assert re.fullmatch(r"[0-9a-f]{64}", g1.fingerprint)
    assert kinematics.G1Kinematics().fingerprint == g1.fingerprint


def test_velocity_convention_matches_its_reference_definitions() -> None:
    rng = np.random.default_rng(0)
    positions = rng.normal(size=(40, 2, 3))
    expected = gaussian_filter1d(np.gradient(positions, 1 / motion.FPS, axis=0), 2.0, axis=0, mode="nearest")
    np.testing.assert_allclose(kinematics.linear_velocity(positions, motion.FPS), expected, atol=1e-9)

    joints = rng.normal(size=(10, 3))
    velocity = kinematics.joint_velocity(joints, motion.FPS)
    np.testing.assert_allclose(velocity[:-1], np.diff(joints, axis=0) * motion.FPS)
    np.testing.assert_allclose(
        velocity[-1], velocity[-3], err_msg="the last frame repeats the second-to-last difference"
    )

    rate = 1.5
    yaw = rate * np.arange(60) / motion.FPS
    quaternions = _quat_from_yaw_pitch(yaw, np.zeros_like(yaw))[:, None]
    angular = kinematics.angular_velocity(quaternions, motion.FPS)
    np.testing.assert_allclose(angular[:-9, 0], [[0.0, 0.0, rate]] * 51, atol=1e-9)
    flipped = quaternions.copy()
    flipped[30:] *= -1.0
    difference = kinematics.angular_velocity(flipped, motion.FPS) - angular
    # a sign change between two frames reverses that frame's velocity (-rate instead of rate) before filtering
    np.testing.assert_allclose(difference[:, 0, 2].sum(), -2.0 * rate, atol=1e-9)


def test_compact_round_trip_reproduces_the_training_view(g1: kinematics.G1Kinematics) -> None:
    for largest_positive in (False, True):
        original = _training_clip(g1, 120, 3, largest_positive=largest_positive)
        compact, position_error, rotation_error = release.compact_from_training(original, g1)
        assert position_error < 1e-6 and rotation_error < 1e-6
        assert motion.validate_compact(compact, name="clip") == 120
        expanded = kinematics.expand(compact, g1)
        assert motion.validate_dense(expanded, name="clip") == 120
        assert expanded["joint_pos"].tobytes() == original["joint_pos"].tobytes()
        np.testing.assert_allclose(expanded["body_pos_w"], original["body_pos_w"], atol=1e-6)
        np.testing.assert_allclose(expanded["body_quat_w"], original["body_quat_w"], atol=1e-6)
        reference = kinematics.dense_arrays(original["joint_pos"], original["body_pos_w"], original["body_quat_w"])
        for key in ("joint_vel", "body_lin_vel_w", "body_ang_vel_w"):
            np.testing.assert_allclose(expanded[key], reference[key], atol=1e-3)
    flips = motion.unpack_flips(compact["body_quat_flip"])
    assert flips.any() and not flips.all()


def test_motion_loader_sees_the_same_clip(tmp_path: Path, g1: kinematics.G1Kinematics) -> None:
    pytest.importorskip("torch")
    from holosoma_tracker.command.loader import TrackerMotionLoader as MotionLoader

    original = _training_clip(g1, 90, 5, largest_positive=True)
    compact, _, _ = release.compact_from_training(original, g1)
    paths = {"original": tmp_path / "original.npz", "expanded": tmp_path / "expanded.npz"}
    np.savez(paths["original"], **original)
    motion.write_npz(paths["expanded"], kinematics.expand(compact, g1))
    for recompute in (False, True):
        loaded = {
            label: MotionLoader(
                str(path),
                list(motion.BODY_NAMES),
                list(motion.JOINT_NAMES),
                recompute_velocities_from_positions=recompute,
            )
            for label, path in paths.items()
        }
        for field in ("joint_pos", "body_pos_w", "body_quat_w"):
            np.testing.assert_allclose(
                getattr(loaded["expanded"], field).numpy(), getattr(loaded["original"], field).numpy(), atol=1e-6
            )
        if recompute:
            for field in ("joint_vel", "body_lin_vel_w", "body_ang_vel_w"):
                np.testing.assert_allclose(
                    getattr(loaded["expanded"], field).numpy(), getattr(loaded["original"], field).numpy(), atol=1e-3
                )


def test_build_verify_expand_round_trip(tmp_path: Path, g1: kinematics.G1Kinematics) -> None:
    catalog, artifacts, rows = _corpus(tmp_path, g1)
    output = tmp_path / "release"
    cli.main(_build_args(tmp_path, catalog, artifacts, output))
    summary = json.loads((output / "release.json").read_text())
    records = read_catalog(output / "catalog.jsonl")
    assert [f"{record.clip_id}.npz" for record in records] == rows
    assert summary["format"] == "compact" and summary["clips"] == len(rows)
    assert (
        summary["sources"]["bones"]["clips"] == 3 and summary["sources"]["bones"]["license"] == "LicenseRef-BONES-SEED"
    )
    assert summary["kinematics"]["fingerprint"] == g1.fingerprint
    assert sorted(json.loads((output / "sources.json").read_text())["sources"]) == ["bones", "hiphi", "hundredstyle"]
    assert (output / "DATASET_CARD.md").is_file() and not (output / release.PARTIAL_NAME).exists()
    for record in records:
        source_file = tmp_path / "training" / record.source / Path(record.path).name
        assert record.training_sha256 == motion.sha256_file(source_file)
        assert record.sha256 == motion.sha256_file(output / record.path)
        assert record.max_position_error_m is not None and record.max_position_error_m < 1e-6
    cli.main(["verify", str(output)])

    expanded = tmp_path / "motions"
    cli.main(["expand", str(output), str(expanded), "--workers", "2"])
    assert sorted(path.name for path in expanded.glob("*.npz")) == rows
    for record in records:
        original = motion.load_npz(tmp_path / "training" / record.source / Path(record.path).name)
        dense = motion.load_npz(expanded / f"{record.clip_id}.npz")
        assert motion.validate_dense(dense, name=record.clip_id) == record.frames
        np.testing.assert_allclose(dense["body_pos_w"], original["body_pos_w"], atol=1e-6)
        np.testing.assert_allclose(dense["body_quat_w"], original["body_quat_w"], atol=1e-6)

    rebuilt = tmp_path / "rebuilt"
    cli.main(_build_args(tmp_path, catalog, artifacts, rebuilt, "--workers", "2"))
    assert (rebuilt / "catalog.jsonl").read_bytes() == (output / "catalog.jsonl").read_bytes()


def test_build_requires_matching_checksums(tmp_path: Path, g1: kinematics.G1Kinematics) -> None:
    catalog, artifacts, _ = _corpus(tmp_path, g1)
    cli.main(_build_args(tmp_path, catalog, artifacts, tmp_path / "a", "--hashes-only"))

    tampered = tmp_path / "training" / "hiphi" / "Adjusting-adjust_0001.npz"
    arrays = motion.load_npz(tampered)
    arrays["joint_pos"][0, 7] += 1e-3
    np.savez_compressed(tampered, **arrays)
    with pytest.raises(SystemExit, match="does not match the training checksum manifest"):
        cli.main(_build_args(tmp_path, catalog, artifacts, tmp_path / "b"))


def test_build_rejects_clips_whose_bodies_are_not_their_kinematics(tmp_path: Path, g1: kinematics.G1Kinematics) -> None:
    catalog, artifacts, _ = _corpus(tmp_path, g1)
    path = tmp_path / "training" / "bones" / "jump_up_002__A007.npz"
    arrays = motion.load_npz(path)
    arrays["body_pos_w"][10, 20] += 0.01
    np.savez_compressed(path, **arrays)
    lines = [
        f"{motion.sha256_file(path)}\t{path.stat().st_size}\t{path.name}" if line.endswith(f"\t{path.name}") else line
        for line in artifacts.read_text().splitlines()
    ]
    artifacts.write_text("".join(f"{line}\n" for line in lines))
    with pytest.raises(SystemExit, match="forward kinematics differs"):
        cli.main(_build_args(tmp_path, catalog, artifacts, tmp_path / "release"))
    cli.main(_build_args(tmp_path, catalog, artifacts, tmp_path / "dense", "--format", "dense"))


def test_dense_build_keeps_training_files_and_strips_extra_keys(tmp_path: Path, g1: kinematics.G1Kinematics) -> None:
    catalog, artifacts, _ = _corpus(tmp_path, g1)
    path = tmp_path / "training" / "hundredstyle" / "Aeroplane_FW__000000_000300.npz"
    arrays = motion.load_npz(path)
    np.savez_compressed(path, **arrays, source_path=np.asarray("/private/location/clip.npz"))
    lines = [
        f"{motion.sha256_file(path)}\t{path.stat().st_size}\t{path.name}" if line.endswith(f"\t{path.name}") else line
        for line in artifacts.read_text().splitlines()
    ]
    artifacts.write_text("".join(f"{line}\n" for line in lines))
    output = tmp_path / "release"
    cli.main(_build_args(tmp_path, catalog, artifacts, output, "--format", "dense"))
    for record in read_catalog(output / "catalog.jsonl"):
        released = motion.load_npz(output / record.path)
        assert sorted(released) == sorted(motion.DENSE_KEYS)
        assert (record.sha256 == record.training_sha256) == (Path(record.path).name != path.name)
    cli.main(["verify", str(output)])
    with pytest.raises(SystemExit, match="already Holosoma motions"):
        cli.main(["expand", str(output), str(tmp_path / "motions")])


def test_verify_reports_tampered_missing_and_unlisted_files(tmp_path: Path, g1: kinematics.G1Kinematics) -> None:
    catalog, artifacts, _ = _corpus(tmp_path, g1)
    output = tmp_path / "release"
    cli.main(_build_args(tmp_path, catalog, artifacts, output))
    records = read_catalog(output / "catalog.jsonl")
    (output / records[0].path).unlink()
    tampered = output / records[1].path
    corrupted = bytearray(tampered.read_bytes())
    corrupted[len(corrupted) // 2] ^= 0xFF
    tampered.write_bytes(bytes(corrupted))
    (output / "bones" / "stray.npz").write_bytes(b"")
    with pytest.raises(SystemExit) as raised:
        cli.main(["verify", str(output)])
    message = str(raised.value)
    assert "3 problems" in message
    assert "missing" in message and "size or sha256" in message and "stray.npz" in message


def test_resume_reuses_finished_clips(tmp_path: Path, g1: kinematics.G1Kinematics) -> None:
    catalog, artifacts, rows = _corpus(tmp_path, g1)
    output = tmp_path / "release"
    first = tmp_path / "first.txt"
    first.write_text("".join(f"{row}\n" for row in rows[:3]))
    cli.main(_build_args(tmp_path, catalog, artifacts, output, "--only", str(first)))
    finished = {path: path.stat().st_mtime_ns for path in output.glob("*/*.npz")}
    (output / "catalog.jsonl").rename(output / release.PARTIAL_NAME)
    (output / "release.json").unlink()
    with pytest.raises(SystemExit, match="not empty"):
        cli.main(_build_args(tmp_path, catalog, artifacts, output))
    cli.main(_build_args(tmp_path, catalog, artifacts, output, "--resume"))
    assert len(read_catalog(output / "catalog.jsonl")) == len(rows)
    assert all(path.stat().st_mtime_ns == mtime for path, mtime in finished.items())
    cli.main(["verify", str(output)])


def test_npz_writer_is_deterministic(tmp_path: Path) -> None:
    arrays = {"a": np.arange(10, dtype=np.float32), "names": np.asarray(["x", "y"])}
    motion.write_npz(tmp_path / "one.npz", arrays)
    motion.write_npz(tmp_path / "two.npz", arrays)
    assert (tmp_path / "one.npz").read_bytes() == (tmp_path / "two.npz").read_bytes()
    loaded = motion.load_npz(tmp_path / "one.npz")
    assert loaded["names"].tolist() == ["x", "y"]


def test_sources_table_covers_the_corpus_with_attribution() -> None:
    sources = load_sources()
    assert sorted(sources) == ["amass", "amass_hard", "bones", "hiphi", "hundredstyle", "omomo_suitcase"]
    for source in sources.values():
        if source.rebuild.method != "unavailable":
            assert source.attribution and source.license and source.license_url.startswith("https://")
    assert "Motion Data by Bones Studio" in sources["bones"].attribution
    card = (DATA_DIR / "DATASET_CARD.md").read_text()
    for source in sources.values():
        assert source.title in card


FILES = sorted(path for path in DATA_DIR.rglob("*") if path.is_file() and "__pycache__" not in path.parts)
# Object-store URIs, experiment-tracker references, internal run codes and absolute local paths.
FORBIDDEN = re.compile(r"s3://|wandb|\bD\d{2,3}\b|\bGE\d{2}\b|/home/|/Users/")


@pytest.mark.parametrize("path", FILES, ids=[str(path.relative_to(DATA_DIR)) for path in FILES])
def test_data_files_carry_no_internal_references(path: Path) -> None:
    assert not FORBIDDEN.findall(path.read_text(encoding="utf-8")), path


def test_card_checksums_match_the_packaged_tables() -> None:
    card = (DATA_DIR / "DATASET_CARD.md").read_text()
    digest = hashlib.sha256((DATA_DIR / "sources.json").read_bytes()).hexdigest()
    assert digest in card, "update the sources.json checksum in DATASET_CARD.md"
