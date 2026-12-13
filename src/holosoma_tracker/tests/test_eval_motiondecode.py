"""MotionDecode kit: pins, scorer, fetcher helpers, policy bundles and the harness edits (no simulator)."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import types
from pathlib import Path
from typing import Any

import pytest
import yaml

import holosoma_tracker
from holosoma_tracker import fetch_checkpoints
from holosoma_tracker.eval.motiondecode import apply_harness_edits, fetch, score, stage_policies

PACKAGE_DIR = Path(holosoma_tracker.__file__).resolve().parent
KIT = PACKAGE_DIR / "eval" / "motiondecode"
CONTRACT_FIXTURE = Path(__file__).resolve().parent / "fixtures" / "holosoma_local_actor_contract.json"
README = PACKAGE_DIR / "eval" / "README.md"
SHA256 = re.compile(r"[0-9a-f]{64}")
SPLIT_SIZES = {"locomotion": 80, "manipulation": 48, "ground": 60, "dance": 40}


def _json(name: str) -> dict[str, Any]:
    return json.loads((KIT / name).read_text(encoding="utf-8"))


def test_suites_pin_228_unique_hashed_clips() -> None:
    suites = fetch.load_suites()
    assert {name: split["count"] for name, split in suites["splits"].items()} == SPLIT_SIZES
    paths = [clip["path"] for split in suites["splits"].values() for clip in split["clips"]]
    assert len(paths) == len(set(paths)) == 228
    for name, split in suites["splits"].items():
        assert len(split["clips"]) == split["count"]
        assert all(clip["path"].startswith(f"motions/{name}/") for clip in split["clips"])
        assert all(SHA256.fullmatch(clip["sha256"]) for clip in split["clips"])
        assert SHA256.fullmatch(split["motion_list_sha256"])
        assert re.fullmatch(r"[0-9a-f]{40}", split["revision"])
        assert re.fullmatch(r"[\w.-]+/[\w.-]+", split["repository"])
        pins = fetch.split_pins(split)
        assert len(pins) == split["count"] + 1 and pins[fetch.MOTION_LIST] == split["motion_list_sha256"]


def test_suites_pin_the_harness_edits_and_the_plant() -> None:
    harness = fetch.load_suites()["harness"]
    assert hashlib.sha256((KIT / harness["edits"]).read_bytes()).hexdigest() == harness["edits_sha256"]
    assert (PACKAGE_DIR.parent / harness["plant_yaml"]["from"]).is_file()


def _write_csv(path: Path, label: str, values: list[tuple[float, float, float, bool]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "path",
        "local_body_tracking_error",
        "wrist_tracking_error",
        "root_final_error_norm",
        "terminated",
        "local_body_orientation_error",
        "wrist_orientation_error",
        "normalized_tracking_return",
        "progress",
    ]
    exists = path.is_file()
    with path.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        if not exists:
            writer.writeheader()
        for i, (body, wrist, root, terminated) in enumerate(values):
            writer.writerow(
                {
                    "path": f"out/{path.parent.name}/trajectories/{label}/seed_0/{i:02d}_clip.npz",
                    "local_body_tracking_error": body,
                    "wrist_tracking_error": wrist,
                    "root_final_error_norm": root,
                    "terminated": terminated,
                    "local_body_orientation_error": 0.1,
                    "wrist_orientation_error": 0.2,
                    "normalized_tracking_return": 1.5,
                    "progress": 0.5 if terminated else 1.0,
                }
            )


def test_scorer_takes_clip_means_and_clip_weighted_md168(tmp_path: Path) -> None:
    _write_csv(tmp_path / "md_locomotion" / score.CSV_NAME, "a", [(0.02, 0.03, 0.5, False), (0.04, 0.05, 1.5, True)])
    _write_csv(tmp_path / "md_manipulation" / score.CSV_NAME, "a", [(0.03, 0.03, 0.0, False)])
    _write_csv(tmp_path / "md_dance" / score.CSV_NAME, "a", [(0.06, 0.06, 0.0, False)] * 3)
    _write_csv(tmp_path / "md_dance" / score.CSV_NAME, "b", [(0.01, 0.01, 0.0, False)])
    result = score.board(tmp_path)
    assert set(result) == {"a", "b"}
    loco = result["a"]["suites"]["md_locomotion"]
    assert loco["n"] == 2
    assert math.isclose(loco["body_mm"], 30.0)
    assert math.isclose(loco["wrist_mm"], 40.0)
    assert math.isclose(loco["root_m"], 1.0)
    assert math.isclose(loco["succ_pct"], 50.0)
    pooled = result["a"]["md168"]
    assert pooled["n"] == 6
    assert math.isclose(pooled["body_mm"], (20 + 40 + 30 + 3 * 60) / 6)
    assert math.isclose(pooled["succ_pct"], 100 * 5 / 6)
    assert result["b"]["md168"] is None  # Locomotion and Manipulation missing


def test_scorer_verdicts() -> None:
    spec = {
        "table_precision": {"body_mm": 0.005, "wrist_mm": 0.005, "root_m": 0.0005, "succ_pct": 0.05},
        "exact_rel_tol": 1e-9,
    }
    want = {"suites": {"md_dance": {"n": 40, "body_mm": 41.65, "wrist_mm": 49.49, "succ_pct": 97.5}}}

    def measured(body: float, n: int = 40) -> dict[str, Any]:
        return {"suites": {"md_dance": {"n": n, "body_mm": body, "wrist_mm": 49.49, "succ_pct": 97.5}}}

    assert score.compare(measured(41.65), want, spec)[0] == "exact"
    assert score.compare(measured(41.653), want, spec)[0] == "table"
    assert score.compare(measured(41.70), want, spec)[0] == "differs"
    assert score.compare(measured(41.65, n=39), want, spec)[0] == "incomplete"


def test_policy_label_reads_the_trajectory_path() -> None:
    assert score.policy_label("/x/md_dance/trajectories/holosoma_local/seed_0/a.npz") == "holosoma_local"
    with pytest.raises(ValueError, match="trajectory"):
        score.policy_label("/x/md_dance/a.npz")


def test_expected_rows_are_consistent() -> None:
    expected = _json("expected.json")
    for label, row in expected["rows"].items():
        suites = row["suites"]
        assert {name: suites[f"md_{name}"]["n"] for name in SPLIT_SIZES} == SPLIT_SIZES, label
        assert "root_m" in suites["md_locomotion"]
        for name, cell in suites.items():
            clips = cell["succ_pct"] * cell["n"] / 100
            assert math.isclose(clips, round(clips), abs_tol=1e-6), (label, name)
    pins = expected["controls"]["sonic_release_md_body_mm"]
    for name, value in pins.items():
        assert value == expected["rows"]["sonic_release"]["suites"][name]["body_mm"]


# The README's MotionDecode table: the (split, key) of each column after the label and the model name.
README_COLUMNS = [
    (split, key) for split in score.SPLITS for key in score.CELLS if key != "root_m" or split == "md_locomotion"
]


def readme_table(heading: str) -> dict[str, list[str]]:
    """``{label: cells after the model name}`` of the kit README's table under ``heading``."""
    section = README.read_text(encoding="utf-8").split(f"\n{heading}\n", 1)[1].split("\n#", 1)[0]
    rows = [line.strip("|").split("|") for line in section.splitlines() if line.startswith("| `")]
    return {cells[0].strip().strip("`"): [cell.strip() for cell in cells[2:]] for cells in rows}


def printed(text: str, value: float) -> bool:
    """Whether ``text`` is ``value`` rounded to the decimals ``text`` shows."""
    return abs(float(text) - value) <= 0.5 * 10.0 ** -len(text.partition(".")[2]) + 1e-9


def test_readme_table_prints_the_expected_rows() -> None:
    expected = _json("expected.json")["rows"]
    table = readme_table("### MotionDecode (MD-only failure rule)")
    assert set(table) == set(expected)
    for label, cells in table.items():
        row = expected[label]
        values = [row["suites"][split][key] for split, key in README_COLUMNS]
        assert len(cells) == len(values), label
        assert all(printed(text, value) for text, value in zip(cells, values, strict=True)), label


def test_fetch_verifies_clips_and_pins_the_reference_model(tmp_path: Path) -> None:
    (tmp_path / "motions").mkdir()
    clips = []
    for name in ("a.npz", "b.npz"):
        data = name.encode()
        (tmp_path / "motions" / name).write_bytes(data)
        clips.append({"path": f"motions/{name}", "sha256": hashlib.sha256(data).hexdigest()})
    assert fetch.verify_clips(tmp_path, clips, [c["path"] for c in clips]) == 2
    with pytest.raises(ValueError, match="differs from the pinned list"):
        fetch.verify_clips(tmp_path, clips, [clips[1]["path"], clips[0]["path"]])
    (tmp_path / "motions" / "b.npz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="sha256"):
        fetch.verify_clips(tmp_path, clips, [c["path"] for c in clips])

    reference = fetch.load_suites()["reference_fk"]
    (tmp_path / "manifest.json").write_text(json.dumps({"mjcf": reference["published"]}), encoding="utf-8")
    fetch.pin_reference_fk(tmp_path, reference)
    assert json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))["mjcf"] == reference["pinned"]
    (tmp_path / "manifest.json").write_text(json.dumps({"mjcf": "other.xml"}), encoding="utf-8")
    with pytest.raises(ValueError, match="FK model"):
        fetch.pin_reference_fk(tmp_path, reference)


def test_fetch_installs_a_verified_download(tmp_path: Path) -> None:
    data, target = tmp_path / "data" / "split", tmp_path / "harness" / "split"
    (data / "motions").mkdir(parents=True)
    (data / ".cache").mkdir()
    (data / ".cache" / "lock").write_text("x", encoding="utf-8")
    (data / "motions" / "a.npz").write_bytes(b"a")
    (data / "manifest.json").write_text("{}", encoding="utf-8")
    fetch.install_tree(data, target)
    assert (target / "motions" / "a.npz").read_bytes() == b"a"
    assert (target / "manifest.json").read_text(encoding="utf-8") == "{}"
    assert not (target / ".cache").exists()
    (target / "manifest.json").write_text("rewritten", encoding="utf-8")
    assert (data / "manifest.json").read_text(encoding="utf-8") == "{}"


def test_download_checks_the_pinned_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    files = {"motion-list.txt": b"motions/a b.npz\n", "motions/a b.npz": b"clip", "manifest.json": b"{}"}
    pins = {name: hashlib.sha256(files[name]).hexdigest() for name in ("motion-list.txt", "motions/a b.npz")}
    calls: list[tuple[str, dict[str, Any]]] = []

    def snapshot_download(repo_id: str, **kwargs: Any) -> str:
        calls.append((repo_id, kwargs))
        for name, data in files.items():
            (kwargs["local_dir"] / name).parent.mkdir(parents=True, exist_ok=True)
            (kwargs["local_dir"] / name).write_bytes(data)
        return str(kwargs["local_dir"])

    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(snapshot_download=snapshot_download))
    fetch.download_split("org/split", "rev", tmp_path, pins)
    assert calls == [
        (
            "org/split",
            {"repo_type": "dataset", "revision": "rev", "local_dir": tmp_path, "ignore_patterns": [".gitattributes"]},
        )
    ]
    files["motions/a b.npz"] = b"changed"
    with pytest.raises(ValueError, match="sha256 differs"):
        fetch.download_split("org/split", "rev", tmp_path, pins)
    files["motions/a b.npz"] = b"clip"
    with pytest.raises(ValueError, match="is missing"):
        fetch.download_split("org/split", "rev", tmp_path, {**pins, "motions/b.npz": "0" * 64})


def test_holosoma_local_bundle_matches_the_release_contract() -> None:
    policy = yaml.safe_load((KIT / "policies" / "holosoma_local" / "policy.yaml").read_text(encoding="utf-8"))
    metadata = json.loads(CONTRACT_FIXTURE.read_text(encoding="utf-8"))["metadata"]
    names = json.loads(metadata["dof_names"])
    term = policy["observation"]["obs"]["g1_flat"]
    assert term["_target_"] == "holosoma.holosoma_local_obs"
    assert term["history_steps"] == list(range(9))
    assert term["future_steps"] == policy["motion"]["future_steps"] == [0, 2, 4, 6, 8]
    assert policy["observation"]["time_step"]["ts"]["_target_"] == "holosoma.holosoma_time_step"
    assert policy["policy_joint_names"] == names
    assert policy["action_scale"] == json.loads(metadata["action_scale"])
    for key, meta_key in (("joint_kp", "kp"), ("joint_kd", "kd")):
        values = dict(zip(names, json.loads(metadata[meta_key]), strict=True))
        for pattern, value in policy[key].items():
            matched = [name for name in names if re.fullmatch(pattern, name)]
            assert matched, pattern
            assert all(values[name] == value for name in matched), (key, pattern)
    assert "motion_path" not in policy["motion"]


def test_every_staged_checkpoint_has_a_bundle_and_an_expected_row() -> None:
    for name in stage_policies.RELEASED:
        assert (KIT / "policies" / stage_policies.SHARED_POLICY.get(name, name) / "policy.yaml").is_file(), name
    assert set(stage_policies.RELEASED) <= set(_json("expected.json")["rows"])


def test_released_sha256_are_the_fetch_checksums() -> None:
    public = fetch_checkpoints.read_sums()
    for name, sha256 in stage_policies.RELEASED.items():
        assert public.get(f"{name}.onnx", sha256) == sha256, name


def _actor(path: Path, metadata: dict[str, str], obs_dim: int = 12) -> Path:
    """A linear actor ``actions = obs @ W`` with the release graph's input and output names."""
    onnx = pytest.importorskip("onnx")
    helper, dtype = onnx.helper, onnx.TensorProto.FLOAT
    graph = helper.make_graph(
        [helper.make_node("MatMul", ["obs", "W"], ["actions"])],
        "actor",
        [helper.make_tensor_value_info("obs", dtype, [1, obs_dim])],
        [helper.make_tensor_value_info("actions", dtype, [1, 4])],
        [helper.make_tensor("W", dtype, [obs_dim, 4], [0.0] * (obs_dim * 4))],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    for key, value in metadata.items():
        model.metadata_props.add(key=key, value=value)
    onnx.save(model, str(path))
    return path


def test_staging_checks_the_tracker_contract(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    contract = {"dof_names": '["a", "b"]', "kp": "[1.0, 2.0]", "holosoma_tracker_kind": "local"}
    reference = stage_policies.tracker_contract(_actor(tmp_path / "reference.onnx", contract))
    assert reference == {"inputs": {"obs": 12}, "outputs": {"actions": 4}, "metadata": contract}
    # metadata outside the contract (e.g. training provenance) does not count; a contract value or a width does
    same = _actor(tmp_path / "same.onnx", {**contract, "provenance": "{}"})
    gains = _actor(tmp_path / "gains.onnx", {**contract, "kp": "[1.0, 3.0]"})
    wider = _actor(tmp_path / "wider.onnx", contract, obs_dim=13)
    monkeypatch.setitem(stage_policies.CONTRACT_SHA256, "holosoma_local", stage_policies.contract_sha256(reference))
    harness = tmp_path / "harness"
    for path in (gains, wider):
        monkeypatch.setitem(stage_policies.RELEASED, "holosoma_local_fastsac", stage_policies.sha256_file(path))
        with pytest.raises(SystemExit, match="tracker contract"):
            stage_policies.stage_holosoma(harness, "holosoma_local_fastsac", path)
    monkeypatch.setitem(stage_policies.RELEASED, "holosoma_local_fastsac", stage_policies.sha256_file(same))
    stage_policies.stage_holosoma(harness, "holosoma_local_fastsac", same)
    staged = harness / "checkpoints" / "holosoma" / "holosoma_local_fastsac"
    assert (staged / "policy.yaml").read_bytes() == (KIT / "policies" / "holosoma_local" / "policy.yaml").read_bytes()
    assert (staged / "policy.onnx").read_bytes() == same.read_bytes()
    with pytest.raises(SystemExit, match="sha256"):
        stage_policies.stage_holosoma(harness, "holosoma_local", same)


def test_baseline_pins_are_complete() -> None:
    pins = _json("baselines.json")
    for name, bundle in pins["bundles"].items():
        assert "policy.yaml" in bundle["files"], name
        assert "policy.onnx" in bundle["files"], name
        for spec in bundle["files"].values():
            assert SHA256.fullmatch(spec["sha256"])
            assert spec["drive_id"]
    assert set(pins["bundles"]) <= set(_json("expected.json")["rows"])


def test_harness_edits_carry_no_upstream_text() -> None:
    edits = json.loads((KIT / "sim2real_7fb055e_edits.json").read_text(encoding="utf-8"))
    assert edits["format"] == apply_harness_edits.FORMAT
    files = edits["files"]
    # Only line numbers and our own lines: no field can hold upstream text (no context, no removed lines).
    for spec in files.values():
        assert SHA256.fullmatch(spec["sha256_after"])
        if spec.get("new"):
            assert set(spec) == {"new", "lines", "sha256_after"}
        else:
            assert set(spec) == {"sha256_before", "ops", "sha256_after"} and SHA256.fullmatch(spec["sha256_before"])
            assert all(set(op) == {"at", "delete", "insert"} for op in spec["ops"])


def test_harness_edits_apply_only_to_their_base(tmp_path: Path) -> None:
    base = b"a\nb\nc\nd\n"
    patched = b"a\nB1\nB2\nc\nd\nE\n"
    edits = {
        "format": apply_harness_edits.FORMAT,
        "files": {
            "x.py": {
                "sha256_before": hashlib.sha256(base).hexdigest(),
                "ops": [{"at": 2, "delete": 1, "insert": ["B1", "B2"]}, {"at": 5, "delete": 0, "insert": ["E"]}],
                "sha256_after": hashlib.sha256(patched).hexdigest(),
            },
            "new/y.py": {"new": True, "lines": ["ours"], "sha256_after": hashlib.sha256(b"ours\n").hexdigest()},
        },
    }
    path = tmp_path / "edits.json"
    path.write_text(json.dumps(edits), encoding="utf-8")
    root = tmp_path / "tree"
    root.mkdir()
    (root / "x.py").write_bytes(base)
    assert apply_harness_edits.main([str(path), str(root), "--check"]) == 1
    assert apply_harness_edits.main([str(path), str(root)]) == 0
    assert (root / "x.py").read_bytes() == patched and (root / "new" / "y.py").read_bytes() == b"ours\n"
    assert apply_harness_edits.main([str(path), str(root), "--check"]) == 0
    assert apply_harness_edits.main([str(path), str(root)]) == 0
    (root / "x.py").write_bytes(base + b"z\n")
    assert apply_harness_edits.main([str(path), str(root)]) == 1


SHELL_SCRIPTS = (
    "_pins.sh",
    "motiondecode/setup_harness.sh",
    "motiondecode/run_md.sh",
    "humantracker/setup_humantracker.sh",
)


@pytest.mark.skipif(shutil.which("bash") is None, reason="no bash")
@pytest.mark.parametrize("script", SHELL_SCRIPTS)
def test_kit_shell_scripts_parse(script: str) -> None:
    command = ["bash", "-n", str(PACKAGE_DIR / "eval" / script)]
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("script", ["motiondecode/score.py", "humantracker/aggregate.py"])
def test_scorers_run_as_plain_scripts(script: str, tmp_path: Path) -> None:
    command = [sys.executable, str(PACKAGE_DIR / "eval" / script), "--help"]
    result = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr


def test_run_md_default_workers_fit_the_usable_cpus() -> None:
    if not hasattr(os, "sched_getaffinity"):
        pytest.skip("no CPU affinity on this platform")
    block = (KIT / "run_md.sh").read_text(encoding="utf-8").split("<<'PY'\n", 1)[1].split("\nPY\n", 1)[0]
    assert "os.sched_getaffinity(0)" in block
    result = subprocess.run([sys.executable, "-c", block], capture_output=True, text=True, check=True)
    assert 1 <= int(result.stdout) <= max(1, len(os.sched_getaffinity(0)) - 2)
