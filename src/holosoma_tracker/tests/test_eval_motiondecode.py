"""MotionDecode kit: pins, scorer, fetcher helpers, policy bundles and the harness edits (no simulator)."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import os
import re
import shutil
import subprocess
import sys
import urllib.error
import urllib.parse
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
CHECKPOINTS = Path(__file__).resolve().parent / "fixtures" / "checkpoints"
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


def test_suites_pin_the_protocol_and_the_harness() -> None:
    suites = fetch.load_suites()
    protocol = suites["protocol"]
    assert protocol["seed"] == 0
    assert protocol["initial_pause_s"] == 0.0
    assert protocol["max_runtime_s"] is None
    assert protocol["threads_per_rollout"] == 1
    assert "0.30 m" in protocol["failure_rule"]
    harness = suites["harness"]
    assert harness["commit"].startswith("7fb055e")
    assert harness["graft_commit"].startswith("73b3bec")
    assert hashlib.sha256((KIT / harness["edits"]).read_bytes()).hexdigest() == harness["edits_sha256"]
    assert suites["plant"]["robot"] == "g1-model15"
    assert "a57ffbdf" in suites["plant"]["mjcf"]
    published, pinned = suites["reference_fk"]["published"], suites["reference_fk"]["pinned"]
    assert "@main/" in published
    assert pinned == published.replace("@main/", f"@{pinned.split('@')[1].split('/')[0]}/")
    assert re.fullmatch(r"[0-9a-f]{40}", pinned.split("@")[1].split("/")[0])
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
        for key in ("body_mm", "wrist_mm", "succ_pct"):
            pooled = sum(suites[s][key] * suites[s]["n"] for s in score.MD168_SPLITS) / 168
            assert math.isclose(pooled, row["md168"][key], rel_tol=1e-9), (label, key)
        for name, cell in suites.items():
            clips = cell["succ_pct"] * cell["n"] / 100
            assert math.isclose(clips, round(clips), abs_tol=1e-6), (label, name)
    pins = expected["controls"]["sonic_release_md_body_mm"]
    for name, value in pins.items():
        assert value == expected["rows"]["sonic_release"]["suites"][name]["body_mm"]
    assert round(pins["md_locomotion"], 4) == 29.7267
    assert round(pins["md_manipulation"], 4) == 45.6230
    assert round(pins["md_ground"], 2) == 78.18
    assert round(pins["md_dance"], 4) == 48.5163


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


def test_fetch_needs_a_download_or_verify_only() -> None:
    with pytest.raises(SystemExit):
        fetch.main(["--harness", "x"])
    with pytest.raises(SystemExit):
        fetch.main(["--harness", "x", "--data", "y", "--verify-only"])
    with pytest.raises(SystemExit):
        fetch.main(["--harness", "x", "--verify-only", "--download"])
    assert "huggingface_hub" not in (KIT / "fetch.py").read_text(encoding="utf-8")  # the standard library only


def test_suites_pin_the_repository_of_every_split() -> None:
    suites = fetch.load_suites()
    specs = list(suites["splits"].values())
    assert all(re.fullmatch(r"[\w.-]+/[\w.-]+", spec["repository"]) for spec in specs)
    assert all(re.fullmatch(r"[0-9a-f]{40}", spec["revision"]) for spec in specs)
    for name, split in suites["splits"].items():
        pins = fetch.split_pins(split)
        assert len(pins) == SPLIT_SIZES[name] + 1 and pins[fetch.MOTION_LIST] == split["motion_list_sha256"]
    setup = (KIT / "setup_harness.sh").read_text(encoding="utf-8")
    assert "FETCH+=(--download)" in setup and "md_data" in setup


class FakeHub:
    """urlopen stand-in for the Hub: a repository tree and its files; with ``fail_first`` every URL answers HTTP 429
    once before it succeeds."""

    def __init__(self, files: dict[str, bytes], *, fail_first: bool = True) -> None:
        self.files, self.fail_first = files, fail_first
        self.seen: list[str] = []

    def __call__(self, request: Any, timeout: float | None = None) -> io.BytesIO:
        url = request.full_url
        self.seen.append(url)
        if self.fail_first and self.seen.count(url) == 1:
            raise urllib.error.HTTPError(url, 429, "Too Many Requests", {"Retry-After": "0"}, None)  # type: ignore[arg-type]
        if "/api/datasets/" in url:
            tree = [{"type": "file", "path": path} for path in [*self.files, ".gitattributes"]]
            return io.BytesIO(json.dumps([*tree, {"type": "directory", "path": "motions"}]).encode())
        return io.BytesIO(self.files[urllib.parse.unquote(url.split("/resolve/rev/", 1)[1])])


def test_download_fetches_the_pinned_files_with_retries_and_resumes(tmp_path: Path, monkeypatch: Any) -> None:
    files = {"motion-list.txt": b"motions/a b.npz\n", "motions/a b.npz": b"clip", "manifest.json": b"{}"}
    pins = {name: hashlib.sha256(files[name]).hexdigest() for name in ("motion-list.txt", "motions/a b.npz")}
    hub = FakeHub(files)
    waits: list[float] = []
    monkeypatch.setattr(fetch.urllib.request, "urlopen", hub)
    monkeypatch.setattr(fetch.time, "sleep", waits.append)
    monkeypatch.setenv("HF_ENDPOINT", "https://hub.test")
    assert fetch.download_split("org/split", "rev", tmp_path, pins, workers=1) == (3, 0)
    assert hub.seen[0] == "https://hub.test/api/datasets/org/split/tree/rev?recursive=true"
    assert "https://hub.test/datasets/org/split/resolve/rev/motions/a%20b.npz" in hub.seen
    assert waits == [0.0] * 4  # one 429 per URL, Retry-After 0
    assert (tmp_path / "motions" / "a b.npz").read_bytes() == b"clip" and not (tmp_path / ".gitattributes").exists()
    hub.fail_first = False
    assert fetch.download_split("org/split", "rev", tmp_path, pins, workers=1) == (0, 3)  # resumed: nothing to fetch
    (tmp_path / "motions" / "a b.npz").unlink()
    files["motions/a b.npz"] = b"changed"
    with pytest.raises(ValueError, match="sha256 differs"):
        fetch.download_split("org/split", "rev", tmp_path, pins, workers=1)
    assert not (tmp_path / "motions" / "a b.npz").exists()
    with pytest.raises(ValueError, match="pinned files are missing"):
        fetch.download_split("org/split", "rev", tmp_path, {**pins, "motions/b.npz": "0" * 64}, workers=1)


def test_hub_get_backs_off_on_server_errors_and_stops_on_client_errors(monkeypatch: Any) -> None:
    calls: list[int] = []
    waits: list[float] = []

    def failing(code: int) -> Any:
        def urlopen(request: Any, timeout: float | None = None) -> Any:
            calls.append(code)
            raise urllib.error.HTTPError(request.full_url, code, "error", {}, None)  # type: ignore[arg-type]

        return urlopen

    monkeypatch.setattr(fetch.time, "sleep", waits.append)
    monkeypatch.setattr(fetch.urllib.request, "urlopen", failing(503))
    with pytest.raises(urllib.error.HTTPError):
        fetch.hub_get("https://hub.test/x", attempts=4, backoff_s=2.0)
    assert calls == [503] * 4 and waits == [2.0, 4.0, 8.0]
    calls.clear()
    monkeypatch.setattr(fetch.urllib.request, "urlopen", failing(404))
    with pytest.raises(urllib.error.HTTPError):
        fetch.hub_get("https://hub.test/x")
    assert calls == [404]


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


def test_holosoma_global_bundle_is_the_full_body_mocap_mode() -> None:
    policy = yaml.safe_load((KIT / "policies" / "holosoma_global_mocap" / "policy.yaml").read_text(encoding="utf-8"))
    terms = policy["observation"]["obs"]
    assert terms["obs0_dense"]["root_source"] == "global"
    assert terms["obs0_dense"]["future_steps"] == [0, 2, 4, 6, 8]
    assert terms["obs3_encoder_select"]["select"] == [1.0, 0.0]
    assert terms["obs1_sparse_poses"]["_target_"].endswith("sparse_poses_zero")
    assert terms["obs2_sparse_masks"]["_target_"].endswith("sparse_masks_zero")
    assert all(spec["history_length"] == 9 for name, spec in terms.items() if name.startswith(("obs0_p", "obs1_b")))


def test_holosoma_fastsac_runs_with_the_holosoma_local_bundle() -> None:
    shared = {"holosoma_local_fastsac": "holosoma_local"}
    assert shared == stage_policies.SHARED_POLICY
    assert set(stage_policies.RELEASED) == {"holosoma_local", "holosoma_global_mocap", *shared}
    assert all(SHA256.fullmatch(value) for value in stage_policies.RELEASED.values())
    assert set(stage_policies.CONTRACT_SHA256) == {"holosoma_local"}
    assert sorted(path.name for path in (KIT / "policies").iterdir()) == ["holosoma_global_mocap", "holosoma_local"]
    assert set(stage_policies.RELEASED) <= set(_json("expected.json")["rows"])
    setup = (KIT / "setup_harness.sh").read_text(encoding="utf-8")
    for name in stage_policies.RELEASED:
        assert f'STAGE+=(--{name.replace("_", "-")} "${{{name.upper()}}}")' in setup, name


def test_released_sha256_are_the_model_card_and_readme_checksums() -> None:
    card = (PACKAGE_DIR.parent / "MODEL_CARD.md").read_text(encoding="utf-8")
    readme = README.read_text(encoding="utf-8")
    public = fetch_checkpoints.read_sums()
    # the card's checksums are the public files; the kit pins every evaluated file, a local copy is checked against it
    checksums = card.split("## Checksums", 1)[1]
    assert dict(re.findall(r"^\| `([^`]+)` \| `([0-9a-f]{64})` \|$", checksums, re.MULTILINE)) == public
    for name, sha256 in stage_policies.RELEASED.items():
        assert f"| `{name}.onnx` | `{sha256}` |" in readme, name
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


def test_the_pinned_contract_is_the_released_holosoma_local_contract() -> None:
    path = CHECKPOINTS / "holosoma_local.onnx"
    if not path.is_file() or stage_policies.sha256_file(path) != stage_policies.RELEASED["holosoma_local"]:
        pytest.skip(f"no released holosoma_local.onnx in {CHECKPOINTS}")
    pytest.importorskip("onnx")
    contract = stage_policies.tracker_contract(path)
    assert contract["inputs"] == {"obs": 2267} and contract["outputs"] == {"actions": 29}
    assert stage_policies.contract_sha256(contract) == stage_policies.CONTRACT_SHA256["holosoma_local"]


def test_baseline_pins_are_complete() -> None:
    pins = _json("baselines.json")
    for name, bundle in pins["bundles"].items():
        assert "policy.yaml" in bundle["files"], name
        assert "policy.onnx" in bundle["files"], name
        for spec in bundle["files"].values():
            assert SHA256.fullmatch(spec["sha256"])
            assert spec.get("drive_id") or spec.get("url", "").startswith("https://")
    assert set(pins["labels"]) == set(pins["bundles"]) == {"sonic_release", "sonic_v1_1"}
    expected = _json("expected.json")["rows"]
    assert set(pins["labels"]) <= set(expected)


def test_harness_edits_carry_the_adapters_and_no_upstream_text() -> None:
    edits = json.loads((KIT / "sim2real_7fb055e_edits.json").read_text(encoding="utf-8"))
    assert edits["format"] == apply_harness_edits.FORMAT
    assert edits["base"]["commit"].startswith("7fb055e") and edits["base"]["graft_commit"].startswith("73b3bec")
    files = edits["files"]
    assert {
        "sim2real/rl_policy/observations/holosoma_local.py",
        "sim2real/rl_policy/observations/holosoma_global.py",
        "scripts/tracking_experiment/compute_tracking_metrics_md.py",
    } <= set(files)
    new_files = [path for path, spec in files.items() if spec.get("new")]
    assert all("holosoma" in path or "reference_velocity" in path for path in new_files)
    ours = "\n".join(
        line
        for spec in files.values()
        for line in (spec["lines"] if spec.get("new") else [x for op in spec["ops"] for x in op["insert"]])
    )
    assert 'class holosoma_local_obs(Observation, namespace="holosoma")' in ours
    assert "WBT_MD_ORI_TERMINATION" in ours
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


def test_scripts_read_their_pins() -> None:
    setup = (KIT / "setup_harness.sh").read_text(encoding="utf-8")
    for key in ("repository", "commit", "graft_commit", "edits", "patched_sha256", "plant_yaml"):
        assert key in setup, key
    run = (KIT / "run_md.sh").read_text(encoding="utf-8")
    assert "--robot g1-model15" in run
    assert "--seeds 0" in run
    assert "--initial-pause-s 0.0" in run
    assert "WBT_MD_ORI_TERMINATION=0" in run
    assert "OMP_NUM_THREADS=1" in run
    # default workers: the usable CPUs (affinity set capped by the cgroup quota), not the host's online CPUs
    assert "os.sched_getaffinity(0)" in run and "_NPROCESSORS_ONLN" not in run
    assert "/sys/fs/cgroup/cpu.max" in run and "cpu.cfs_quota_us" in run and "cpu.cfs_period_us" in run
    # the offline rollouts need the plant MJCF that the robot config names
    assert "HF_HUB_OFFLINE=1" in run and 'pathlib.Path("sim2real/config/robots").glob("*.py")' in run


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


def test_run_md_default_workers_fit_the_usable_cpus() -> None:
    if not hasattr(os, "sched_getaffinity"):
        pytest.skip("no CPU affinity on this platform")
    block = (KIT / "run_md.sh").read_text(encoding="utf-8").split("<<'PY'\n", 1)[1].split("\nPY\n", 1)[0]
    assert "os.sched_getaffinity(0)" in block
    result = subprocess.run([sys.executable, "-c", block], capture_output=True, text=True, check=True)
    assert 1 <= int(result.stdout) <= max(1, len(os.sched_getaffinity(0)) - 2)
