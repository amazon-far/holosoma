"""Stage the MotionDecode board's policy bundles into the harness tree, checking every file by sha256.

Run with the harness's own Python (``setup_harness.sh`` and the README do this):

    <harness>/.venv/bin/python stage_policies.py --harness <harness> \\
        [--holosoma-local holosoma_local.onnx] [--holosoma-local-fastsac holosoma_local_fastsac.onnx] \\
        [--holosoma-global-mocap holosoma_global_mocap.onnx] \\
        [--baselines sonic_release,sonic_v1_1|all|none]

- Holosoma bundles: ``policies/<name>/policy.yaml`` with the released ONNX (``RELEASED``); files sharing the
  Holosoma-Local yaml (``SHARED_POLICY``) must carry its tracker contract (``CONTRACT_SHA256``).
- Baselines (``baselines.json``): the public sim2real bundles of SONIC (the release control and v1.1).

Needs ``onnx`` and ``curl``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING or __package__:
    from holosoma_tracker.eval.motiondecode.fetch import sha256_file
else:  # run as a file, next to fetch.py
    from fetch import sha256_file

KIT_DIR = Path(__file__).resolve().parent
BASELINES_PATH = KIT_DIR / "baselines.json"


# Its own copy of holosoma_tracker.fetch_checkpoints.read_sums: this script runs outside the package.
def read_sums(path: Path) -> dict[str, str]:
    """``{file name: sha256}`` of a ``sha256sum``-style file."""
    sums: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, name = line.split(maxsplit=1)
        sums[name.strip().lstrip("*")] = digest
    return sums


_SUMS = read_sums(KIT_DIR.parents[1] / "SHA256SUMS")
RELEASED = {
    name: _SUMS[f"{name}.onnx"] for name in ("holosoma_local", "holosoma_local_fastsac", "holosoma_global_mocap")
}
# Released files that run with the policy yaml of another bundle (the same tracker contract).
SHARED_POLICY = {
    "holosoma_local_fastsac": "holosoma_local",
}
# sha256 of the tracker contract (``contract_sha256``) of the bundle whose policy yaml a file is staged with.
CONTRACT_SHA256 = {"holosoma_local": "c06f4ffe5f63e181bffe0c25b331f5c2079f3f72a268ae888d593666c9a881d9"}
# Copies of holosoma_tracker.contract._CONTRACT_PREFIX and ROBOT_KEYS (this script runs outside the package); they
# are inputs of CONTRACT_SHA256, so a change to either needs a new pin.
CONTRACT_PREFIX = "holosoma_tracker_"
CONTRACT_KEYS = ("dof_names", "kp", "kd", "action_scale", "default_joint_pos", "observation_names")


def check(path: Path, want: str, what: str) -> None:
    got = sha256_file(path)
    if got != want:
        raise SystemExit(f"[FAIL] {what}: {path} sha256 {got} != pinned {want}")


def tracker_contract(path: Path) -> dict[str, Any]:
    """The tracker contract of an ONNX: the widths of its graph inputs and outputs and its contract metadata."""
    import onnx

    model = onnx.load(str(path), load_external_data=False)
    initializers = {tensor.name for tensor in model.graph.initializer}

    def widths(values: Any) -> dict[str, int]:
        return {v.name: int(v.type.tensor_type.shape.dim[-1].dim_value) for v in values if v.name not in initializers}

    metadata = {
        prop.key: prop.value
        for prop in model.metadata_props
        if prop.key.startswith(CONTRACT_PREFIX) or prop.key in CONTRACT_KEYS
    }
    return {"inputs": widths(model.graph.input), "outputs": widths(model.graph.output), "metadata": metadata}


def contract_sha256(contract: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(contract, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def download(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["curl", "-sSL", "--retry", "5", "--fail", url, "-o", str(destination)], check=True)
    if destination.read_bytes()[:64].lstrip().lower().startswith((b"<!doctype", b"<html")):
        raise SystemExit(f"[FAIL] {url} returned an HTML page instead of the file")


def fetch_file(spec: dict[str, Any], destination: Path, drive_url: str) -> None:
    if destination.is_file() and sha256_file(destination) == spec["sha256"]:
        return
    download(drive_url.format(id=spec["drive_id"]), destination)
    check(destination, spec["sha256"], destination.name)


def stage_baseline(harness: Path, name: str, pins: dict[str, Any]) -> None:
    bundle = pins["bundles"][name]
    bundle_dir = harness / bundle["dir"]
    for rel, spec in bundle["files"].items():
        fetch_file(spec, bundle_dir / rel, pins["drive_download"])
    print(f"[OK] {name}: {bundle['dir']}")


def stage_holosoma(harness: Path, name: str, onnx_path: Path) -> None:
    check(onnx_path, RELEASED[name], f"released {name}.onnx")
    policy = SHARED_POLICY.get(name, name)
    if policy in CONTRACT_SHA256:
        got, want = contract_sha256(tracker_contract(onnx_path)), CONTRACT_SHA256[policy]
        if got != want:
            raise SystemExit(f"[FAIL] {name}.onnx: tracker contract sha256 {got} != the {policy} contract {want}")
    target = harness / "checkpoints" / "holosoma" / name
    target.mkdir(parents=True, exist_ok=True)
    shutil.copy2(KIT_DIR / "policies" / policy / "policy.yaml", target / "policy.yaml")
    shutil.copy2(onnx_path, target / "policy.onnx")
    print(f"[OK] {name}: checkpoints/holosoma/{name}")


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--harness", type=Path, required=True, help="the patched sim2real tree")
    parser.add_argument("--holosoma-local", type=Path, help="the released holosoma_local.onnx")
    parser.add_argument("--holosoma-local-fastsac", type=Path, help="the released holosoma_local_fastsac.onnx")
    parser.add_argument("--holosoma-global-mocap", type=Path, help="the released holosoma_global_mocap.onnx")
    parser.add_argument("--baselines", default="sonic_release", help="comma-separated baseline names, all or none")
    args = parser.parse_args(argv)
    harness = args.harness.resolve()
    pins = json.loads(BASELINES_PATH.read_text(encoding="utf-8"))
    for name in RELEASED:
        path = getattr(args, name)
        if path is not None:
            stage_holosoma(harness, name, path.resolve())
    names = {"all": list(pins["bundles"]), "none": []}.get(
        args.baselines, [name for name in args.baselines.split(",") if name]
    )
    unknown = sorted(set(names) - set(pins["bundles"]))
    if unknown:
        raise SystemExit(f"[FAIL] unknown baselines {unknown}; known: {sorted(pins['bundles'])}")
    for name in names:
        stage_baseline(harness, name, pins)


if __name__ == "__main__":
    main()
