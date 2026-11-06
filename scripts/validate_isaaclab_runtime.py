"""Fail CI before runtime problems can be reported as skipped simulator tests."""

from __future__ import annotations

import argparse
import importlib.metadata
import importlib.util
import json
import re
import sys
from pathlib import Path

from holosoma.config_types.simulator import ISAACLAB_NAMES, canonical_simulator_name
from holosoma.simulator.isaacsim.backends import get_backend


def validate_runtime(backend_name: str, *, multigpu: bool = False) -> dict[str, str | int]:
    # get_backend permits an absent optional runtime for CPU utilities. CI needs
    # an actual installation and a matching native API family.
    backend_name = canonical_simulator_name(backend_name)
    lab_version = importlib.metadata.version("isaaclab")
    backend = get_backend(backend_name)
    torch_version = importlib.metadata.version("torch")
    warp_version = importlib.metadata.version("warp-lang")
    scripts = Path(__file__).resolve().parent
    requirements = (
        line.split("#", 1)[0].strip() for line in (scripts / f"{backend_name}_constraints.txt").read_text().splitlines()
    )
    pins = dict(requirement.split("==", 1) for requirement in requirements if "==" in requirement)
    expected_torch, expected_warp = pins["torch"], pins["warp-lang"]
    if torch_version.split("+", 1)[0] != expected_torch:
        raise RuntimeError(f"{backend_name} requires torch {expected_torch}; found {torch_version}.")
    if warp_version != expected_warp:
        raise RuntimeError(f"{backend_name} requires warp-lang {expected_warp}; found {warp_version}.")

    if backend.is_isaaclab3:
        try:
            importer_version = importlib.metadata.version("isaacsim-asset-isolated")
        except importlib.metadata.PackageNotFoundError as exc:
            raise RuntimeError("Isaac Lab importer extra is missing; rerun scripts/setup_isaaclab3.sh.") from exc
        versions = dict(re.findall(r"^([A-Z0-9_]+)=([^\s#]+)", (scripts / "versions.sh").read_text(), re.MULTILINE))
        expected_importer = versions["ISAACLAB3_IMPORTER_VERSION"]
        if importer_version != expected_importer:
            raise RuntimeError(
                f"Isaac Lab requires standalone importers {expected_importer}; found {importer_version}."
            )
        for package in ("moviepy", "imageio_ffmpeg", "ovrtx", "ovphysx", "ovstage", "physx_usd_schemas"):
            if importlib.util.find_spec(package) is None:
                raise RuntimeError(
                    f"Isaac Lab video/OV extras are missing {package}; install the complete Lab 3 profile."
                )

    import torch

    required_devices = 2 if multigpu else 1
    if not torch.cuda.is_available():
        raise RuntimeError("Isaac Sim CI requires a usable CUDA device; simulator tests must not all skip.")
    device_count = torch.cuda.device_count()
    if device_count < required_devices:
        raise RuntimeError(f"This CI suite requires {required_devices} CUDA devices; found {device_count}.")
    return {
        "backend": backend_name,
        "isaaclab_package": lab_version,
        "torch": torch_version,
        "warp": warp_version,
        "cuda_devices": device_count,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", type=canonical_simulator_name, choices=ISAACLAB_NAMES, required=True)
    parser.add_argument("--multigpu", action="store_true")
    args = parser.parse_args()
    try:
        print(json.dumps(validate_runtime(args.backend, multigpu=args.multigpu), sort_keys=True))
    except (ImportError, RuntimeError, importlib.metadata.PackageNotFoundError) as exc:
        print(f"Isaac Sim runtime preflight failed: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
