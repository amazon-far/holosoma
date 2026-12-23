"""URDF of the Unitree G1 Model 15 plant for Isaac Sim, ``@holosoma_tracker/robots/g1_29dof_with_hand.urdf``.

``g1_29dof_with_hand.urdf`` (this directory) names its meshes ``meshes/...``, the meshes of Holosoma's G1 model.
URDF importers resolve mesh files next to the URDF, so the path loader below writes a copy that names them by
absolute path, once per URDF and holosoma installation, to the temporary directory. It is registered in the
``holosoma.path_loader`` entry points.

Its fixed joints whose child link has mass are marked ``dont_collapse``, so an import that collapses fixed joints keeps
those links as bodies (51 bodies). ``@holosoma_tracker/robots/g1_29dof_with_hand_merged.urdf`` is the same URDF without
the marks: every fixed joint merges into its parent link (30 bodies).
"""

from __future__ import annotations

import hashlib
import importlib.util
import os
import tempfile
from pathlib import Path

G1_WITH_HAND_URDF = Path(__file__).with_name("g1_29dof_with_hand.urdf")
G1_WITH_HAND_PATH = "@holosoma_tracker/robots/g1_29dof_with_hand.urdf"
G1_WITH_HAND_MERGED_PATH = "@holosoma_tracker/robots/g1_29dof_with_hand_merged.urdf"
_MESHES = 'filename="meshes/'
_DONT_COLLAPSE = ' dont_collapse="true"'


def _g1_meshes() -> Path:
    spec = importlib.util.find_spec("holosoma")
    if spec is None or not spec.submodule_search_locations:
        raise FileNotFoundError("The G1 meshes come with the holosoma package, which is not installed")
    return Path(next(iter(spec.submodule_search_locations))) / "data" / "robots" / "g1" / "meshes"


def g1_29dof_with_hand_urdf(merged: bool = False) -> Path:
    """The Model 15 URDF with absolute mesh paths, written on first use to a directory keyed by its content; ``merged``
    drops its ``dont_collapse`` marks."""
    text = G1_WITH_HAND_URDF.read_text(encoding="utf-8")
    if merged:
        text = text.replace(_DONT_COLLAPSE, "")
    if _MESHES not in text:
        raise ValueError(f"{G1_WITH_HAND_URDF} names no meshes/ files")
    resolved = text.replace(_MESHES, f'filename="{_g1_meshes()}{os.sep}')
    digest = hashlib.sha256(resolved.encode()).hexdigest()[:12]
    path = Path(tempfile.gettempdir()) / "holosoma_tracker" / f"g1_29dof_with_hand_{digest}" / G1_WITH_HAND_URDF.name
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        staging = path.with_name(f".{path.name}.{os.getpid()}")
        staging.write_text(resolved, encoding="utf-8")
        staging.replace(path)
    return path


class TrackerPathLoader:
    """``holosoma.path_loader`` of the tracker's robot assets."""

    def matches(self, value: str) -> bool:
        return value in (G1_WITH_HAND_PATH, G1_WITH_HAND_MERGED_PATH)

    def load(self, value: str) -> str:
        if not self.matches(value):
            raise ValueError(f"Unsupported holosoma_tracker path {value!r}")
        return str(g1_29dof_with_hand_urdf(merged=value == G1_WITH_HAND_MERGED_PATH))


tracker_path_loader = TrackerPathLoader()

__all__ = [
    "G1_WITH_HAND_MERGED_PATH",
    "G1_WITH_HAND_PATH",
    "G1_WITH_HAND_URDF",
    "TrackerPathLoader",
    "g1_29dof_with_hand_urdf",
    "tracker_path_loader",
]
