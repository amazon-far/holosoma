"""Prepare data-only USD schemas before standalone simulation stage creation."""

from __future__ import annotations

import importlib.metadata
from pathlib import Path


def register_standalone_schemas() -> None:
    """Register codeless PhysX schemas before the standalone URDF importer creates a stage."""
    from pxr import Plug

    distribution = importlib.metadata.distribution("ovphysx")
    schema_root = Path(str(distribution.locate_file("ovphysx/schemas/physx")))
    resources = sorted(schema_root.glob("*/resources/plugInfo.json"))
    if not resources:
        raise RuntimeError("Standalone PhysX USD schemas are missing; rerun scripts/setup_isaaclab3.sh.")
    registry = Plug.Registry()
    registered = {plugin.name.casefold() for plugin in registry.GetAllPlugins()}
    paths = [str(path.parent) for path in resources if path.parent.parent.name.casefold() not in registered]
    if paths:
        registry.RegisterPlugins(paths)
