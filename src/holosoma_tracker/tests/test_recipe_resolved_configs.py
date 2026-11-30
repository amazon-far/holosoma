"""The resolved config of every shipped training preset is pinned: the holosoma-tracker presets (Holosoma-Local, its
base, Holosoma-Global and, where shipped, the FastSAC recipe).

Each preset is resolved as ``exp:<name>`` on the command line resolves it and serialized two ways: the YAML that
``ExperimentConfig.save_config`` writes (sorted keys) and the JSON of ``to_serializable_dict()`` in insertion order,
which also pins the order of the manager terms (the reward-sum and observation-concatenation order) and of the config
fields. ``fixtures/resolved_config_sha256.json`` holds their sha256; a refactor of the presets must leave every one
unchanged. A preset that is no longer shipped may disappear; every shipped preset must be pinned.

Regenerate after an intended recipe change with ``python src/holosoma_tracker/tests/test_recipe_resolved_configs.py``.
"""

from __future__ import annotations

import hashlib
import json
from importlib.metadata import entry_points
from pathlib import Path
from typing import Any

import pytest
import yaml

from holosoma.config_values.experiment import get_annotated_experiment_config
from holosoma.utils.config_registry import parse_config

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "resolved_config_sha256.json"


def shipped_presets() -> list[str]:
    """The experiment presets holosoma-tracker registers (its entry points)."""
    return sorted(
        ep.name for ep in entry_points(group="holosoma.config.experiment") if ep.value.startswith("holosoma_tracker.")
    )


def serialized(name: str) -> dict[str, str]:
    """The YAML ``save_config`` writes and the insertion-ordered JSON of preset ``name``, resolved as ``exp:<name>``."""
    config: Any = parse_config(get_annotated_experiment_config, args=[f"exp:{name}"])
    data = config.to_serializable_dict()
    return {"yaml": yaml.safe_dump(data), "json": json.dumps(data, indent=1)}


def digests(name: str) -> dict[str, str]:
    return {kind: hashlib.sha256(text.encode()).hexdigest() for kind, text in serialized(name).items()}


def test_the_tracker_presets_are_found() -> None:
    assert {"holosoma-local", "holosoma-local-base", "holosoma-global"} <= set(shipped_presets())


@pytest.mark.parametrize("name", shipped_presets())
def test_the_resolved_config_of_each_shipped_preset_is_unchanged(name: str) -> None:
    pinned = json.loads(FIXTURE.read_text())
    assert name in pinned, f"{name} is shipped but not pinned; regenerate the fixture"
    assert digests(name) == pinned[name]


if __name__ == "__main__":
    FIXTURE.write_text(json.dumps({name: digests(name) for name in shipped_presets()}, indent=2, sort_keys=True) + "\n")
