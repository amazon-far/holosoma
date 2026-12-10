"""Per-clip prior of the corpus distribution, from an oversampling spec.

A spec is a JSON file of categories, each a regular expression over clip names (the file name without ``.npz``,
``<source>--`` namespace included) and a factor of at least 1. A clip's prior is the largest factor of the categories
it matches, 1 if none. The prior multiplies the corpus distribution of the adaptive sampler, so it raises how often a
clip enters a pool; the reset distribution within a pool is unchanged (``CorpusPoolSampler``).

A spec belongs to one catalog: it records the catalog's clip count and each category's match count, and a corpus whose
counts differ is rejected, so a spec never silently weights a different set of clips. ``SPEC_DIR`` holds
the specs this package ships:

- ``low_posture_oversample.json``: low-posture clips (sitting, kneeling, lying and getting up) and reach clips (a
  hand within 5 cm of the ground with the feet down), each 10 times as likely, on the released corpus catalog.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
from loguru import logger

SPEC_DIR = Path(__file__).resolve().parent / "oversample_specs"
"""The specs shipped with the package; a bare file name in ``oversample_spec`` is looked up here."""


def spec_path(spec: str) -> Path:
    """The file of ``spec``: a path, or the name of a shipped spec in ``SPEC_DIR``."""
    path = Path(spec).expanduser()
    if path.is_absolute() or len(path.parts) > 1:
        return path
    return SPEC_DIR / path


def load_spec(spec: str) -> dict[str, Any]:
    """Read and validate an oversampling spec (``spec_path``)."""
    path = spec_path(spec)
    if not path.is_file():
        raise FileNotFoundError(
            f"oversampling spec {spec!r} not found at {path} (a config that names a spec this release does not ship "
            "uses names from an earlier version; regenerate it with the current release)"
        )
    payload: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    categories = payload.get("categories")
    if not isinstance(categories, dict) or not categories:
        raise ValueError(f"{path}: an oversampling spec needs a non-empty 'categories' mapping")
    if int(payload.get("catalog_count", 0)) <= 0:
        raise ValueError(f"{path}: an oversampling spec records the clip count of its catalog ('catalog_count')")
    for name, category in categories.items():
        factor = float(category["factor"])
        if not math.isfinite(factor) or factor < 1.0:
            raise ValueError(f"{path}: the factor of category {name!r} must be finite and at least 1")
        re.compile(category["regex"])
        if int(category["count"]) < 0:
            raise ValueError(f"{path}: category {name!r} has a negative clip count")
    return payload


def clip_prior(spec: str, clip_names: Sequence[str], device: str | torch.device) -> torch.Tensor | None:
    """``(num_clips,)`` float32 prior of the corpus clips ``clip_names`` (``.npz`` file names, in corpus order), or None
    for an empty ``spec``."""
    if not spec:
        return None
    payload = load_spec(spec)
    keys = [Path(name).stem for name in clip_names]
    if len(keys) != int(payload["catalog_count"]):
        raise RuntimeError(
            f"oversampling spec {spec!r} was built for a {payload['catalog_count']}-clip catalog; the corpus has "
            f"{len(keys)} clips (set oversample_spec to '' or build a spec for this corpus)"
        )
    weights = torch.ones(len(keys), dtype=torch.float64)
    for name, category in payload["categories"].items():
        pattern = re.compile(category["regex"])
        mask = torch.tensor([pattern.search(key) is not None for key in keys], dtype=torch.bool)
        count = int(mask.sum().item())
        if count != int(category["count"]):
            raise RuntimeError(
                f"oversampling spec {spec!r}: category {name!r} matches {count} clips of the corpus, the spec expects "
                f"{category['count']}"
            )
        weights[mask] = torch.clamp_min(weights[mask], float(category["factor"]))
    logger.info(
        f"Oversampling ({spec}): {int((weights > 1.0).sum().item())} of {len(keys)} clips up-weighted ("
        + ", ".join(
            f"{name} x{category['factor']}={category['count']}" for name, category in payload["categories"].items()
        )
        + ")"
    )
    return weights.to(device=device, dtype=torch.float32)


__all__ = ["SPEC_DIR", "clip_prior", "load_spec", "spec_path"]
