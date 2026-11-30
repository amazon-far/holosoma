from __future__ import annotations

import dataclasses
import json
from pathlib import Path

from holosoma_retargeting.cascaded_retargeting.config import PipelineConfig

CORPUS_SETTINGS = Path(__file__).resolve().parents[1] / "settings" / "corpus.json"


def test_defaults_are_the_corpus_settings() -> None:
    recorded = json.loads(CORPUS_SETTINGS.read_text(encoding="utf-8"))["pipeline"]
    defaults = dataclasses.asdict(PipelineConfig())
    assert sorted(recorded) == sorted(defaults)
    mismatches = []
    for section, fields in defaults.items():
        assert sorted(recorded[section]) == sorted(fields), f"{section}: the recorded and default fields differ"
        for name, value in fields.items():
            expected = recorded[section][name]
            if type(value) is not type(expected) or value != expected:
                mismatches.append(f"{section}.{name}: default {value!r}, corpus {expected!r}")
    assert not mismatches, "\n".join(mismatches)
