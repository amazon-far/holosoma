"""The public corpus files hold only the five named sources: Bones-seed, HiPHI, AMASS (with its CMU clips), 100STYLE
and OMOMO.

The released catalog is a release artifact, not a repository file: set HOLOSOMA_TRACKER_RELEASE to a release directory
(release.json, catalog.jsonl) to check one. Names that must not appear are matched by the sha256 of lower-case tokens
and adjacent token pairs, as in test_eval_hygiene.py, so this file does not spell them out.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import os
import re
from collections.abc import Iterable
from pathlib import Path

import pytest

from holosoma_tracker.data import release
from holosoma_tracker.data.corpus import load_sources, read_clip_list, split_clip_id

NAMED_SOURCES = ("amass", "amass_hard", "bones", "hiphi", "hundredstyle", "omomo_suitcase")
# Labels and tokens that must not appear in the public corpus files: four family labels as token pairs, four single
# tokens, and the placeholder word of an earlier anonymised listing.
FORBIDDEN_TOKEN_SHA256 = frozenset(
    {
        "60b5ad78a1d1ae91dcbcd18b2d96fc15824ca6a42e6e49acb5ba9b9282ba8a11",
        "219011f27bd6842a6d630cb55bd4e1f97b9d273ad6dcf12460fcb86d5d34f7c0",
        "fd0579689142e4dff715d6fb29c6e7cd1d4b8bbfab057682b0d8193de11aec13",
        "5822342c87ac11c085c013eb06b5629c9b934b7b461495a9e0f7aa52b139ca74",
        "9ea2483b344bb5c59f34a4b43ef6bc9d5ac9bd4e0370e4b1b90a1a416b0b28cd",
        "6bd8dc17a8b2b6d2fa6ac36f9becafed6a8dd5fe72574cb1e9d341084db5b9f7",
        "2a82e52f9257715a3a4c1ea76d7bec6e8429301c40f12a69b6b9c257e91b93dd",
        "dd7dddd43dd368d7cf91ef34eda6670c3d35dd935487ae7be64f2cd46c9cb870",
        "e882bcaadb1e02e2020fd8774f86f6fccb1c1db63593f0fda63b88aaa2970afc",
    }
)


def forbidden_tokens(text: str) -> list[str]:
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    grams = {*tokens, *(f"{a} {b}" for a, b in itertools.pairwise(tokens))}
    return sorted(gram for gram in grams if hashlib.sha256(gram.encode()).hexdigest() in FORBIDDEN_TOKEN_SHA256)


def id_problems(clip_ids: Iterable[str]) -> list[str]:
    """Clip ids outside the named sources."""
    return [clip_id for clip_id in clip_ids if split_clip_id(clip_id)[0] not in NAMED_SOURCES]


def test_the_packaged_sources_and_clip_lists_are_the_named_ones() -> None:
    assert sorted(load_sources()) == sorted(NAMED_SOURCES)
    soma_clips = Path(release.__file__).with_name("hiphi_soma_clips.txt")
    assert id_problems(read_clip_list(soma_clips)) == []
    assert not forbidden_tokens(soma_clips.read_text(encoding="utf-8"))
    assert not forbidden_tokens(Path(release.__file__).with_name("sources.json").read_text(encoding="utf-8"))


def test_the_checks_catch_other_sources_and_names() -> None:
    assert id_problems(["bones--walk_001__A001", "amass_hard--CMU__01__x", "hiphi--Adjusting-adjust_0001"]) == []
    assert id_problems(["extra--walk", "bones--walk"]) == ["extra--walk"]
    assert forbidden_tokens("a " + "Skele" + "ton0 take")
    assert forbidden_tokens("x--" + "un" + "named_001")
    assert not forbidden_tokens("bones--walk_001__A001 hiphi--Adjusting-adjust_0001")


RELEASE = os.environ.get("HOLOSOMA_TRACKER_RELEASE")


@pytest.mark.skipif(not RELEASE, reason="set HOLOSOMA_TRACKER_RELEASE to a release directory to check it")
def test_a_release_holds_only_the_named_sources() -> None:
    root = Path(str(RELEASE))
    summary, records = release.read_release(root)
    ids = [record.clip_id for record in records]
    assert id_problems(ids) == []
    assert {record.source for record in records} == set(NAMED_SOURCES)
    assert all(record.path == f"{record.source}/{split_clip_id(record.clip_id)[1]}.npz" for record in records)
    assert not (root / "subsets").exists(), "a release carries no clip lists besides its catalog"
    for name in ["catalog.jsonl", "release.json", "sources.json"]:
        assert forbidden_tokens((root / name).read_text(encoding="utf-8")) == [], name
    assert sorted(json.loads((root / "release.json").read_text(encoding="utf-8"))["sources"]) == sorted(NAMED_SOURCES)
    assert sorted(json.loads((root / "sources.json").read_text(encoding="utf-8"))["sources"]) == sorted(NAMED_SOURCES)
    assert summary["clips"] == len(ids)
