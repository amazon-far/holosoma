"""Fail a pull request that changes holosoma-inference under a version that has already been released.

A version counts as released once its ``holosoma-inference-v<version>`` tag exists. Run in CI on
pull requests, with tags fetched:

    python scripts/ci/check_version_bump.py --base origin/main --head HEAD

Tests, caches and ``*.md`` files are exempt. The ``skip-version-bump`` label turns the check off.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import PurePosixPath

import tomllib  # type: ignore[import-not-found]  # mypy targets 3.10; CI runs this script on 3.12

PYPROJECT = "src/holosoma_inference/pyproject.toml"
TAG_PREFIX = "holosoma-inference-v"
# The wheel ships the Python package plus the native extension built from holosoma_cpp.
SHIPPED = (
    "src/holosoma_inference/holosoma_inference/",
    "src/holosoma_inference/holosoma_cpp/",
    PYPROJECT,
)
_NOT_SHIPPED_DIRS = {"tests", "__pycache__"}
_NOT_SHIPPED_SUFFIXES = (".md",)


def is_shipped(path: str) -> bool:
    if not path.startswith(SHIPPED):
        return False
    return not (_NOT_SHIPPED_DIRS & set(PurePosixPath(path).parts)) and not path.endswith(_NOT_SHIPPED_SUFFIXES)


def read_version(pyproject_text: str | None) -> str | None:
    """Return the ``[project]`` version, or None if the file is absent."""
    if pyproject_text is None:
        return None
    return tomllib.loads(pyproject_text)["project"]["version"]


def _numeric(version: str) -> tuple[int, ...] | None:
    if not re.fullmatch(r"\d+(\.\d+)*", version):
        return None
    return tuple(int(part) for part in version.split("."))


def check(changed: list[str], base_version: str | None, head_version: str | None, released: bool) -> str | None:
    """Return why the change fails the gate, or None if it passes."""
    shipped = [path for path in changed if is_shipped(path)]
    if not shipped or base_version is None:
        return None
    if head_version == base_version:
        if not released:
            return None
        listed = "\n".join(f"  {path}" for path in shipped)
        return (
            f"holosoma-inference: {len(shipped)} shipped file(s) changed but the version is still {base_version}, "
            f"which is already released as {TAG_PREFIX}{base_version}:\n{listed}"
        )
    base, head = _numeric(base_version), _numeric(head_version or "")
    if base is not None and head is not None and head < base:
        return f"holosoma-inference: version went backwards, {base_version} -> {head_version}"
    return None


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], check=True, capture_output=True, text=True).stdout


def _show(commit: str, path: str) -> str | None:
    result = subprocess.run(["git", "show", f"{commit}:{path}"], capture_output=True, text=True, check=False)
    return result.stdout if result.returncode == 0 else None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base", required=True, help="the branch the pull request merges into")
    parser.add_argument("--head", default="HEAD")
    args = parser.parse_args(argv)

    merge_base = _git("merge-base", args.base, args.head).strip()
    changed = _git("diff", "--name-only", merge_base, args.head, "--").splitlines()
    base_version = read_version(_show(merge_base, PYPROJECT))
    head_version = read_version(_show(args.head, PYPROJECT))
    released = bool(base_version) and bool(_git("tag", "--list", f"{TAG_PREFIX}{base_version}").strip())
    failure = check(changed, base_version, head_version, released)
    print(f"holosoma-inference: {base_version} (released: {released}) -> {head_version}: {'FAIL' if failure else 'ok'}")
    if failure is None:
        return 0
    print(f"::error title=Version bump required::{failure.splitlines()[0]}")
    print(failure)
    print("Bump the version in the same pull request, or add the skip-version-bump label if nothing shipped changes.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
