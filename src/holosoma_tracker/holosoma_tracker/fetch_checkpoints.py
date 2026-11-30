"""Download the released tracker checkpoints from their GitHub release and verify them.

    holosoma-tracker-fetch-checkpoints                      # all released files into ./checkpoints
    holosoma-tracker-fetch-checkpoints holosoma_local --dest ~/ckpt
    holosoma-tracker-fetch-checkpoints all --tag <release tag> --base-url <mirror>

The released files are the ones ``SHA256SUMS`` (next to this module) lists: one ``<name>.onnx`` per checkpoint,
attached to a GitHub release of the Holosoma repository and downloaded from ``<base url>/<tag>/<file>``. Each file is
checked against its sha256 there, and its local path is printed. A file that is already in ``--dest`` with the right
sha256 is not downloaded again. The tag comes from ``--tag``, else ``HOLOSOMA_CHECKPOINTS_TAG``, else the release this
package expects; the base URL from ``--base-url``, else ``HOLOSOMA_CHECKPOINTS_BASE_URL``, else the repository's release
downloads (any mirror with the same ``<tag>/<file>`` layout works, including ``file://``). Local files work everywhere
a checkpoint path is taken; this tool only fetches them.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import sys
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Sequence
from pathlib import Path

SHA256SUMS = Path(__file__).with_name("SHA256SUMS")
TAG_ENV = "HOLOSOMA_CHECKPOINTS_TAG"
BASE_URL_ENV = "HOLOSOMA_CHECKPOINTS_BASE_URL"
DEFAULT_TAG = "holosoma-tracker-v1.0"
DEFAULT_BASE_URL = "https://github.com/amazon-far/holosoma/releases/download"
TIMEOUT_S = 60.0
URL_SCHEMES = ("https", "http", "file")

Downloader = Callable[[str, Path], None]


class FetchError(RuntimeError):
    pass


def read_sums(path: Path = SHA256SUMS) -> dict[str, str]:
    """``{file name: sha256}`` of a ``sha256sum``-style file."""
    sums: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, name = line.split(maxsplit=1)
        sums[name.strip().lstrip("*")] = digest
    return sums


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_names(names: Sequence[str], sums: dict[str, str]) -> list[str]:
    """File names for ``names`` (``all``, ``<name>`` or ``<name>.onnx``), in the order of ``SHA256SUMS``."""
    if not names or "all" in names:
        return list(sums)
    by_stem = {Path(name).stem: name for name in sums}
    files = []
    for name in names:
        file = name if name in sums else by_stem.get(name)
        if file is None:
            raise FetchError(f"unknown checkpoint {name!r}; released: {', '.join(by_stem)}")
        files.append(file)
    return list(dict.fromkeys(files))


def url_download(url: str, path: Path) -> None:
    """Download ``url`` (``https``, ``http`` or ``file``) to ``path`` through a temporary file in the same directory."""
    if urllib.parse.urlsplit(url).scheme not in URL_SCHEMES:
        raise FetchError(f"{url}: only {', '.join(URL_SCHEMES)} URLs are supported")
    request = urllib.request.Request(url, headers={"User-Agent": "holosoma-tracker-fetch-checkpoints"})  # noqa: S310
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as temporary:
        try:
            with urllib.request.urlopen(request, timeout=TIMEOUT_S) as response:  # noqa: S310 (schemes checked above)
                shutil.copyfileobj(response, temporary)
        except BaseException:
            Path(temporary.name).unlink(missing_ok=True)
            raise
    Path(temporary.name).replace(path)


def fetch(
    names: Sequence[str],
    dest: Path,
    tag: str | None = None,
    base_url: str | None = None,
    download: Downloader | None = None,
    sums: dict[str, str] | None = None,
) -> dict[str, Path]:
    """Download and verify the named checkpoints into ``dest``; ``{file name: local path}``."""
    sums = read_sums() if sums is None else sums
    files = resolve_names(names, sums)
    tag = tag or os.environ.get(TAG_ENV) or DEFAULT_TAG
    base_url = (base_url or os.environ.get(BASE_URL_ENV) or DEFAULT_BASE_URL).rstrip("/")
    download = url_download if download is None else download
    dest.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for file in files:
        path = dest / file
        if not (path.is_file() and sha256_file(path) == sums[file]):
            url = f"{base_url}/{tag}/{file}"
            try:
                download(url, path)
            except urllib.error.HTTPError as error:
                if error.code == 404:
                    raise FetchError(
                        f"{file} of release {tag} is not published yet ({url}: HTTP 404); pass --tag or set {TAG_ENV}, "
                        "or use local files: every tool takes a checkpoint path"
                    ) from error
                raise FetchError(f"{url}: HTTP {error.code} {error.reason}") from error
            except (urllib.error.URLError, OSError) as error:
                raise FetchError(f"{url}: {error}") from error
        got = sha256_file(path)
        if got != sums[file]:
            raise FetchError(f"{path}: sha256 {got} differs from the released {sums[file]} (release {tag})")
        paths[file] = path
    return paths


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("names", nargs="*", default=["all"], help="checkpoint names (holosoma_local, ...) or all")
    parser.add_argument("--dest", type=Path, default=Path("checkpoints"), help="download directory (flat)")
    parser.add_argument("--tag", help=f"release tag (default: ${TAG_ENV}, else {DEFAULT_TAG})")
    parser.add_argument("--base-url", help=f"release download URL (default: ${BASE_URL_ENV}, else {DEFAULT_BASE_URL})")
    args = parser.parse_args(argv)
    try:
        paths = fetch(args.names, args.dest, tag=args.tag, base_url=args.base_url)
    except FetchError as error:
        print(f"holosoma-tracker-fetch-checkpoints: {error}", file=sys.stderr)
        raise SystemExit(1) from error
    for file, path in paths.items():
        print(f"{Path(file).stem}\t{path}")


__all__ = ["DEFAULT_BASE_URL", "DEFAULT_TAG", "SHA256SUMS", "FetchError", "fetch", "main", "read_sums", "resolve_names"]

if __name__ == "__main__":
    main()
