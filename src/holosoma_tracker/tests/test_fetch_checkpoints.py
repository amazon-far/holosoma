from __future__ import annotations

import hashlib
import threading
from collections.abc import Iterator
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from holosoma_tracker import fetch_checkpoints

PUBLIC = {
    "holosoma_local.onnx": "21554e94a7fc81fbb7e04e3836addd01bc93fa03759a79ce4fbd56287a9d5b46",
    "holosoma_local_fastsac.onnx": "60da9bc2a20e8f3c3f561b7a3e8c36d4e1aaf21b725a3409b9d52b6e416a0aee",
    "holosoma_global_mocap.onnx": "b056983f8e109903d36f32266ac313c41243299993c9e8285a57f3b82809874a",
    "holosoma_global_superodom.onnx": "12fbe3ce71a911f2781051596d6aa4a777eac3f550b169c9a0886784e81d038e",
}
TAG = "holosoma-tracker-v9.9"


class _Release:
    """A local HTTP server laid out like a GitHub release download: ``<base>/<tag>/<file>``; records every GET."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.requests: list[str] = []
        release = self

        class Handler(SimpleHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802 (the http.server method name)
                release.requests.append(self.path)
                super().do_GET()

            def log_message(self, *_args: Any) -> None:
                return None

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), partial(Handler, directory=str(root)))
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.server.server_address[1]}"


@pytest.fixture
def release(tmp_path: Path) -> Iterator[tuple[_Release, dict[str, str]]]:
    files = {name: f"weights of {name}".encode() for name in PUBLIC}
    (tmp_path / "server" / TAG).mkdir(parents=True)
    for name, blob in files.items():
        (tmp_path / "server" / TAG / name).write_bytes(blob)
    server = _Release(tmp_path / "server")
    server.thread.start()
    try:
        yield server, {name: hashlib.sha256(blob).hexdigest() for name, blob in files.items()}
    finally:
        server.server.shutdown()
        server.server.server_close()


def test_the_shipped_sums_list_exactly_the_public_checkpoints() -> None:
    assert fetch_checkpoints.read_sums() == PUBLIC


def test_the_default_source_is_the_repository_release(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert fetch_checkpoints.DEFAULT_BASE_URL == "https://github.com/amazon-far/holosoma/releases/download"
    seen: list[str] = []

    def record(url: str, path: Path) -> None:
        seen.append(url)
        path.write_bytes(b"x")

    monkeypatch.delenv(fetch_checkpoints.TAG_ENV, raising=False)
    monkeypatch.delenv(fetch_checkpoints.BASE_URL_ENV, raising=False)
    with pytest.raises(fetch_checkpoints.FetchError, match="sha256"):
        fetch_checkpoints.fetch(["holosoma_local"], tmp_path, download=record)
    assert seen == [f"{fetch_checkpoints.DEFAULT_BASE_URL}/{fetch_checkpoints.DEFAULT_TAG}/holosoma_local.onnx"]


def test_fetch_downloads_verifies_and_reuses_the_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, release: tuple[_Release, dict[str, str]]
) -> None:
    server, sums = release
    monkeypatch.setattr(fetch_checkpoints, "read_sums", lambda: sums)
    monkeypatch.setenv(fetch_checkpoints.TAG_ENV, TAG)
    monkeypatch.setenv(fetch_checkpoints.BASE_URL_ENV, server.base_url)
    fetch_checkpoints.main(["all", "--dest", str(tmp_path / "ckpt")])
    assert sorted(server.requests) == sorted(f"/{TAG}/{name}" for name in PUBLIC)
    assert sorted(path.name for path in (tmp_path / "ckpt").iterdir()) == sorted(PUBLIC)
    # present and intact: not downloaded again; names work with or without the suffix
    paths = fetch_checkpoints.fetch(["holosoma_local", "holosoma_global_mocap.onnx"], tmp_path / "ckpt", sums=sums)
    assert len(server.requests) == len(PUBLIC)
    assert list(paths) == ["holosoma_local.onnx", "holosoma_global_mocap.onnx"]
    assert all(path.parent == tmp_path / "ckpt" for path in paths.values())


def test_fetch_rejects_a_file_whose_sha256_differs(tmp_path: Path, release: tuple[_Release, dict[str, str]]) -> None:
    server, sums = release
    (server.root / TAG / "holosoma_local.onnx").write_bytes(b"tampered")
    with pytest.raises(fetch_checkpoints.FetchError, match="sha256 .* differs from the released"):
        fetch_checkpoints.fetch(["holosoma_local"], tmp_path / "ckpt", tag=TAG, base_url=server.base_url, sums=sums)


def test_fetch_rejects_an_unknown_name(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], release: tuple[_Release, dict[str, str]]
) -> None:
    server, sums = release
    with pytest.raises(fetch_checkpoints.FetchError, match="unknown checkpoint 'holosoma_local_v0'"):
        fetch_checkpoints.fetch(["holosoma_local_v0"], tmp_path, tag=TAG, base_url=server.base_url, sums=sums)
    assert not server.requests
    with pytest.raises(SystemExit):
        fetch_checkpoints.main(["nonexistent", "--dest", str(tmp_path), "--tag", TAG, "--base-url", server.base_url])
    assert "unknown checkpoint" in capsys.readouterr().err


def test_only_web_and_file_urls_are_fetched(tmp_path: Path) -> None:
    with pytest.raises(fetch_checkpoints.FetchError, match="only https, http, file URLs"):
        fetch_checkpoints.url_download("ftp://example.invalid/holosoma_local.onnx", tmp_path / "holosoma_local.onnx")
    assert not list(tmp_path.iterdir())


def test_an_unpublished_release_says_so(tmp_path: Path, release: tuple[_Release, dict[str, str]]) -> None:
    server, sums = release
    with pytest.raises(fetch_checkpoints.FetchError, match="not published yet"):
        fetch_checkpoints.fetch(["all"], tmp_path / "ckpt", tag="no-such-tag", base_url=server.base_url, sums=sums)
    assert not list((tmp_path / "ckpt").iterdir())
