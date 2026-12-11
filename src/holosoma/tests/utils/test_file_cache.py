"""Unit tests for file caching utilities.

This test suite focuses on internal protocol-agnostic functions to minimize
test count while maintaining comprehensive coverage. Protocol-specific logic
is tested minimally, as most bugs are in the core caching logic.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from holosoma.utils.file_cache import (
    _get_cache_path,
    _get_metadata_path,
    _get_protocol,
    _is_cache_valid,
    _is_remote_uri,
    _load_metadata,
    _save_metadata,
    cached_open,
    get_cached_file_path,
)
from holosoma.utils.wandb import parse_wandb_uri


@pytest.fixture
def temp_cache_dir(tmp_path, monkeypatch):
    """Use temporary directory for cache during tests."""
    cache_dir = tmp_path / "test_cache"
    cache_dir.mkdir()
    monkeypatch.setenv("HOLOSOMA_CACHE_DIR", str(cache_dir))
    return cache_dir


@pytest.fixture
def mock_smart_open(monkeypatch):
    """Mock smart_open for S3/HTTP downloads."""

    class MockFileReader:
        def __init__(self, content: bytes):
            self.content = content

        def read(self) -> bytes:
            return self.content

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

    def mock_open(uri: str, mode: str):
        mock_open.calls.append(uri)  # type: ignore[attr-defined]
        return MockFileReader(f"fake content for {uri}".encode())

    mock_open.calls = []  # type: ignore[attr-defined]

    # Mock the _get_smart_open function to return our mock
    mock_module = MagicMock()
    mock_module.open = mock_open

    def mock_get_smart_open():
        return mock_module

    monkeypatch.setattr("holosoma.utils.file_cache._get_smart_open", mock_get_smart_open)
    return mock_open


@pytest.fixture
def mock_wandb(monkeypatch):
    """Mock wandb API for checkpoint downloads."""

    downloads: list[str] = []

    class MockFile:
        def __init__(self, name: str):
            self.name = name

        def download(self, root: str, replace: bool = False):
            downloads.append(self.name)
            path = Path(root) / self.name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"fake wandb checkpoint content")

    class MockRun:
        def file(self, name: str):
            return MockFile(name)

    class MockApi:
        def run(self, path: str):
            return MockRun()

    # Mock the _get_wandb function
    mock_wandb_module = MagicMock()
    mock_wandb_module.Api = MockApi
    mock_wandb_module.downloads = downloads

    def mock_get_wandb():
        return mock_wandb_module

    monkeypatch.setattr("holosoma.utils.wandb.get_wandb", mock_get_wandb)
    return mock_wandb_module


class TestCacheInternals:
    """Test core caching logic - protocol-agnostic."""

    def test_cache_path_structure(self, temp_cache_dir):
        """Cache path follows expected structure."""
        # Use s3:// since fake:// protocol isn't recognized
        path = _get_cache_path("s3://bucket/file.npz")

        # Should be under cache dir
        assert temp_cache_dir in path.parents

        # Should have protocol subdirectory
        assert path.parent.name == "s3"

        # Should preserve extension
        assert path.suffix == ".npz"

    @pytest.mark.parametrize("content", [None, b"", b"some content"])
    def test_is_cache_valid_requires_content(self, tmp_path, content):
        """A missing or empty file is invalid; a file with content is valid."""
        cache_file = tmp_path / "file.txt"
        if content is not None:
            cache_file.write_bytes(content)
        assert _is_cache_valid(cache_file) == bool(content)

    @pytest.mark.parametrize(
        ("ttl_minutes", "age_seconds", "expected_valid"),
        [
            ("60", 7200, False),  # expired
            ("60", 1800, True),  # within TTL
            ("0", 10 * 365 * 24 * 3600, True),  # TTL 0 never expires
        ],
    )
    def test_ttl(self, tmp_path, monkeypatch, ttl_minutes, age_seconds, expected_valid):
        """Cache validity follows HOLOSOMA_CACHE_TTL_MINUTES against the metadata timestamp."""
        cache_file = tmp_path / "file.txt"
        cache_file.write_bytes(b"content")
        _save_metadata(cache_file, "s3://test/uri")

        metadata_path = _get_metadata_path(cache_file)
        metadata = json.loads(metadata_path.read_text())
        metadata["cached_at"] = time.time() - age_seconds
        metadata_path.write_text(json.dumps(metadata))

        monkeypatch.setenv("HOLOSOMA_CACHE_TTL_MINUTES", ttl_minutes)
        assert _is_cache_valid(cache_file) is expected_valid

    def test_metadata_save_and_load(self, tmp_path):
        """Metadata round-trips correctly."""
        cache_file = tmp_path / "file.txt"
        cache_file.write_bytes(b"test content")

        # Save metadata (use s3:// since fake:// isn't recognized)
        _save_metadata(cache_file, "s3://test/uri", {"extra": "info"})

        # Load and verify
        metadata = _load_metadata(cache_file)
        assert metadata is not None
        assert metadata["uri"] == "s3://test/uri"
        assert metadata["extra"] == "info"
        assert "cached_at" in metadata
        assert "cached_at_iso" in metadata
        assert "size_bytes" in metadata
        assert metadata["size_bytes"] == 12  # len(b"test content")
        assert metadata["protocol"] == "s3"

    def test_metadata_load_missing_file(self, tmp_path):
        """Loading metadata from non-existent file returns None."""
        cache_path = tmp_path / "nonexistent.txt"
        metadata = _load_metadata(cache_path)
        assert metadata is None

    def test_metadata_load_corrupted_file(self, tmp_path):
        """Loading corrupted metadata returns None and logs warning."""
        cache_path = tmp_path / "file.txt"
        meta_path = _get_metadata_path(cache_path)
        meta_path.write_text("not valid json{")

        metadata = _load_metadata(cache_path)
        assert metadata is None


class TestProtocolDetection:
    """Test protocol detection and classification."""

    def test_is_remote_uri_detection(self):
        """Correctly identify remote URIs."""
        assert _is_remote_uri("s3://bucket/file")
        assert _is_remote_uri("wandb://entity/project/run/file")
        assert _is_remote_uri("http://example.com/file")
        assert _is_remote_uri("https://example.com/file")

        assert not _is_remote_uri("/local/path")
        assert not _is_remote_uri("./relative/path")
        assert not _is_remote_uri("file.txt")

    def test_get_protocol_classification(self):
        """Correctly classify protocols."""
        assert _get_protocol("s3://bucket/file") == "s3"
        assert _get_protocol("wandb://e/p/r/f") == "wandb"
        assert _get_protocol("http://example.com") == "http"
        assert _get_protocol("https://example.com") == "https"
        assert _get_protocol("/local/path") == "local"
        assert _get_protocol("./relative") == "local"


class TestWandbUriParsing:
    """Test W&B-specific URI parsing."""

    def test_basic_wandb_uri_parsing(self):
        """Parse basic W&B URI."""
        uri = "wandb://entity/project/run_id/file.pt"
        run_path, file_name = parse_wandb_uri(uri)

        assert run_path == "entity/project/run_id"
        assert file_name == "file.pt"

    def test_wandb_uri_with_runs_keyword(self):
        """Parse W&B URI with 'runs' keyword."""
        uri = "wandb://entity/project/runs/run_id/file.pt"
        run_path, file_name = parse_wandb_uri(uri)

        assert run_path == "entity/project/run_id"
        assert file_name == "file.pt"

    def test_wandb_uri_with_nested_path(self):
        """Parse W&B URI with nested file path."""
        uri = "wandb://entity/project/run_id/checkpoints/best/model.pt"
        run_path, file_name = parse_wandb_uri(uri)

        assert run_path == "entity/project/run_id"
        assert file_name == "checkpoints/best/model.pt"

    def test_wandb_uri_invalid_format(self):
        """Reject invalid W&B URIs."""
        with pytest.raises(ValueError, match="Invalid wandb URI"):
            parse_wandb_uri("wandb://invalid")

        with pytest.raises(ValueError, match="Invalid wandb URI"):
            parse_wandb_uri("wandb://entity/project")

    def test_wandb_uri_wrong_protocol(self):
        """Reject non-wandb URIs."""
        with pytest.raises(ValueError, match="Not a wandb URI"):
            parse_wandb_uri("s3://bucket/file")


class TestLocalFilePaths:
    """Test handling of local file paths."""

    def test_package_prefixed_path_resolved(self):
        """Registered package prefixes use the shared path resolver."""
        result = get_cached_file_path("@holosoma/data/scene_objects/boxes/small_box.urdf")
        assert Path(result).is_absolute()
        assert Path(result).is_file()


class TestIntegrationWithMocks:
    """Integration tests with mocked downloaders."""

    def test_s3_download_and_cache(self, mock_smart_open, temp_cache_dir):
        """S3 file is downloaded and cached."""
        uri = "s3://bucket/data.npz"

        path1 = get_cached_file_path(uri)
        assert Path(path1).exists()
        assert temp_cache_dir in Path(path1).parents

        path2 = get_cached_file_path(uri)
        assert path1 == path2
        assert mock_smart_open.calls == [uri]

    def test_wandb_download_and_cache(self, mock_wandb, temp_cache_dir):
        """W&B file is downloaded and cached."""
        uri = "wandb://entity/project/run_id/model.pt"

        path1 = get_cached_file_path(uri)
        assert Path(path1).exists()
        assert temp_cache_dir in Path(path1).parents

        path2 = get_cached_file_path(uri)
        assert path1 == path2
        assert mock_wandb.downloads == ["model.pt"]

    def test_cached_open_context_manager(self, mock_smart_open, temp_cache_dir):
        """cached_open context manager works correctly."""
        uri = "s3://bucket/file.txt"

        with cached_open(uri, "rb") as f:
            content = f.read()

        assert content == f"fake content for {uri}".encode()

    def test_cache_disabled_via_parameter(self, mock_smart_open, temp_cache_dir):
        """use_cache=False bypasses cache."""
        uri = "s3://bucket/file.txt"

        # Download with cache disabled
        path = get_cached_file_path(uri, use_cache=False)

        # Should be in temp location, not cache
        assert temp_cache_dir not in Path(path).parents

    def test_cache_disabled_via_env_var(self, mock_smart_open, temp_cache_dir, monkeypatch):
        """HOLOSOMA_CACHE_ENABLED=false disables caching."""
        monkeypatch.setenv("HOLOSOMA_CACHE_ENABLED", "false")

        uri = "s3://bucket/file.txt"
        path = get_cached_file_path(uri)

        # Should be in temp location, not cache
        assert temp_cache_dir not in Path(path).parents
