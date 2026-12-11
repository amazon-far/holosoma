"""Format x backend support matrix for scene rigid objects (pure, no simulator).

Every backend loads a different subset of the tri-format sibling fields
(usd_file / urdf_file / xml_file). This locks the FULL matrix in one place via the
shared selector: each SUPPORTED cell picks the right format+path (honouring per-backend
preference order), and each UNSUPPORTED cell raises a clear error naming what was
provided vs. what the backend supports — never silently dropped.

    backend    usd   urdf  xml
    -------    ---   ----  ---
    MuJoCo      x     ok   ok    (prefers xml over urdf)
    IsaacSim   ok     ok    x    (prefers usd over urdf)

Live spawn of the supported cells is covered per backend by test_scene_spawn_mujoco.py
(MuJoCo urdf+xml) and the scene_spawn_assert.py harness (IsaacSim usd+urdf).
"""

from __future__ import annotations

import pytest

from holosoma.config_types.scene import RigidObjectConfig
from holosoma.simulator.shared.asset_format import select_asset_format

# format -> the RigidObjectConfig kwarg that carries it, with a sample path.
_FIELD = {"usd": "usd_file", "urdf": "urdf_file", "xml": "xml_file"}
_PATH = {"usd": "a.usd", "urdf": "a.urdf", "xml": "a.xml"}

# Mirrors each backend's get_supported_scene_formats() (mujoco.py, isaacsim.py), which can't be
# imported without the simulator SDKs; update a row if that backend's list changes.
BACKENDS = {
    "mujoco": ["xml", "urdf"],
    "isaacsim": ["usd", "urdf"],
}
ALL_FORMATS = ["usd", "urdf", "xml"]


def _obj(fmt):
    return RigidObjectConfig(**{_FIELD[fmt]: _PATH[fmt]})


@pytest.mark.parametrize(("backend", "supported"), BACKENDS.items())
@pytest.mark.parametrize("fmt", ALL_FORMATS)
def test_single_format_cell(backend, supported, fmt):
    """Every (format, backend) cell: supported -> selected; unsupported -> loud error."""
    obj = _obj(fmt)
    if fmt in supported:
        chosen_fmt, chosen_path = select_asset_format(obj, supported)
        assert chosen_fmt == fmt
        assert chosen_path == _PATH[fmt]
    else:
        with pytest.raises(ValueError, match="but this backend loads") as ei:
            select_asset_format(obj, supported)
        msg = str(ei.value)
        # The message must name what was PROVIDED (the unsupported fmt) AND what the backend
        # loads (every supported fmt), with the contrasting wording — never silently dropped.
        # A vacuous/empty message would fail all of these.
        assert fmt in msg
        assert "but this backend loads" in msg
        assert all(s in msg for s in supported)
        assert "Set one of the supported formats" in msg


def test_object_with_no_asset_errors():
    """An object providing no asset file at all fails loud for every backend."""
    obj = RigidObjectConfig()
    for supported in BACKENDS.values():
        with pytest.raises(ValueError, match="(?i)none"):
            select_asset_format(obj, supported)


@pytest.mark.parametrize(
    ("backend", "fields", "expected"),
    [
        ("mujoco", {"urdf_file": "a.urdf", "xml_file": "a.xml"}, ("xml", "a.xml")),
        ("isaacsim", {"usd_file": "a.usd", "urdf_file": "a.urdf"}, ("usd", "a.usd")),
        # USD is unsupported on MuJoCo, so its urdf sibling is used rather than raising.
        ("mujoco", {"usd_file": "a.usd", "urdf_file": "a.urdf"}, ("urdf", "a.urdf")),
    ],
    ids=["mujoco-prefers-xml", "isaacsim-prefers-usd", "unsupported-falls-back-to-sibling"],
)
def test_format_preference(backend, fields, expected):
    """With several formats present, each backend picks its preferred supported one."""
    assert select_asset_format(RigidObjectConfig(**fields), BACKENDS[backend]) == expected
