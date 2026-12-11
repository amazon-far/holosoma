"""Unit tests for frequency-string -> decimation resolution (pure; no simulator)."""

from __future__ import annotations

import pydantic
import pytest

from holosoma.config_types.frequency import DecimationLike, resolve_decimation
from holosoma.config_types.sensor import CameraSensorConfig, SensorMountConfig
from holosoma.config_types.simulator import BridgeConfig, PhysxConfig, SimEngineConfig

pytestmark = pytest.mark.no_sim

# A minimal valid mount required on every camera.
_MOUNT = SensorMountConfig(target_kind="robot_link", target="pelvis")


# ----- resolve_decimation -----


def test_int_below_one_rejected() -> None:
    with pytest.raises(ValueError, match="must be >= 1"):
        resolve_decimation(0, 200, field="x")


def test_bool_rejected() -> None:
    # bool is an int subclass; must not pass through as a decimation.
    with pytest.raises(ValueError, match="bool"):
        resolve_decimation(True, 200, field="x")


@pytest.mark.parametrize(
    ("value", "base_hz", "expected"),
    [
        ("50Hz", 200, 4),
        (">60Hz", 200, 3),  # floor(200/60): achieved 66.7Hz >= target
        ("<60Hz", 200, 4),  # ceil(200/60): achieved 50Hz <= target
        ("  > 60 hz ", 200, 3),
        (" <60Hz ", 200, 4),
        ("  50 hz ", 200, 4),
        ("0.5Hz", 1, 2),
        (">400Hz", 200, 1),  # faster than base clamps to 1
        ("<400Hz", 200, 1),
    ],
)
def test_frequency_string_resolves(value: str, base_hz: float, expected: int) -> None:
    assert resolve_decimation(value, base_hz, field="x") == expected


@pytest.mark.parametrize("value", ["60Hz", "400Hz"])
def test_bare_frequency_requires_exact_divisor(value: str) -> None:
    with pytest.raises(ValueError, match="not exactly achievable"):
        resolve_decimation(value, 200, field="x")


def test_malformed_strings_rejected() -> None:
    for bad in ("50", "Hz", "50khz", "-50Hz", "fastHz"):
        with pytest.raises(ValueError, match="invalid"):
            resolve_decimation(bad, 200, field="x")


def test_zero_frequency_rejected() -> None:
    with pytest.raises(ValueError, match="positive"):
        resolve_decimation("0Hz", 200, field="x")


# ----- SimEngineConfig integration -----


def _sim(control_decimation: DecimationLike, fps: int = 200) -> SimEngineConfig:
    return SimEngineConfig(
        fps=fps,
        control_decimation=control_decimation,
        substeps=1,
        physx=PhysxConfig(solver_type=1, num_position_iterations=4, num_velocity_iterations=0),
    )


def test_sim_config_keeps_value_as_written_and_resolves_steps() -> None:
    cfg = _sim("50Hz")
    assert cfg.control_decimation == "50Hz"  # field holds what the user wrote
    assert cfg.control_decimation_steps == 4


def test_sim_config_rejects_bad_rate_at_construction() -> None:
    with pytest.raises(pydantic.ValidationError):
        _sim("banana")
    with pytest.raises(pydantic.ValidationError):
        _sim(0)


# ----- bridge configs -----


def test_bridge_config_rejects_bad_rate_at_construction() -> None:
    with pytest.raises(pydantic.ValidationError, match="transport_decimation"):
        BridgeConfig(transport_decimation="fast")
    with pytest.raises(pydantic.ValidationError, match="transport_decimation"):
        BridgeConfig(transport_decimation=0)


# ----- sensor configs -----


def test_camera_rejects_malformed_at_construction() -> None:
    with pytest.raises(ValueError, match="update_decimation"):
        CameraSensorConfig(mount=_MOUNT, update_decimation="20hz!")
