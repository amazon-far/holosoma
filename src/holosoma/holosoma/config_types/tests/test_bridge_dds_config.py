from __future__ import annotations

from dataclasses import field
from typing import Any

import pytest
from pydantic import ValidationError
from pydantic.dataclasses import dataclass

from holosoma.config_types.simulator import BridgeConfig
from holosoma.utils.config_registry import parse_config

pytestmark = pytest.mark.no_sim

_XML = ' \n<CycloneDDS><Domain Id="0"/></CycloneDDS>\t'


@dataclass(frozen=True)
class _SimulatorInit:
    bridge: BridgeConfig = field(default_factory=BridgeConfig)


@dataclass(frozen=True)
class _Simulator:
    config: _SimulatorInit = field(default_factory=_SimulatorInit)


@dataclass(frozen=True)
class _CLI:
    simulator: _Simulator = field(default_factory=_Simulator)


@pytest.mark.parametrize("value", ["", " \n\t\r", b"", b" \n\t\r"])
def test_bridge_dds_config_rejects_blank_after_type_normalization(value: Any) -> None:
    with pytest.raises(ValidationError, match="dds_config must be a non-empty inline XML string or None"):
        BridgeConfig(dds_config=value)


def test_bridge_dds_config_cli_spelling_and_byte_preservation() -> None:
    config = parse_config(_CLI, args=["--simulator.config.bridge.dds-config", _XML])
    assert config.simulator.config.bridge.dds_config == _XML
    assert config.simulator.config.bridge.domain_id == 0
    assert parse_config(_CLI, args=[]).simulator.config.bridge.dds_config is None
