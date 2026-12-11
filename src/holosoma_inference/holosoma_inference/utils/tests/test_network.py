"""Unit tests for holosoma_inference.utils.network."""

from holosoma_inference.utils import network


def _fake_sysfs(monkeypatch, tmp_path, states):
    for name, state in states.items():
        (tmp_path / name).mkdir()
        (tmp_path / name / "operstate").write_text(f"{state}\n")
    monkeypatch.setattr(network, "Path", lambda _: tmp_path)


def test_detect_robot_interface_returns_the_wired_nic_that_is_up(monkeypatch, tmp_path):
    _fake_sysfs(monkeypatch, tmp_path, {"lo": "up", "docker0": "up", "eth0": "down", "enp3s0": "up"})
    assert network.detect_robot_interface() == "enp3s0"


def test_detect_robot_interface_falls_back_to_loopback(monkeypatch, tmp_path):
    _fake_sysfs(monkeypatch, tmp_path, {"lo": "up", "wlan0": "up"})
    assert network.detect_robot_interface() == "lo"
