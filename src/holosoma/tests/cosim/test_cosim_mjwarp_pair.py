"""An MJWarp render task renders exactly what an MJWarp head publishes over the co-sim bridge."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("mujoco")
pytest.importorskip("zmq")

pytestmark = pytest.mark.mujoco_warp
if not torch.cuda.is_available():
    pytest.skip("Co-simulation shares CUDA memory between processes", allow_module_level=True)

from tests.cosim.cosim_pair_roles import assert_loopback_pair, run_pair  # noqa: E402


def test_peer_images_become_the_head_remote_camera_data() -> None:
    sent, rendered = run_pair(2, "--loopback")
    outputs = ("loopback/rgb", "loopback/depth")

    assert_loopback_pair(sent, rendered)
    assert (
        rendered["episodes"]
        == sent["episodes"]
        == [
            ("episode_start", [0, 1]),
            ("episode_end", [1]),
            ("episode_start", [1]),
        ]
    )
    assert torch.equal(rendered["overview/rgb"], sent["overview/rgb"])  # the same camera rendered on both sides
    for output in outputs:
        assert torch.equal(sent[output], sent[output.replace("loopback", "overview")])
    # On both sides: the reset env matches the moved overview, and the other env keeps its frame.
    before, after = sent["reset"]
    for output in outputs:
        assert torch.equal(after[output][1], after[output.replace("loopback", "overview")][1])
        assert torch.equal(after[output][0], before[output][0])
