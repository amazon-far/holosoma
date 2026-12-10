"""FastSAC's stand-in for disabled observation normalization accepts the normalizer's call arguments."""

from __future__ import annotations

import pytest
import torch

from holosoma.agents.fast_sac.fast_sac_utils import IdentityNormalization

pytestmark = pytest.mark.no_sim


def test_identity_normalization_accepts_update_argument() -> None:
    obs = torch.randn(4, 3)

    torch.testing.assert_close(IdentityNormalization()(obs, update=False), obs)
