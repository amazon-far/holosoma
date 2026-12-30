"""A Super Odometry run's saved config rebuilds its odometry corruption term with the configured models."""

from __future__ import annotations

from types import SimpleNamespace

from holosoma.utils.eval_utils import _experiment_config_from_saved
from holosoma_tracker.config_values.experiment import holosoma_global_superodom
from holosoma_tracker.terms.odometry import ODOMETRY_CORRUPTION_TERM, OdometryCorruption


def test_the_odometry_corruption_term_rebuilds_from_a_saved_config() -> None:
    saved = _experiment_config_from_saved(holosoma_global_superodom.to_serializable_dict())
    assert holosoma_global_superodom.randomization is not None and saved.randomization is not None
    configured = holosoma_global_superodom.randomization.setup_terms[ODOMETRY_CORRUPTION_TERM]
    reloaded = saved.randomization.setup_terms[ODOMETRY_CORRUPTION_TERM]
    assert isinstance(reloaded.params["error_model"], dict)  # a reloaded config holds the models as dicts

    built, expected = OdometryCorruption(reloaded, SimpleNamespace()), OdometryCorruption(configured, SimpleNamespace())

    assert built.error_model == expected.error_model
    assert built.dropout_model == expected.dropout_model
    assert built.crossfade == expected.crossfade
