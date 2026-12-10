"""Train a Holosoma tracker preset: ``python -m holosoma_tracker.train exp:holosoma-local ...``.

``holosoma.train_agent`` on the config :func:`holosoma_tracker.hooks.prepare_training` prepared. The preparation only
sets process-wide torch flags, which the process group and log setup of ``train`` leave unchanged.
"""

from __future__ import annotations

from holosoma.config_values.experiment import get_annotated_experiment_config
from holosoma.train_agent import train
from holosoma.utils.config_registry import parse_config
from holosoma_tracker.hooks import prepare_training


def main() -> None:
    # Pass the factory uncalled so parse_config builds it after plugins load.
    train(prepare_training(parse_config(get_annotated_experiment_config)))


if __name__ == "__main__":
    main()
