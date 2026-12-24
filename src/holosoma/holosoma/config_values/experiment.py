from dataclasses import replace
from typing import Annotated

import tyro

from holosoma.config_types.experiment import ExperimentConfig
from holosoma.config_types.plugin import RobotInitializationConfig, SceneHeightSensorConfig
from holosoma.config_types.sensor import RaycastTargetsConfig
from holosoma.config_values.loco.g1.experiment import g1_29dof, g1_29dof_fast_sac
from holosoma.config_values.loco.t1.experiment import t1_29dof, t1_29dof_fast_sac
from holosoma.config_values.scene import flat_ground, generated_heightfield, wbt_object_ground
from holosoma.config_values.terrain import terrain_off
from holosoma.config_values.wbt.g1.experiment import (
    g1_29dof_wbt,
    g1_29dof_wbt_fast_sac,
    g1_29dof_wbt_fast_sac_w_object,
    g1_29dof_wbt_w_object,
)
from holosoma.utils.config_registry import ConfigRegistry

EXPERIMENT_REGISTRY = ConfigRegistry(ExperimentConfig, group="holosoma.config.experiment")

_ground_colliders = RaycastTargetsConfig(include=("actor:ground",), geometry="collision")
for name, config in (
    ("g1_29dof", g1_29dof),
    ("g1_29dof_fast_sac", g1_29dof_fast_sac),
    ("t1_29dof", t1_29dof),
    ("t1_29dof_fast_sac", t1_29dof_fast_sac),
):
    EXPERIMENT_REGISTRY.add(
        name,
        replace(
            config,
            terrain=terrain_off,
            scene=generated_heightfield,
            plugin={
                **config.plugin,
                "heights": SceneHeightSensorConfig(targets=_ground_colliders),
                # The existing reset randomizer still supplies velocity jitter.
                "placement": RobotInitializationConfig(
                    targets=_ground_colliders, xy_jitter=config.terrain.terrain_term.spawn.xy_offset_range
                ),
            },
        ),
    )
    EXPERIMENT_REGISTRY.add(f"{name}_legacy_terrain", config)

for name, config, ground_scene in (
    ("g1_29dof_wbt", g1_29dof_wbt, flat_ground),
    ("g1_29dof_wbt_w_object", g1_29dof_wbt_w_object, wbt_object_ground),
    ("g1_29dof_wbt_fast_sac", g1_29dof_wbt_fast_sac, flat_ground),
    ("g1_29dof_wbt_fast_sac_w_object", g1_29dof_wbt_fast_sac_w_object, wbt_object_ground),
):
    EXPERIMENT_REGISTRY.add(name, replace(config, terrain=terrain_off, scene=ground_scene))
    EXPERIMENT_REGISTRY.add(f"{name}_legacy_terrain", config)


def get_annotated_experiment_config() -> type:
    """Return the ``exp:`` subcommand type."""
    return Annotated[  # type: ignore[return-value]  # Annotated[...] alias; mypy models it as object
        ExperimentConfig,
        tyro.conf.arg(
            constructor=tyro.extras.subcommand_type_from_defaults(
                {f"exp:{k.replace('_', '-')}": v for k, v in EXPERIMENT_REGISTRY.items()}
            )
        ),
    ]


from holosoma.utils.config_registry import (  # noqa: E402
    deprecated_defaults_alias as _deprecated_defaults_alias,
)

__getattr__ = _deprecated_defaults_alias(__name__, EXPERIMENT_REGISTRY)
