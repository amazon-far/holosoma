"""MuJoCo lighting: ``light_setup.build_lights`` adds the scene's lights to the world spec.

Builds only the ``MjSpec`` (no sim launch), so it is fast. ``MujocoSceneManager`` still owns the
render visuals (``apply_render``).
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

# Collection imports every test module regardless of the -m marker, so guard the mujoco-only imports:
# in the isaacsim CI jobs (no mujoco installed) this skips the module instead of erroring.
pytest.importorskip("mujoco")

import mujoco

import holosoma.config_values.run_sim as run_sim_values
from holosoma.config_types.light import (
    DEFAULT_LIGHT_KEY,
    DefaultLightConfig,
    DistantLightConfig,
    DomeLightConfig,
    RectLightConfig,
    SphereLightConfig,
)
from holosoma.simulator.mujoco import light_setup
from holosoma.simulator.mujoco.scene_manager import MujocoSceneManager

# CPU MjSpec build with the classic-backend config (no Warp runtime) — mark it accordingly, matching
# the other spec-level mujoco tests. ``mujoco_classic`` implies the ``mujoco`` umbrella (see conftest).
pytestmark = pytest.mark.mujoco_classic


def _manager() -> MujocoSceneManager:
    # MujocoSceneManager annotates its arg as SimulatorConfig but reads .sim.fps off the inner
    # SimulatorInitConfig (.config); the real backend passes it with the same type: ignore.
    return MujocoSceneManager(run_sim_values.mujoco.config)  # type: ignore[arg-type]


def test_add_lighting_builds_supported_and_skips_unsupported() -> None:
    mgr = _manager()
    # Orientation is a 90° rotation about X: straight-down (-Z) becomes +Y, which the assertion checks
    # independently of the production math.
    lights = {
        "sun": DistantLightConfig(color=(0.9, 0.9, 0.8), orientation=(0.70710678, 0.70710678, 0.0, 0.0)),
        # High intensity, but MuJoCo lights have no scalar-intensity analogue: color alone sets diffuse,
        # so the diffuse assertion below must stay (1, 1, 1), unscaled by intensity.
        "lamp": SphereLightConfig(color=(1.0, 1.0, 1.0), intensity=5000.0, position=(1.0, 2.0, 3.0)),
        "panel": RectLightConfig(width=0.2, height=0.3),  # MuJoCo has no rect light -> skipped
        "off": SphereLightConfig(enabled=False),  # disabled -> skipped
    }
    light_setup.build_lights(mgr.world_spec, lights)

    added = list(mgr.world_spec.worldbody.lights)
    assert len(added) == 2  # sun (directional) + lamp (point); panel + off skipped
    directional = next(light for light in added if light.type == mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
    point = next(light for light in added if light.type == mujoco.mjtLightType.mjLIGHT_POINT)

    # Sphere -> point light at the configured position; color becomes diffuse (intensity is ignored).
    assert list(point.pos) == pytest.approx([1.0, 2.0, 3.0])
    assert list(point.diffuse) == pytest.approx([1.0, 1.0, 1.0])  # not scaled by intensity=5000

    # Distant -> directional light; color becomes diffuse; the orientation rotates -Z to +Y.
    assert list(directional.diffuse) == pytest.approx([0.9, 0.9, 0.8])
    assert list(directional.dir) == pytest.approx([0.0, 1.0, 0.0], abs=1e-6)


def test_default_light_keeps_headlight_and_authors_nothing() -> None:
    mgr = _manager()
    light_setup.build_lights(mgr.world_spec, {DEFAULT_LIGHT_KEY: DefaultLightConfig()})
    # The default rig keeps MuJoCo's headlight and authors no worldbody light (the default sentinel
    # maps to the headlight, not a MuJoCo light element).
    assert list(mgr.world_spec.worldbody.lights) == []
    assert mgr.world_spec.visual.headlight.active == 1


def test_empty_rig_turns_headlight_off() -> None:
    mgr = _manager()
    light_setup.build_lights(mgr.world_spec, {})
    # No default rig: the headlight is off, leaving only the scene's baked lights.
    assert list(mgr.world_spec.worldbody.lights) == []
    assert mgr.world_spec.visual.headlight.active == 0


def test_populated_rig_turns_headlight_off() -> None:
    mgr = _manager()
    light_setup.build_lights(mgr.world_spec, {"sun": DistantLightConfig()})
    # An authored rig is the sole source, so the headlight is off.
    assert mgr.world_spec.visual.headlight.active == 0
    assert len(list(mgr.world_spec.worldbody.lights)) == 1


def test_distant_light_mujoco_settings_reach_compiled_model_only_when_set() -> None:
    mgr = _manager()
    lights = {
        "sun": DistantLightConfig(
            ambient=(0.206, 0.206, 0.2145), specular=(0.0, 0.0, 0.0), position=(0.65, -0.15, 1.8)
        ),
        "lamp": SphereLightConfig(),
    }
    light_setup.build_lights(mgr.world_spec, lights)
    model = mgr.compile()
    default = mujoco.MjSpec().worldbody.add_light()

    assert model.light_ambient[0].tolist() == pytest.approx([0.206, 0.206, 0.2145])
    assert model.light_specular[0].tolist() == [0.0, 0.0, 0.0]
    assert model.light_ambient[1].tolist() == pytest.approx(list(default.ambient))
    assert model.light_specular[1].tolist() == pytest.approx(list(default.specular))
    assert model.light_pos[0].tolist() == pytest.approx([0.65, -0.15, 1.8])


@pytest.mark.parametrize("light_type", [DomeLightConfig, RectLightConfig, DefaultLightConfig])
def test_ambient_and_specular_are_rejected_on_lights_mujoco_does_not_build(light_type: type) -> None:
    with pytest.raises(ValidationError):
        light_type(ambient=(0.1, 0.1, 0.1))
