"""``IsaacSimRenderConfig.carb_settings``: the carb settings in ``kit_args`` that apply after the rendering preset."""

from holosoma.config_types.simulator import IsaacSimRenderConfig


def test_carb_settings_parse_the_kit_args_settings_and_skip_other_args() -> None:
    config = IsaacSimRenderConfig(
        kit_args="--/rtx/sceneDb/ambientLightIntensity=0.0 --/rtx/post/aa/op=3 --/rtx/shadows/enabled=true "
        "--/rtx/rendermode=RaytracedLighting --ext-folder=/exts --/app/flag"
    )
    assert config.carb_settings() == {
        "/rtx/sceneDb/ambientLightIntensity": 0.0,
        "/rtx/post/aa/op": 3,
        "/rtx/shadows/enabled": True,
        "/rtx/rendermode": "RaytracedLighting",
    }
