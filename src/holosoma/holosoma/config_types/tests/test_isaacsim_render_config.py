"""``IsaacSimRenderConfig.carb_settings``: the scalar ``kit_args`` settings applied over the rendering preset."""

from holosoma.config_types.simulator import IsaacSimRenderConfig


def test_carb_settings_type_scalar_settings_and_leave_the_rest_to_kit() -> None:
    config = IsaacSimRenderConfig(
        kit_args="--/rtx/sceneDb/ambientLightIntensity=0.0 --/rtx/post/aa/op=3 --/rtx/shadows/enabled=True "
        "--/rtx/rendermode=RaytracedLighting --/rtx/array=[1,2,3] --/rtx/quoted='a b' --/rtx/pair=1,2 "
        "--/rtx/empty= --/app/flag --ext-folder=/exts"
    )
    assert config.carb_settings() == {
        "/rtx/sceneDb/ambientLightIntensity": 0.0,
        "/rtx/post/aa/op": 3,
        "/rtx/shadows/enabled": True,
        "/rtx/rendermode": "RaytracedLighting",
    }
