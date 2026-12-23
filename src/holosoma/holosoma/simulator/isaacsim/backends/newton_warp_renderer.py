"""Keep Newton Warp camera visibility independent of the shared sensor BVH."""

from __future__ import annotations

import warp as wp
from isaaclab_newton.renderers.newton_warp_renderer import NewtonWarpRenderer
from newton import GeoType, ShapeFlags

_VISIBLE = wp.constant(int(ShapeFlags.VISIBLE))
_NO_GEOMETRY = wp.constant(int(GeoType.NONE))


@wp.kernel
def _mask_hidden_shapes(
    shape_types: wp.array(dtype=wp.int32),  # type: ignore[valid-type]
    shape_flags: wp.array(dtype=wp.int32),  # type: ignore[valid-type]
    visible_types: wp.array(dtype=wp.int32),  # type: ignore[valid-type]
) -> None:
    index = wp.tid()
    visible_types[index] = shape_types[index] if shape_flags[index] & _VISIBLE else _NO_GEOMETRY


class HolosomaNewtonWarpRenderer(NewtonWarpRenderer):
    """Hide collision-only shapes from camera rays while LiDAR can still hit them."""

    def initialize(self) -> None:
        super().initialize()
        model = self.backend.model
        if model._bvh_shape_flags_mask == int(ShapeFlags.VISIBLE):
            return

        # Lab 3.1's Newton ray caster adds collision shapes to the shared BVH.
        # Warp cameras use the same BVH without a visibility filter. Give the
        # camera its own types and leave the original types and BVH intact.
        assert self.newton_sensor is not None
        context = self.newton_sensor._render_context
        shape_types = context._get_shape_render_type
        visible_types = wp.empty(model.shape_count, dtype=wp.int32, device=model.device)

        def render_types() -> wp.array:
            wp.launch(
                _mask_hidden_shapes,
                dim=model.shape_count,
                inputs=[shape_types(), model.shape_flags],
                outputs=[visible_types],
                device=model.device,
            )
            return visible_types

        setattr(context, "_get_shape_render_type", render_types)
