"""IsaacSim physics randomization writers (mass / CoM / inertia / material).

These do not route through IsaacLab's ``mdp.randomize_rigid_body_*`` events: IsaacLab reads a gaussian's
two parameters as ``(mean, std)``, while holosoma configs give ``[lo, hi]`` bounds. Every draw goes through
the shared keyed :meth:`holosoma.utils.sampler.TermSampler.draw`, so a config means the same thing as on
MuJoCo and is reproducible per (term, env, episode).
"""

from __future__ import annotations

from typing import Literal, Sequence

import torch
from isaaclab.assets import Articulation, RigidObject
from isaaclab.envs import ManagerBasedEnv
from isaaclab.managers import SceneEntityCfg

from holosoma.utils.sampler import DistributionSpec, DistributionLike, TermSampler, quantiles


def _resolve_body_ids(asset: RigidObject | Articulation, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Resolve the body indices targeted by ``asset_cfg`` (CPU long tensor)."""
    if asset_cfg.body_ids == slice(None):
        if asset_cfg.body_names is not None:
            body_ids, _ = asset.find_bodies(asset_cfg.body_names)
            return torch.tensor(body_ids, dtype=torch.int, device="cpu")
        return torch.arange(asset.num_bodies, dtype=torch.int, device="cpu")
    return torch.tensor(asset_cfg.body_ids, dtype=torch.int, device="cpu")


def _cpu_env_ids(env: ManagerBasedEnv, env_ids: torch.Tensor | None) -> torch.Tensor:
    """``env_ids`` on CPU, or every env when ``None``."""
    return torch.arange(env.scene.num_envs, device="cpu") if env_ids is None else env_ids.cpu()


def _apply_operation(current: torch.Tensor, value: torch.Tensor, operation: str) -> torch.Tensor:
    """Combine ``current`` with ``value`` by ``operation`` ("add", "scale" or "abs")."""
    if operation == "add":
        return current + value
    if operation == "scale":
        return current * value
    if operation == "abs":
        return value
    raise ValueError(f"Unknown operation: '{operation}'. Use 'add', 'abs' or 'scale'.")


def _sample_columns(
    sampler: TermSampler,
    specs: Sequence[DistributionSpec],
    env_ids: torch.Tensor,
    body_ids: torch.Tensor,
    device: str | torch.device,
) -> torch.Tensor:
    """Keyed per-component draw -> ``[n_env, n_body, len(specs)]``.

    Each component (x/y/z for CoM, the 6 inertia components) gets its own int stream coord ``k`` so
    they stay on independent streams; ``body_ids`` are the stable per-body keys (passed as a ``[1,
    n_body]`` coord so they form the trailing dimension). Routes through the bound
    :class:`TermSampler`, so a per-component config (different bounds, or even a different
    ``kind``/explicit mean,std per component) is honored AND reproducible per (term, env, episode).
    """
    cols = [
        sampler.draw(spec, env_ids=env_ids, coords=(k, body_ids[None, :]), device=device)  # [n_env, n_body]
        for k, spec in enumerate(specs)
    ]
    return torch.stack(cols, dim=-1)  # [n_env, n_body, n_spec]


def randomize_rigid_body_mass(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | None,
    asset_cfg: SceneEntityCfg,
    mass: DistributionLike,
    operation: Literal["add", "abs", "scale"],
    sampler: TermSampler,
    axis: int = 0,
    min_mass: float = 1e-6,
    recompute_inertia: bool = True,
) -> None:
    """Randomize rigid-body mass, drawing through the bound keyed sampler.

    ``mass`` is a config range value ([lo, hi] pair / spec dict / DistributionSpec). Composes the
    perturbation onto the CURRENT live mass
    (add/scale; see the comment below), clamps to ``min_mass``, and — when ``recompute_inertia`` —
    rescales each body's inertia by the SAME factor its mass changed by THIS call (``m_after /
    m_before``). Unlike IsaacLab's event it draws from the project ``TermSampler`` — so gaussian /
    log_uniform mean the same thing here as on MuJoCo and the draw is reproducible per
    (term, env, episode).

    ``axis`` is the sampler STREAM coord (a plain int) so independent mass draws stay decorrelated — a
    link-mass SCALE and a base-mass ADD must use different stream coords, or a body in both lists (e.g.
    the torso) would get perfectly-correlated scale and add.

    ``recompute_inertia`` uses an explicit MULTIPLICATIVE ratio (not PhysX recompute-from-geometry),
    so it commutes with a separate inertia-shape DR term — order between the two does not matter,
    unlike a from-geometry recompute which would clobber a prior inertia scale.
    """
    spec = DistributionSpec.parse(mass)
    asset: RigidObject | Articulation = env.scene[asset_cfg.name]

    env_ids = _cpu_env_ids(env, env_ids)

    body_ids = _resolve_body_ids(asset, asset_cfg)

    # Compose onto the current live mass, as MuJoCo does (``current + random`` / ``current * random``).
    masses = asset.root_physx_view.get_masses()
    mass_before = masses[env_ids[:, None], body_ids].clone()

    # ``axis`` int coord = stream; body_ids as a [1, n_body] coord -> [n_env, n_body] to match the index.
    bias = sampler.draw(spec, env_ids=env_ids, coords=(axis, body_ids[None, :]), device=masses.device)

    masses[env_ids[:, None], body_ids] = _apply_operation(masses[env_ids[:, None], body_ids], bias, operation)

    masses[env_ids[:, None], body_ids] = masses[env_ids[:, None], body_ids].clamp(min=min_mass)
    asset.root_physx_view.set_masses(masses, env_ids)

    if recompute_inertia:
        # Scale inertia by the per-body mass ratio THIS call produced (commutes with inertia DR).
        ratios = masses[env_ids[:, None], body_ids] / mass_before.clamp(min=min_mass)
        inertias = asset.root_physx_view.get_inertias()
        if isinstance(asset, Articulation):
            inertias[env_ids[:, None], body_ids] *= ratios[..., None]
        else:
            inertias[env_ids] *= ratios
        asset.root_physx_view.set_inertias(inertias, env_ids)


def randomize_body_com(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | None,
    asset_cfg: SceneEntityCfg,
    specs: Sequence[DistributionSpec],
    operation: Literal["add", "abs", "scale"],
    sampler: TermSampler,
) -> None:
    """Randomize body center-of-mass by adding/scaling/setting a per-axis (x,y,z) sample.

    ``specs`` is one :class:`DistributionSpec` per axis. CoM is reset to ``env.default_coms`` before
    applying, so repeated calls compose from the original CoM. Draws through the bound keyed sampler,
    so gaussian (truncated to the band) and log_uniform behave identically to other backends and the
    draw is reproducible per (term, env, episode). Targets a single torso body (the per-axis sample is
    shared across any resolved bodies).
    """
    asset: RigidObject | Articulation = env.scene[asset_cfg.name]

    env_ids = _cpu_env_ids(env, env_ids)

    body_ids = _resolve_body_ids(asset, asset_cfg)
    assert body_ids.numel() == 1, (
        f"randomize_body_com expects a single body, got {body_ids.numel()} "
        f"(asset_cfg.body_names={asset_cfg.body_names!r}); CoM DR targets one body (the torso)."
    )

    coms = asset.root_physx_view.get_coms()
    coms[env_ids[:, None], body_ids] = env.default_coms[env_ids[:, None], body_ids].clone()

    bias = _sample_columns(sampler, specs, env_ids, body_ids, coms.device).to(torch.float)  # [n_env, 1, 3]
    coms[env_ids[:, None], body_ids, :3] = _apply_operation(coms[env_ids[:, None], body_ids, :3], bias, operation)

    asset.root_physx_view.set_coms(coms, env_ids)


def randomize_rigid_body_inertia(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | None,
    asset_cfg: SceneEntityCfg,
    specs: Sequence[DistributionSpec],
    operation: Literal["add", "scale", "abs"],
    sampler: TermSampler,
) -> None:
    """Randomize the rigid-body inertia tensor by scaling/adding/setting per-component samples.

    ``specs`` holds 6 :class:`DistributionSpec` in the order [Ixx, Iyy, Izz, Ixy, Iyz, Ixz]. The 3x3
    inertia is symmetric; off-diagonals are mirrored. Draws through the bound keyed sampler, so a
    gaussian or log_uniform scale config means the same thing as on MuJoCo and is
    reproducible per (term, env, episode).

    The inertia matrix is stored (PhysX) in the order Ixx, Iyx, Izx, Ixy, Iyy, Izy, Ixz, Iyz, Izz.
    """
    asset: RigidObject | Articulation = env.scene[asset_cfg.name]

    env_ids = _cpu_env_ids(env, env_ids)

    body_ids = _resolve_body_ids(asset, asset_cfg)

    inertias_original = asset.root_physx_view.get_inertias()  # (num_envs, 9) or (num_envs, num_bodies, 9)
    if inertias_original.ndim == 2:
        inertias = inertias_original.unsqueeze(1).clone()  # (num_envs, 1, 9)
    else:
        inertias = inertias_original.clone()  # (num_envs, num_bodies, 9)

    # Per-component sample, ordered [Ixx, Iyy, Izz, Ixy, Iyz, Ixz] -> (n_env, n_body, 6).
    inertia_random = _sample_columns(sampler, specs, env_ids, body_ids, inertias.device)

    # Size the bias to the env SUBSET (inertia_random has len(env_ids) rows), not the full view, so the
    # fill loop and the indexed apply below agree on dim 0 even when env_ids is a strict subset.
    inertias_bias = torch.ones(
        (inertia_random.shape[0], inertia_random.shape[1], 9),
        dtype=inertias.dtype,
        device=inertias.device,
    )
    diagonal_elements = [(0, 0), (1, 4), (2, 8)]  # Ixx, Iyy, Izz -> matrix slots 0,4,8
    off_diagonal_elements = [(3, 1, 3), (4, 7, 5), (5, 6, 2)]  # Ixy, Iyz, Ixz -> symmetric slot pairs

    for param_idx, matrix_idx in diagonal_elements:
        inertias_bias[:, :, matrix_idx] = inertia_random[:, :, param_idx]
    for param_idx, primary_idx, symmetric_idx in off_diagonal_elements:
        inertias_bias[:, :, primary_idx] = inertia_random[:, :, param_idx]
        inertias_bias[:, :, symmetric_idx] = inertias_bias[:, :, primary_idx]

    inertias[env_ids[:, None], body_ids] = _apply_operation(
        inertias[env_ids[:, None], body_ids], inertias_bias, operation
    )

    if inertias_original.ndim == 2:
        inertias = inertias.squeeze(1)

    asset.root_physx_view.set_inertias(inertias, env_ids)


def randomize_rigid_body_material(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | None,
    asset_cfg: SceneEntityCfg,
    static_friction: DistributionLike | None,
    dynamic_friction: DistributionLike | None,
    restitution: DistributionLike | None,
    num_buckets: int | None,
    sampler: TermSampler,
    make_consistent: bool = True,
    per_env: bool = False,
) -> None:
    """Randomize friction/restitution, bucketed or continuous, per shape or per env.

    Each channel is a config range value ([lo, hi] / spec dict / DistributionSpec), or ``None`` to keep
    each shape's spawned value; returns early if all three are ``None``.

    PhysX caps unique materials per scene (~64k), hence two knobs:
    - ``num_buckets``: an int fills that many materials with the spec's quantile values and assigns each
      shape a bucket (IsaacLab's mechanism, an ``n``-atom approximation of the distribution); ``None``
      draws continuously.
    - ``per_env``: ``False`` draws per shape; ``True`` draws one value per env, broadcast over its shapes.

    ``make_consistent`` clamps dynamic friction <= static friction, as PhysX expects. Every draw goes
    through the keyed ``sampler`` on distinct stream coords, so a seeded run is reproducible.
    """

    def _spec(leaf: DistributionLike | None) -> DistributionSpec | None:
        return None if leaf is None else DistributionSpec.parse(leaf)

    static_friction_spec = _spec(static_friction)
    dynamic_friction_spec = _spec(dynamic_friction)
    restitution_spec = _spec(restitution)
    channel_specs = (static_friction_spec, dynamic_friction_spec, restitution_spec)
    if all(spec is None for spec in channel_specs):
        return

    asset: RigidObject | Articulation = env.scene[asset_cfg.name]

    env_ids = _cpu_env_ids(env, env_ids)

    materials = asset.root_physx_view.get_material_properties()
    total_num_shapes = asset.root_physx_view.max_shapes
    samples = materials[env_ids].clone()  # (n_env, n_shapes, 3); start from current, overwrite chosen cols

    # ``per_env`` picks the shape coordinate: absent -> one draw per env, broadcast across shapes;
    # present (a [1, n_shapes] coord) -> an independent per-(env, shape) draw. The trailing shape
    # broadcast/assignment is identical either way.
    shape_ids = torch.arange(total_num_shapes)
    shape_coord: tuple[torch.Tensor, ...] = () if per_env else (shape_ids[None, :],)

    for k, spec in enumerate(channel_specs):
        if spec is None:
            continue
        if num_buckets is None:
            # Continuous: channel stream coords 0/1/2 keep the three columns decorrelated.
            drawn = sampler.draw(spec, env_ids=env_ids, coords=(k, *shape_coord))  # [n_env] or [n_env, n_shapes]
        else:
            # Bucketed: fill a per-channel bucket column with the spec's quantile values, shuffle it
            # with a KEYED permutation (distinct stream coord per channel so columns are not
            # rank-aligned — matches IsaacLab's independent per-column draw, reproducible per seed),
            # then pick a bucket via the keyed selection (stream coord 3, distinct from 0/1/2). Total
            # unique materials stay bounded at num_buckets.
            column = quantiles(spec, num_buckets, "cpu")[sampler.permute(num_buckets, (k,))]
            bucket_ids = sampler.draw_int(0, num_buckets - 1, env_ids=env_ids, coords=(3, *shape_coord))
            drawn = column[bucket_ids]
        samples[..., k] = drawn[:, None] if per_env else drawn  # broadcast per-env value over shapes

    if make_consistent and (static_friction_spec is not None or dynamic_friction_spec is not None):
        samples[..., 1] = torch.min(samples[..., 0], samples[..., 1])  # dynamic <= static (PhysX)

    materials[env_ids] = samples.to(materials.dtype)
    asset.root_physx_view.set_material_properties(materials, env_ids)
