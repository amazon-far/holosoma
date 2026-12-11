from __future__ import annotations

import mujoco  # type: ignore[import-not-found]
import numpy as np


def geom_names(model) -> list[str]:
    """Return the name of every geom, "" for unnamed ones."""
    return [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or "" for g in range(model.ngeom)]


def candidate_geom_pairs(model, data, threshold: float) -> set[tuple[int, int]]:
    """Run mj_collision with every geom margin set to threshold and return the (low, high) geom id pairs it reports.

    The model's margins are restored before returning. Kinematics in data must be current.
    """
    saved_margins = model.geom_margin.copy()
    model.geom_margin[:] = threshold
    mujoco.mj_collision(model, data)

    candidates = set()
    for k in range(data.ncon):
        c = data.contact[k]
        g1, g2 = int(c.geom1), int(c.geom2)
        if g1 < 0 or g2 < 0:
            continue
        candidates.add((min(g1, g2), max(g1, g2)))

    model.geom_margin[:] = saved_margins
    return candidates


def is_object_or_ground_pair(model, names: list[str], object_name: str, g1: int, g2: int) -> bool:
    """True if both geoms have collisions enabled and the pair involves the object or the ground.

    Object-ground pairs are excluded.
    """
    if model.geom_contype[g1] == 0 and model.geom_conaffinity[g1] == 0:
        return False
    if model.geom_contype[g2] == 0 and model.geom_conaffinity[g2] == 0:
        return False
    is_obj1, is_obj2 = object_name in names[g1], object_name in names[g2]
    is_ground1, is_ground2 = "ground" in names[g1], "ground" in names[g2]
    if (is_obj1 and is_ground2) or (is_ground1 and is_obj2):
        return False
    return is_obj1 or is_obj2 or is_ground1 or is_ground2


def _mesh_local_vf(model, geom_id):
    """Return local vertices and faces for a MuJoCo mesh geom."""
    mesh_id = int(model.geom_dataid[geom_id])  # Note: sometime geom does not have mesh, mesh_id will be -1

    v0, nv = int(model.mesh_vertadr[mesh_id]), int(model.mesh_vertnum[mesh_id])
    f0, nf = int(model.mesh_faceadr[mesh_id]), int(model.mesh_facenum[mesh_id])

    V = model.mesh_vert[v0 : v0 + nv].astype(np.float64, copy=True)

    F = model.mesh_face[f0 : f0 + nf].astype(np.int32, copy=True)

    return V, F


def _to_world(v_local, data, geom_id):
    """Transform local vertices to world using geom pose."""
    R = data.geom_xmat[geom_id].reshape(3, 3)
    t = data.geom_xpos[geom_id]

    return v_local @ R.T + t


def _world_mesh_from_geom(model, data, geom_id):
    V_local, F = _mesh_local_vf(model, geom_id)

    V_world = _to_world(V_local, data, geom_id)

    return V_world, F
