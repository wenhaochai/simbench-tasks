"""Small z-buffer rasteriser for MuJoCo geoms (no OpenGL needed)."""
import numpy as np, math
import mujoco


def raster(tris_uv, tris_z, ids, H=480, W=640, zbuf=None, idbuf=None, shade=None, img=None, colors=None):
    if zbuf is None: zbuf = np.full((H, W), np.inf, np.float32)
    if idbuf is None: idbuf = np.full((H, W), -1, np.int32)
    for t in range(len(ids)):
        p = tris_uv[t]; z = tris_z[t]
        if np.any(z <= 1e-3): continue
        x0 = max(int(math.floor(p[:, 0].min())), 0); x1 = min(int(math.ceil(p[:, 0].max())), W - 1)
        y0 = max(int(math.floor(p[:, 1].min())), 0); y1 = min(int(math.ceil(p[:, 1].max())), H - 1)
        if x1 < x0 or y1 < y0: continue
        (ax, ay), (bx, by), (cx, cy) = p
        den = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        if abs(den) < 1e-9: continue
        X, Y = np.meshgrid(np.arange(x0, x1 + 1) + 0.0, np.arange(y0, y1 + 1) + 0.0)
        l0 = ((by - cy) * (X - cx) + (cx - bx) * (Y - cy)) / den
        l1 = ((cy - ay) * (X - cx) + (ax - cx) * (Y - cy)) / den
        l2 = 1 - l0 - l1
        ins = (l0 >= -1e-6) & (l1 >= -1e-6) & (l2 >= -1e-6)
        if not ins.any(): continue
        zz = 1 / np.maximum(l0 / z[0] + l1 / z[1] + l2 / z[2], 1e-9)
        sub = zbuf[y0:y1 + 1, x0:x1 + 1]; sid = idbuf[y0:y1 + 1, x0:x1 + 1]
        upd = ins & (zz < sub)
        sub[upd] = zz[upd]; sid[upd] = ids[t]
        if img is not None:
            img[y0:y1 + 1, x0:x1 + 1][upd] = colors[t]
    return zbuf, idbuf


_BOX = np.array([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1], [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]], float)
_BOXF = np.array([[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]])


def box_tris(half, sub=1):
    if sub <= 1:
        return _BOX * half, _BOXF
    # subdivide each face into sub x sub quads (for lens distortion / big faces)
    V = []; F = []
    for ax in range(3):
        for sgn in (-1, 1):
            o = [a for a in range(3) if a != ax]
            base = len(V)
            for i in range(sub + 1):
                for j in range(sub + 1):
                    v = np.zeros(3); v[ax] = sgn
                    v[o[0]] = -1 + 2 * i / sub; v[o[1]] = -1 + 2 * j / sub
                    V.append(v * half)
            for i in range(sub):
                for j in range(sub):
                    a = base + i * (sub + 1) + j; b = a + 1; c = a + sub + 1; d = c + 1
                    F += [[a, b, d], [a, d, c]]
    return np.array(V), np.array(F)


def capsule_tris(r, hl, n=10):
    """capsule along z, half-length hl: approximated as an n-gon prism with pyramidal caps"""
    ang = np.linspace(0, 2 * math.pi, n, endpoint=False)
    ring = np.stack([r * np.cos(ang), r * np.sin(ang)], 1)
    V = [np.c_[ring, np.full(n, -hl)], np.c_[ring, np.full(n, hl)], [[0, 0, -hl - r], [0, 0, hl + r]]]
    V = np.concatenate(V)
    F = []
    for i in range(n):
        j = (i + 1) % n
        F += [[i, j, n + j], [i, n + j, n + i], [2 * n, j, i], [2 * n + 1, n + i, n + j]]
    return V, np.array(F)


def mesh_tris(m, gid):
    mid = m.geom_dataid[gid]
    va, vn = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
    fa, fn = m.mesh_faceadr[mid], m.mesh_facenum[mid]
    return m.mesh_vert[va:va + vn].copy(), m.mesh_face[fa:fa + fn].copy()


class GeomMeshes:
    def __init__(s, m, sub_names=()):
        s.local = {}
        for g in range(m.ngeom):
            t = m.geom_type[g]; sz = m.geom_size[g]
            name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ''
            if t == mujoco.mjtGeom.mjGEOM_BOX:
                s.local[g] = box_tris(sz, 3 if name in sub_names else 1)
            elif t == mujoco.mjtGeom.mjGEOM_CAPSULE:
                s.local[g] = capsule_tris(sz[0], sz[1])
            elif t == mujoco.mjtGeom.mjGEOM_CYLINDER:
                V, F = capsule_tris(sz[0], sz[1]); V[-2:, 2] = np.sign(V[-2:, 2]) * sz[1]; s.local[g] = (V, F)
            elif t == mujoco.mjtGeom.mjGEOM_MESH:
                s.local[g] = mesh_tris(m, g)

    def world_tris(s, gxpos, gxmat, geoms):
        T = []; I = []
        for g in geoms:
            if g not in s.local: continue
            V, F = s.local[g]
            W = gxpos[g] + V @ gxmat[g].reshape(3, 3).T
            T.append(W[F]); I.append(np.full(len(F), g))
        if not T:
            return np.zeros((0, 3, 3)), np.zeros(0, int)
        return np.concatenate(T), np.concatenate(I)


def render_ids(cam, T, I, H=480, W=640):
    uv = cam.proj(T.reshape(-1, 3)).reshape(-1, 3, 2)
    z = cam.tocam(T.reshape(-1, 3))[:, 2].reshape(-1, 3)
    zb, ib = raster(uv, z, I, H, W)
    return zb, ib
