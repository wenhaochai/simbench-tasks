"""Small software renderer for MuJoCo geoms (box, capsule, cylinder, sphere, plane-free):
painter's algorithm over triangles with cv2.fillConvexPoly. Used for masks (occlusion) and
as fallback video renderer when no OpenGL is available."""
import numpy as np, cv2
import mujoco

def _unit_mesh(kind, n=12):
    if kind == 'box':
        V = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
        F = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
        return V, F
    if kind == 'cyl':
        a = np.linspace(0, 2 * np.pi, n, endpoint=False)
        ring = np.stack([np.cos(a), np.sin(a)], 1)
        V = np.r_[np.c_[ring, -np.ones(n)], np.c_[ring, np.ones(n)]]
        F = [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)]
        F += [tuple(range(n - 1, -1, -1)), tuple(range(n, 2 * n))]
        return V, F
    if kind == 'sphere':
        nl = n // 2
        V = []
        for i in range(nl + 1):
            th = np.pi * i / nl
            for j in range(n):
                ph = 2 * np.pi * j / n
                V.append([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)])
        V = np.array(V)
        F = []
        for i in range(nl):
            for j in range(n):
                a, b = i * n + j, i * n + (j + 1) % n
                F.append((a, b, b + n, a + n))
        return V, F

MESH = {k: _unit_mesh(k) for k in ('box', 'cyl', 'sphere')}


def geom_faces(m, d, gid):
    """returns list of (Nx3 world polygon vertices) for a geom"""
    t = m.geom_type[gid]; s = m.geom_size[gid]; p = d.geom_xpos[gid]; R = d.geom_xmat[gid].reshape(3, 3)
    polys = []
    if t == mujoco.mjtGeom.mjGEOM_BOX:
        V, F = MESH['box']; W = (V * s) @ R.T + p
        polys = [W[list(f)] for f in F]
    elif t in (mujoco.mjtGeom.mjGEOM_CAPSULE, mujoco.mjtGeom.mjGEOM_CYLINDER):
        V, F = MESH['cyl']; W = (V * [s[0], s[0], s[1]]) @ R.T + p
        polys = [W[list(f)] for f in F]
        if t == mujoco.mjtGeom.mjGEOM_CAPSULE:
            Vs, Fs = MESH['sphere']
            for sgn in (-1, 1):
                Ws = (Vs * s[0] + [0, 0, sgn * s[1]]) @ R.T + p
                polys += [Ws[list(f)] for f in Fs]
    elif t == mujoco.mjtGeom.mjGEOM_SPHERE:
        Vs, Fs = MESH['sphere']; Ws = Vs * s[0] + p
        polys = [Ws[list(f)] for f in Fs]
    return polys


def collect(m, d, gids):
    polys, owner = [], []
    for g in gids:
        ps = geom_faces(m, d, g); polys += ps; owner += [g] * len(ps)
    return polys, owner


def render_ids(cam, polys, owner, shape=(480, 640), bg=-1, shift=2):
    """painter's algorithm id buffer. cam: object with proj(P)->(uv,z)."""
    ids = np.full(shape, bg, np.int32)
    if not polys: return ids
    allv = np.concatenate(polys); uv, z = cam.proj(allv)
    lens = [len(p) for p in polys]; idx = np.cumsum([0] + lens)
    depth = np.array([z[idx[i]:idx[i + 1]].mean() for i in range(len(polys))])
    order = np.argsort(-depth)
    sc = 1 << shift
    for i in order:
        zz = z[idx[i]:idx[i + 1]]
        if (zz < 0.05).any(): continue
        pts = np.round(uv[idx[i]:idx[i + 1]] * sc).astype(np.int32)
        if np.abs(pts).max() > 1e6: continue
        cv2.fillConvexPoly(ids, cv2.convexHull(pts), int(owner[i]), cv2.LINE_8, shift)
    return ids


def render_color(cam, polys, colors, img, light=np.array([0.3, 0.3, 0.9]), shift=2, cam_pos=None):
    """flat-shaded painter's render onto img (BGR uint8). colors: per-poly rgb 0..1"""
    if not polys: return img
    allv = np.concatenate(polys); uv, z = cam.proj(allv)
    lens = [len(p) for p in polys]; idx = np.cumsum([0] + lens)
    depth = np.array([z[idx[i]:idx[i + 1]].mean() for i in range(len(polys))])
    order = np.argsort(-depth)
    L = light / np.linalg.norm(light); sc = 1 << shift
    for i in order:
        zz = z[idx[i]:idx[i + 1]]
        if (zz < 0.05).any(): continue
        P = polys[i]
        nrm = np.cross(P[1] - P[0], P[2] - P[0]); nn = np.linalg.norm(nrm)
        if nn < 1e-12:
            nrm = np.cross(P[2] - P[0], P[-1] - P[0]); nn = np.linalg.norm(nrm) + 1e-12
        nrm = nrm / nn
        sh = 0.45 + 0.55 * abs(nrm @ L)
        c = np.clip(np.array(colors[i]) * sh, 0, 1) * 255
        pts = np.round(uv[idx[i]:idx[i + 1]] * sc).astype(np.int32)
        if np.abs(pts).max() > 1e6: continue
        cv2.fillConvexPoly(img, cv2.convexHull(pts), (int(c[2]), int(c[1]), int(c[0])), cv2.LINE_AA, shift)
    return img
