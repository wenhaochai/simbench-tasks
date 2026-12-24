"""Meshes of the scene and the z-buffered views of them."""
import ctypes
import numpy as np, cv2
import scene
from physics import LIB, _d, _i, _p


def raster(V, tris, ids, W, H, depth=None, idbuf=None):
    if depth is None:
        depth = np.full((H, W), 1e9, np.float32)
        idbuf = np.full((H, W), -1, np.int32)
    V, tris, ids = _d(V), _i(tris), _i(ids)
    LIB.raster(_p(V), ctypes.c_int(len(tris)), _p(tris), _p(ids), ctypes.c_int(W), ctypes.c_int(H), _p(depth), _p(idbuf))
    return depth, idbuf


def band_mesh(B, P):
    """closed thick ribbon through the node grid (N,R,3) -> vertices, triangles"""
    N, R = B.shape[:2]
    B = B.copy()
    # edge rows reach to the real width
    grow = max(P.get('draw_width', P['width']) - P['rowspan'], 0) / 2
    across = B[:, R - 1] - B[:, 0]
    across /= np.linalg.norm(across, axis=1, keepdims=True) + 1e-12
    B[:, 0] -= grow * across; B[:, R - 1] += grow * across
    tang = np.roll(B, -1, 0) - np.roll(B, 1, 0)
    nrm = np.cross(tang, across[:, None, :])
    nrm /= np.linalg.norm(nrm, axis=2, keepdims=True) + 1e-12
    h = P['render_thick'] / 2
    front, back = B + h * nrm, B - h * nrm
    V = np.concatenate([front.reshape(-1, 3), back.reshape(-1, 3)])
    idx = np.arange(N * R).reshape(N, R)
    nx = np.roll(idx, -1, 0)
    quads = []
    for off in (0, N * R):
        a, b, c, d = idx[:, :-1], nx[:, :-1], nx[:, 1:], idx[:, 1:]
        quads.append(np.stack([a, b, c, d], -1).reshape(-1, 4) + off)
    for r in (0, R - 1):
        quads.append(np.stack([idx[:, r], nx[:, r], nx[:, r] + N * R, idx[:, r] + N * R], -1))
    q = np.concatenate(quads)
    return V, np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])


def robot_mesh(M):
    """all robot boxes at link transforms M (NLINK,4,4) -> vertices, triangles, part index per triangle"""
    V, T, I = [], [], []
    for k, (name, link, v) in enumerate(scene.PARTS):
        V.append(v @ M[link][:3, :3].T + M[link][:3, 3])
        T.append(scene.TRIS + 8 * k); I.append(np.full(12, k))
    return np.concatenate(V), np.concatenate(T), np.concatenate(I)


def cylinder(c0, c1, r, n=32):
    a = c1 - c0; a = a / np.linalg.norm(a)
    u = np.cross(a, [0, 0, 1.0] if abs(a[2]) < 0.9 else [1.0, 0, 0]); u /= np.linalg.norm(u)
    v = np.cross(a, u)
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ring = r * (np.cos(th)[:, None] * u + np.sin(th)[:, None] * v)
    V = np.concatenate([c0 + ring, c1 + ring, [c0], [c1]])
    T = []
    for i in range(n):
        j = (i + 1) % n
        T += [(i, j, n + j), (i, n + j, n + i), (2 * n, j, i), (2 * n + 1, n + i, n + j)]
    return V, np.array(T)


def peg_mesh(P):
    S = scene.S
    ax = scene.AXIS
    out_v, out_t, n = [], [], 0
    for b in scene.pegs(P)[0]:
        tip = b - S['peg_len'] * ax
        neck = tip + P['peg_tc'] * ax
        for c0, c1, r in ((b, neck, S['peg_rs']), (neck, tip, S['peg_rc'])):
            V, T = cylinder(c0, c1, r)
            out_v.append(V); out_t.append(T + n); n += len(V)
    return np.concatenate(out_v), np.concatenate(out_t)


def band_masks(B, M, P, cam=None):
    """visible band pixels per frame. B (frames,N,R,3), M (frames,NLINK,4,4)"""
    cam = cam or scene.CAM
    W, H = cam.size
    pv, pt = peg_mesh(P)
    peg_depth, peg_id = raster(cam.project(pv), pt, np.zeros(len(pt), np.int32), W, H)
    out = np.zeros((len(B), H, W), bool)
    for k in range(len(B)):
        depth, ids = peg_depth.copy(), peg_id.copy()
        rv, rt, _ = robot_mesh(M[k])
        raster(cam.project(rv), rt, np.zeros(len(rt), np.int32), W, H, depth, ids)
        bv, bt = band_mesh(B[k], P)
        raster(cam.project(bv), bt, np.ones(len(bt), np.int32), W, H, depth, ids)
        out[k] = ids == 1
    return out
