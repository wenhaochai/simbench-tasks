"""Triangle meshes of the scene, and rasterisation."""
import numpy as np
from ctypes import c_int
from world import *

PURPLE, BLACK, GREEN, WHITE, DARK = [np.array(c, float) for c in ((112, 80, 222), (25, 25, 28), (25, 215, 130), (232, 242, 245), (38, 46, 54))]

def hull_box(c8):
    """8 corners ordered as bits (x,y,z) -> 12 triangles."""
    q = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    return np.array([[c8[a], c8[b], c8[c]] for f in q for a, b, c in ((f[0], f[1], f[2]), (f[0], f[2], f[3]))])

def box(lo, hi):
    return hull_box(np.array([[(lo, hi)[i][0], (lo, hi)[j][1], (lo, hi)[k][2]] for i in (0, 1) for j in (0, 1) for k in (0, 1)], float))

def frustum(secs):
    """Tapered blade from cross-sections (z, x_a, x_b, half_y)."""
    out = []
    for (z0, a0, b0, h0), (z1, a1, b1, h1) in zip(secs[:-1], secs[1:]):
        c = []
        for i in (0, 1):
            for j in (0, 1):
                for z, a, b, h in ((z0, a0, b0, h0), (z1, a1, b1, h1)):
                    c.append([(min(a, b), max(a, b))[i], (-h, h)[j], z])
        out.append(hull_box(np.array(c)))
    return np.concatenate(out)

def cylinder(p0, p1, r, n=20):
    p0, p1 = np.array(p0, float), np.array(p1, float)
    d = (p1 - p0) / np.linalg.norm(p1 - p0)
    a = np.cross(d, [0, 0, 1] if abs(d[2]) < 0.9 else [1, 0, 0]); a /= np.linalg.norm(a)
    b = np.cross(d, a)
    ring = [r * (np.cos(t) * a + np.sin(t) * b) for t in np.linspace(0, 2*np.pi, n+1)]
    tris = []
    for u, v in zip(ring[:-1], ring[1:]):
        tris += [[p0+u, p0+v, p1+v], [p0+u, p1+v, p1+u], [p0, p0+v, p0+u], [p1, p1+u, p1+v]]
    return np.array(tris)

def beam(a, b, side, hw, hh):
    """Box from point a to b with half sizes hw (along side) and hh."""
    d = b - a; d = d / np.linalg.norm(d)
    s = side - d * (d @ side); s /= np.linalg.norm(s)
    u = np.cross(d, s)
    return hull_box(np.array([(a, b)[i] + s*hw*(-1, 1)[j] + u*hh*(-1, 1)[k] for i in (0, 1) for j in (0, 1) for k in (0, 1)]))

def robot_mesh(P, q, g):
    """List of (triangles in world coordinates, colour)."""
    M = fk(q + joint_offsets(P))
    off = np.array([P['ox'], P['oy'], P['oz']])
    W = M[-1]
    def w(tr): return tr @ W[:3, :3].T + W[:3, 3] + off
    fixed, mov = jaw_sections(P)
    jo = np.array([P['jx'], P['jy'], P['jz']])
    fw = np.array([1.0, P['fw'], 1.0])
    parts = [(w(frustum(fixed) * fw + jo), PURPLE),
             (w(moving(P, frustum(mov).reshape(-1, 3), g).reshape(-1, 3, 3) * fw + jo), PURPLE),
             (w(box((-0.028, -0.019, -0.042), (0.030, 0.019, -0.004))), PURPLE),
             (w(box((-0.018, -0.0215, -0.038), (0.016, 0.0215, -0.012))), BLACK),
             (w(cylinder((0, 0, 0.002), (0, 0, -0.006), 0.026)), PURPLE),
             ]
    # wrist camera on its bracket: a tilted plate and the lens under it
    c = np.array([P['mx'], P['my'], P['mz']])
    a = P['mtilt']
    R = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    half = np.array([P['msx'], P['msy'], 0.008])
    plate = box(-half, half).reshape(-1, 3) @ R.T + c
    parts.append((w(plate.reshape(-1, 3, 3)), PURPLE))
    parts.append((w(beam(np.array([0.02, 0.004, -0.024]), c, np.array([0, 1.0, 0]), 0.011, 0.004)), PURPLE))
    parts.append((w(cylinder(c - R[:, 2] * 0.008, c - R[:, 2] * 0.022, 0.009)), BLACK))
    pos = [m[:3, 3] + off for m in M]
    lat = M[1][:3, 2]
    for i in (1, 2, 3):           # link bodies sit in the arm's mid plane, not at the joint frames
        pos[i] = pos[i] + lat * ((pos[4] - pos[i]) @ lat) * P['mid']
    side = M[1][:3, 2]           # axis of the pitch joints
    parts.append((beam(pos[3], pos[4], side, 0.022*P['armw'], 0.018), PURPLE))
    parts.append((cylinder(pos[3] - side*0.027, pos[3] + side*0.027, 0.018), PURPLE))
    parts.append((beam(pos[2], pos[3], side, 0.022*P['armw'], 0.016), PURPLE))
    parts.append((cylinder(pos[2] - side*0.028, pos[2] + side*0.028, 0.020), BLACK))
    parts.append((beam(pos[1], pos[2], side, 0.026*P['armw'], 0.016), PURPLE))
    parts.append((cylinder(pos[1] - side*0.030, pos[1] + side*0.030, 0.023), PURPLE))
    parts.append((beam(pos[0], pos[1], side, 0.022, 0.022), PURPLE))
    parts.append((box((0.0, -0.035, P['zf']), (0.075, 0.035, 0.055)), PURPLE))
    return parts

def pillar_mesh(P):
    out = []
    for y, z, xc, tc, rs, rc, xw in pillars(P):
        out.append((cylinder((xc + tc, y, z), (xw, y, z), rs), GREEN))
        out.append((cylinder((xc, y, z), (xc + tc, y, z), rc, 28), GREEN))
    return out

def band_mesh(P, X, cam):
    """Ribbon surface plus a thin slab along every row, so that it stays visible edge-on."""
    rows, N, _ = X.shape
    tr = []
    for r in range(rows - 1):
        a, b = X[r], X[r+1]
        a1, b1 = np.roll(a, -1, 0), np.roll(b, -1, 0)
        tr.append(np.stack([a, b, b1], 1)); tr.append(np.stack([a, b1, a1], 1))
    eye = -cam[0].T @ cam[1]
    h = P['thick'] / 2
    for r in (0, rows - 1):
        a, a1 = X[r], np.roll(X[r], -1, 0)
        n = np.cross(a1 - a, eye - a)
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
        n *= h
        tr.append(np.stack([a+n, a-n, a1-n], 1)); tr.append(np.stack([a+n, a1-n, a1+n], 1))
    return np.concatenate(tr)

LIGHT = np.array([-0.35, -0.25, 0.9]); LIGHT /= np.linalg.norm(LIGHT)

class Canvas:
    def __init__(self, W=640, H=480):
        self.W, self.H = W, H
        self.z = np.full((H, W), 1e9, np.float32)
        self.id = np.zeros((H, W), np.int32)
        self.shade = np.ones((H, W), np.float32)
    def draw(self, cam, tris, ident, shade=None, centre=(320, 240)):
        uvz = project(cam, tris)
        uvz[..., 0] += centre[0] - 320; uvz[..., 1] += centre[1] - 240
        uvz = np.ascontiguousarray(uvz)
        ids = np.full(len(tris), ident, np.int32)
        if shade is None:
            n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
            n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
            shade = 0.55 + 0.45 * np.abs(n @ LIGHT)
        shade = np.ascontiguousarray(shade, float)
        LIB.raster(ptr(uvz), c_int(len(tris)), ptr(ids), ptr(shade), c_int(self.W), c_int(self.H), ptr(self.z), ptr(self.id), ptr(self.shade))

def band_masks(P, X, joints, grip):
    cam = camera(P)
    occ = Canvas()
    for tr, _ in pillar_mesh(P):
        occ.draw(cam, tr, 1)
    out = np.zeros((len(X), 480, 640), bool)
    for i in range(len(X)):
        c = Canvas(); c.z[:] = occ.z; c.id[:] = occ.id
        for tr, _ in robot_mesh(P, joints[i], grip[i]):
            c.draw(cam, tr, 2)
        c.draw(cam, band_mesh(P, X[i], cam), 3)
        out[i] = c.id == 3
    return out
