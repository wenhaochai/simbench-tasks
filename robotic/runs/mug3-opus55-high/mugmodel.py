"""Geometry of the mug: render mesh and collision primitives (mug frame: origin at bottom centre, z = axis, handle on +x)."""
import numpy as np

DEFAULT = dict(R0=0.036, R1=0.041, H=0.085, t=0.003, tb=0.004,
               hz0=0.020, hz1=0.075, hd=0.030, hb=0.008, hw=0.012)

def radius(p, z):
    return p['R0'] + (p['R1'] - p['R0']) * z / p['H']

def box_mesh(c, R, h):
    """box centred c, rotation R (3x3 columns=axes), half sizes h -> (V,F)"""
    s = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float)
    V = c + (s * h) @ R.T
    F = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
                  [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
    return V, F

def handle_boxes(p):
    """three boxes (centre, half sizes) in mug frame, axis aligned"""
    hz0, hz1, hd, hb, hw = p['hz0'], p['hz1'], p['hd'], p['hb'], p['hw']
    rt = radius(p, hz1 - hb / 2) - p['t']  # start a bit inside the wall
    rb = radius(p, hz0 + hb / 2) - p['t']
    xo = p['R1'] + hd  # outer face x
    B = []
    # top bar
    B.append((np.array([(rt + xo) / 2, 0, hz1 - hb / 2]), np.array([(xo - rt) / 2, hw / 2, hb / 2])))
    # bottom bar
    B.append((np.array([(rb + xo) / 2, 0, hz0 + hb / 2]), np.array([(xo - rb) / 2, hw / 2, hb / 2])))
    # outer vertical bar
    B.append((np.array([xo - hb / 2, 0, (hz0 + hz1) / 2]), np.array([hb / 2, hw / 2, (hz1 - hz0) / 2])))
    return B

def mesh(p=DEFAULT, n=40):
    R0, R1, H, t, tb = p['R0'], p['R1'], p['H'], p['t'], p['tb']
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    c, s = np.cos(th), np.sin(th)
    rings = [(R0, 0.0), (R1, H), (R1 - t, H), (R0 - t, tb)]
    V = []
    for r, z in rings:
        V.append(np.stack([r * c, r * s, np.full(n, z)], 1))
    V = np.vstack(V)
    F = []
    for a in range(3):
        for i in range(n):
            j = (i + 1) % n
            F.append([a * n + i, a * n + j, (a + 1) * n + j])
            F.append([a * n + i, (a + 1) * n + j, (a + 1) * n + i])
    # bottom outer and inner disks
    V = np.vstack([V, [[0, 0, 0], [0, 0, tb]]])
    cb, ci = len(V) - 2, len(V) - 1
    for i in range(n):
        j = (i + 1) % n
        F.append([cb, j, i])
        F.append([ci, 3 * n + i, 3 * n + j])
    F = [np.array(F)]
    Vs = [V]
    off = len(V)
    for cc, hh in handle_boxes(p):
        bv, bf = box_mesh(cc, np.eye(3), hh)
        Vs.append(bv); F.append(bf + off); off += len(bv)
    return np.vstack(Vs), np.vstack(F)

def collision_geoms(p=DEFAULT, n=20):
    """list of dicts for MJCF: wall boxes, bottom cylinder, handle boxes (mug frame)."""
    R0, R1, H, t, tb = p['R0'], p['R1'], p['H'], p['t'], p['tb']
    G = []
    slope = np.arctan2(R1 - R0, H)
    rm = (R0 + R1) / 2 - t / 2
    half_w = rm * np.tan(np.pi / n) * 1.02 + t / 2 * 0  # tangential half width
    L = np.hypot(H, R1 - R0)
    for i in range(n):
        a = 2 * np.pi * i / n
        # local frame: x radial (tilted), y tangential, z along wall
        er = np.array([np.cos(a), np.sin(a), 0]); et = np.array([-np.sin(a), np.cos(a), 0]); ez = np.array([0, 0, 1.])
        ezw = np.cos(slope) * ez + np.sin(slope) * er
        erw = np.cross(et, ezw)
        Rm = np.stack([erw, et, ezw], 1)
        c = er * rm + ez * H / 2
        G.append(dict(type='box', pos=c, R=Rm, size=np.array([t / 2, half_w, L / 2])))
    G.append(dict(type='cylinder', pos=np.array([0, 0, tb / 2]), R=np.eye(3), size=np.array([R0 - 0.0005, tb / 2])))
    for cc, hh in handle_boxes(p):
        G.append(dict(type='box', pos=cc, R=np.eye(3), size=hh))
    return G
