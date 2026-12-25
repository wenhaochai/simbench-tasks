import numpy as np
from scene import ring, cup_profile, handle_parts, MUG_SHAPE

def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)

class Mesh:

    def __init__(self):
        self.v = []
        self.n = []
        self.c = []
        self.f = []
        self.nvert = 0

    def add(self, v, n, c, f):
        v = np.asarray(v)
        self.f.append(np.asarray(f, dtype=np.int32) + self.nvert)
        self.nvert += len(v)
        self.v.append(v)
        self.n.append(np.broadcast_to(n, v.shape))
        self.c.append(np.broadcast_to(c, v.shape))

    def poly(self, p, color):
        p = np.asarray(p)
        n = unit(np.cross(p[1] - p[0], p[2] - p[0]))
        self.add(p, n, color, [[0, i, i + 1] for i in range(1, len(p) - 1)])

    def finish(self):
        return tuple((np.ascontiguousarray(np.concatenate(a), dtype=dt) for a, dt in [(self.v, np.float64), (self.n, np.float64), (self.c, np.float64), (self.f, np.int32)]))

def rect(m, center, size, color):
    pts = np.array([np.array(center) + size * np.array([x, y, z]) for z in [-1, 1] for y in [-1, 1] for x in [-1, 1]])
    for face in [[0, 2, 3, 1], [4, 5, 7, 6], [0, 1, 5, 4], [1, 3, 7, 5], [3, 2, 6, 7], [2, 0, 4, 6]]:
        m.poly(pts[face], color)

def prism(m, poly, width, color, center=0.0, sidecols=None):
    # Polygon in x,z, extruded along the y axis.
    p = np.asarray(poly)
    a = np.c_[p[:, 0], np.full(len(p), center - width / 2), p[:, 1]]
    b = a.copy()
    b[:, 1] += width
    # Counterclockwise x,z gives an outward normal on the -y face.
    area = np.sum(p[:, 0] * np.roll(p[:, 1], -1) - p[:, 1] * np.roll(p[:, 0], -1))
    if area < 0:
        a = a[::-1]
        b = b[::-1]
    m.poly(a, color)
    m.poly(b[::-1], color)
    for j in range(len(p)):
        m.poly([a[j - 1], b[j - 1], b[j], a[j]], color if sidecols is None else sidecols)

def tube(m, a, b, rad, color, rad2=None, n=36, caps=True):
    if rad2 is None:
        rad2 = rad
    a, b = (np.asarray(a), np.asarray(b))
    axis = unit(b - a)
    u = unit(np.cross([0, 0, 1] if abs(axis[2]) < 0.85 else [0, 1, 0], axis))
    v = np.cross(axis, u)
    angles = np.arange(n) * 2 * np.pi / n
    norm = np.outer(np.cos(angles), u) + np.outer(np.sin(angles), v)
    p = a + rad * norm
    q = b + rad2 * norm
    side = unit(norm + axis * (rad - rad2) / np.linalg.norm(b - a))
    i = np.arange(n)
    j = (i + 1) % n
    m.add(np.vstack([p, q]), np.vstack([side, side]), color, np.vstack([np.stack([i, j, n + j], axis=1), np.stack([i, n + j, n + i], axis=1)]))
    if caps:
        m.poly(p[::-1], color)
        m.poly(q, color)

def mug_mesh(shape=MUG_SHAPE):
    m = Mesh()
    rb, rt, h = shape[:3]
    green = [0.64, 0.81, 0.395]
    inner = [0.62, 0.78, 0.37]
    lip = [0.79, 0.89, 0.57]
    profile = cup_profile(shape) + [(rt - 0.0017, h), (rt - 0.0025, h - 0.0015), (rb - 0.0028, 0.005), (rb - 0.005, 0.0038)]
    for i, ((r0, z0), (r1, z1)) in enumerate(zip(profile, profile[1:])):
        tube(m, [0, 0, z0], [0, 0, z1 + 1e-07], r0, green if i < 3 else lip if i < 6 else inner, r1, 64, False)
        if z1 < z0:
            m.n[-1] = -m.n[-1]
    m.poly(ring(profile[-1][0], profile[-1][1]), inner)
    m.poly(ring(rb - 0.002, 0)[::-1], green)
    for p in handle_parts(shape):
        prism(m, p[:4][:, [0, 2]], shape[4], green)
    return m.finish()
