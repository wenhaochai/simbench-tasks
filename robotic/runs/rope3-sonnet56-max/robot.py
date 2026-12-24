"""Simple SO-100 shape model (boxes and jaw prisms) for occlusion and rendering. Colours are BGR."""
import numpy as np
import model as M

WHITE = (222, 224, 228)
WHITE2 = (200, 204, 210)
BLACK = (28, 28, 30)
GREEN = (10, 105, 80)
GREY = (120, 122, 128)
RED = (30, 30, 150)
PCB = (60, 120, 30)

_CUBE_F = np.array([(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1), (2, 3, 7), (2, 7, 6),
                    (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3)])


class Mesh:
    def __init__(self):
        self.v, self.f, self.c, self.n = [], [], [], 0

    def add(self, verts, faces, color):
        self.v.append(np.asarray(verts, float))
        self.f.append(np.asarray(faces) + self.n)
        self.c.append(np.tile(np.asarray(color, np.float32), (len(faces), 1)))
        self.n += len(verts)

    def box(self, origin, ex, ey, ez, lo, hi, color):
        """box lo..hi in the frame (ex, ey, ez) at origin"""
        v = [origin + ex * (hi[0] if i & 4 else lo[0]) + ey * (hi[1] if i & 2 else lo[1]) + ez * (hi[2] if i & 1 else lo[2])
             for i in range(8)]
        self.add(v, _CUBE_F, color)

    def prism(self, origin, ex, ey, ez, poly, z0, z1, color):
        """polygon (x, y) extruded along ez; z0, z1 may vary per vertex (tapered jaws)"""
        n = len(poly)
        z0 = np.broadcast_to(z0, n)
        z1 = np.broadcast_to(z1, n)
        v = [origin + ex * x + ey * y + ez * z for (x, y), z in zip(poly, z0)]
        v += [origin + ex * x + ey * y + ez * z for (x, y), z in zip(poly, z1)]
        f = []
        for i in range(1, n - 1):
            f += [(0, i, i + 1), (n, n + i + 1, n + i)]
        for i in range(n):
            j = (i + 1) % n
            f += [(i, j, n + j), (i, n + j, n + i)]
        self.add(v, f, color)

    def cylinder(self, centre, axis, radius, half, color, k=14):
        axis = axis / np.linalg.norm(axis)
        e1 = np.cross(axis, [0, 0, 1.0] if abs(axis[2]) < 0.9 else [1.0, 0, 0])
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(axis, e1)
        poly = [(radius * np.cos(t), radius * np.sin(t)) for t in np.linspace(0, 2 * np.pi, k, endpoint=False)]
        self.prism(centre, e1, e2, axis, poly, -half, half, color)

    def get(self):
        return np.concatenate(self.v), np.concatenate(self.f).astype(np.int32), np.concatenate(self.c)


def jaw_profiles(da, do, gap):
    """the quadrilaterals used for collisions (csim.cpp), in the tool (a, o) plane"""
    fixed = [(a + (da if a > -0.02 else 0), o + do) for a, o in M.JAW_FIXED]
    moving = [(a + (da if a > -0.02 else 0), o + do - (gap if a > -0.02 else 0)) for a, o in M.JAW_MOVING]
    return fixed, moving


def moving_point(a, o, phi):
    pa, po = M.JAW_PIVOT
    c, s = np.cos(phi), np.sin(phi)
    return pa + c * (a - pa) - s * (o - po), po + s * (a - pa) + c * (o - po)


def gripper(mesh, h, a, o, l, g, p):
    da, do, gap, lc = p['jaw_da'], p['jaw_do'], p['jaw_gap'], p['jaw_dl']
    # drawn thickness: the fitted collision width can exceed the real one, which would hide the green marks
    w = min(p['jaw_w'], 1.2)
    fixed, moving = jaw_profiles(da, do, gap)
    phi = M.JAW_K * g
    moving = [moving_point(x, y, phi) for x, y in moving]
    O = h + l * lc
    hw = lambda poly: np.array([0.0035 * w if x > -0.02 else 0.0095 * w for x, _ in poly])
    for poly in (fixed, moving):
        mesh.prism(O, a, o, l, poly, -hw(poly), hw(poly), WHITE)

    # green triangles on the camera side of both jaws, lying just above the tapered face
    def face(x):
        a_tip, a_base = 0.0105, -0.046
        u = min(max((a_tip - x) / (a_tip - a_base), 0.0), 1.0)
        return (0.0035 + 0.006 * u) * w + 0.0008

    def mark(apex, base, half):
        d = np.array(base) - np.array(apex)
        n = np.array([-d[1], d[0]]) / np.linalg.norm(d)
        tri = [apex, tuple(np.array(base) + n * half), tuple(np.array(base) - n * half)]
        mesh.add([O + a * q[0] + o * q[1] + l * face(q[0]) for q in tri], [(0, 1, 2)], GREEN)

    mark((M.F_APEX[0] + da, M.F_APEX[1] + do), (M.F_BASE[0], M.F_BASE[1] + do), 0.0048)
    pa, po = M.JAW_PIVOT
    shift = lambda q, ex: (pa + q[0] + ex[0], po + q[1] + ex[1])
    m_apex = moving_point(*shift(M.M_APEX, (da, do - gap)), M.JAW_PHI0 + phi)
    m_base = moving_point(*shift(M.M_BASE, (0.0, do - gap)), M.JAW_PHI0 + phi)
    mark(m_apex, m_base, 0.0046)
    # housing of the fixed jaw, servo and horn of the moving one
    pa, po = pa, po - M.BODY_O
    O = O + o * M.BODY_O
    mesh.prism(O, a, o, l, [(-0.046, -0.033), (-0.046, -0.008), (-0.098, -0.008), (-0.098, -0.022), (-0.072, -0.034)],
               -0.017, 0.016, WHITE)
    mesh.box(O, a, o, l, (-0.098, -0.008, -0.019), (-0.058, 0.030, 0.012), BLACK)
    horn = [(pa + 0.012 * np.cos(t), po + 0.011 * np.sin(t)) for t in np.linspace(0, 2 * np.pi, 12, endpoint=False)]
    mesh.prism(O, a, o, l, horn, 0.012, 0.0155, WHITE2)
    mesh.prism(O, a, o, l, [(-0.046, 0.0070), (-0.046, 0.0235), (-0.075, 0.031), (-0.082, 0.012)], 0.004, 0.012, WHITE)
    for dx, dy in ((0.006, 0.0), (-0.006, 0.0), (0.0, 0.006), (0.0, -0.006)):
        mesh.cylinder(O + a * (pa + dx) + o * (po + dy) + l * 0.0158, l, 0.0017, 0.0004, GREY, 8)


def arm(mesh, F, i, p, g):
    """the moving links; F = model.frames(joints), row i"""
    h, a, o, l = F['hand'][i], F['a'][i], F['o'][i], F['l'][i]
    radial, lat, up = F['radial'][i], F['lat'][i], np.array([0, 0, 1.0])
    pan, sh, el, wr = F['pan'][i], F['shoulder'][i], F['elbow'][i], F['wrist'][i]
    # turning shoulder block with its servo
    mesh.box(pan, radial, lat, up, (-0.022, -0.027, 0.062), (0.050, 0.027, 0.096), WHITE)
    mesh.box(pan, radial, lat, up, (0.006, -0.024, 0.094), (0.056, 0.024, 0.132), WHITE2)
    mesh.cylinder(sh + lat * 0.028, lat, 0.011, 0.002, BLACK)
    for p0, p1, wid in ((sh, el, 0.024), (el, wr, 0.022)):
        e = p1 - p0
        L = np.linalg.norm(e)
        e /= L
        n = np.cross(lat, e)
        for side in (-1, 1):  # two side plates and the web between them
            mesh.box(p0, e, lat, n, (-0.012, side * wid - 0.003, -0.015), (L + 0.012, side * wid + 0.003, 0.015), WHITE)
        mesh.box(p0, e, lat, n, (0.02, -wid, -0.008), (L - 0.028, wid, 0.008), WHITE2)
        mesh.box(p0, e, lat, n, (L - 0.028, -0.019, -0.016), (L + 0.016, 0.019, 0.016), BLACK)
        mesh.cylinder(p1 + lat * (wid + 0.004), lat, 0.010, 0.002, WHITE2)
    # wrist: pitch block, then the roll servo in front of the gripper housing
    e = a
    n = np.cross(lat, e)
    mesh.box(wr, e, lat, n, (-0.010, -0.019, -0.016), (0.030, 0.019, 0.016), WHITE)
    hb = h + o * M.BODY_O
    mesh.box(hb, a, o, l, (-0.135, -0.017, -0.017), (-0.096, 0.018, 0.017), BLACK)
    mesh.box(hb, a, o, l, (-0.104, -0.022, -0.021), (-0.096, 0.022, 0.021), WHITE)
    gripper(mesh, h, a, o, l, g, p)


def base(mesh):
    """static parts: the base of the arm and the board it stands on (never move)"""
    O = np.array([0.0, -0.02, 0.0])
    x, y, z = np.eye(3)
    mesh.box(O, x, y, z, (-0.052, -0.062, -0.002), (0.052, 0.045, 0.014), WHITE)
    mesh.box(O, x, y, z, (-0.036, -0.052, 0.014), (0.036, 0.030, 0.062), WHITE)
    mesh.box(O, x, y, z, (-0.070, -0.070, -0.014), (0.070, 0.055, -0.002), PCB)


def scene_mesh(F, i, g, p, static=True):
    mesh = Mesh()
    if static:
        base(mesh)
    arm(mesh, F, i, p, g)
    return mesh.get()
