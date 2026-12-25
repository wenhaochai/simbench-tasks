"""Scene geometry shared by the simulator and the renderer: camera, UR5 + gripper visual model, mug tree."""
import numpy as np
import cv2

# ---------------- UR5 kinematics (published DH) ----------------
DH_A = [0, -0.425, -0.39225, 0, 0, 0]
DH_D = [0.089159, 0, 0, 0.10915, 0.09465, 0.0823]
DH_AL = [np.pi / 2, 0, 0, np.pi / 2, -np.pi / 2, 0]

def dh(th, d, a, al):
    ct, st = np.cos(th), np.sin(th); ca, sa = np.cos(al), np.sin(al)
    return np.array([[ct, -st * ca, st * sa, a * ct], [st, ct * ca, -ct * sa, a * st], [0, sa, ca, d], [0, 0, 0, 1]])

def fk(q):
    T = np.eye(4); Ts = [T]
    for i in range(6):
        T = T @ dh(q[i], DH_D[i], DH_A[i], DH_AL[i]); Ts.append(T)
    return Ts

# ---------------- camera ----------------
class Camera:
    def __init__(self, f, rvec, tvec, k1=0.0, cx=320.0, cy=180.0, W=640, H=360):
        self.f = float(f); self.R = cv2.Rodrigues(np.asarray(rvec, float))[0]; self.t = np.asarray(tvec, float)
        self.k1 = float(k1); self.cx = cx; self.cy = cy; self.W = W; self.H = H
    @staticmethod
    def look_at(eye, target, f, W=640, H=360, up=(0, 0, 1)):
        eye = np.asarray(eye, float); z = np.asarray(target, float) - eye; z /= np.linalg.norm(z)
        x = np.cross(z, up); x /= np.linalg.norm(x); y = np.cross(z, x)
        R = np.stack([x, y, z]); c = Camera(f, np.zeros(3), np.zeros(3), 0.0, W / 2, H / 2, W, H)
        c.R = R; c.t = -R @ eye; return c
    @property
    def center(self):
        return -self.R.T @ self.t
    def project(self, P):
        pc = np.asarray(P) @ self.R.T + self.t
        z = pc[..., 2]; zz = np.where(z > 1e-4, z, 1e-4)
        xn = pc[..., 0] / zz; yn = pc[..., 1] / zz
        s = 1 + self.k1 * (xn * xn + yn * yn)
        return self.f * xn * s + self.cx, self.f * yn * s + self.cy, z
    def ray(self, u, v):
        """unit ray (world) through pixel (ignores tiny distortion via 3 fixed-point iterations)"""
        xn, yn = (u - self.cx) / self.f, (v - self.cy) / self.f
        x0, y0 = xn, yn
        for _ in range(5):
            s = 1 + self.k1 * (x0 * x0 + y0 * y0); x0, y0 = xn / s, yn / s
        d = self.R.T @ np.array([x0, y0, 1.0]); return d / np.linalg.norm(d)

# ---------------- primitive meshes ----------------
def cyl_mesh(p0, p1, r, n=16):
    p0 = np.asarray(p0, float); p1 = np.asarray(p1, float)
    a = p1 - p0; a = a / np.linalg.norm(a)
    u = np.cross(a, [1, 0, 0])
    if np.linalg.norm(u) < 0.1: u = np.cross(a, [0, 1, 0])
    u /= np.linalg.norm(u); v = np.cross(a, u)
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ring = r * (np.cos(th)[:, None] * u + np.sin(th)[:, None] * v)
    V = np.vstack([p0 + ring, p1 + ring, p0, p1])
    F = []
    for i in range(n):
        j = (i + 1) % n
        F += [[i, j, n + j], [i, n + j, n + i], [2 * n, j, i], [2 * n + 1, n + i, n + j]]
    return V, np.array(F)

BOX_F = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
                  [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])

def hexa_mesh(V8):
    """8 vertices ordered as itertools.product((-1,1),(-1,1),(-1,1)) over (a,b,c)"""
    return np.asarray(V8, float), BOX_F.copy()

def box_verts(c, h, R=np.eye(3)):
    s = np.array([[a, b, cc] for a in (-1, 1) for b in (-1, 1) for cc in (-1, 1)], float)
    return np.asarray(c) + (s * h) @ np.asarray(R).T

# ---------------- robot visual model ----------------
def arm_cylinders(q, P):
    T = fk(q); O = [t[:3, 3] for t in T]; Z = [t[:3, 2] for t in T]
    C = []
    C.append((O[0], O[0] + 0.086 * Z[0], P['r_base']))
    C.append((O[0] + 0.03 * Z[0], O[1] + 0.065 * Z[0], P['r_sh']))
    C.append((O[1] - 0.01 * Z[1], O[1] + 0.195 * Z[1], P['r_j2']))
    C.append((O[1] + 0.13585 * Z[1], O[2] + 0.13585 * Z[1], P['r_ua']))
    C.append((O[2] - 0.04 * Z[2], O[2] + 0.19 * Z[2], P['r_el']))
    C.append((O[2] + 0.01615 * Z[2], O[3] + 0.01615 * Z[3], P['r_fa']))
    C.append((O[3] - 0.035 * Z[3], O[3] + 0.155 * Z[3], P['r_w']))
    C.append((O[4] - 0.05 * Z[4], O[4] + 0.135 * Z[4], P['r_w']))
    C.append((O[5] - 0.05 * Z[5], O[6], P['r_w']))
    C.append((O[6], O[6] + P['zc'] * Z[6], P['r_c']))
    return C, T[6]

def gripper_local(P):
    """gripper body boxes in flange frame: list of (centre, halfsize)"""
    return [(np.array([0, 0, (P['zb0'] + P['zb1']) / 2]), np.array([P['bx'], P['by'], (P['zb1'] - P['zb0']) / 2]))]

def finger_local(P, s):
    """finger (orange part) vertices in the finger frame (finger joint position = inner face x)."""
    V = []
    for a in (0, 1):
        for b in (-1, 1):
            for z in (P['fz0'], P['fz1']):
                w = P['fw0'] if z == P['fz0'] else P['fw1']
                V.append([s * a * w, b * P['fty'], z])
    return np.array(V)

def mount_local(P, s):
    """white finger mount block, finger frame"""
    c = np.array([s * P['mw'] / 2, 0, (P['zb1'] + P['fz0']) / 2 + 0.0])
    h = np.array([P['mw'] / 2, P['fty'] + 0.002, (P['fz0'] - P['zb1']) / 2 + 0.004])
    return c, h
