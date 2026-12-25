"""Procedural geometry for the tabletop scene. Colors are BGR."""
import numpy as np
from functools import lru_cache
from scipy.interpolate import CubicSpline
from mesh import Mesh, axes, grid, unit
from scene import base, knots, fk


ivory = [220, 219, 218]
plastic = [208, 208, 207]
dark = [22, 22, 23]
metal = [118, 121, 122]

@lru_cache(None)
def digit(side, width):
    m = Mesh()
    d = width*2
    # Tapered finger, anti-slip insert and triangular marker
    m.prism([(0, 0), (-1, -3.6), (-49, -18.4), (-52, -1), (-30, -.25)], d, ivory)
    m.prism([(-2, .18), (-3, -.9), (-35, -1), (-35, .18)], d-1, [189, 184, 175])
    for z in (-width-.12, width+.12):
        tri = [[-6, -4, z], [-49, -16.6, z], [-49, -3, z]]
        if z>0:
            tri = tri[::-1]
        m.face(tri, [20, 99, 75])
    if side == 0:
        m.prism([(-48, -1), (-47, -19), (-66, -24), (-92, -21), (-92, 1)], d+3, plastic)
        for z in (-1, 1):
            for x in [-62, -83]:
                m.cylinder((x, -9, z*width), (x, -9, z*(width+2)), 1.7, [65, 67, 71], .25)
    else:
        m.prism([(-46, -1), (-48, -18), (-79, -18), (-85, -11), (-85, -3), (-78, 0)], d, plastic)
        for z in (-1, 1):
            m.cylinder((-75, -9, z*(width-1)), (-75, -9, z*(width+1)), 9.7, ivory, 1)
            for x, y in [(x, y)for x in [-80, -70] for y in [-4, -14]]:
                m.cylinder((x, y, z*width), (x, y, z*(width+2)), 2.3, metal, .6, 10)
                m.cylinder((x, y, z*(width+1.7)), (x, y, z*(width+2.2)), 1.05, dark, 0, 6)
    return m.finish()

@lru_cache(None)
def wrist():
    m = Mesh()
    m.box([38, 0, 0], [64, 43, 41], ivory, 3.5)
    m.cylinder([-12, 0, 0], [16, 0, 0], 20, plastic, 2, 24)
    m.cylinder([1, 0, 0], [6, 0, 0], 20.4, dark, 1, 24)
    for z in [-1, 1]:
        m.box([37, -6, z*20], [42, 24, 4], dark, 1)
        for x in [23,35,47]:
            m.box([x, 12, z*20], [3, 11, 4], dark, .5, np.array([[.75, -.66, 0], [.66, .75, 0], [0, 0, 1]]))
    m.box([74, -1, 0], [7, 63, 36], ivory, 2)
    m.box([91, 6, -6], [29, 48, 25], dark, 2.4)
    m.box([90, -21, -2], [33, 23, 29], plastic, 2)
    m.cylinder([91, -34, 0], [91, -31, 0], 6, [134, 165, 186], .4)
    m.cylinder([91, -34, 0], [91, -33.6, 0], 4, [85, 130, 158])
    m.cylinder([91, 13, 4], [91, 13, 11], 8, metal, 1)
    for y in [-24,19]:
        m.cylinder([72, y, 0], [79, y, 0], 2, metal)
    for i, c in enumerate([[22, 24, 28], [40, 37, 152], [170, 171, 178]]):
        m.wire([(20, -22, 7+i*1.6), (32, -22, 23+i*1.6), (62, -11, 23+i*1.5), (78, -7, 21+i), (103, -5, 17+i), (93, 8, 10)], .96, c)
    return m.finish()

def bolts(m, x, y, z=21):
    for d in (-1, 1):
        a = np.array([x, y, z*d])
        m.cylinder(a, a+[0, 0, d*1.5], 2.4, metal, .4, 10)
        m.cylinder(a+[0, 0, d*1.5], a+[0, 0, d*1.6], 1.15, dark, 0, 6)

@lru_cache(None)
def link(length, arm):
    m = Mesh()
    l = length
    m.box([l*.5, 0, 0], [l-14, 34, 33], ivory, 4.)
    for x in (0, l):
        m.cylinder([x, 0, -18], [x, 0, 18], 18, plastic, 2.5, 24)
    m.box([l-16, 0, 0], [43, 38, 35], dark, 3)
    for z in [-1, 1]:
        m.box([l*.53, 1, z*18.5], [l-3, 31, 6], ivory, 2.6)
        for x in [0, l]:
            m.cylinder([x, 0, z*16], [x, 0, z*22], 17, plastic, 2, 24)
            m.cylinder([x, 0, z*22], [x, 0, z*23], 10, ivory, .8)
        for i in range(4):
            m.cylinder([37+i*10, 0, z*21.5], [37+i*10, 0, z*21.8], 2.2, [69, 72, 76])
    for x in [0, l]:
        for a in np.arange(0,2*np.pi,1.57)[:4]:
            bolts(m, x+6*np.cos(a), 6*np.sin(a), 22)
    for i, c in enumerate([dark, [46, 44, 134], dark]):
        m.wire([[0, -16, 5+i*1.6], [36, -21, 11+i*1.6], [l*.7, -22, 10+i*1.6], [l, -17, 3+i*1.6]], 1.22, c)
    return m.finish()

@lru_cache(None)
def stand():
    m = Mesh()
    green = [95, 137, 49]
    m.box([0, 18, 6], [92, 112, 12], ivory, 4)
    m.box([0, 18, 34], [60, 76, 48], plastic, 6)
    for x in (-42, 42):
        m.box([x, 50, 8], [15, 66, 16], green, 2)
        for y in [24,57]:
            m.cylinder([x, y, 15], [x, y, 17], 3.7, metal, .6)
    m.box([0, 12, 54], [68, 73, 8], ivory, 2)
    m.box([0, 9, 61], [54, 46, 11], dark, 2)
    m.box([2, -17, 45], [78, 48, 8], [118, 156, 191], 1)
    m.box([39, -17, 32], [10, 70, 46], plastic, 1.8)
    m.box([18, -36, 30], [32, 31, 33], ivory, 2)
    m.box([39, -51, 36], [32, 27, 35], [26, 26, 25], 2)
    m.box([41, -56, 17], [31, 20, 3], green, 1)
    for x in [31,49]:
        m.cylinder([x, -66, 15], [x, -69, 15], 6, metal, 1)
    # power socket, board headers and fasteners
    m.box([36, -60, 40], [24, 13, 25], [37, 38, 35], .65)
    for x in (32, 48):
        m.cylinder([x, -67, 16], [x, -70, 16], 4.6, green, .5)
        m.cylinder([x, -70, 16], [x, -71, 16], 2.3, metal, .6)
    for z in (37, 41, 45, 49):
        m.box([30, -65, z], [17, 5, 1], dark, .3)
    for x in (-32, -39):
        for y in [-30, 36]:
            m.cylinder([x, y, 11], [x, y, 13], 3.6, metal, .8)
    m.cylinder([-33, 48, 55], [-33, 48, 61], 10, dark, 1)
    m.wire([[44, -64, 44], [59, -70, 25], [53, -76, 23], [30, -69, 34]], 1.7, dark)
    m.wire([[-8, 65, 48], [-42, 83, 39], [-59, 109, 16], [-96, 118, 4], [-137, 212, 4]], 3, dark)
    return m.finish()

@lru_cache(None)
def turret():
    m = Mesh()
    m.box([10, 0, -38], [62, 55, 31], ivory, 3)
    m.box([20, 0, -8], [36, 35, 47], dark, 2)
    for side in [-1, 1]:
        m.box([20, side*21, -10], [50, 8, 48], ivory, 2.4)
        m.cylinder([30, side*21, 0], [30, side*27, 0], 16, ivory, 2)
        for a in [0, 1.57, 3.14, 4.71]:
            x, z = 30+10*np.cos(a), 10*np.sin(a)
            m.cylinder([x, side*27, z], [x, side*28, z], 1.94, metal, .5, 10)
        for i in range(4):
            for j in range(2):
                m.cylinder([3+i*8, side*24, -33-j*9], [3+i*8, side*28, -33-j*9], 1.75, [89, 82, 75], .25)
    return m.finish()

def robot(q, f, params, full):
    h, O, sh, e, N = [v[0] for v in fk(q[None], params['offset'])]
    m = Mesh()
    for i in (0,1):
        m.add(digit(i, params['width']), f[i, 0], f[i, 1:])
    m.add(wrist(), h, O)
    if full:
        pos = base+[0, -45.2, 0]
        m.add(stand(), pos, np.eye(3))
        axis = np.cross(N, [0, 0, 1])
        m.add(turret(), pos+[0, 0, 119], np.array([axis, N, [0, 0, 1]]))
        for i, (a, b) in enumerate([(sh, e), (e, h)]):
            D = unit(b-a)
            m.add(link([116., 135.][i], i), a, np.array([D, np.cross(N, D), N]))
        m.wire([pos+[-21, 60, 39], pos+[-41, 28, 56], pos+[-43, -13, 69], sh-27*N+[0, -15, -38]], 2.4, dark)
        m.wire([e-15*N+[0, 0, 13], (e+h)*.5-23*N+[0, 0, 21], h-25*N+[0, 0, 8], h+O[0]*25-O[1]*19+O[2]*13], 1.8, dark)
    return m.finish()

yarn = [135, 184, 190]
fibre = [163, 201, 204]
@lru_cache(None)
def knot():
    m = Mesh(1)
    # Two interleaved turns of cord around the core.
    t = np.linspace(0, 2*np.pi, 40)
    for i in (-1, 1):
        path = np.c_[4.95*np.cos(t), 4.95*np.sin(t), 2.7*i+1.85*np.sin(t*2)+1.45*np.cos(t)]
        m.tube(path, 3.18, [129+6*i, 174+5*i, 188+6*i], 10)
    return m.finish()

@lru_cache(None)
def fray():
    m = Mesh(1)
    rng = np.random.default_rng(42)
    for i in range(32):
        t = np.linspace(0, 1, 6)[:, None]
        a = rng.uniform(0, 6.28)
        d = np.array([np.cos(a), np.sin(a)])
        p = np.c_[d*(rng.uniform(.4, 2.55)+t**1.5*rng.uniform(1., 5.2))+rng.normal(0, .39, (6, 2)), t*rng.uniform(10., 17.)-14.]
        m.tube(p, np.linspace(.96, .52, len(p)), np.array(fibre)*rng.uniform(.89, 1.08), 5)
    return m.finish()

@lru_cache(None)
def nut():
    m = Mesh(1)
    a = np.pi/6+np.arange(6)*np.pi/3
    def ring(r, z):return np.c_[r*np.cos(a), r*np.sin(a), np.full(6, z)]
    rings = [ring(r, z) for r, z in [(5.35, -5.8), (10.6, -5.8), (11.85, -4.5), (11.85, 4.5), (10.6, 5.8), (5.35, 5.8), (4.7, 5.1), (4.7, -5.1), (5.35, -5.8)]]
    for j, (u, v) in enumerate(zip(rings, rings[1:])):
        for i in range(6):
            m.face([u[i-1], u[i], v[i], v[i-1]], ([36, 37, 39] if j in (0, 4) else [42, 44, 47] if j in (1, 3) else [25, 26, 27] if j == 2 else [14, 14, 14]))
    return m.finish()

def rope(X, s, full=True):
    m = Mesh(1)
    p = X[:-1]
    spline = CubicSpline(np.arange(27), p)
    u = np.linspace(.55, 25.45, 138)
    center = spline(u)
    z = unit(spline(u, 1))
    x = unit(np.cross(z, [0, 0, 1]))
    y = unit(np.cross(z, x))
    # Rope fibre ridges
    if full:
        t = np.arange(18)*np.pi/9
        angle = t[None, :]+u[:, None]*3.6
        dr = (3.31+.16*np.cos(t*3))[:, None]
        n = np.cos(angle)[..., None]*x[:, None]+np.sin(angle)[..., None]*y[:, None]
        rgb = (.99+.055*np.cos(3*t))[:, None]*yarn
        m.put(center[:, None]+n*dr, n, np.tile(rgb, (len(u), 1)), grid(len(u), len(t)))
    else:
        m.tube(center, 3.4, yarn, 10, (x, y))
    for k in knots:
        a = unit(spline(k, 1))
        b = unit(np.cross(a, [0, 0, 1]))
        m.add(knot(), p[k], np.array([b, np.cross(a, b), a]))
    for i,j in [(0,2),(26,24)]:
        m.add(fray(), p[i], axes(p[i]-p[j]))
    a = unit(spline(s, 1))
    b = unit(np.cross([0., 0., 1.], a))
    m.add(nut(), X[-1], np.array([b, np.cross(a, b), a]))
    return m.finish()
