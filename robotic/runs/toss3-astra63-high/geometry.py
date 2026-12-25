"""Procedural meshes for the arm, printed links, cables and blocks.
Vertex format is position and shading normal. Last four values per triangle
are the BGR diffuse color and strength of the gloss lobe.
"""
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial import ConvexHull
from itertools import product

RED = (4, 4, 163, 14)
BLUE = (107, 26, 3, 15)
RUBBER = (16, 15, 16, 9)
DARK = (35, 32, 32, 15)
STEEL = (128, 141, 147, 90)
HOLE = (4, 4, 9, 1)
CABLE = (37, 18, 38, 13)

def unit(v):
    return v/np.linalg.norm(v, axis=-1, keepdims=True).clip(1e-12)

def triangles(p, n, col):
    v = np.concatenate([p, n], axis=-1).reshape(-1, 18)
    return np.c_[v, np.broadcast_to(col, (len(v), 4))]

class Mesh:
    def __init__(self): self.parts = []
    def build(self): return np.ascontiguousarray(np.vstack(self.parts), dtype='d')
    def solid(self, verts, col):
        hull = ConvexHull(verts)
        pts = np.array(verts)[hull.simplices]
        self.parts.append(triangles(pts, np.broadcast_to(hull.equations[:, None, :3], pts.shape), col))
    def box(self, o, size, col, r=.7):
        half = np.array(size)/2
        r = min(r, .98*half.min())
        axes = np.array(list(product([-1, 1], repeat=3)))
        if r:
            relative = (axes[:, None, :]*(half-r+np.eye(3)*r)).reshape(-1, 3)
        else: relative = axes*half
        self.solid(relative+o, col)
    def profile(self, points, y, depth, col):
        self.solid([(x, dy+y, z) for x, z in points for dy in (-depth/2, depth/2)], col)
    def cylinder(self, center, axis, radius, length, col, n=20):
        direction = np.eye(3)[axis]
        t = np.arange(n)*(2*np.pi/n)
        normals = np.outer(np.cos(t), np.eye(3)[axis-1])+np.outer(np.sin(t), np.eye(3)[axis-2])
        circles = []
        for side in (-1, 1):
            o = np.array(center)+direction*length*.5*side
            v = o+normals*radius
            circles.append(v)
            pts = np.stack([np.broadcast_to(o, v.shape), v, np.roll(v, 1, axis=0)], axis=1)
            self.parts.append(triangles(pts, np.broadcast_to(direction*side, pts.shape), col))
        self.strip(np.stack(circles), np.stack([normals]*2), col)
    def strip(self, v, n, col):
        a = np.concatenate([v, n], -1)
        b = np.roll(a, -1, axis=1)
        self.parts.append(np.vstack([np.c_[x.reshape(-1, 18), np.broadcast_to(col, (x.size//18, 4))]
                for x in (np.stack([a[:-1], a[1:], b[1:]], -2), np.stack([a[:-1], b[1:], b[:-1]], -2))]))
    def tube(self, points, r, col, n=8, steps=28):
        path = CubicSpline(np.linspace(0, 1, len(points)), points)
        t = np.linspace(0, 1, steps)
        direction = unit(path(t, 1))
        vec = unit(np.cross(direction, [0, 1, 0]))
        vec2 = np.cross(direction, vec)
        phi = (np.arange(n)*2*np.pi/n)[None, :, None]
        normals = vec[:, None, :]*np.cos(phi)+vec2[:, None, :]*np.sin(phi)
        self.strip(path(t)[:, None, :]+normals*r, normals, col)
    def bolt(self, center, bright=False):
        self.cylinder(center, 1, 1.95, 1.05, STEEL if bright else (4, 3, 57, 6), 10)
        self.cylinder(np.array(center)-[0, .56, 0], 1, .86, .28, HOLE, 6)
    def motor(self, x, z, y=0, bright=False):
        self.cylinder((x, y, z), 1, 15.3, 34, RUBBER)
        for s in (-1, 1):
            self.cylinder((x, y+s*17, z), 1, 14.4, 5, RED)
            self.cylinder((x, y+s*20, z), 1, 12.7, 2, RED)
        for dx in (-5, 5):
            for dz in (-5, 5): self.bolt((x+dx, y-21.2, z+dz), bright)
        self.cylinder((x, y-21, z), 1, 1.6, .8, (6, 5, 86, 3), 10)


def block(side, black):
    m = Mesh()
    m.box([0, 0, 0], [side]*3, (7, 12, 14, 8) if black else (0, 1, 159, 5), .65)
    return m.build()

def build_arm(p):
    meshes = []
    # Base, in table coordinates
    m = Mesh()
    m.box([42, 0, 6], [98, 85, 12], BLUE, 2.5)
    for x in [4, 80]:
        for y in [-34, 34]:
            m.cylinder([x, y, 12], 2, 4, 2, STEEL)
            m.cylinder([x, y, 13], 2, 2.5, 1, HOLE, 6)
    m.box([45, 0, 31], [59, 62, 41], RED, 3)
    m.box([45, -31, 30], [41, 4, 28], RUBBER, 1)
    m.cylinder([45.2, 0, 54], 2, 32, 8, BLUE, 40)
    m.cylinder([45.2, 0, 59], 2, 26, 6, RUBBER, 40)
    m.box([9, 2, 30], [13, 23, 16], DARK, 2)
    m.tube([[10, 1, 29], [-5, 0, 27], [-23, -7, 16], [-60, -12, 3], [-109, -32, 2], [-205, -37, 2], [-310, 0, 2]], 2, CABLE, steps=60)
    for x in [27, 63]:
        for z in [20, 40]: m.bolt([x, -33.2, z], True)
    m.box([44, -33, 30], [21, 1, 6], DARK)
    for x in (38, 42, 46): m.cylinder([x, -34, 30], 1, 1, 2, (20, 30, 219, 1), 8)
    meshes.append((-1, m.build()))
    # Yaw bracket, local origin is the shoulder
    m = Mesh()
    m.cylinder([-30.6, 0, 64-p.base_z], 2, 29, 8, RED, 40)
    m.box([-24, 0, -43], [46, 51, 27], BLUE, 2)
    for y in (-23, 23):
        m.profile([(-43, -53), (2, -53), (15, 0), (7, 13), (-7, 13), (-28, -12)], y, 7, RED)
    m.box([-14, 0, -12], [42, 35, 32], RUBBER, 3)
    m.motor(0, 0, -6, True)
    m.tube([[-32, -21, -35], [-44, -30, -39], [-60, -28, -62], [-47, -12, -74]], 2, CABLE)
    meshes.append((7, m.build()))
    # Upper link
    m = Mesh()
    m.box([58, 0, 0], [109, 30, 21], RED, 2)
    for y in [-17, 17]:
        m.profile([(0, -14), (116, -16), (116, 16), (0, 14)], y, 5, BLUE)
        m.box([59, y*1.16, 0], [67, 3, 17], RED, 1)
        if y < 0:
            for x in [30, 88]: m.bolt((x, -21, 0), True)
    m.box([100, 0, 0], [37, 34, 36], RED, 2)
    m.motor(116, 0, -2, True)
    m.tube([[5, 5, 13], [12, 10, 25], [50, 11, 19], [92, 14, 23], [112, 9, 16]], 1.8, CABLE)
    meshes.append((2, m.build()))
    # Forearm and pitch servo
    m = Mesh()
    m.box([59, 0, 0], [124, 26, 23], RED, 1.8)
    m.box([58, 0, 11.6], [112, 26, 4], BLUE, 1.3)
    m.box([55, 0, -10.8], [112, 23, 2], (4, 4, 118, 6))
    m.box([12, 0, 0], [20, 37, 31], BLUE, 2)
    m.box([101, 0, 0], [10, 38, 36], BLUE, 1.6)
    m.box([116, 0, 0], [22, 39, 35], RED, 1.6)
    m.box([136, 0, 0], [36, 35, 29], DARK, 4)
    m.box([111, 19, 0], [38, 5, 24], BLUE)
    for z in (-10, 10): m.bolt([111, -19.8, z])
    m.motor(135, 0, -1.6)
    m.cylinder([154, -13, -4], 1, 1.4, 2, (7, 15, 255, 0), 10)
    m.box([21, -8, -12], [11, 10, 6], RUBBER)
    m.box([60, 11, 12], [67, 2.5, 1.5], (96, 25, 4, 15))
    for x in [21, 93]: m.cylinder([x, 0, 14], 2, 2.3, 1, DARK, 10)
    meshes.append((3, m.build()))
    # Roll servo
    m = Mesh()
    for y in (-16, 16):
        m.profile([(-8, -5), (10, -4), (12, -25), (-13, -25)], y, 5, RED)
    m.box([0, 0, -40], [36, 32, 40], RED, 1.25)
    m.box([0, -16, -40], [26, 4, 33], RUBBER, 2)
    m.box([0, 16, -40], [25, 4, 33], RUBBER, 2)
    m.box([17, 2, -40], [7, 31, 34], BLUE, 2)
    m.cylinder([1, 0, -60.5], 2, 15, 5, RUBBER)
    meshes.append((4, m.build()))
    # Palm, jaw servo, webbing of the fixed finger
    m = Mesh()
    m.box([-3, 0, -67], [51, 31, 6], BLUE, 1.7)
    m.profile([(-22, -64), (2, -65), (-2, -90), (-13, -101), (-23, -99)], 0, 29, BLUE)
    m.box([13, 0, -82], [41, 33, 29], RUBBER, 3)
    m.box([16, 0, -65.5], [36, 33, 6], BLUE, 2)
    m.cylinder([p.pivot, 0, -86], 1, 11, 37, DARK)
    m.box([-3, -15, -82], [5, 4, 18], DARK)
    m.profile([(-35, -65), (-17, -65), (-18, -107), (-28, -117), (-35, -100)], 0, p.width+5, RED)
    meshes.append((5, m.build()))
    # Local origins of the contact pads are at the inside bottom corners
    m = Mesh()
    w = p.width
    m.profile([(-6, 4), (-3, .1), (-.5, .4), (-.5, 66), (-8, 69), (-8, 15)], 0, w, BLUE)
    m.profile([(-5, 8), (-24, 66), (-24, 85), (-6, 78)], 0, w+.3, RED)
    for z0 in (2, 10, 18, 26, 34, 42, 50, 58): m.box((-.82, 0, z0+1), (1.82, w, 5), BLUE, .32)
    meshes.append((0, m.build()))
    m = Mesh()
    m.profile([(2.4, .8), (5, 1.5), (14, 24), (14, 64), (1.9, 65)], 0, w, RED)
    m.box([1.4, 0, 8], [2.9, w+1.2, 15], BLUE, .55)
    for z in (3, 9, 15): m.box([.44, 0, z], [1.2, w+1.4, 3.5], BLUE, .4)
    meshes.append((1, m.build()))
    m = Mesh()
    m.box([0, 0, -12], [18, 26, 20], RED, 2)
    for sign in (-1, 1):
        y = sign*17
        m.profile([(-10, -1), (-9, 5), (0, 10), (9, 6), (10, -21), (-6, -19)], y, 4, RED)
        m.cylinder([0, y, 0], 1, 10, 5, RED)
    for x in (-5, 5):
        for z in (-5, 5): m.bolt([x, -20, z], True)
    meshes.append((6, m.build()))
    # The cable spans two moving frames, approximated in wrist coordinates
    m = Mesh()
    path = np.array([[18, -5, -13], [37, -13, -18], [48, -18, -35], [42, -21, -47], [15, -23, -62], [8, -21, -72], [10, -16, -82]])
    m.tube(path, 1.55, CABLE)
    m.tube(path+[0, -1.1, .95], .72, (120, 140, 185, 16))
    m.tube(path+[0, -.5, -1], .58, (24, 22, 137, 9))
    meshes.append((4, m.build()))
    return meshes
