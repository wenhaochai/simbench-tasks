"""Scene constants (fitted on dev), robot kinematics and geometry."""
import os, json
import numpy as np
from scipy.spatial.transform import Rotation as R
from scipy.spatial import ConvexHull

W, H = 640, 480
# camera (fitted to the wrist-camera screws and finger tips in the dev videos)
CAM_RV = np.array([2.0001412583649594, 2.006924313449448, -0.40770786970225514])
CAM_T = np.array([0.012603308454044075, -0.3081876703054891, 0.7474654596414887])
CAM_F = 611.2814898812321
# robot: AgileX Piper, modified DH
_a = [0, 0, .28503, -.02198, 0, 0]
_al = [0, -np.pi/2, 0, np.pi/2, -np.pi/2, np.pi/2]
_off = np.radians([0, -174.22, -100.78, 0, 0, 0])
_d = [.123, 0, 0, .25075, 0, .091]

def fk(q):
    """Frames of base and links 1..6 (4x4)."""
    M = np.eye(4); out = [M]
    for i in range(6):
        th = q[i] + _off[i]; c, s = np.cos(th), np.sin(th); ca, sa = np.cos(_al[i]), np.sin(_al[i])
        M = M @ np.array([[c, -s, 0, _a[i]], [s*ca, c*ca, -sa, -sa*_d[i]], [s*sa, c*sa, ca, ca*_d[i]], [0, 0, 0, 1]])
        out.append(M)
    return out

def hull(pts):
    """Convex part: vertices and outward triangles."""
    pts = np.asarray(pts, float); h = ConvexHull(pts); c = pts[h.vertices].mean(0)
    tris = []
    for s, eq in zip(h.simplices, h.equations):
        a, b, d = pts[s]
        if np.dot(np.cross(b-a, d-a), eq[:3]) < 0: s = s[::-1]
        tris.append(s)
    return pts, np.array(tris)

def box(x0, x1, y0, y1, z0, z1):
    return np.array([[x, y, z] for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)], float)

def cyl(p0, p1, r0, r1=None, n=14):
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float); r1 = r0 if r1 is None else r1
    z = p1-p0; z /= np.linalg.norm(z)
    x = np.cross(z, [1, 0, 0] if abs(z[0]) < .9 else [0, 1, 0]); x /= np.linalg.norm(x); y = np.cross(z, x)
    th = np.linspace(0, 2*np.pi, n, endpoint=False)
    ring = np.outer(np.cos(th), x) + np.outer(np.sin(th), y)
    return np.r_[p0+ring*r0, p1+ring*r1]

def finger(sign, P):
    """Finger in the flange frame for opening 0; inner face at y = yc. sign = +-1."""
    x0, x1 = P['fx0'], P['fx1']; zt = P['ztip']
    pts = []
    for z, wy, a, b in ((.068, .030, x0-.006, x1+.006), (.100, .019, x0-.002, x1+.002), (zt, .006, x0, x1)):
        for x in (a, b):
            pts += [[x, 0, z], [x, sign*wy, z]]
    return np.array(pts)

# drawn shape of the robot, refined on the dark robot pixels of the dev videos (shape.json)
_f = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'shape.json')
SHAPE = json.load(open(_f)) if os.path.exists(_f) else dict(grip=[[0]*6]*8, arm=[1]*24)

def visual_gripper(G=None):
    """Gripper parts as drawn: each face of each part moved by the fitted offset."""
    G = SHAPE['grip'] if G is None else G
    out = []
    for (col, pts), o in zip(gripper_parts(), G):
        mid = (pts.min(0)+pts.max(0))/2
        out.append((col, pts + np.where(pts > mid, o[1::2], o[0::2])))
    return out

# gripper body, flange frame: (colour, points)
def gripper_parts():
    dark, silver = (28, 28, 30), (150, 150, 152)
    return [
        (dark, cyl([0, -.006, -.02], [0, -.006, .025], .031)),            # wrist flange
        (dark, box(-.035, .025, -.040, .022, .020, .072)),                 # housing
        (dark, box(-.022, .012, -.084, .066, .055, .072)),                 # finger rail
        (dark, box(-.060, -.030, -.060, -.012, .006, .034)),               # camera bracket
        (silver, box(-.081, -.060, -.073, .007, .036, .051)),              # camera body
        (dark, box(-.082, -.062, -.070, -.006, .010, .033)),               # camera mounting plate
        (silver, cyl([-.079, -.0613, .021], [-.0835, -.0613, .021], .0065, n=10)),
        (silver, cyl([-.079, -.0174, .021], [-.0835, -.0174, .021], .0065, n=10)),
    ]

def arm_parts(q, k=None):
    """World-frame convex parts of the arm (colour, points)."""
    F = fk(q); dark, grey, white = (26, 26, 28), (45, 45, 48), (205, 205, 205)
    def p(i, v=(0, 0, 0)): return F[i][:3, :3] @ np.asarray(v, float) + F[i][:3, 3]
    k = SHAPE['arm'] if k is None else k
    cyl = lambda p0, p1, r, _it=None: globals()['cyl'](p0, p1, r)
    out = [(grey, box(-.06, .056, -.125, .125, 0, .014)),
           (dark, cyl([0, 0, 0], [0, 0, .09], .045)),
           (dark, cyl([0, 0, .08], p(2), .038)),
           (dark, cyl(p(2, (0, 0, -.045)), p(2, (0, 0, .045)), .040))]
    def seg(a, b, r, col=dark, n=2):
        for k in range(n):
            out.append((col, cyl(a+(b-a)*k/n, a+(b-a)*(k+1)/n, r)))
    seg(p(2), p(3), .027, n=4)
    out.append((dark, cyl(p(3, (0, 0, -.04)), p(3, (0, 0, .04)), .038)))
    seg(p(3), p(4), .030, n=4)
    out.append((dark, cyl(p(5, (0, 0, -.038)), p(5, (0, 0, .038)), .036)))
    out.append((dark, cyl(p(4, (0, 0, -.07)), p(4, (0, 0, .01)), .033)))
    out.append((dark, cyl(p(6, (0, 0, -.075)), p(6, (0, 0, -.035)), .031)))
    out.append((white, cyl(p(6, (0, 0, -.035)), p(6, (0, 0, -.017)), .0325)))
    out.append((dark, cyl(p(6, (0, 0, -.017)), p(6, (0, 0, 0)), .031)))
    for i, (col, pts) in enumerate(out):
        if i and i < len(k):
            c = pts.reshape(2, -1, 3); m = c.mean(1, keepdims=True)
            out[i] = (col, (m + (c-m)*k[i]).reshape(-1, 3))
    return out

def cable(q):
    """Camera cable as a smooth curve (drawing only)."""
    M = fk(q)[6]; a = M[:3, :3] @ [-.065, -.10, .035] + M[:3, 3]
    b = M[:3, :3] @ [-.09, -.19, .02] + M[:3, 3]; c = np.array([-.02, -.13, .30]); d = np.array([-.05, -.09, .03])
    s = np.linspace(0, 1, 24)[:, None]
    return (1-s)**3*a + 3*(1-s)**2*s*b + 3*(1-s)*s**2*c + s**3*d
