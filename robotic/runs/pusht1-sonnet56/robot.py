"""UR5e kinematics (DH) with numeric IK, and a primitive-shape model of the arm and the stick."""
import numpy as np
from scipy.optimize import least_squares
from scene import DZ

A = [0, -.425, -.3922, 0, 0, 0]; D = [.1625, 0, 0, .1333, .0997, .0996]
AL = [np.pi/2, 0, 0, np.pi/2, -np.pi/2, 0]
FLANGE = 0.222                      # flange height above the measured stick tip
Q0 = np.array([0.182, -1.915, -1.996, -0.801, 1.571, -2.059])

def fk(q):
    M = np.eye(4); out = [M]
    for i in range(6):
        c, s, ca, sa = np.cos(q[i]), np.sin(q[i]), np.cos(AL[i]), np.sin(AL[i])
        M = M @ np.array([[c, -s*ca, s*sa, A[i]*c], [s, c*ca, -c*sa, A[i]*s], [0, sa, ca, D[i]], [0, 0, 0, 1]])
        out.append(M)
    return out

def joint_path(tip):
    """Joint angles that hold the stick vertical at each tip position (fixed tool yaw, warm start)."""
    yawx = fk(Q0)[-1][:3, 0]
    def res(q, xy):
        M = fk(q)[-1]
        return np.r_[M[:3, 3] - [xy[0], xy[1], FLANGE], (M[:3, 2] - [0, 0, -1])*.3, (M[:3, 0] - yawx)*.05]
    q = Q0.copy(); out = []
    for xy in tip:
        q = least_squares(res, q, args=(xy,), max_nfev=25, xtol=1e-6).x
        out.append(q)
    return out

# colours, BGR
SILVER = (168, 166, 164); GREY = (96, 94, 92); BLUE = (168, 146, 108); BLACK = (26, 24, 24); ROD = (62, 46, 36)

def cylinder(a, b, r, color, n=18, seg=0.03, caps=True):
    """List of faces (vertices, colour, outward normal)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ax = b - a; L = np.linalg.norm(ax)
    if L < 1e-6: return []
    ax /= L
    u = np.cross(ax, [0, 0, 1] if abs(ax[2]) < .9 else [1, 0, 0]); u /= np.linalg.norm(u)
    v = np.cross(ax, u)
    th = np.linspace(0, 2*np.pi, n + 1)
    ring = np.cos(th)[:, None]*u + np.sin(th)[:, None]*v
    faces = []
    k = max(1, int(np.ceil(L/seg)))
    for j in range(k):
        p, q = a + ax*L*j/k, a + ax*L*(j+1)/k
        for i in range(n):
            nm = ring[i] + ring[i+1]; nm /= np.linalg.norm(nm)
            faces.append((np.array([p + r*ring[i], p + r*ring[i+1], q + r*ring[i+1], q + r*ring[i]]), color, nm))
    if caps:
        faces.append((a + r*ring[:-1], color, -ax)); faces.append((b + r*ring[:-1], color, ax))
    return faces

def robot_faces(q, tip):
    M = fk(q); p = [m[:3, 3] for m in M]; z = [m[:3, 2] for m in M]
    F = []
    cyl = lambda *a, **k: F.extend(cylinder(*a, **k))
    cyl((0, 0, -.01), (0, 0, .1), .075, GREY)
    # shoulder
    cyl((0, 0, .1), (0, 0, .215), .062, GREY)
    s = z[1]
    cyl(p[1] - .06*s, p[1] + .19*s, .06, GREY); cyl(p[1] - .085*s, p[1] - .06*s, .061, BLUE)
    # upper arm
    a, b = p[1] + .138*s, p[2] + .138*s
    cyl(a, b, .043, SILVER, seg=.04)
    cyl(a - .055*s, a + .055*s, .06, GREY); cyl(a + .055*s, a + .08*s, .061, BLUE)
    cyl(b - .075*s, b + .055*s, .06, GREY); cyl(b + .055*s, b + .08*s, .061, BLUE)
    # forearm
    a, b = p[2] + .01*s, p[3] + .01*s
    cyl(a, a + .07*s, .058, GREY)
    cyl(a, b, .038, SILVER, seg=.04)
    d = (b - a)/np.linalg.norm(b - a)
    cyl(a + .055*d, a + .09*d, .046, BLACK); cyl(b - .09*d, b - .055*d, .043, BLACK)
    # wrist 1, 2, 3
    w = z[3]
    cyl(p[3] - .042*w, p[3] + .055*w, .042, GREY); cyl(p[3] - .058*w, p[3] - .042*w, .043, BLUE)
    cyl(p[3] + .055*w, p[4] + .04*w, .040, GREY)
    u = z[4]
    cyl(p[4] - .04*u, p[4] + .045*u, .041, GREY); cyl(p[4] - .056*u, p[4] - .04*u, .042, BLUE)
    cyl(p[4] + .045*u, p[5] + .034*u, .040, GREY); cyl(p[5] + .034*u, p[5] + .05*u, .042, BLUE)
    x, y = tip
    cyl((x, y, .268), (x, y, p[5][2]), .040, GREY, caps=False)
    cyl((x, y, .243), (x, y, .268), .042, SILVER)
    cyl((x, y, .226), (x, y, .243), .040, GREY)
    cyl((x, y, .196), (x, y, .226), .044, BLACK)
    cyl((x, y, -DZ*.3), (x, y, .196), .012, ROD, n=12, seg=.02)
    # connector and cable
    c0 = np.array([x, y + .056, .248])
    cyl((x, y + .036, .248), c0, .011, SILVER, n=8)
    c1, c2, c3 = c0 + [0, .12, 0], np.array([p[3][0] - .1, p[3][1] + .12, p[3][2] - .06]), p[3] + [-.05, .02, .03]
    t = np.linspace(0, 1, 15)[:, None]
    pts = (1-t)**3*c0 + 3*(1-t)**2*t*c1 + 3*(1-t)*t**2*c2 + t**3*c3
    for i in range(len(pts) - 1): cyl(pts[i], pts[i+1], .0055, BLACK, n=6, caps=False)
    return F
