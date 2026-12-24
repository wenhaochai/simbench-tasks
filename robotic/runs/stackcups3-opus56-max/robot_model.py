"""Piper arm + gripper as convex parts. Every part is rigid in one link frame (DH frames of the arm, link 6 = hand)."""
import numpy as np
Y0 = -0.0045            # lateral offset of the gripper/wrist axis in the hand frame (calibration)
FX = -0.0059             # fingers sit this much towards the camera side
GAP = 0.0001            # inner face of a finger = opening/2 + GAP from the gripper axis

def dh(al, a, th, d):
    ca, sa, ct, st = np.cos(al), np.sin(al), np.cos(th), np.sin(th)
    return np.array([[ct, -st, 0, a], [st*ca, ct*ca, -sa, -sa*d], [st*sa, ct*sa, ca, ca*d], [0, 0, 0, 1]])
DH_AL = [0, -np.pi/2, 0, np.pi/2, -np.pi/2, np.pi/2]
DH_A = [0, 0, .28503, -.02198, 0, 0]
DH_TH = [0, -np.radians(172.22), -np.radians(102.78), 0, 0, 0]
DQ = [0.0, -0.00965, 0.00915, 0.00291, -0.00175, 0.00169]   # joint zero offsets (rad)
DH_D = [.123, 0, 0, .25075, 0, .091]
def fk_all(q):
    T = np.eye(4); out = [T]
    for i in range(6):
        T = T @ dh(DH_AL[i], DH_A[i], q[i]+DH_TH[i]+DQ[i], DH_D[i]); out.append(T)
    return out           # out[0]=base, out[k]=link k

def box(x0, x1, y0, y1, z0, z1):
    return np.array([[x, y, z] for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)], float)
def cyl(axis, c, r, h0, h1, n=28, r2=None):
    a = np.linspace(0, 2*np.pi, n, endpoint=False); r2 = r if r2 is None else r2
    u, v, w = {'x': (1, 2, 0), 'y': (2, 0, 1), 'z': (0, 1, 2)}[axis]; P = np.zeros((2*n, 3))
    P[:n, u], P[:n, v], P[:n, w] = r*np.cos(a), r*np.sin(a), h0
    P[n:, u], P[n:, v], P[n:, w] = r2*np.cos(a), r2*np.sin(a), h1
    return P + np.asarray(c, float)
BLACK, DARK, SILVER, WHITE, STEEL = 'black', 'dark', 'silver', 'white', 'steel'

# finger profile in its own frame: inner face y=0, material towards +y (finger 'p') ; z along the approach axis
# rows: z, thickness, x-half-width (front/back)
FINGER = np.array([[0.0620, 0.0300, 0.0150], [0.0780, 0.0235, 0.0150], [0.0900, 0.0202, 0.0140], [0.1050, 0.0138, 0.0130], [0.1200, 0.0091, 0.0120], [0.1320, 0.0064, 0.0110], [0.1391, 0.0058, 0.0100]])
FOW, FTH = 0.6, 0.85     # the outer side of a finger is a ridge: width relative to the inner pad; thickness scale
def finger_parts(sgn):
    out = []
    for a, b in zip(FINGER[:-1], FINGER[1:]):
        P = [[sx*r[2]*(FOW if y else 1)+FX, sgn*y*r[1]*FTH, r[0]] for r in (a, b) for sx in (-1, 1) for y in (0, 1)]
        out.append(np.array(P))
    return out

def hand_parts():
    y = Y0; h = .0820
    P = [('body', box(-.0415, .0045, y-.0304, y+.0304, -.002, .057), BLACK),
         ('rail', box(-.0150, .0060, y-h, y+h, .046, .062), BLACK),
         ('wing+', np.r_[box(-.030, .010, y+.028, y+.0304, .032, .057), box(-.0150, .0060, y+.066, y+h, .046, .062)], BLACK),
         ('wing-', np.r_[box(-.030, .010, y-.0304, y-.028, .032, .057), box(-.0150, .0060, y-h, y-.066, .046, .062)], BLACK),
         ('wrist', cyl('z', (0, y, 0), .0293, -.075, -.002), BLACK),
         ('label', cyl('z', (0, y, 0), .0297, -.026, -.011), WHITE),
         ('bracket', np.r_[box(-.0890, -.0850, y-.0638, y+.0100, .0018, .0266), box(-.0890, -.0850, y-.056, y+.0185, .0018, .018)], DARK),
         ('arm', np.r_[box(-.0870, -.0850, y-.030, y+.0185, .0018, .012), box(-.0415, -.0395, y-.024, y+.024, .012, .034)], DARK),
         ('realsense', box(-.0850, -.0680, y-.0655, y+.0090, .015, .0385), SILVER),
         ('rslip', box(-.0905, -.0680, y-.0640, y+.0080, .0266, .0385), SILVER),
         ('plug', box(-.0800, -.0690, y-.0930, y-.0650, .0265, .0365), BLACK)]
    return P
def arm_parts():
    """{link: [(name, vertices, material)]} for links 0..5"""
    return {5: [('joint5', cyl('z', (0, 0, 0), .0275, -.0375, .0255), BLACK)],
            4: [('forearm', cyl('z', (0, 0, 0), .0318, -.20, -.02), BLACK)]}
