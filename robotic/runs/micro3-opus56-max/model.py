"""Scene model: calibrated camera, first-frame fit of the microwave, MuJoCo model of robot + microwave."""
import json, os
import numpy as np, cv2
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rot

HERE = os.path.dirname(os.path.abspath(__file__))
P = json.load(open(os.path.join(HERE, 'params.json')))
CAM = P['cam']
CAM_POS = np.array(CAM['pos'])
CAM_R = np.array(CAM['R'])            # rows: image right, image down, viewing direction (in the level world frame)
SIDES = ('left', 'right')

# ---- microwave: metres, frame: x along the front (hinge side = 0), y into the oven, z up from the door bottom ----
DW, DH, DT = P['door']['W'], P['door']['H'], P['door']['t']
ZB, HA, HB, RR = P['door']['zb'], P['door']['a'], P['door']['b'], P['door']['rr']
RS = 0.002                            # corner radius on the latch side
BOTTOM = 0.0012                       # the lower edge is rounded: its outline lies this much higher

# ---- mechanism (fitted to the three dev videos) ----
MECH = dict(
    door_mass=1.8, hinge_friction=0.1007, hinge_damping=0.0098,
    btn_x=0.394, btn_z=0.036, btn_hx=0.040, btn_hz=0.031, btn_travel=0.022, btn_k=250.0, btn_c=4.0, btn_pre=1.0,
    release=0.0055, lift_gain=6.0,    # the lever lifts the pawl once the button is in by `release`
    kick_x=0.300, kick_len=0.035, kick_k=235.0, kick_pre=0.0,
    hook_r=0.0015, face=0.0006, latch_x=0.330, latch_k=60.0, latch_pre=2.0, latch_c=1.0,
    lever_k=600.0, lever_c=700.0)


def project(Pw):
    p = (np.asarray(Pw) - CAM_POS) @ CAM_R.T
    z = np.maximum(p[..., 2], 0.03)
    a, b = p[..., 0] / z, p[..., 1] / z
    r2 = np.minimum(a * a + b * b, 0.6)
    d = 1 + CAM['k'] * r2
    return np.stack([CAM['f'] * a * d + CAM['cx'], CAM['f'] * b * d + CAM['cy']], -1)


# ---------------------------------------------------------------- first-frame fit
def door_points(pose, th):
    """corner cloud of the door slab at opening angle th, world frame (hinge-side corners are rounded)"""
    out = []
    for e, f in ((1., 0.), (.617, .076), (.293, .293), (.076, .617), (0., 1.)):
        L = np.array([[e * RR, 0], [e * RR, DT], [DW - e * RS, 0], [DW - e * RS, DT]]) - [HA, HB]
        dz = np.array([f * RR, f * RR, f * RS, f * RS])
        c, s = np.cos(-th), np.sin(-th)
        L = L @ np.array([[c, s], [-s, c]]) + [HA, HB]
        c, s = np.cos(pose[2]), np.sin(pose[2])
        Q = L @ np.array([[c, s], [-s, c]]) + pose[:2]
        out += [np.c_[Q, ZB + BOTTOM + dz], np.c_[Q, ZB + DH - dz]]
    return np.vstack(out)


def hull(p):
    return p[cv2.convexHull(p.astype(np.float32), returnPoints=False)[:, 0]]


def signed_dist(pt, poly):
    a, b = poly, np.roll(poly, -1, 0)
    d = b - a
    L = np.maximum((d ** 2).sum(1), 1e-9)
    w = pt[:, None] - a[None]
    u = np.clip((w * d).sum(2) / L, 0, 1)
    m = np.sqrt(((w - u[..., None] * d) ** 2).sum(2)).min(1)
    cr = d[:, 0] * w[..., 1] - d[:, 1] * w[..., 0]
    ar = np.sum(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])
    return np.where((cr * np.sign(ar) >= 0).all(1), -m, m)


def front_point(pose, x, z):
    c, s = np.cos(pose[2]), np.sin(pose[2])
    return np.stack([pose[0] + c * x, pose[1] + s * x, ZB + z], -1)


def fit_pose(mask, img=None):
    """place the microwave on the table (x, y, yaw): its front landmarks and the closed door must match the first frame"""
    cs, _ = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cs, key=len)[:, 0].astype(float)
    k = (c[:, 0] > 1) & (c[:, 0] < 638) & (c[:, 1] > 1) & (c[:, 1] < 476)
    c = c[k][::4]
    x0 = np.mean(P['pose0'], 0)
    outline = lambda x: signed_dist(c, hull(project(door_points(x, 0.))))
    first = least_squares(outline, x0, loss='soft_l1', f_scale=1.5, x_scale=[.05, .05, .1]).x
    lm = {}
    if img is not None:
        import landmarks
        lm = {n: v for n, v in landmarks.detect(img, mask > 0).items() if n in P['landmarks']}
        for n in list(lm):                                   # drop anything that is clearly not the landmark
            q = P['landmarks'][n]
            if np.linalg.norm(project(front_point(first, q['x'], q['z'])) - lm[n]) > 9:
                del lm[n]
    if len(lm) < 2:
        return first, float(np.abs(outline(first)).mean())
    Q = [P['landmarks'][n] for n in lm]
    X, Z, S = (np.array([q[k] for q in Q]) for k in 'xzs')
    U = np.array([lm[n] for n in lm])

    def res(x):
        e = (project(front_point(x, X, Z)) - U) / S[:, None]
        return np.r_[e.ravel(), outline(x) * 0.08]
    s = least_squares(res, first, loss='soft_l1', f_scale=2.0, x_scale=[.05, .05, .1])
    return s.x, float(np.abs(outline(s.x)).mean())


# ---------------------------------------------------------------- robot shapes
# hand frame of the left arm (metres): x across the fingers, y up (towards the wrist camera), z towards the finger tips.
# The right hand is the same part turned by 180 degrees about z.
HAND_SOLREF = (0.012, 1.0)             # compliant grip: soft contact on the robot side
FINGER_BASE = (0.034, 0.0785)          # x, z of the finger pivot
FINGER_LEN = 0.041
OPEN_ANG, CLOSED_ANG = np.radians(18.0), np.radians(-36.0)


def finger_angle(g):
    return CLOSED_ANG + (OPEN_ANG - CLOSED_ANG) * np.clip(np.asarray(g) / 1000.0, 0, 1)


def quat(R):
    q = Rot.from_matrix(R).as_quat()
    return np.r_[q[3], q[:3]]


def align_z(d):
    d = np.asarray(d, float) / np.linalg.norm(d)
    a = np.array([1., 0, 0]) if abs(d[0]) < .9 else np.array([0, 1., 0])
    x = np.cross(a, d)
    x /= np.linalg.norm(x)
    return np.stack([x, np.cross(d, x), d], 1)


def g(name, typ, size, pos, R=None, mat='black', hit=True):
    return dict(name=name, type=typ, size=[float(v) for v in size], pos=np.asarray(pos, float), R=np.eye(3) if R is None else R, mat=mat, hit=hit)


def cyl(name, p, q, r, mat, hit=True, typ='cylinder'):
    p, q = np.asarray(p, float), np.asarray(q, float)
    return g(name, typ, [r, np.linalg.norm(q - p) / 2], (p + q) / 2, align_z(q - p), mat, hit)


def rotx(a):
    return Rot.from_euler('x', a).as_matrix()


def hand_geoms():
    G = []
    # black gripper body
    G.append(g('sleeve', 'box', [.0198, .0150, .032], [.0005, -.0135, .030], None, 'black', False))
    G.append(g('palm0', 'box', [.027, .0105, .010], [0, -.0115, .059], None, 'black', False))
    G.append(g('palm1', 'box', [.040, .0110, .0090], [0, -.0115, .0765], None, 'black', False))
    G.append(g('palm2', 'box', [.026, .0110, .0055], [0, -.0115, .0895], None, 'black', False))
    G.append(cyl('lobeL', [.037, -.023, .0745], [.037, 0, .0745], .0085, 'black', False))
    G.append(cyl('lobeR', [-.037, -.023, .0745], [-.037, 0, .0745], .0085, 'black', False))
    # colliders of the gripper body: slimmer than the drawn shape by the calibration uncertainty (about 8 mm)
    G.append(g('hit_sleeve', 'box', [.019, .012, .032], [0, -.014, .030], None, 'hidden'))
    G.append(g('hit_palm', 'box', [.028, .010, .020], [0, -.013, .066], None, 'hidden'))
    # silver wrist
    G.append(cyl('wrist', [-.003, -.008, -.076], [-.003, -.008, .000], .032, 'silver'))
    G.append(cyl('collar', [0, -.008, -.100], [0, -.008, -.076], .034, 'brown'))
    G.append(cyl('plug', [-.026, -.030, -.036], [-.040, -.040, -.040], .005, 'silver', False))
    # wrist camera on its bracket
    a = np.radians(-24)
    G.append(g('bar', 'box', [.0155, .043, .007], [.003, .086, -.020], rotx(np.radians(24.5)), 'grey', False))
    G.append(g('foot', 'box', [.013, .017, .009], [.002, .036, -.052], rotx(np.radians(24.5)), 'silver2', False))
    G.append(g('cambox', 'box', [.021, .020, .0115], [.001, .108, -.001], rotx(np.radians(18)), 'grey', False))
    return G


def finger_geoms(sgn):
    """proximal link in its own frame (pivot at the origin, link along z)"""
    return [cyl('prox', [sgn * .0065, -.009, 0], [sgn * .0065, -.009, FINGER_LEN], .0024, 'black', False, 'capsule'),
            cyl('prox2', [sgn * -.0035, -.010, 0], [sgn * -.0035, -.010, FINGER_LEN], .0045, 'black', True, 'capsule')]


def tip_geoms(sgn):
    """distal pad, stays parallel to the hand axis (four-bar finger).  Drawn: two boxes (pad, padlow); the collider is the contact
    envelope measured from the frames in which the hand pushes the door (front 126 mm from the wrist flange when closed)."""
    x0, hx = ((-0.00440, .0055) if sgn > 0 else (0.00140, .0085))
    return [g('pad', 'box', [.0036, .0045, .0075], [-sgn * .0060, -.0095, .0215], None, 'black', False),
            g('padlow', 'box', [.0050, .0062, .0070], [-sgn * .0060, -.0100, .0085], None, 'black', False),
            g('hit_pad', 'box', [hx, .014, .009], [x0, -.011, 0.00519], None, 'hidden')]


def closest(w1, c1, w2, c2):
    """point on axis 2 that is closest to axis 1"""
    s = np.linalg.lstsq(np.stack([w1, -w2], 1), c2 - c1, rcond=None)[0]
    return c2 + s[1] * w2


def arm_geoms(S, E, Wp, a7, ax):
    """arm shells in the arm base frame at the reference posture. S, E, Wp: shoulder, elbow, wrist; a7: wrist motor axis"""
    f = (Wp - E) / np.linalg.norm(Wp - E)
    up = ax[6]
    u = up - f * (up @ f)                                    # forearm shell and neck sit off the elbow-wrist line
    u /= np.linalg.norm(u)
    l = np.cross(f, u)
    l *= np.sign(l[2])
    r = .0285
    G = [(2, cyl('upper', S, E, .055, 'brown', True, 'capsule')),
         (4, cyl('elbow', E - .045 * ax[3], E + .045 * ax[3], .052, 'brown')),
         (5, cyl('fore', E + .02 * f - .017 * u + .0175 * l, Wp - .0587 * f - .017 * u + .0175 * l, .046, 'brown')),
         (5, cyl('neck', Wp - .075 * f - .018 * u + .0466 * l, Wp - .018 * u + .0466 * l, .0272, 'brown', True, 'capsule')),
         (6, cyl('motor', a7 - .052 * up, a7 + .021 * up, r, 'brown')),
         (6, cyl('cap', a7 + .021 * up, a7 + .0245 * up, r, 'gold'))]
    out = []
    for l, e in G:
        e['link'] = l
        out.append(e)
    return out


MATERIALS = '''<material name="hidden" rgba="0 0 0 0"/><material name="black" rgba=".05 .05 .055 1" specular=".25" shininess=".35"/>
<material name="silver" rgba=".62 .64 .67 1" specular=".6" shininess=".6"/>
<material name="silver2" rgba=".80 .80 .80 1" specular=".6" shininess=".6"/>
<material name="grey" rgba=".60 .60 .61 1" specular=".3" shininess=".4"/>
<material name="brown" rgba=".16 .065 .045 1" specular=".5" shininess=".7"/>
<material name="gold" rgba=".62 .47 .24 1" specular=".5" shininess=".6"/>'''
