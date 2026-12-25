"""AlphaBot 2 arms: kinematics identified from the dev recordings, and simple solid geometry."""
import numpy as np
from scipy.spatial.transform import Rotation as Rot

from raster import box, cylinder, hull_mesh
from raster import cylinder as _cyl

SIDES = ('left', 'right')

# Product-of-exponentials model of each arm in its own base frame (x up, z outwards), fitted
# to (joints, hand) of the three dev videos; it reproduces the recorded hand to about 1 mm.
# Each row is a joint: unit axis, then a point on the axis (arm straight down at q = 0).
_JOINTS = {
    'left': [[(0, 0, 1), (0, 0, 0)], [(0, 1, 0), (0, 0, .178)], [(-1, 0, 0), (0, 0, .178)],
             [(0, 0, 1), (-.290, .0115, .178)], [(-1, 0, 0), (0, 0, .178)],
             [(0, 0, 1), (-.600, .001, 0)], [(0, 1, .01), (-.608, 0, .180)]],
    'right': [[(-.01, -.01, 1), (-.003, -.001, 0)], [(-.01, 1, .01), (-.005, -.001, .180)],
              [(-1, -.01, 0), (0, -.001, .180)], [(0, .01, -1), (-.293, -.010, 0)],
              [(-1, 0, .01), (.001, -.005, .175)], [(0, .01, -1), (-.602, -.001, .002)],
              [(.01, -1, -.01), (-.613, -.006, .181)]],
}


class Arms:
    """World frame: X forward (away from the robot), Y left, Z up."""
    def __init__(self, calib, kin=None):
        B = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]], float)
        D = np.diag([1.0, -1, -1])
        self.base = {'left': (B, np.zeros(3)),
                     'right': (B @ Rot.from_rotvec(calib['right_rotvec']).as_matrix() @ D,
                               B @ np.asarray(calib['right_offset']))}
        self.kin = kin

    def joint(self, side, i):
        if self.kin is not None:
            w = self.kin[side][6 * i:6 * i + 3]; p = self.kin[side][6 * i + 3:6 * i + 6]
        else:
            w, p = _JOINTS[side][i]
        w = np.asarray(w, float)
        return w / np.linalg.norm(w), np.asarray(p, float)

    def links(self, side, q):
        """World transforms (R, t) of the base and links 1..7: world = R @ p_zero + t."""
        A, a = self.base[side]
        T = np.eye(3); t = np.zeros(3); out = [(A, a)]
        for i in range(7):
            w, p = self.joint(side, i)
            R = Rot.from_rotvec(w * q[i]).as_matrix()
            t = t + T @ (p - R @ p); T = T @ R
            out.append((A @ T, A @ t + a))
        return out

    def hand(self, side, pos, rot):
        """World pose of the recorded hand frame.  `hand_rot` is a rotation vector (the fit of the
        kinematic chain is exact for that reading and off by degrees for any Euler order)."""
        A, a = self.base[side]
        return A @ Rot.from_rotvec(rot).as_matrix(), A @ np.asarray(pos) + a


# ------------------------------------------------------------------ geometry
BROWN = (26, 30, 62)      # BGR
GOLD = (52, 104, 150)
SILVER = (170, 166, 158)
DSILVER = (125, 122, 118)
BLACK = (22, 21, 20)
CYAN = (230, 220, 60)

GX, GY = 0.008, 0.004     # centre line of the gripper in the hand frame

# Dimensions of the hand (m), adjusted so that the occlusion of the door in the dev videos matches.
SHAPE = dict(gx=0.012, gy=-0.002, wrist_w=0.014, knuckle_w=0.028, top_w=0.035, palm_t=0.0172, finger_w=0.003, finger_t=0.0135, finger_top=0.151, wrist_r=0.0355, wrist_z0=-0.078, cam_x=0.012, cam_y=0.113, cam_z=0.023, cam_sx=0.019, cam_sy=0.024, cam_sz=0.015, br_x=-0.025, br_w=0.017, br_y1=0.07, br_y2=0.064, br_z=-0.016, arm_r=1)


def _prism_xz(profile, y0, y1):
    """Convex polygon in (x, z), extruded in y."""
    p = np.asarray(profile, float)
    return hull_mesh([[x, y, z] for y in (y0, y1) for x, z in p])


def gripper_parts(opening, S=SHAPE):
    """Parts of the parallel gripper in the hand frame.  opening in [0, 1].
    Returns (name, triangles, colour); names 'palm' and 'finger' are used for contact."""
    e = 0.0075 + 0.040 * opening
    gx, gy, w0, w1, w2, t = S['gx'], S['gy'], S['wrist_w'], S['knuckle_w'], S['top_w'], S['palm_t']
    fw, ft, top = S['finger_w'], S['finger_t'], S['finger_top']
    out = []
    out.append(('palm', _prism_xz([(gx - w0, 0.0), (gx + w0, 0.0), (gx + w0 + .002, .050), (gx - w0 - .002, .050)],
                                  gy - t - .001, gy + t + .001), BLACK))
    out.append(('palm', _prism_xz([(gx - w0 - .002, .048), (gx + w0 + .002, .048), (gx + w1, .078),
                                   (gx + w2, .096), (gx + w2 * .5, .103), (gx - w2 * .5, .103),
                                   (gx - w2, .096), (gx - w1, .078)], gy - t + .001, gy + t - .001), BLACK))
    for s in (-1, 1):
        a = gx + s * .030
        b = gx + s * (e + fw)
        for dx, z0, z1 in ((0.0, .082, .118), (s * .012, .092, .124)):
            out.append(('link', _prism_xz([(a + dx - .0045, z0), (a + dx + .0045, z0),
                                           (b + dx * .5 + .0045, z1), (b + dx * .5 - .0045, z1)],
                                          gy - ft, gy + ft), BLACK))
        c = gx + s * e
        out.append(('finger', _prism_xz([(c - fw, .118), (c + fw, .118), (c + fw, top - .008),
                                         (c + fw * .6, top), (c - fw * .6, top), (c - fw, top - .008)],
                                        gy - ft, gy + ft), BLACK))
    return out


def hand_parts(side, opening, S=SHAPE):
    """Everything rigid with the hand frame."""
    s = 1.0 if side == 'left' else -1.0
    gx, gy = S['gx'], S['gy']
    out = gripper_parts(opening, S)
    out.append(('wrist', cylinder((gx, gy, S['wrist_z0']), (gx, gy, -.004), S['wrist_r']), SILVER))
    out.append(('wrist', cylinder((gx, gy, -.006), (gx, gy, .006), S['wrist_r'] + .002), DSILVER))
    # wrist camera on its bracket
    bx, bw, y1, y2, bz = gx + S['br_x'], S['br_w'], S['br_y1'], S['br_y2'], S['br_z']
    out.append(('bracket', hull_mesh([[bx + dx, s * y, z] for dx in (-bw, bw)
                                      for y, z in ((y1 - .016, -.074), (y1, -.074), (y2 - .008, -.052),
                                                   (y2 - .022, -.040))]), SILVER))
    out.append(('bracket', hull_mesh([[bx + dx, s * y, z] for dx in (-bw, bw)
                                      for y, z in ((y2 - .016, -.056), (y2, -.056), (S['cam_y'] + .005, bz - .010),
                                                   (S['cam_y'] - .011, bz))]), SILVER))
    cx, cy, cz = gx + S['cam_x'], s * S['cam_y'], S['cam_z']
    hx, hy, hz = S['cam_sx'], S['cam_sy'], S['cam_sz']
    out.append(('camera', box((cx - hx, cy - hy, cz - hz), (cx + hx, cy + hy, cz + hz)), SILVER))
    # status LED and the small metal pin
    led = np.array([-.019, -.011, -.021]) if side == 'left' else np.array([-.025, .007, -.033])
    d = led - [gx, gy, led[2]]; d[2] = 0; d /= np.linalg.norm(d)
    cen = np.array([gx, gy, led[2]]) + d * (S['wrist_r'] - .0003)
    out.append(('led', cylinder(cen, cen + d * .002, .008, n=10), CYAN))
    pin = np.array([.02, -.068, -.012]) if side == 'left' else np.array([-.040, .008, .030])
    out.append(('pin', cylinder((gx, gy, pin[2]), pin, .0045, n=8), DSILVER))
    return out


def link_parts(arms, side, S=SHAPE):
    """Geometry of the arm links: list of (link index, triangles, colour), zero-pose coords."""
    y4 = arms.joint(side, 3)[1][1]
    p6 = arms.joint(side, 5)[1]
    w7, p7 = arms.joint(side, 6)
    z = .178
    k = S['arm_r']
    cylinder = lambda a, b, r, r1=None: _cyl(a, b, r * k, None if r1 is None else r1 * k)
    out = [
        (1, cylinder((0, 0, -.02), (0, 0, .13), .065), BROWN),
        (2, cylinder((0, 0, .11), (0, 0, .24), .058), BROWN),
        (3, cylinder((-.03, 0, z), (-.255, 0, z), .050, .045), BROWN),
        (4, cylinder((-.29, y4, z - .058), (-.29, y4, z + .058), .047), BROWN),
        (4, cylinder((-.29, y4, z + .058), (-.29, y4, z + .064), .042), GOLD),
        (4, cylinder((-.31, 0, z), (-.40, 0, z), .045), BROWN),
        (5, cylinder((-.39, 0, z), (-.567, 0, z), .043, .036), BROWN),
        (6, cylinder((-.60, p6[1], z - .042), (-.60, p6[1], z + .042), .036), BROWN),
    ]
    # wrist roll motor with the brass cap (the cap centre was triangulated from the videos)
    c = np.array([-.613, 0, .1815])
    out.append((7, _cyl(c - w7 * .034, c + w7 * .037, .0305), BROWN))
    out.append((7, _cyl(c + w7 * .037, c + w7 * .043, .0295, .0275), GOLD))
    out.append((7, _cyl((-.615, 0, .180), (-.660, 0, .179), .030), SILVER))
    return out


def detail_hand(side, opening, S=SHAPE):
    """hand_parts with finer detail and truer colours, for the videos only."""
    s = 1.0 if side == 'left' else -1.0
    gx, gy, ft, top = S['gx'], S['gy'], S['finger_t'], S['finger_top']
    e = 0.0075 + 0.040 * opening
    tone = {SILVER: (146, 142, 134), DSILVER: (100, 97, 93)}
    out = [(n, T, tone.get(c, c)) for n, T, c in hand_parts(side, opening, S) if n != 'finger']
    pin, knob = (48, 46, 46), (86, 84, 82)
    for u in (-1, 1):
        c = gx + u * e
        out.append(('pad', _prism_xz([(c - .0048, .118), (c + .0048, .118), (c + .0048, top - .006),
                                      (c + .0028, top), (c - .0028, top), (c - .0048, top - .006)],
                                     gy - ft, gy + ft), BLACK))
        for x, z in ((gx + u * .030, .084), (gx + u * .042, .094), (c + u * .002, .116)):
            out.append(('screw', cylinder((x, gy - ft - .0025, z), (x, gy + ft + .0025, z), .0045, n=8), pin))
            for y in (gy - ft - .003, gy + ft + .003):
                out.append(('screw', cylinder((x, y - .0004, z), (x, y + .0004, z), .0022, n=6), knob))
    # the neck that carries the camera
    bx, bw, bz = gx + S['br_x'], S['br_w'], S['br_z']
    cx, cy, cz = gx + S['cam_x'], S['cam_y'], S['cam_z']
    hx, hy, hz = S['cam_sx'], S['cam_sy'], S['cam_sz']
    neck = [[bx + dx, s * y, z] for dx in (-bw, bw) for y, z in ((cy + .005, bz - .010), (cy - .011, bz))]
    neck += [[cx + dx, s * y, cz - hz + .002] for dx in (-hx, hx) for y in (cy - hy, cy + hy * .3)]
    out.append(('bracket', hull_mesh(neck), tone[SILVER]))
    # screws on the camera housing
    for dx in (-.6, .6):
        for dy in (-.6, .6):
            p = np.array([cx + dx * hx, s * (cy + dy * hy), cz + hz])
            out.append(('screw', cylinder(p, p + [0, 0, .0012], .0032, n=8), pin))
    return out


class RobotModel:
    def __init__(self, arms, shape=SHAPE, detail=False):
        self.arms = arms
        self.build_hand = detail_hand if detail else hand_parts
        self.shape = shape
        self.links = {s: link_parts(arms, s, shape) for s in SIDES}
        if detail:
            self.links = {s: [(i, T, (146, 142, 134) if c == SILVER else c) for i, T, c in v]
                          for s, v in self.links.items()}
        self._hand = {}

    def hand_geom(self, side, opening):
        key = (side, int(round(np.clip(opening, 0, 1) * 40)))
        if key not in self._hand:
            self._hand[key] = self.build_hand(side, key[1] / 40, self.shape)
        return self._hand[key]

    def triangles(self, frame):
        """frame[side] = dict(q, pos, rot, grip).  Returns world triangles (n,3,3) and colours (n,3)."""
        tris, cols = [], []
        for side in SIDES:
            f = frame[side]
            L = self.arms.links(side, f['q'])
            for i, T, c in self.links[side]:
                R, t = L[i]
                tris.append(T @ R.T + t); cols.append(np.tile(c, (len(T), 1)))
            R, t = self.arms.hand(side, f['pos'], f['rot'])
            for _, T, c in self.hand_geom(side, f['grip'] / 1001.0):
                tris.append(T @ R.T + t); cols.append(np.tile(c, (len(T), 1)))
        return np.concatenate(tris), np.concatenate(cols).astype(float)


def frame_of(motion, i):
    """One frame of robot.npz."""
    return {s: dict(q=motion['joints_' + s][i], pos=motion['hand_' + s][i], rot=motion['hand_rot_' + s][i],
                    grip=motion['gripper_' + s][i]) for s in SIDES}
