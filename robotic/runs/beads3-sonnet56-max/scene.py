"""The calibrated scene: camera, arm bases, brushes, arm kinematics, and what of the robot hides the beads.

World frame: metres, origin on the table in the black frame, X right in the image, Y away from the camera, Z up.
"""
import json, os
import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
CAL = json.load(open(os.path.join(HERE, 'calib.json')))
ARMS = ('left', 'right')
# arm kinematics fitted to the recorded joints and hand poses (rms 0.4 mm): upper arm, forearm, shoulder height, wrist to hand
L1, O1, L2, O2, HB, DH = 0.2852, -3.2782, -0.2518, 0.3112, 0.1229, 0.0911


class Camera:
    def __init__(s, R=None, t=None, f=None, k1=0.0, c=(111.5, 111.5), size=224):
        s.R, s.t, s.f, s.k, s.c, s.size = np.asarray(R, float), np.asarray(t, float), float(f), float(k1), np.asarray(c, float), size

    def project(s, p):
        pc = np.asarray(p) @ s.R.T + s.t
        z = np.maximum(pc[..., 2], 0.05)
        xy = pc[..., :2] / z[..., None]
        r2 = np.minimum((xy * xy).sum(-1), 2.0)
        return s.c + s.f * xy * (1 + s.k * r2)[..., None], pc[..., 2]

    def pack(s):
        return np.r_[s.R.ravel(), s.t, s.f, s.k, s.c]

    @property
    def position(s):
        return -s.R.T @ s.t


def camera():
    c = CAL['camera']
    return Camera(c['R'], c['t'], c['f'], c['k1'], c['c'])


def interp_pose(robot, arm, dt):
    """Hand position, rotation and joints at video frame i (the robot log is dt frames off the video)."""
    n = len(robot['t'])
    t = np.clip(np.arange(n) + dt, 0, n - 1)
    j = np.minimum(t.astype(int), n - 2) if n > 1 else np.zeros(n, int)
    w = t - j
    k = np.minimum(j + 1, n - 1)
    lerp = lambda x: x[j] * (1 - w.reshape((-1,) + (1,) * (x.ndim - 1))) + x[k] * w.reshape((-1,) + (1,) * (x.ndim - 1))
    return lerp(robot['hand_' + arm]), lerp(robot['hand_rot_' + arm]), lerp(robot['joints_' + arm])


def base(arm):
    a = CAL['arms'][arm]
    return np.asarray(a['R']), np.asarray(a['T'])


def brush(arm):
    b = CAL['brush'][arm]
    return dict(F=np.asarray(b['F']), B=np.asarray(b['B']), w=b['w'], Lb=b['Lb'], Lh=b['Lh'], s1=b['s1'], s2=b['s2'])


def chain(robot, arm, dt=None):
    """World positions per frame of shoulder, elbow, wrist and hand."""
    dt = CAL['dt'] if dt is None else dt
    h, R, J = interp_pose(robot, arm, dt)
    a1 = -J[:, 1] + O1
    a2 = a1 - J[:, 2] + O2
    c, s = np.cos(J[:, 0]), np.sin(J[:, 0])
    rz = lambda r, z: np.stack([c * r, s * r, z * np.ones_like(c)], 1)
    sh = rz(0 * c, HB)
    el = sh + rz(L1 * np.cos(a1), L1 * np.sin(a1))
    wr = el + rz(L2 * np.cos(a2), L2 * np.sin(a2))
    Rb, T = base(arm)
    return [p @ Rb.T + T for p in (sh, el, wr, h)]


def hand_to_world(robot, arm, pts, dt=None):
    """pts (M,3) in the hand frame -> (F,M,3) world."""
    h, R, _ = interp_pose(robot, arm, CAL['dt'] if dt is None else dt)
    Rb, T = base(arm)
    return (np.einsum('nij,mj->nmi', R, pts) + h[:, None, :]) @ Rb.T + T


def tool_path(robot, params):
    """Corners of the two bristle blades per frame, (F,2,4,3): root a, root b, tip a, tip b."""
    out = []
    for k, arm in enumerate(ARMS):
        br = brush(arm)
        F, u, v = br['F'], br['B'][:, 0], br['B'][:, 1]
        hw = 0.5 * br['w'] * params['width_scale'] * params.get('width_' + arm, 1.0)
        root = F + v * params['root_v']
        tip = F + v * (br['Lb'] + params['extend'])
        pts = np.array([root - u * hw, root + u * hw, tip - u * hw, tip + u * hw])
        w = hand_to_world(robot, arm, pts, CAL['dt'] + params.get('time_shift', 0.0))
        w = w + np.array([params['dx_' + arm], params['dy_' + arm], params['dz_' + arm]])
        # residual calibration errors: tilt across the brush width, and arm sag that grows with the reach
        w[:, :, 2] += np.array([-0.5, 0.5, -0.5, 0.5]) * params.get('roll_' + arm, 0.0)
        shoulder = base(arm)[1]
        h = interp_pose(robot, arm, CAL['dt'] + params.get('time_shift', 0.0))[0] @ base(arm)[0].T + shoulder
        reach = np.linalg.norm(h[:, :2] - shoulder[:2], axis=1)
        w[:, :, 2] -= (params.get('sag_' + arm, 0.0) * (reach - 0.3))[:, None]
        out.append(w)
    return np.stack(out, 1)


# ---- shape of the brush, as convex prisms in the hand frame ----------------------------------------------------
def brush_parts(arm, thick=0.016):
    """List of (name, points (8,3)): the flat paint brush, from the bristle tips to the handle."""
    br = brush(arm)
    hw, Lb, Lh, s1, s2 = br['w'] / 2, br['Lb'], br['Lh'], br['s1'], br['s2']
    prof = [(0.0, hw), (-0.22 * Lh, hw * 0.84 * s1), (-0.55 * Lh, hw * 0.46 * s2), (-1.0 * Lh, hw * 0.24), (-1.35 * Lh, hw * 0.20)]
    polys = [('bristle', [(-hw * 1.01, 0.5 * Lb), (hw * 1.01, 0.5 * Lb), (hw * 1.02, Lb), (-hw * 1.02, Lb)], 0.3),
             ('ferrule', [(-hw, 0), (hw, 0), (hw * 1.01, 0.5 * Lb), (-hw * 1.01, 0.5 * Lb)], 1.0)]
    for (v0, a0), (v1, a1) in zip(prof[:-1], prof[1:]):
        polys.append(('wood', [(-a0, v0), (a0, v0), (a1, v1), (-a1, v1)], 1.0))
    out = []
    for name, p, end in polys:
        p = np.array(p, float)
        th = np.array([thick, thick, thick * end, thick * end])
        lo, hi = np.c_[p, -th / 2], np.c_[p, th / 2]
        out.append((name, np.r_[lo, hi] @ br['B'].T + br['F']))
    return out


def clip_z(pts, z):
    """Part of a prism (8 points: two quads) above height z, as a point set for a convex hull."""
    edges = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]
    keep = [p for p in pts if p[2] >= z]
    for i, j in edges:
        a, b = pts[i], pts[j]
        if (a[2] - z) * (b[2] - z) < 0:
            keep.append(a + (b - a) * (z - a[2]) / (b[2] - a[2]))
    return np.array(keep)


def hull_model():
    """Gripper and wrist as voxels in the hand frame, carved from the development videos' silhouettes."""
    d = np.load(os.path.join(HERE, 'gripper.npz'))
    return d['points'].astype(float), d['material'], float(d['voxel'])


def capsule_poly(cam, a, b, r):
    """Image hull of a thick segment."""
    d = b - a
    d = d / (np.linalg.norm(d) + 1e-9)
    e = np.cross(d, [0.3, 0.5, 0.8]); e /= np.linalg.norm(e)
    g = np.cross(d, e)
    ang = np.linspace(0, 2 * np.pi, 12, endpoint=False)
    ring = (np.cos(ang)[:, None] * e + np.sin(ang)[:, None] * g) * r
    uv, z = cam.project(np.r_[a + ring, b + ring])
    return cv2.convexHull(np.round(np.clip(uv[z > 0.05], -2000, 2000) * 16).astype(np.int32)) if (z > 0.05).any() else None


def occluders(robot, cam, z_min=0.01):
    """(F,224,224) bool: pixels where the robot (brush, gripper, arm) is in front of the table's beads."""
    n = len(robot['t'])
    pts, _, vox = hull_model()
    occ = np.zeros((n, 224, 224), np.uint8)
    disc = max(1, int(round(cam.f * vox / 0.35 / 2)))
    for arm in ARMS:
        parts = brush_parts(arm)
        world = [hand_to_world(robot, arm, p) for _, p in parts]
        hull = hand_to_world(robot, arm, pts)
        sh, el, wr, hd = chain(robot, arm)
        uv, z = cam.project(hull)
        uv = np.round(uv).astype(int)
        for i in range(n):
            im = occ[i]
            for w in world:
                p = clip_z(w[i], z_min)
                if len(p) >= 3:
                    q, _ = cam.project(p)
                    cv2.fillConvexPoly(im, cv2.convexHull(np.round(np.clip(q, -2000, 2000) * 16).astype(np.int32)), 1, 8, 4)
            ok = (uv[i, :, 0] >= 0) & (uv[i, :, 0] < 224) & (uv[i, :, 1] >= 0) & (uv[i, :, 1] < 224) & (z[i] > 0.05) & (hull[i, :, 2] > z_min)
            if ok.any():
                m = np.zeros((224, 224), np.uint8)
                m[uv[i][ok, 1], uv[i][ok, 0]] = 1
                im |= cv2.dilate(m, np.ones((2 * disc + 1, 2 * disc + 1), np.uint8))
            for a, b, r in ((el[i], wr[i], 0.033), (sh[i], el[i], 0.035)):
                poly = capsule_poly(cam, a, b, r)
                if poly is not None and np.abs(poly).max() < 16000:
                    cv2.fillConvexPoly(im, poly, 1, 8, 4)
    k = np.ones((3, 3), np.uint8)
    for i in range(n):
        occ[i] = cv2.morphologyEx(occ[i], cv2.MORPH_CLOSE, k)
    return occ.astype(bool)
