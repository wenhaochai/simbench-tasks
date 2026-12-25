"""Scene constants (fitted on the dev videos) and geometry helpers."""
import numpy as np
from scipy.spatial.transform import Rotation as Rot

P = {'f': 616.1737907487648, 'k1': 0.01894318079750105, 'cx': 320.0, 'cy': 240.0,
     # camera -> world rotation (world: x forward, y left, z up; table top at z = 0)
     'R_wc': [[0.02571287762262657, -0.6690202070971354, 0.7427993069598744],
              [-0.9992622451249313, -0.03840527916681883, 0.0],
              [0.028527414748713533, -0.7422513031499672, -0.6695141444211095]],
     'cam_pos': [0, 0, 0.583],
     # frames in which robot.npz gives the hand poses (one per arm), as world poses
     'armL_R': [[0.1692891363, 0.9822126092, -0.0812377911], [0.0322655653, 0.0768599867, 0.9965196816], [0.9850381321, -0.1713211394, -0.0186800843]],
     'armL_t': [-0.0853157908, -0.0257705781, 0.5179094944],
     'armL_R0': [[0.053426782924703896, 0.9976128979503189, -0.043750253821929666],
                [0.05587236582772949, 0.040757713660236235, 0.9976056773665647],
                [0.9970074511271866, -0.05574329215571045, -0.053561439268508905]],
     'armL_t0': [-0.11047976093399352, -0.020797234062110863, 0.46153599708017723],
     'armR_R': [[0.07485864945746373, -0.9952539207555702, 0.06217568513550625],
                [0.008935795861115934, -0.0616786293659156, -0.9980560596639201],
                [0.9971541175534165, 0.07526871793917483, 0.004276206971127105]],
     'armR_t': [-0.11496298178437313, -0.11306015237963501, 0.44433873729478385],
     'armL_R3': [[0.051460039905764414, 0.9985955222949474, -0.012603457675483034], [0.10487987591410768, 0.007146539234056438, 0.9944592191765416], [0.9931525944793872, -0.05249676018057365, -0.10436481327250499]],
     'armL_t3': [-0.13265000191157178, 0.02798506574623164, 0.421725302286066],
     # rigid correction of the hand geometry in the canonical hand frame (rotvec, translation)
     'geo_left': [0.10717245856542591, 0.35153184308373175, -0.03405956984417848, -0.02365243069632888, 0.022279932478578707, 0.015777092782802076],
     'geo_right': [0, 0, 0, 0, 0, 0],
     # microwave door (front face rectangle used to locate the microwave)
     'door_W': 0.3272630403982872, 'door_H': 0.2332594517541457,
     'hinge_a': -0.018352152481407025, 'hinge_b': -0.0034334788755379366,
     'hinge_z': 0.035419944853134044, 'psi': 0.037363634379925674,
     # centre of the dark display window of the control panel (microwave frame, on the door plane)
     'disp_x': 0.34770, 'disp_z': 0.20187,
     'hinge_dev': [0.5553518720500898, 0.16432976387397258]}

R_WC = np.array(P['R_wc']); CAM_POS = np.array(P['cam_pos'], float)
ARM = {'left': (np.array(P['armL_R3']), np.array(P['armL_t3'])),
       'right': (np.array(P['armR_R']), np.array(P['armR_t']))}
# canonical hand frame: columns (p = finger opening axis, a = approach, q = towards the wrist plate)
import os as _os
EULER = _os.environ.get('EULER', 'xyz')
CANONS = {'XYZ': {'left': np.diag([-1.0, 1.0, -1.0]), 'right': np.diag([1.0, -1.0, -1.0])},
          'xyz': {'left': np.diag([-1.0, -1.0, 1.0]),
                  'right': np.eye(3)}}
CANON = CANONS[EULER]
if EULER == 'xyz':
    P['geo_left'] = [0.43283, 0.14274, -0.26774, -0.00186, -0.02927, 0.02276]
    gl = P['geo_left']
    P['geo_right'] = [gl[0], -gl[1], -gl[2], -gl[3], gl[4], gl[5]]   # mirror image of the left hand


def hand_frames(rb, side):
    """world poses (N,4,4) of the canonical hand frame from robot.npz arrays"""
    Ra, ta = ARM[side]
    pos = rb['hand_' + side] @ Ra.T + ta
    Rh = Rot.from_euler(EULER, rb['hand_rot_' + side]).as_matrix()
    C = Rot.from_rotvec(P['geo_' + side][:3]).as_matrix()
    R = np.einsum('ij,njk,kl->nil', Ra, Rh, CANON[side])
    pos = pos + R @ np.array(P['geo_' + side][3:6])
    R = R @ C
    T = np.zeros((len(pos), 4, 4)); T[:, :3, :3] = R; T[:, :3, 3] = pos; T[:, 3, 3] = 1
    return T


def mw_axes(psi):
    """microwave frame in world: x_M along the door to the right, y_M into the microwave, z up"""
    c, s = np.cos(psi), np.sin(psi)
    xm = np.array([s, -c, 0.0]); ym = np.array([c, s, 0.0]); zm = np.array([0, 0, 1.0])
    return np.stack([xm, ym, zm], 1)


# ---------------------------------------------------------------- microwave pose from the door mask
def door_rect_world(X, Y, psi, W=None, H=None):
    """4 corners (bl, br, tr, tl) of the closed door front rectangle in world"""
    W = P['door_W'] if W is None else W; H = P['door_H'] if H is None else H
    M = mw_axes(psi); o = np.array([X, Y, P['hinge_z']])
    a, b = P['hinge_a'], P['hinge_b']
    loc = np.array([[a, b, 0], [a + W, b, 0], [a + W, b, H], [a, b, H]])
    return o + loc @ M.T


def _seg_dist(pts, poly):
    A = poly; B = np.roll(poly, -1, 0); AB = B - A
    AP = pts[:, None, :] - A[None]
    t = np.clip((AP * AB[None]).sum(2) / np.maximum((AB ** 2).sum(1), 1e-9)[None], 0, 1)
    pr = A[None] + t[..., None] * AB[None]
    return np.sqrt(((pts[:, None, :] - pr) ** 2).sum(2)).min(1)


def find_display(img, uv0, win=30):
    """dark display window of the control panel near the predicted image position uv0 -> centroid or None"""
    import cv2
    if img is None: return None
    H, W = img.shape[:2]
    x0, x1 = int(max(uv0[0] - win, 0)), int(min(uv0[0] + win, W)); y0, y1 = int(max(uv0[1] - win, 0)), int(min(uv0[1] + win, H))
    if x1 - x0 < 10 or y1 - y0 < 10: return None
    v = cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)[..., 2]
    m = (v < 70).astype(np.uint8)
    n, lab, st, cen = cv2.connectedComponentsWithStats(m)
    if n < 2: return None
    k = 1 + np.argmax(st[1:, 4])
    a, w, h = st[k, 4], st[k, 2], st[k, 3]
    if not (250 < a < 2500 and 1.5 < w / max(h, 1) < 5): return None
    c = cen[k] + [x0, y0]
    if np.hypot(*(c - uv0)) > win * 0.8: return None
    return c


def fit_microwave(mask, cam, img=None):
    """fit hinge position (X, Y) on the table and yaw psi to the first-frame door mask
    (and to the control-panel display seen in the first frame, which pins down the yaw)"""
    import cv2
    from scipy.optimize import least_squares
    m = (mask > 0).astype(np.uint8)
    cnt, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cnt, key=cv2.contourArea).reshape(-1, 2).astype(float)
    c = c[np.linspace(0, len(c) - 1, 300).astype(int)]
    edge = np.ones(m.shape, np.uint8); cv2.drawContours(edge, cnt, -1, 0, 1)
    dt = cv2.distanceTransform(edge, cv2.DIST_L2, 5)

    def samp(poly, n=200):
        B = np.roll(poly, -1, 0); L = np.linalg.norm(B - poly, axis=1); cum = np.r_[0, np.cumsum(L)]
        s = np.linspace(0, cum[-1], n, endpoint=False); k = np.searchsorted(cum, s, side='right') - 1
        t = (s - cum[k]) / np.maximum(L[k], 1e-9)
        return poly[k] + t[:, None] * (B[k] - poly[k])

    def disp_uv(q):
        X, Y, psi = q
        return cam.project(np.array([X, Y, P['hinge_z']]) + mw_axes(psi) @ np.array([P['disp_x'], P['hinge_b'], P['disp_z']]))[0]

    def res(q, dc=None, psi_w=0.3 / np.radians(0.5)):
        X, Y, psi = q
        uv, _ = cam.project(door_rect_world(X, Y, psi))
        r1 = np.minimum(_seg_dist(c, uv), 30) / np.sqrt(len(c))
        ps = samp(uv)
        x = np.clip(ps[:, 0], 0, m.shape[1] - 1).astype(int); y = np.clip(ps[:, 1], 0, m.shape[0] - 1).astype(int)
        r2 = np.minimum(dt[y, x], 30) / np.sqrt(len(ps))
        r = [r1, r2, [(psi - P['psi']) * psi_w]]
        if dc is not None: r.append(disp_uv(q) - dc)
        return np.concatenate(r)

    best = None
    for dx in (-0.02, 0.0, 0.02):
        for dy in (-0.02, 0.0, 0.02):
            q0 = [P['hinge_dev'][0] + dx, P['hinge_dev'][1] + dy, P['psi']]
            r = least_squares(res, q0, x_scale=[0.01, 0.01, 0.02], max_nfev=200)
            if best is None or r.cost < best.cost: best = r
    q = best.x
    dc = find_display(img, disp_uv(q))
    if dc is not None:
        r = least_squares(lambda x: res(x, dc, 0.1 / np.radians(1.0)), q, x_scale=[0.01, 0.01, 0.02], max_nfev=200)
        if np.hypot(*(disp_uv(r.x) - dc)) < 4 and abs(r.x[2] - q[2]) < np.radians(4): q = r.x
    return q


def door_local_mask(mask, cam, X, Y, psi, res=0.001):
    """back-project the first-frame door mask onto the closed door plane.
    returns (local bool mask [iz, ix], res, x0, z0) in door coordinates (x along door, z up)"""
    M = mw_axes(psi); o = np.array([X, Y, P['hinge_z']]); b = P['hinge_b']
    ex, ez, n = M[:, 0], M[:, 2], M[:, 1]
    p0 = o + b * n
    x0, x1 = -0.08, P['door_W'] + 0.08; z0, z1 = -0.06, P['door_H'] + 0.08
    xs = np.arange(x0, x1, res) + res / 2; zs = np.arange(z0, z1, res) + res / 2
    XX, ZZ = np.meshgrid(xs, zs)
    pts = p0 + XX[..., None] * ex + ZZ[..., None] * ez
    uv, z = cam.project(pts)
    u = np.round(uv[..., 0]).astype(int); v = np.round(uv[..., 1]).astype(int)
    ok = (u >= 0) & (v >= 0) & (u < mask.shape[1]) & (v < mask.shape[0]) & (z > 0)
    loc = np.zeros(XX.shape, bool)
    loc[ok] = mask[v[ok], u[ok]] > 0
    return loc, res, x0, z0
