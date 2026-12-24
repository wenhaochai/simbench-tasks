"""Box-on-table simulator: MuJoCo rigid box on a table, pushed and gripped only by
contact with kinematic hand colliders that follow the recorded flange pose and finger joints.
usage: python sim.py IN OUT [--render]
"""
import sys, os, math, copy
import numpy as np
import cv2
import mujoco
from scipy.spatial.transform import Rotation as Rot

# ---- parameters (fitted on the dev videos, see NOTES.md) ----
P = dict(
    f=469.779,                        # focal length in px; principal point = image centre
    cam=[1.5809, -0.0478, 0.6049],        # camera centre in robot base frame (m)
    tgt=[0.383, -0.0502, 0.4273],        # camera looks at this point
    zt=0.0,                         # table top height in base frame (m)
    box_half=[0.115, 0.059, 0.0699],    # half extents of the cardboard box (m)
    mu=1.5,                         # friction (box-table and box-hand)
    box_mass=0.3,
    palm_off=[0.0, 0.0, 0.05],      # palm centre in flange frame (m)
    palm_half=[0.045, 0.04, 0.012],
    finger_len=[0.05, 0.04, 0.035],
    finger_r=0.005,
    finger_base_x=[-0.03, 0.0, 0.03, 0.05],  # index, middle, ring, thumb (flange x)
    flex_sign=-1.0,
)
DT = 0.002          # physics step (s)
NSUB = 50           # physics steps per recorded frame (0.1 s)
NFING = 4


def cam_matrices(p):
    C = np.array(p['cam'], float)
    T = np.array(p['tgt'], float)
    fwd = T - C
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0, 0, 1.0]); right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    R = np.stack([right, down, fwd])
    K = np.array([[p['f'], 0, 320.0], [0, p['f'], 240.0], [0, 0, 1.0]])
    return C, R, K


def project(pts, p):
    C, R, K = cam_matrices(p)
    pc = (np.asarray(pts, float) - C) @ R.T
    uv = (K @ pc.T).T
    return uv[:, :2] / uv[:, 2:3]


def ray_to_plane(u, v, z, p):
    C, R, K = cam_matrices(p)
    d = R.T @ np.linalg.inv(K) @ np.array([u, v, 1.0])
    t = (z - C[2]) / d[2]
    return C + t * d


def box_corners(pos, R, half):
    s = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float)
    return pos[None] + (s * np.asarray(half)[None]) @ R.T


def mask_from_pts(pts2d, shape=(480, 640)):
    m = np.zeros(shape, np.uint8)
    hull = cv2.convexHull(np.round(pts2d * 16).astype(np.int32))
    cv2.fillConvexPoly(m, hull, 1, lineType=cv2.LINE_8, shift=4)
    return m.astype(bool)


def yaw_R(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def fit_initial(mask0, p):
    """Box x, y, yaw on the table so that the projected box matches the first-frame mask (IoU)."""
    half = p['box_half']
    ys, xs = np.nonzero(mask0)
    base = ray_to_plane(xs.mean(), ys.max(), p['zt'], p)
    cx, cy, cyaw = base[0], base[1], 0.0
    best = (-1.0, (cx, cy, cyaw))

    def score(x, y, yaw):
        pos = np.array([x, y, p['zt'] + half[2]])
        m = mask_from_pts(project(box_corners(pos, yaw_R(yaw), half), p))
        return (m & mask0).sum() / max((m | mask0).sum(), 1)

    for span, n, yspan, ny in ((0.2, 11, math.pi, 18), (0.03, 9, 0.35, 15), (0.006, 7, 0.06, 9)):
        cx, cy, cyaw = best[1]
        for x in np.linspace(cx - span, cx + span, n):
            for y in np.linspace(cy - span, cy + span, n):
                for yaw in np.linspace(cyaw - yspan, cyaw + yspan, ny):
                    s = score(x, y, yaw)
                    if s > best[0]:
                        best = (s, (x, y, yaw))
    return best[1], best[0]


def hand_segments(fing, flange_pos, flange_R, p):
    """Finger capsules (world points) and palm centre. Flange frame: z along the fingers."""
    L = p['finger_len']
    fs = p['flex_sign']
    segs = []
    for i in range(NFING):
        q = fing[4 * i:4 * i + 4]
        side = -1.0 if i == NFING - 1 else 1.0   # thumb curls the other way
        pt = np.array([p['finger_base_x'][i] * p.get('base_scale', 1.0), 0.0, p['palm_off'][2]])
        ang = 0.0
        Rab = Rot.from_euler('z', q[0] * p.get('ab_scale', 0.3)).as_matrix()
        pts = [pt.copy()]
        for k in range(3):
            ang += fs * side * q[k + 1]
            dk = Rab @ (Rot.from_euler('x', ang).as_matrix() @ np.array([0, 0, 1.0]))
            pt = pt + dk * L[k]
            pts.append(pt.copy())
        for a, b in zip(pts[:-1], pts[1:]):
            segs.append((flange_pos + flange_R @ a, flange_pos + flange_R @ b))
    palm_c = flange_pos + flange_R @ np.array(p['palm_off'])
    return segs, palm_c


def build_model(p):
    hl = [l / 2 for l in p['finger_len']]
    xml = ['<mujoco><option timestep="%g" gravity="0 0 -9.81" integrator="Euler" cone="pyramidal" impratio="1"/>' % DT,
           '<worldbody>',
           '<geom name="table" type="plane" size="2 2 0.1" pos="0 0 %g" friction="%g 0.005 0.0001"/>' % (p['zt'], p['mu']),
           '<body name="box" pos="0 0 %g"><freejoint name="boxj"/>' % (p['zt'] + p['box_half'][2]),
           '<geom name="boxg" type="box" size="%g %g %g" mass="%g" friction="%g 0.005 0.0001" condim="3"/>' % (*p['box_half'], p['box_mass'], p['mu']),
           '</body>']
    for i in range(NFING * 3):
        xml.append('<body name="mp%d" mocap="true"><geom type="capsule" size="%g %g" friction="%g 0.005 0.0001"/></body>'
                   % (i, p['finger_r'], hl[i % 3], p['mu']))
    xml.append('<body name="mpalm" mocap="true"><geom type="box" size="%g %g %g" friction="%g 0.005 0.0001"/></body>'
               % (*p['palm_half'], p['mu']))
    xml.append('</worldbody></mujoco>')
    return '\n'.join(xml)


def _rot_z_to(d):
    z = np.array([0, 0, 1.0])
    v = np.cross(z, d); c = float(np.dot(z, d))
    if np.linalg.norm(v) < 1e-9:
        return np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx / (1 + c)


def _quat_wxyz(R):
    q = Rot.from_matrix(R).as_quat()
    return [q[3], q[0], q[1], q[2]]


def hand_occluder(segs, palm_c, flR, p, C_R_K=None, shape=(480, 640), cam=None):
    """2D occluder mask of the hand (capsules + palm box), in the image of camera p."""
    m = np.zeros(shape, np.uint8)
    C, R, K = cam_matrices(p) if cam is None else cam
    fdist = lambda X: np.linalg.norm(X - C)
    for a, b in segs:
        ua, ub = project([a, b], p)
        da, db = fdist(a), fdist(b)
        rpx = max(2.0, p['finger_r'] * p['f'] / min(da, db))
        cv2.line(m, tuple(np.round(ua * 16).astype(int)), tuple(np.round(ub * 16).astype(int)),
                 1, thickness=max(1, int(2 * rpx)), lineType=cv2.LINE_8, shift=4)
        for u in (ua, ub):
            cv2.circle(m, tuple(np.round(u * 16).astype(int)), int(rpx * 16), 1, -1, lineType=cv2.LINE_8, shift=4)
    s8 = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float)
    corners = palm_c[None] + (s8 * np.asarray(p['palm_half'])[None]) @ flR.T
    hull = cv2.convexHull(np.round(project(corners, p) * 16).astype(np.int32))
    cv2.fillConvexPoly(m, hull, 1, lineType=cv2.LINE_8, shift=4)
    return m.astype(bool)


def simulate(inp, out, render=False, p=P):
    os.makedirs(out, exist_ok=True)
    robot = np.load(os.path.join(inp, 'robot.npz'))
    mask0 = cv2.imread(os.path.join(inp, 'mask_box.png'), 0) > 127
    T = len(robot['t'])
    (x0, y0, yaw0), _ = fit_initial(mask0, p)

    model = mujoco.MjModel.from_xml_string(build_model(p))
    data = mujoco.MjData(model)
    qadr = model.joint('boxj').qposadr[0]
    data.qpos[qadr:qadr + 3] = [x0, y0, p['zt'] + p['box_half'][2]]
    data.qpos[qadr + 3:qadr + 7] = _quat_wxyz(yaw_R(yaw0))
    n_seg = NFING * 3
    ids = [model.body(f'mp{i}').mocapid[0] for i in range(n_seg)]
    palm_id = model.body('mpalm').mocapid[0]
    box_body = model.body('box').id

    def set_hand(k):
        fl = robot['hand'][k] - np.array([0, 0, p['zt']])
        flR = robot['hand_rot'][k]
        segs, palm_c = hand_segments(robot['fingers'][k], fl, flR, p)
        for i, (a, b) in enumerate(segs):
            d = b - a
            L = np.linalg.norm(d)
            R = _rot_z_to(d / L) if L > 1e-9 else np.eye(3)
            data.mocap_pos[ids[i]] = (a + b) / 2
            data.mocap_quat[ids[i]] = _quat_wxyz(R)
        data.mocap_pos[palm_id] = palm_c
        data.mocap_quat[palm_id] = _quat_wxyz(flR)
        return segs, palm_c, flR

    masks = np.zeros((T, 480, 640), bool)
    box_state, hand_state = [], []
    for k in range(T):
        segs, palm_c, flR = set_hand(k)
        for _ in range(NSUB):
            mujoco.mj_step(model, data)
        pos = data.xpos[box_body].copy()
        R = data.xmat[box_body].reshape(3, 3).copy()
        box_state.append((pos, R))
        hand_state.append((segs, palm_c, flR))
        box_m = mask_from_pts(project(box_corners(pos, R, p['box_half']), p))
        occ = hand_occluder(segs, palm_c, flR, p)
        masks[k] = box_m & ~occ
    np.savez_compressed(os.path.join(out, 'masks.npz'), box=masks)
    if render:
        render_videos(out, inp, mask0, robot, box_state, hand_state, p)
    return masks


def render_videos(out, inp, mask0, robot, box_state, hand_state, p):
    """camera.mp4: the recorded camera view (first frame as background, box + hand drawn).
    novel.mp4: the same motion seen from a different viewpoint on a plain background."""
    fps = 10
    cam_img = _load_bg(inp, mask0)
    p_nov = copy.deepcopy(p)
    th = 0.6
    C = np.array(p['cam']); T_ = np.array(p['tgt'])
    rel = C - T_
    rot = Rot.from_euler('z', 40, degrees=True).as_matrix()
    p_nov['cam'] = list(T_ + rot @ rel)
    w_cam = cv2.VideoWriter(os.path.join(out, 'camera.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), fps, (640, 480))
    w_nov = cv2.VideoWriter(os.path.join(out, 'novel.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), fps, (640, 480))
    for k, ((pos, R), (segs, palm_c, flR)) in enumerate(zip(box_state, hand_state)):
        for pp, w, bg in ((p, w_cam, cam_img), (p_nov, w_nov, np.full((480, 640, 3), 200, np.uint8))):
            im = bg.copy()
            bm = mask_from_pts(project(box_corners(pos, R, p['box_half']), pp))
            shade = np.array([150, 170, 190], np.uint8)  # cardboard (BGR)
            im[bm] = shade
            hm = hand_occluder(segs, palm_c, flR, pp, cam=cam_matrices(pp))
            im[hm] = (60, 60, 60)
            w.write(im)
    w_cam.release(); w_nov.release()


def _load_bg(inp, mask0):
    """First frame with the box removed (inpainted), used as the recorded-camera background."""
    im = cv2.imread(os.path.join(inp, 'first.png'))
    if im is None:
        return np.full((480, 640, 3), 128, np.uint8)
    im = cv2.resize(im, (640, 480))
    m = cv2.dilate(mask0.astype(np.uint8) * 255, np.ones((9, 9), np.uint8))
    return cv2.inpaint(im, m, 5, cv2.INPAINT_TELEA)


if __name__ == '__main__':
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    simulate(args[0], args[1], render='--render' in sys.argv)
