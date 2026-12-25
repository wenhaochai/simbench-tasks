"""Ball simulator for the Airbot MMK2 tennis-racket scene.

    python sim.py IN OUT [--render]

Physics: MuJoCo. The robot is kinematic: the right gripper's four pads and the
racket (held by the left gripper) are mocap bodies that follow the recorded
wrist poses. The yellow ball is a free rigid sphere; it moves only through
contact (pads, racket, table), friction and gravity. Nothing attaches the ball
to a body or places it by rule.
"""
import sys, os, json
import numpy as np, cv2, mujoco
from scipy.spatial.transform import Rotation as Rot, Slerp

W_, H_ = 640, 480
PAD_NAMES = ['padXp', 'padXm', 'padYp', 'padYm']
PAD_AXIS = {'padXp': 0, 'padXm': 0, 'padYp': 1, 'padYm': 1}
PAD_SIGN = {'padXp': 1, 'padXm': -1, 'padYp': 1, 'padYm': -1}
RIM_SEG = 24

# ---- fitted constants (see NOTES.md) -------------------------------------
PARAMS = {'rvec': [1.8094234721856894, -1.4355897188635052, 0.6634645681560957], 'tvec': [0.09367610631936957, 1.232454873771284, 0.4223965327169207], 'f': 495.19135612680947, 'conv': 'yzx', 'table_z': 0.9871454066642008, 'R': 0.04, 'm_ball': 0.03, 'mu_ball': 0.8, 'mu_table': 0.6, 'mu_racket': 0.6, 'mu_pad': 1.0, 'a': 0.11646157497701803, 'L': 0.07306113481143445, 'net_scale': 0.92, 'net_half': 0.002, 'handle_r': 0.01, 'rim': 0.004, 'Tr_rot': [0.7693534103696817, -3.1271138731523678, 1.1079084171999178], 'Tr_t': [0.059720375859274095, -0.0031439036570241052, 0.04883638875755027], 'gR': [0.1303541894186123, -0.14223081979072486, -0.13809420495800034], 'gap_open': 0.1176640538581602, 'gap_closed': 0.09, 'pad_half': 0.004, 'pad_w': 0.012, 'sR_open': 4.7, 'sR_closed': 8.5, 'dt': 0.002, 'sL_open': 3.0, 'sL_closed': 15.0}
PARAMS.setdefault('sL_open', 3.0)
PARAMS.setdefault('sL_closed', 15.0)


# ---- camera ---------------------------------------------------------------
class Camera:
    def __init__(self, rvec, tvec, f, cx=320.0, cy=240.0):
        self.R = Rot.from_rotvec(np.asarray(rvec, float))
        self.t = np.asarray(tvec, float)
        self.f, self.cx, self.cy = float(f), float(cx), float(cy)

    def to_cam(self, X):
        return self.R.apply(np.atleast_2d(X)) + self.t

    def project(self, X):
        Xc = self.to_cam(X)
        z = np.maximum(Xc[:, 2], 1e-4)
        return np.c_[self.f * Xc[:, 0] / z + self.cx, self.f * Xc[:, 1] / z + self.cy], Xc[:, 2]

    def ray(self, uv):
        uv = np.atleast_2d(uv)
        d = np.c_[(uv[:, 0] - self.cx) / self.f, (uv[:, 1] - self.cy) / self.f, np.ones(len(uv))]
        return self.R.inv().apply(d)

    def center(self):
        return -self.R.inv().apply(self.t)


def ray_plane(cam, uv, z0):
    C = cam.center()
    D = cam.ray(uv)
    s = (z0 - C[2]) / D[:, 2]
    return C + D * s[:, None]


def disk_mask(cam, X, r_world):
    """Silhouette of a sphere (radius r_world, centre X) as a bool image."""
    uv, depth = cam.project(X)
    u, v = uv[0]
    d = depth[0]
    rad = cam.f * r_world / np.sqrt(max(d * d - r_world * r_world, 1e-9))
    m = np.zeros((H_, W_), bool)
    x0, x1 = max(int(np.floor(u - rad)) - 1, 0), min(int(np.ceil(u + rad)) + 2, W_)
    y0, y1 = max(int(np.floor(v - rad)) - 1, 0), min(int(np.ceil(v + rad)) + 2, H_)
    if x1 <= x0 or y1 <= y0:
        return m
    yy, xx = np.mgrid[y0:y1, x0:x1]
    m[y0:y1, x0:x1] = (xx + 0.5 - u) ** 2 + (yy + 0.5 - v) ** 2 <= rad * rad
    return m


# ---- robot tracks -----------------------------------------------------------
def robot_track(robot, arm, conv, times):
    rt = robot['t']
    pos = robot['hand_' + arm]
    R = Rot.from_euler(conv, robot['hand_rot_' + arm])
    tc = np.clip(times, rt[0], rt[-1])
    k = np.clip(np.searchsorted(rt, tc, side='right') - 1, 0, len(rt) - 2)
    a = (tc - rt[k]) / (rt[k + 1] - rt[k])
    p = (1 - a)[:, None] * pos[k] + a[:, None] * pos[k + 1]
    Rt = Slerp(rt, R)(tc)
    return p, Rt


def closure(sumf, s_open, s_closed):
    return np.clip((sumf - s_open) / (s_closed - s_open), 0, 1)


def rot_quat_wxyz(R):
    q = R.as_quat()
    return np.array([q[3], q[0], q[1], q[2]])


# ---- physics ----------------------------------------------------------------
def build_xml(P):
    a, L, R = P['a'], P['L'], P['R']
    lines = ['<mujoco><option timestep="%g" gravity="0 0 -9.81" integrator="Euler"/>' % P['dt']]
    lines.append('<default><geom solref="0.01 1" solimp="0.9 0.95 0.001"/></default>')
    lines.append('<worldbody>')
    lines.append('<geom name="table" type="plane" pos="0 0 %g" size="3 3 0.1" friction="%g 0.005 0.0001"/>'
                 % (P['table_z'], P['mu_table']))
    lines.append('<body name="ball" pos="0 0 %g"><freejoint name="bj"/>' % (P['table_z'] + R))
    lines.append('<geom name="ball" type="sphere" size="%g" mass="%g" friction="%g 0.005 0.0001"/></body>'
                 % (R, P['m_ball'], P['mu_ball']))
    # racket: rim (ring of capsules), net (thin disc), handle; kinematic, held by the left hand
    lines.append('<body name="racket" mocap="true" pos="0 0 0">')
    th = np.linspace(0, 2 * np.pi, RIM_SEG, endpoint=False)
    pts = np.c_[a * np.cos(th), a * np.sin(th), np.zeros_like(th)]
    for k in range(RIM_SEG):
        p, q = pts[k], pts[(k + 1) % RIM_SEG]
        lines.append('<geom type="capsule" fromto="%g %g %g %g %g %g" size="%g" friction="%g 0.005 0.0001"/>'
                     % (*p, *q, P['rim'], P['mu_racket']))
    lines.append('<geom type="cylinder" size="%g %g" friction="%g 0.005 0.0001"/>'
                 % (a * P['net_scale'], P['net_half'], P['mu_racket']))
    lines.append('<geom type="capsule" fromto="%g 0 0 %g 0 0" size="%g" friction="%g 0.005 0.0001"/>'
                 % (-a, -a - L, P['handle_r'], P['mu_racket']))
    lines.append('</body>')
    # right gripper: four pads (mocap), closing symmetrically about the grasp point
    for name in PAD_NAMES:
        ax = PAD_AXIS[name]
        hs = [P['pad_w'], P['pad_w'], P['pad_w']]
        hs[ax] = P['pad_half']
        lines.append('<body name="%s" mocap="true" pos="0 0 0">' % name)
        lines.append('<geom type="box" size="%g %g %g" friction="%g 0.005 0.0001"/>' % (*hs, P['mu_pad']))
        lines.append('</body>')
    lines.append('</worldbody></mujoco>')
    return '\n'.join(lines)


def racket_rest_xy(first_img, cam, P):
    """Pixel centre of the racket rim ellipse in the first frame (the racket rests on the table there)."""
    hsv = cv2.cvtColor(first_img, cv2.COLOR_BGR2HSV)
    blue = cv2.inRange(hsv, (90, 60, 120), (115, 255, 255))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(blue)
    if n < 2:
        return None
    big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    m = (lab == big).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    filled = m.copy()
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cnt = max(cnts, key=cv2.contourArea)
    filled = np.zeros_like(m); cv2.drawContours(filled, [cnt], -1, 255, -1)
    P_ = np.argwhere(filled > 0)[:, ::-1].astype(float)   # (x, y)
    if len(P_) < 300:
        return None
    ctr = np.median(P_, 0)
    for _ in range(6):
        d = np.linalg.norm(P_ - ctr, axis=1)
        R0 = np.percentile(d, 70)
        sel = (d > 0.8 * R0) & (d < 1.2 * R0)
        if sel.sum() < 30:
            break
        (ex, ey), _, _ = cv2.fitEllipse(P_[sel].astype(np.float32))
        ctr = np.array([ex, ey])
    return ctr


def rest_on_table(P, pos, rot):
    """Lower a racket pose so that its lowest point touches the table (xy and yaw kept)."""
    th = np.linspace(0, 2 * np.pi, 60, endpoint=False)
    ring = np.c_[P['a'] * np.cos(th), P['a'] * np.sin(th), np.zeros_like(th)]
    hs = np.linspace(0, 1, 20)
    handle = np.c_[-P['a'] - P['L'] * hs, 0 * hs, 0 * hs]
    zs = rot.apply(np.r_[ring, handle])[:, 2]
    p = np.array(pos, float).copy()
    p[2] = P['table_z'] + P['rim'] - zs.min()
    return p


def racket_track(P, robot, tabs, rest_uv=None, cam=None):
    """Racket pose (position, rotation) for each time in tabs.

    Phase A (before the left grasp): the racket lies on the table where it was grasped.
    Phase B (held): the racket moves rigidly with the left wrist (pose from the recorded wrist).
    Phase C (after release): it is put down: the pose at release, lowered so that it rests on the table.
    """
    rt = robot['t']
    Tr_rot = Rot.from_rotvec(P['Tr_rot'])
    Tr_t = np.asarray(P['Tr_t'], float)
    pl, Rl = robot_track(robot, 'left', P['conv'], tabs)
    sumL = np.interp(tabs, rt, robot['fingers_left'].sum(1))
    cL = closure(sumL, P['sL_open'], P['sL_closed'])
    held = cL > 0.5
    idx = np.nonzero(held)[0]
    rot_all = Rl * Tr_rot
    pos_all = pl + Rl.apply(Tr_t)
    quat = rot_all.as_quat().copy()
    out_pos = pos_all.copy()
    if len(idx) == 0:
        return np.tile(rest_on_table(P, pos_all[0], rot_all[0]), (len(tabs), 1)), Rot.from_quat(np.tile(quat[0], (len(tabs), 1)))
    j0 = idx[0]
    rest0 = rest_on_table(P, pos_all[j0], rot_all[j0])
    if rest_uv is not None and cam is not None:
        # keep the resting pose on the pixel of the rim centre; the centre sits at the racket's own height
        for _ in range(3):
            rest0[:2] = ray_plane(cam, rest_uv[None], rest0[2])[0][:2]
            rest0 = rest_on_table(P, rest0, rot_all[j0])
    out_pos[:j0] = rest0
    quat[:j0] = quat[j0]
    after = np.nonzero(~held[j0:])[0]
    if len(after):
        j1 = j0 + after[0]
        rest1 = rest_on_table(P, pos_all[j1 - 1], rot_all[j1 - 1])
        out_pos[j1:] = rest1
        quat[j1:] = quat[j1 - 1]
    return out_pos, Rot.from_quat(quat)


def simulate(P, robot, cam, ball0, n_frames=None, settle=0.3, rest_uv=None):
    """Physics run; returns ball centre (N,3) at the robot's frame times."""
    rt = robot['t'] - robot['t'][0]
    N = len(rt) if n_frames is None else n_frames
    model = mujoco.MjModel.from_xml_string(build_xml(P))
    data = mujoco.MjData(model)
    dt = P['dt']
    t_grid = np.arange(0, rt[N - 1] + 1e-9 + settle, dt)
    tabs = np.maximum(t_grid - settle, 0.0) + robot['t'][0]
    ph, Rh = robot_track(robot, 'right', P['conv'], tabs)
    pr, Rr = racket_track(P, robot, tabs, rest_uv, cam)
    sumR = np.interp(tabs, robot['t'], robot['fingers_right'].sum(1))
    cR = closure(sumR, P['sR_open'], P['sR_closed'])
    gap = P['gap_open'] + (P['gap_closed'] - P['gap_open']) * cR
    gR = np.asarray(P['gR'], float)
    ids = {name: model.body(name).mocapid[0] for name in ['racket'] + PAD_NAMES}
    bj = model.joint('bj').qposadr[0]
    data.qpos[bj:bj + 3] = ball0
    data.qpos[bj + 3:bj + 7] = [1, 0, 0, 0]
    mujoco.mj_forward(model, data)

    def set_mocap(j):
        Rhj = Rh[j]
        for name in PAD_NAMES:
            e = np.zeros(3)
            e[PAD_AXIS[name]] = PAD_SIGN[name] * gap[j] / 2
            data.mocap_pos[ids[name]] = ph[j] + Rhj.apply(gR + e)
            data.mocap_quat[ids[name]] = rot_quat_wxyz(Rhj)
        data.mocap_pos[ids['racket']] = pr[j]
        data.mocap_quat[ids['racket']] = rot_quat_wxyz(Rr[j])

    out = np.zeros((N, 3))
    k_out = 0
    for j in range(len(t_grid)):
        set_mocap(j)
        mujoco.mj_step(model, data)
        tj = j * dt - settle
        while k_out < N and tj >= rt[k_out] - 1e-9:
            out[k_out] = data.qpos[bj:bj + 3]
            k_out += 1
        if k_out >= N:
            break
    if k_out < N:
        out[k_out:] = data.qpos[bj:bj + 3]
    return out, dict(pr=pr, Rr=Rr)


# ---- rendering ----------------------------------------------------------------
def draw_ball(img, cam, X, R, alpha=1.0):
    uv, depth = cam.project(X)
    u, v = uv[0]
    d = depth[0]
    rad = cam.f * R / np.sqrt(max(d * d - R * R, 1e-9))
    x0, x1 = int(max(u - rad - 2, 0)), int(min(u + rad + 3, W_))
    y0, y1 = int(max(v - rad - 2, 0)), int(min(v + rad + 3, H_))
    if x1 <= x0 or y1 <= y0:
        return
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(float)
    dx, dy = (xx + 0.5 - u) / rad, (yy + 0.5 - v) / rad
    r2 = dx * dx + dy * dy
    inside = r2 <= 1.0
    nz = np.sqrt(np.clip(1 - r2, 0, 1))
    shade = 0.35 + 0.65 * np.clip(0.6 * (-dx) + 0.5 * (-dy) + 0.6 * nz, 0, 1)
    col = np.zeros(inside.shape + (3,))
    col[..., 0] = 0.05 * 255
    col[..., 1] = 210 * shade
    col[..., 2] = 235 * shade
    roi = img[y0:y1, x0:x1].astype(float)
    roi[inside] = (1 - alpha) * roi[inside] + alpha * col[inside]
    img[y0:y1, x0:x1] = np.clip(roi, 0, 255).astype(np.uint8)


def draw_polyline3d(img, cam, pts, color, thick):
    uv, depth = cam.project(pts)
    ok = depth > 0.05
    uv = uv[ok].round().astype(np.int32)
    for a_, b_ in zip(uv[:-1], uv[1:]):
        if np.abs(a_ - b_).max() < 200:
            cv2.line(img, tuple(int(c) for c in a_), tuple(int(c) for c in b_), color, thick)


def draw_racket(img, cam, P, racket_pos, racket_rot):
    a, L = P['a'], P['L']
    th = np.linspace(0, 2 * np.pi, 120)
    ring = np.c_[a * np.cos(th), a * np.sin(th), np.zeros_like(th)]
    hs = np.linspace(0, 1, 40)
    handle = np.c_[-a - L * hs, np.zeros_like(hs), np.zeros_like(hs)]
    Rw = racket_rot
    ringw = racket_pos + Rw.apply(ring)
    handw = racket_pos + Rw.apply(handle)
    draw_polyline3d(img, cam, ringw, (200, 150, 90), 7)
    draw_polyline3d(img, cam, handw, (200, 150, 90), 9)


def look_camera(C, T, f, cx=320.0, cy=240.0):
    """Camera at C looking at T (OpenCV convention)."""
    fwd = np.asarray(T, float) - np.asarray(C, float)
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0.0, 0.0, 1.0]); right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    Rm = np.vstack([right, down, fwd])
    return Camera(Rot.from_matrix(Rm).as_rotvec(), -Rm @ np.asarray(C, float), f, cx, cy)


def render_videos(out_dir, P, robot, cam, first_img, first_mask, pos, aux):
    fps = 10.0
    N = len(pos)
    # background: first frame with the ball and the racket removed
    hsv = cv2.cvtColor(first_img, cv2.COLOR_BGR2HSV)
    blue = cv2.inRange(hsv, (90, 60, 120), (115, 255, 255))
    # remove the real racket's blue rim and handle (the net is left; a full fill smears badly)
    blue = cv2.dilate(blue, np.ones((5, 5), np.uint8))
    ball_m = cv2.dilate(first_mask.astype(np.uint8) * 255, np.ones((9, 9), np.uint8))
    bg = cv2.inpaint(first_img, np.maximum(blue, ball_m), 5, cv2.INPAINT_TELEA)
    # novel viewpoint: a clearly different camera, looking at the table from the side and above
    tgt = np.array([0.55, 0.0, 1.0])
    C0 = cam.center()
    cam2 = look_camera(tgt + np.array([-0.2, 0.75, 0.7]), tgt, 430.0)
    base2 = np.full((H_, W_, 3), (150, 140, 120), np.uint8)
    cam_w = cv2.VideoWriter(os.path.join(out_dir, 'camera.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), fps, (W_, H_))
    nov_w = cv2.VideoWriter(os.path.join(out_dir, 'novel.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), fps, (W_, H_))
    for i in range(N):
        rp, rr = aux['racket_pos'][i], aux['racket_rot'][i]
        fi = bg.copy()
        draw_racket(fi, cam, P, rp, rr)
        draw_ball(fi, cam, pos[i], P['R'])
        ni = base2.copy()
        draw_racket(ni, cam2, P, rp, rr)
        draw_ball(ni, cam2, pos[i], P['R'])
        cam_w.write(fi)
        nov_w.write(ni)
    cam_w.release(); nov_w.release()


# ---- main -------------------------------------------------------------------------
def main(argv):
    if len(argv) < 3:
        print(__doc__)
        return 1
    IN, OUT = argv[1], argv[2]
    render = '--render' in argv
    os.makedirs(OUT, exist_ok=True)
    P = dict(PARAMS)
    first = cv2.imread(os.path.join(IN, 'first.png'))
    mask0 = cv2.imread(os.path.join(IN, 'mask_ball.png'), 0) > 0
    robot = dict(np.load(os.path.join(IN, 'robot.npz')))
    cam = Camera(P['rvec'], P['tvec'], P['f'])
    ys, xs = np.nonzero(mask0)
    uv0 = np.array([[xs.mean(), ys.mean()]])
    ball0 = ray_plane(cam, uv0, P['table_z'] + P['R'])[0]
    rest_uv = racket_rest_xy(first, cam, P)
    pos, aux = simulate(P, robot, cam, ball0, rest_uv=rest_uv)
    masks = np.stack([disk_mask(cam, X, P['R']) for X in pos])
    np.savez_compressed(os.path.join(OUT, 'masks.npz'), ball=masks)
    if render:
        # racket path for drawing (same kinematics as the physics)
        pr, Rr = racket_track(P, robot, robot['t'] - robot['t'][0] + robot['t'][0], rest_uv, cam)
        aux2 = dict(racket_pos=list(pr), racket_rot=[Rr[k] for k in range(len(pos))])
        render_videos(OUT, P, robot, cam, first, mask0, pos, aux2)
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
