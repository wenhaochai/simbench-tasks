"""Ball simulator for the MMK2 tennis-racket scene.

usage: python sim.py IN OUT [--render]

The ball is a dynamic sphere in MuJoCo. It rests on a table plane, is moved only by
contacts (right gripper walls and palm with friction, the racket) and gravity.
The robot moves kinematic (mocap) bodies from robot.npz: a right-hand cage (four walls and a
palm, present while the fingers are closed) and the left wrist, which holds the racket by a weld.
When the left fingers open, the weld is released and the racket falls under gravity.
Camera and start state are fitted offline on the dev videos (see NOTES.md).
"""
import sys, os, argparse
import numpy as np
import cv2
import mujoco
cv2.setNumThreads(1)
from scipy.spatial.transform import Rotation as Rot

# ---- fitted camera (pinhole, robot frame -> pixels) -------------------------
F_PX = 525.0
CX, CY = 320.0, 240.0
CAM_RV = np.array([-3.98, 1.241, 0.639])
CAM_T = np.array([0.145, 1.089, 1.210])
R_CAM = Rot.from_rotvec(CAM_RV).as_matrix()
BALL_R = 0.0355          # m, from apparent size vs depth on dev

# ---- tunable model constants ----------------------------------------------
P = dict(
    ball_mass=0.05,
    mu=2.5,              # gripper and racket friction on the ball
    wall_gap=0.05,       # m, wall clearance when the cup is open (walls are parked then)
    wall_pen=0.012,      # m, penetration of the cage walls when the cup is closed
    g0=0.6, g1=0.85,     # finger-signal thresholds for the cup closure
    g_on=0.6,            # closure above which the walls and palm are placed around the ball
    cup_delta=(0.02, 0.02, -0.02),  # m, cage centre relative to the right wrist (fitted)
    rac_off=(-0.32, 0.03, -0.065),  # racket centre relative to left wrist (first frame + fit)
    rac_r=0.12, rac_h=0.004,
    roll=0.0001,         # rolling friction (inactive with condim 3; kept small)
    rac_mass=0.2,        # kg, racket (dynamic once released)
    rel_hi=0.6, rel_lo=0.3,  # left finger closure: racket is released after it was closed (>rel_hi) and opens (<rel_lo)
    rac_seq='XYZ',      # Euler convention of the left wrist orientation (None: fixed world offset)
    rac_disc=np.eye(3),  # local rotation of the racket disc in the wrist frame
    rac_local=(0.078, 0.203, -0.279),  # racket centre in the left wrist frame (fitted to start and end positions)
    palm_gap=0.02,       # m, palm top sits this far under the ball centre when closed
    g_off=0.3,           # closure below which the cage opens again (hysteresis; g_on closes it)
    palm_mode='closed',  # 'closed': palm only while fingers closed; 'after_grasp': stays under the ball once grasped
    palm_seq=None,       # Euler convention for the right wrist orientation of the palm (None: world aligned)
    dt=0.002, sub=50,    # 0.1 s per recorded frame
)


def racket_centre(rob, i):
    """Racket centre at frame i: rigid with the left wrist (rotated by its Euler angles when rac_seq is set)."""
    if P.get('rac_seq'):
        R = Rot.from_euler(P['rac_seq'], rob['hand_rot_left'][i]).as_matrix()
        return rob['hand_left'][i] + R @ np.array(P['rac_local'], float)
    return rob['hand_left'][i] + np.array(P['rac_off'], float)


def project(X):
    Xc = X @ R_CAM.T + CAM_T
    z = Xc[..., 2]
    u = F_PX * Xc[..., 0] / z + CX
    v = F_PX * Xc[..., 1] / z + CY
    return np.stack([u, v], -1), z


def backproject(u, v, Z):
    Xc = Z * np.array([(u - CX) / F_PX, (v - CY) / F_PX, 1.0])
    return R_CAM.T @ (Xc - CAM_T)


def closure(fingers):
    """0 = open, 1 = closed, from the four finger-pair joints of one hand."""
    s = fingers[:, [4, 6, 8, 10]].mean(1)
    return np.clip((s - P['g0']) / (P['g1'] - P['g0']), 0.0, 1.0)


def build_xml(z_table, x0, r, rp, rq):
    m = P['ball_mass']; mu = P['mu']
    w = 0.005  # half thickness of a wall
    hz = 0.15
    return f"""
<mujoco model="scene">
  <option timestep="{P['dt']}" gravity="0 0 -9.81" integrator="Euler" cone="elliptic"/>
  <default>
    <geom condim="3" friction="{mu} 0.005 {P['roll']}" solref="0.005 1" solimp="0.9 0.95 0.001"/>
  </default>
  <worldbody>
    <geom name="table" type="plane" pos="0 0 {z_table:.5f}" size="3 3 0.1" friction="{mu} 0.005 0.0001"/>
    <body name="ball" pos="{x0[0]:.5f} {x0[1]:.5f} {x0[2]:.5f}">
      <freejoint name="ball_free"/>
      <geom name="ball_g" type="sphere" size="{r:.5f}" mass="{m}" rgba="1 0.9 0 1"/>
    </body>
    <body name="wall_xp" mocap="true" pos="0 0 0">
      <geom type="box" size="{w} 0.04 {hz}" rgba="0.5 0.5 0.5 0.3"/>
    </body>
    <body name="wall_xm" mocap="true" pos="0 0 0">
      <geom type="box" size="{w} 0.04 {hz}" rgba="0.5 0.5 0.5 0.3"/>
    </body>
    <body name="wall_yp" mocap="true" pos="0 0 0">
      <geom type="box" size="0.04 {w} {hz}" rgba="0.5 0.5 0.5 0.3"/>
    </body>
    <body name="wall_ym" mocap="true" pos="0 0 0">
      <geom type="box" size="0.04 {w} {hz}" rgba="0.5 0.5 0.5 0.3"/>
    </body>
    <body name="palm" mocap="true" pos="0 0 0">
      <geom type="box" size="0.035 0.04 0.006" rgba="0.5 0.5 0.5 0.3"/>
    </body>
    <body name="racket" mocap="true" pos="{rp[0]:.5f} {rp[1]:.5f} {rp[2]:.5f}" quat="{rq[0]:.6f} {rq[1]:.6f} {rq[2]:.6f} {rq[3]:.6f}"/>
    <body name="racket_free" pos="{rp[0]:.5f} {rp[1]:.5f} {rp[2]:.5f}" quat="{rq[0]:.6f} {rq[1]:.6f} {rq[2]:.6f} {rq[3]:.6f}">
      <freejoint name="racket_free_j"/>
      <geom name="racket_g" type="cylinder" size="{P['rac_r']} {P['rac_h']}" mass="{P['rac_mass']}" rgba="0.3 0.5 0.9 0.6"/>
    </body>
  </worldbody>
  <equality>
    <weld name="hold_racket" body1="racket" body2="racket_free" active="true" solref="0.01 1"/>
  </equality>
</mujoco>
"""


def simulate(X0, z_table, rob, nframes):
    """Run the physics. Returns ball centres and racket centres, both (nframes, 3)."""
    r = BALL_R
    rp0 = racket_centre(rob, 0)
    rq0 = Rot.from_matrix(Rot.from_euler(P['rac_seq'], rob['hand_rot_left'][0]).as_matrix() @ P['rac_disc']).as_quat() if P.get('rac_seq') else np.array([0, 0, 0, 1.0])
    rq0 = np.array([rq0[3], rq0[0], rq0[1], rq0[2]])
    xml = build_xml(z_table, X0, r, rp0, rq0)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mid = {n: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, n)
           for n in ['wall_xp', 'wall_xm', 'wall_yp', 'wall_ym', 'palm', 'racket']}
    mocap = {k: model.body_mocapid[v] for k, v in mid.items()}
    ball_qadr = model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, 'ball_free')]
    racket_qadr = model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, 'racket_free_j')]
    weld_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, 'hold_racket')
    # left hand lets go of the racket once its fingers have closed and then opened
    gl = closure(rob['fingers_left'])
    release_at = None
    closed_seen = False
    for i in range(len(gl)):
        if gl[i] >= P['rel_hi']:
            closed_seen = True
        if closed_seen and gl[i] < P['rel_lo']:
            release_at = i
            break

    hr = rob['hand_right']; hl = rob['hand_left']
    gr = closure(rob['fingers_right'])
    delta = np.array(P['cup_delta']); roff = np.array(P['rac_off'])
    Rr = Rot.from_euler(P['palm_seq'], rob['hand_rot_right']).as_matrix() if P.get('palm_seq') else None
    grasped = np.maximum.accumulate(gr >= P['g_on'])
    # cage state with hysteresis: closes when the fingers pass g_on, opens when they fall below g_off
    g_off = P.get('g_off', P['g_on'])
    cage = np.zeros(len(gr), bool)
    state = False
    for k in range(len(gr)):
        if not state and gr[k] >= P['g_on']:
            state = True
        elif state and gr[k] < g_off:
            state = False
        cage[k] = state

    def palm_target(i, c, on):
        if P.get('palm_mode') == 'after_grasp':
            on = 1.0 if grasped[i] else 0.0
        Rm = Rr[i] if Rr is not None else np.eye(3)
        pos = c + Rm @ np.array([0.0, 0.0, -(r + P['palm_gap'])])
        return on * pos + (1 - on) * (c + np.array([0.0, 0.0, -2.0]))

    if P.get('rac_seq'):
        Rl = Rot.from_euler(P['rac_seq'], rob['hand_rot_left']).as_matrix()
        rloc = np.array(P['rac_local'], float)
    else:
        Rl = None; rloc = None

    def set_palm_quat(i):
        if Rr is None:
            return
        q = Rot.from_matrix(Rr[i]).as_quat()
        data.mocap_quat[mocap['palm']] = [q[3], q[0], q[1], q[2]]

    def set_racket_quat(i):
        if Rl is None:
            return
        q = Rot.from_matrix(Rl[i] @ P['rac_disc']).as_quat()  # x,y,z,w
        data.mocap_quat[mocap['racket']] = [q[3], q[0], q[1], q[2]]

    def targets(i):
        c = hr[i] + delta
        g = gr[i]
        # walls exist only while the fingers are closed; when open they are parked far away
        on = 1.0 if cage[i] else 0.0
        q = np.clip((g - P['g_on']) / (1.0 - P['g_on']), 0.0, 1.0)
        d = r + 0.005 + P['wall_gap'] * (1 - q) - P['wall_pen'] * q
        park = np.array([0.0, 0.0, -2.0])
        wx = np.array([d, 0, 0]); wy = np.array([0, d, 0])
        pos = {
            'wall_xp': on * (c + wx) + (1 - on) * (c + park),
            'wall_xm': on * (c - wx) + (1 - on) * (c + park),
            'wall_yp': on * (c + wy) + (1 - on) * (c + park),
            'wall_ym': on * (c - wy) + (1 - on) * (c + park),
            'palm': palm_target(i, c, on),
            'racket': (hl[i] + Rl[i] @ rloc) if Rl is not None else (hl[i] + roff),
        }
        return pos

    # initialise mocap positions at frame 0
    tg = targets(0)
    for k, p in tg.items():
        data.mocap_pos[mocap[k]] = p
    mujoco.mj_forward(model, data)

    centres = np.zeros((nframes, 3))
    rac_traj = np.zeros((nframes, 3))
    n = len(hr)
    for i in range(nframes):
        # record the state at time t_i (start of interval i), then advance to t_{i+1}
        centres[i] = data.qpos[ball_qadr:ball_qadr + 3]
        rac_traj[i] = data.qpos[racket_qadr:racket_qadr + 3]
        j = min(i, n - 1)
        j1 = min(i + 1, n - 1)
        if i >= n - 1:
            # hold the last robot pose
            tgt_a = targets(j)
            tgt_b = tgt_a
        else:
            tgt_a = targets(j)
            tgt_b = targets(j1)
        set_racket_quat(j)
        set_palm_quat(j)
        if release_at is not None and i >= release_at:
            data.eq_active[weld_id] = 0
        for s in range(P['sub']):
            a = s / P['sub']
            for k in tgt_a:
                data.mocap_pos[mocap[k]] = (1 - a) * tgt_a[k] + a * tgt_b[k]
            mujoco.mj_step(model, data)
        if not np.all(np.isfinite(data.qpos[ball_qadr:ball_qadr + 3])):
            # numerical guard only: restore the last finite state of the ball
            data.qpos[ball_qadr:ball_qadr + 3] = centres[i] if i > 0 else X0
    return centres, rac_traj


def ball_mask(c, z):
    m = np.zeros((480, 640), np.uint8)
    if not np.all(np.isfinite(c)):
        return m.astype(bool)
    uv, depth = project(c)
    depth = max(float(depth), 0.05)
    rho = min(F_PX * BALL_R / depth, 400.0)
    u, v = np.clip(uv, -1e4, 1e4)
    cv2.circle(m, (int(round(u)), int(round(v))), max(1, int(round(rho))), 1, -1)
    return m.astype(bool)


# ---- rendering (cheap overlays on the recorded background, and a second view) ----
def _proj_with(X, R, T, f):
    Xc = X @ R.T + T
    z = np.maximum(Xc[..., 2], 1e-3)
    return np.stack([f * Xc[..., 0] / z + CX, f * Xc[..., 1] / z + CY], -1), Xc[..., 2]


def _draw_frame(img, centres, rac, rob, i, R, T, f):
    img = img.copy()
    # racket: disc of radius rac_r at its centre, drawn as an ellipse
    rc = rac[i]
    uv, z = _proj_with(rc[None], R, T, f)
    rr = f * P['rac_r'] / z[0]
    overlay = img.copy()
    cv2.ellipse(overlay, (int(uv[0, 0]), int(uv[0, 1])), (int(rr), max(2, int(rr * 0.35))), 0, 0, 360, (200, 120, 40), -1)
    img = cv2.addWeighted(overlay, 0.45, img, 0.55, 0)
    # hands: small grey markers at the wrists
    for key in ['hand_right', 'hand_left']:
        uvh, zh = _proj_with(rob[key][i][None], R, T, f)
        cv2.circle(img, (int(uvh[0, 0]), int(uvh[0, 1])), 9, (150, 150, 150), -1)
    # ball
    uvb, zb = _proj_with(centres[i][None], R, T, f)
    rb = f * BALL_R / zb[0]
    cv2.circle(img, (int(uvb[0, 0]), int(uvb[0, 1])), max(2, int(round(rb))), (0, 215, 255), -1)
    return img


def render(inp, out, centres, rac, rob):
    bg = cv2.imread(os.path.join(inp, 'first.png'))
    m0 = cv2.imread(os.path.join(inp, 'mask_ball.png'), 0)
    m0 = cv2.dilate(m0, np.ones((7, 7), np.uint8))
    bg_clean = cv2.inpaint(bg, m0, 5, cv2.INPAINT_TELEA)
    n = len(centres)
    w1 = cv2.VideoWriter(os.path.join(out, 'camera.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), 10, (640, 480))
    for i in range(n):
        w1.write(_draw_frame(bg_clean, centres, rac, rob, i, R_CAM, CAM_T, F_PX))
    w1.release()
    # second viewpoint: same motion, camera turned about the table and moved back
    R2 = R_CAM @ Rot.from_euler('z', 70, degrees=True).as_matrix()
    T2 = CAM_T + np.array([0.6, -0.4, 0.4])
    plain = np.full((480, 640, 3), (120, 110, 100), np.uint8)
    w2 = cv2.VideoWriter(os.path.join(out, 'novel.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), 10, (640, 480))
    for i in range(n):
        w2.write(_draw_frame(plain, centres, rac, rob, i, R2, T2, 450.0))
    w2.release()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('inp'); ap.add_argument('out'); ap.add_argument('--render', action='store_true')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rob = dict(np.load(os.path.join(a.inp, 'robot.npz')))
    m0 = cv2.imread(os.path.join(a.inp, 'mask_ball.png'), 0) > 127
    ys, xs = np.nonzero(m0)
    u0, v0 = xs.mean(), ys.mean()
    rho0 = np.sqrt(m0.sum() / np.pi)
    Z0 = F_PX * BALL_R / rho0
    X0 = backproject(u0, v0, Z0)
    z_table = X0[2] - BALL_R
    X0 = X0.copy()
    nframes = len(rob['t'])
    centres, rac = simulate(X0, z_table, rob, nframes)
    masks = np.stack([ball_mask(c, None) for c in centres])
    np.savez_compressed(os.path.join(a.out, 'masks.npz'), ball=masks)
    if a.render:
        render(a.inp, a.out, centres, rac, rob)


if __name__ == '__main__':
    main()
