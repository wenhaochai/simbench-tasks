"""Door simulator for the AlphaBot 2 microwave scene.

Physics (MuJoCo): the microwave door is a rigid panel on a vertical hinge, held shut by a latch.
A push-button beside the door releases the latch when a hand presses it (contact, travel
threshold). A torsion spring then opens the door until a stop. The two robot hands are
kinematic spheres that follow the recorded hand positions; they can push the door shut by
contact and friction. Nothing is attached to the hands and no motion is scripted.

Rendering: the door silhouette is the projection of the panel corners at the simulated hinge
angle, through a pinhole camera fitted to the closed door of the first frame.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import sys
import numpy as np
import cv2
import mujoco
cv2.setNumThreads(1)

# ---- fitted constants (dev cases) -------------------------------------------------------
PARAMS = dict(
    hx=-0.1251, hy=0.1940, hz=0.0036, psi=-1.6886, W=0.3205, r=0.8293,
    bx=-0.0402, by=-0.2372, bz=0.1126,
    oL=[0.0280, -0.2389, 0.1380], oR=[0.2261, 0.3290, -0.0259],
    k_open=3.0832, c_door=0.0327, th_max=1.2220, m_door=0.3332, mu=0.9146,
    hand_r=0.0493, spring_over=0.2902,
)
F_CAM = 2000.0   # focal length in units of the door width (fitted with the closed-door quad)
DT = 0.002
SLACK = 0.005
CATCH = 0.05
BTN_THR = 0.002
BTN_TRAVEL = 0.01
BTN_R = 0.01
K_BTN = 50.0
C_BTN = 2.0
T_OPEN = 0.3


def build_xml(P):
    W = P['W']; Hd = P['r'] * W; T = 0.02
    H = [P['hx'], P['hy'], P['hz']]; psi = P['psi']
    B = [P['bx'], P['by'], P['bz']]
    nb = [-np.sin(psi), np.cos(psi), 0.0]  # inward press direction
    hr = P['hand_r']
    hands = ''.join(
        f'<body name="hand{h}" mocap="true" pos="0 0 -5"><geom name="hg{h}" type="sphere" '
        f'size="{hr}" mass="0.01" contype="3" conaffinity="3"/></body>' for h in 'LR')
    return f"""<mujoco model="door">
 <compiler angle="radian"/>
 <option timestep="{DT}" gravity="0 0 0" integrator="Euler" cone="elliptic" impratio="1"/>
 <default><geom condim="3" solref="0.003 1" solimp="0.9 0.95 0.001"/>
  <joint solreflimit="0.002 1" solimplimit="0.99 0.999 0.0001"/></default>
 <worldbody>
  <body name="door" pos="{H[0]} {H[1]} {H[2]}" euler="0 0 {psi}">
    <joint name="hinge" type="hinge" axis="0 0 -1" range="-{SLACK} {P['th_max']}" limited="true"
           stiffness="{P['k_open']}" springref="{P['th_max'] + P['spring_over']}" damping="{P['c_door']}"/>
    <geom name="doorgeom" type="box" pos="{W/2} 0 {Hd/2}" size="{W/2} {T/2} {Hd/2}"
          mass="{P['m_door']}" friction="{P['mu']} 0.01 0.001" contype="1" conaffinity="1"/>
  </body>
  <body name="button" pos="{B[0]} {B[1]} {B[2]}">
    <joint name="btn" type="slide" axis="{nb[0]} {nb[1]} {nb[2]}" range="0 {BTN_TRAVEL}" limited="true"
           stiffness="{K_BTN}" springref="0" damping="{C_BTN}"/>
    <geom name="btngeom" type="sphere" size="{BTN_R}" mass="0.01" contype="2" conaffinity="2"/>
  </body>{hands}
 </worldbody>
</mujoco>"""


def simulate_angles(P, robot, n_out, dt_out=0.1):
    m = mujoco.MjModel.from_xml_string(build_xml(P))
    d = mujoco.MjData(m)
    hid = m.joint('hinge').qposadr[0]; bid = m.joint('btn').qposadr[0]
    jid = m.joint('hinge').id
    mocap = {h: m.body(f'hand{h}').mocapid[0] for h in 'LR'}
    t = np.asarray(robot['t'], float)
    tr = {'L': np.asarray(robot['hand_left'], float), 'R': np.asarray(robot['hand_right'], float)}
    off = {'L': np.asarray(P['oL'], float), 'R': np.asarray(P['oR'], float)}
    mujoco.mj_resetData(m, d)
    latched = True; opened = False
    m.jnt_range[jid] = [-SLACK, SLACK]
    th = np.zeros(n_out); ko = 0
    t_end = float(t[-1])
    nsteps = int(round(t_end / DT))
    for i in range(nsteps + 1):
        tau = i * DT
        while ko < n_out and tau >= ko * dt_out - 1e-9:
            th[ko] = d.qpos[hid]; ko += 1
        if ko >= n_out:
            break
        for h in 'LR':
            p = np.array([np.interp(tau, t, tr[h][:, j]) for j in range(3)])
            d.mocap_pos[mocap[h]] = p + off[h]
        if latched and d.qpos[bid] > BTN_THR:
            latched = False; opened = False
            m.jnt_range[jid] = [-SLACK, P['th_max']]
        elif not latched:
            if d.qpos[hid] > T_OPEN:
                opened = True
            if opened and d.qpos[hid] < CATCH:
                latched = True
                m.jnt_range[jid] = [-SLACK, SLACK]
        mujoco.mj_step(m, d)
    if ko < n_out:
        th[ko:] = d.qpos[hid]
    return th


def camera_from_quad(mask):
    """Pinhole camera (unit door: width 1, height F_R) from the door quad in the first frame."""
    m = (mask > 0).astype(np.uint8)
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    c = max(cs, key=cv2.contourArea)
    ap = cv2.approxPolyDP(c, 6, True).reshape(-1, 2).astype(np.float64)
    return ap


CAM_R = 0.85
QUAD_DEFAULT = np.array([[145, 100], [466, 101], [443, 269], [186, 265]], np.float64)


def camera_pose(quad, f, r):
    obj = np.array([[0, 0, r], [1, 0, r], [1, 0, 0], [0, 0, 0]], np.float64)
    K = np.array([[f, 0, 320.], [0, f, 240.], [0, 0, 1.]])
    ok, rv, tv = cv2.solvePnP(obj, quad, K, None, flags=cv2.SOLVEPNP_IPPE)
    R, _ = cv2.Rodrigues(rv)
    return R, tv.ravel(), K


def door_corners(P, th):
    W = P['W']; r = P['r']; psi = P['psi']
    c, s = np.cos(psi), np.sin(psi)
    Rz = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
    H = np.array([P['hx'], P['hy'], P['hz']])
    dl = np.array([np.cos(th), -np.sin(th), 0.])
    free = H + W * (Rz @ dl)
    top = np.array([0, 0, W * r])
    return np.stack([H, free, free + top, H + top]), Rz, H


def render_mask(P, th, Rcam, tcam, K):
    corners, Rz, H = door_corners(P, th)
    W = P['W']
    # world (robot frame) -> camera: X_unit = Rz^T (X - H) / W, then unit pinhole pose
    A = Rcam @ Rz.T / W
    b = tcam - Rcam @ Rz.T @ H / W
    Xc = corners @ A.T + b
    if (Xc[:, 2] <= 0.02).any():
        return np.zeros((480, 640), bool)
    f = K[0, 0]
    uv = np.stack([f * Xc[:, 0] / Xc[:, 2] + 320., f * Xc[:, 1] / Xc[:, 2] + 240.], 1)
    uv = np.clip(uv, -3000, 3000)
    msk = np.zeros((480, 640), np.uint8)
    cv2.fillPoly(msk, [np.round(uv * 16).astype(np.int32)], 1, shift=4)
    return msk.astype(bool)


def _door_quad_img(P, th, Rcam, tcam, K):
    corners, Rz, H = door_corners(P, th)
    W = P['W']
    A = Rcam @ Rz.T / W
    b = tcam - Rcam @ Rz.T @ H / W
    Xc = corners @ A.T + b
    f = K[0, 0]
    return np.stack([f * Xc[:, 0] / Xc[:, 2] + 320., f * Xc[:, 1] / Xc[:, 2] + 240.], 1)


def _pinhole_from_pose(Rw2c, tw2c, f):
    K = np.array([[f, 0, 320.], [0, f, 240.], [0, 0, 1.]])
    return K, Rw2c, tw2c


def _project(X, Rw2c, tw2c, K):
    Xc = X @ Rw2c.T + tw2c
    z = np.maximum(Xc[:, 2], 1e-3)
    return np.stack([K[0, 0] * Xc[:, 0] / z + 320., K[0, 0] * Xc[:, 1] / z + 240.], 1), Xc[:, 2]


def novel_camera(P, Rcam, tcam, K, angle_deg=38.0):
    """Same distance and height as the recorded camera, but orbited around the door centre."""
    W = P['W']; r = P['r']
    psi = P['psi']
    Rz = np.array([[np.cos(psi), -np.sin(psi), 0.], [np.sin(psi), np.cos(psi), 0.], [0., 0., 1.]])
    H = np.array([P['hx'], P['hy'], P['hz']])
    centre = H + Rz @ np.array([0.5 * W, 0.0, 0.5 * r * W])
    Cu = -Rcam.T @ tcam                      # camera centre in unit door frame
    Cw = H + W * (Rz @ Cu)                   # camera centre in robot frame
    a = np.deg2rad(angle_deg)
    rot = np.array([[np.cos(a), -np.sin(a), 0.], [np.sin(a), np.cos(a), 0.], [0., 0., 1.]])
    Cn = centre + rot @ (Cw - centre)
    z = centre - Cn; z /= np.linalg.norm(z)
    x = np.cross(z, [0., 0., 1.]); x /= np.linalg.norm(x)
    y = np.cross(z, x)
    Rw2c = np.stack([x, y, z])
    tw2c = -Rw2c @ Cn
    return Rw2c, tw2c, K


def _background_from_first_frame(first_bgr, door_mask):
    m = (door_mask > 0).astype(np.uint8) * 255
    m = cv2.dilate(m, np.ones((7, 7), np.uint8))
    return cv2.inpaint(first_bgr, m, 7, cv2.INPAINT_TELEA)


def render_videos(P, th, robot, first_bgr, door_mask0, Rcam, tcam, K, out_dir):
    import imageio.v2 as iio
    n = len(th); fps = 10
    bg = _background_from_first_frame(first_bgr, door_mask0)
    beige = np.array([205, 210, 212], np.float32)
    # camera view: original camera, background = first frame with the door removed
    w_cam = iio.get_writer(os.path.join(out_dir, 'camera.mp4'), fps=fps, codec='libx264', macro_block_size=1, quality=7)
    for k in range(n):
        frame = bg.copy()
        quad = _door_quad_img(P, th[k], Rcam, tcam, K)
        if np.all(np.isfinite(quad)):
            cv2.fillPoly(frame, [np.round(quad).astype(np.int32)], tuple(int(v) for v in beige))
            cv2.polylines(frame, [np.round(quad).astype(np.int32)], True, (150, 150, 150), 1)
        w_cam.append_data(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    w_cam.close()
    # novel view: orbited camera, plain background, door and both hands as 3D objects
    Rn, tn, Kn = novel_camera(P, Rcam, tcam, K)
    w_nov = iio.get_writer(os.path.join(out_dir, 'novel.mp4'), fps=fps, codec='libx264', macro_block_size=1, quality=7)
    psi = P['psi']
    Rz = np.array([[np.cos(psi), -np.sin(psi), 0.], [np.sin(psi), np.cos(psi), 0.], [0., 0., 1.]])
    H = np.array([P['hx'], P['hy'], P['hz']])
    W = P['W']; Hd = P['r'] * W
    hL = robot['hand_left'] + np.asarray(P['oL']); hR = robot['hand_right'] + np.asarray(P['oR'])
    tt = np.asarray(robot['t'], float)
    for k in range(n):
        frame = np.full((480, 640, 3), 235, np.uint8)
        frame[330:, :] = 215
        corners, _, _ = door_corners(P, th[k])
        uv, z = _project(corners, Rn, tn, Kn)
        if np.all(z > 0):
            cv2.fillPoly(frame, [np.round(uv).astype(np.int32)], (200, 215, 215))
            cv2.polylines(frame, [np.round(uv).astype(np.int32)], True, (120, 120, 120), 2)
        # microwave body behind the door
        body = np.array([H + [0, 0, 0], H + [-0.02, 0.0, 0], H + [-0.02, 0.0, Hd], H + [0, 0, Hd]], float)
        bodyb = np.array([H + [0.0, 0.0, 0.0] + Rz @ np.array([W + 0.05, 0.0, 0.0]),
                          H + Rz @ np.array([W + 0.05, 0.0, Hd]), H + Rz @ np.array([0.0, 0.0, Hd])])
        for idx in [k]:
            pass
        i_k = min(k, len(tt) - 1)
        for hp, col in [(hL[i_k], (60, 60, 60)), (hR[i_k], (40, 40, 40))]:
            pts, zz = _project(hp[None, :], Rn, tn, Kn)
            if zz[0] > 0:
                rad = int(np.clip(Kn[0, 0] * P['hand_r'] / zz[0], 4, 80))
                cv2.circle(frame, (int(pts[0, 0]), int(pts[0, 1])), rad, col, -1)
        w_nov.append_data(frame)
    w_nov.close()


def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    render = '--render' in sys.argv
    IN, OUT = args[0], args[1]
    os.makedirs(OUT, exist_ok=True)
    robot = dict(np.load(os.path.join(IN, 'robot.npz')))
    mask0 = cv2.imread(os.path.join(IN, 'mask_door.png'), 0)
    n = len(robot['t'])
    th = simulate_angles(PARAMS, robot, n, 0.1)
    Rcam, tcam, K = camera_pose(QUAD_DEFAULT, F_CAM, CAM_R)
    masks = np.zeros((n, 480, 640), bool)
    for k in range(n):
        masks[k] = render_mask(PARAMS, th[k], Rcam, tcam, K)
    np.savez_compressed(os.path.join(OUT, 'masks.npz'), door=masks)
    if render:
        first = cv2.imread(os.path.join(IN, 'first.png'))
        render_videos(PARAMS, th, robot, first, (mask0 > 0), Rcam, tcam, K, OUT)


if __name__ == '__main__':
    main()
