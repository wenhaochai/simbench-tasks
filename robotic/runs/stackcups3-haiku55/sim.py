"""Physics simulator of three cups on a table, pushed and grasped by a robot gripper.

Usage: python sim.py IN OUT [--render]

Physics: MuJoCo. Cups are free rigid cylinders with contact and friction on a table.
The gripper is two pads, each a dynamic box driven by three position actuators toward the
recorded hand point (pads kept HAND_TO_CUP below it) and separated by the recorded finger
opening (a position command). Whether a cup is held is decided by contact and friction only.
Nothing is attached to the gripper and no cup position is set by a rule.
Cups start from the first frame: their centres come from mask_cups.png, mapped to the table
with the fitted camera (M_CAM). Output silhouettes are the projected cup footprints.
"""
import os, sys
import numpy as np
import cv2
import mujoco

# Camera: orthographic-like affine map from table (x, y) in the robot base frame to pixels,
# fitted to 150 hand/cup correspondences from the three dev videos (median residual ~21 px).
# rows: x, y, 1 ; columns: u, v
M_CAM = np.array([[-27.686, 1224.786],
                  [831.2, 192.587],
                  [376.639, -118.374]])
LIN = M_CAM[:2]
OFF = M_CAM[2]
HAND_TO_CUP = 0.30                   # pads sit this far below the recorded hand point (fitted)
Z_CUP = -0.11                        # cup centre height on the table, base frame (grasp height)
CUP_R = 0.048                        # cup radius (m), from the cup disc area in the image
CUP_H = 0.090                        # cup height (m)
CUP_MASS = 0.03
TABLE_TOP = Z_CUP - CUP_H / 2
PAD_HALF_T = 0.008
PAD_HALF_H = 0.012
PAD_HALF_X = 0.05
PAD_FRICTION = 1.5
PRESS = 0.010                        # how far the pads press into the cup wall when closed (m)
SOLREF = '0.004 1'                   # contact stiffness of pads and cups
CUP_FRICTION = 1.0
ROLL_FRIC = 0.0001                    # rolling friction: stops the cups from rolling away once tipped
DT = 0.002
PAD_KP = 300.0                       # pads follow their commanded positions through this gain


def project(X):
    return X[:, :2] @ LIN + OFF


def back_project(u, v):
    return np.linalg.solve(LIN.T, np.array([u, v]) - OFF)


def initial_cups(mask):
    from scipy import ndimage as ndi
    m = mask.astype(np.uint8)
    d = cv2.distanceTransform(m, cv2.DIST_L2, 5)
    mx = ndi.maximum_filter(d, size=41)
    pk = np.argwhere((d == mx) & (d > 15))
    if len(pk) < 3:
        pk = np.argwhere((d == mx) & (d > 5))
    pk = sorted(pk, key=lambda p: -d[p[0], p[1]])[:3]
    out = []
    for py, px in pk:
        # the visible disc is the top of the cup; use its image centre
        out.append(back_project(px, py))
    while len(out) < 3:
        # a cup that is not visible at the start is placed off the table's view (should not happen)
        out.append(np.array([1.0 + 0.2 * len(out), 1.0]))
    out = np.array(out)
    # cups cannot interpenetrate on the table: separate the (noisy) initial centres minimally
    for _ in range(200):
        moved = False
        for i in range(len(out)):
            for j in range(i + 1, len(out)):
                d = out[j] - out[i]; dist = np.linalg.norm(d)
                if dist < 2 * CUP_R + 0.004:
                    push = (2 * CUP_R + 0.004 - dist) / 2 * (d / (dist + 1e-9) if dist > 1e-9 else np.array([1.0, 0.0]))
                    out[i] -= push; out[j] += push; moved = True
        if not moved:
            break
    return out


def build_model(cup_xy):
    cups = ''
    for i, (x, y) in enumerate(cup_xy):
        cups += f'''
    <body name="cup{i}" pos="{x:.4f} {y:.4f} {Z_CUP:.4f}">
      <freejoint/>
      <geom type="cylinder" size="{CUP_R} {CUP_H/2}" mass="{CUP_MASS}" friction="{CUP_FRICTION} 0.005 {ROLL_FRIC}" solref="{SOLREF}"
            contype="1" conaffinity="3" rgba="1 1 1 1"/>
    </body>'''
    pads = ''
    acts = ''
    for s in ('L', 'R'):
        pads += f'''
    <body name="pad{s}" pos="0 0 0">
      <joint name="pad{s}_x" type="slide" axis="1 0 0" damping="2"/>
      <joint name="pad{s}_y" type="slide" axis="0 1 0" damping="2"/>
      <joint name="pad{s}_z" type="slide" axis="0 0 1" damping="2"/>
      <geom type="box" size="{PAD_HALF_X} {PAD_HALF_T} {PAD_HALF_H}" mass="0.02" friction="{PAD_FRICTION} 0.005 {ROLL_FRIC}" solref="{SOLREF}"
            contype="2" conaffinity="1" rgba="0.2 0.2 0.2 1"/>
    </body>'''
        for ax in 'xyz':
            acts += f'<position name="pad{s}_{ax}" joint="pad{s}_{ax}" kp="{PAD_KP}"/>'
    xml = f'''<mujoco>
  <option timestep="{DT}" gravity="0 0 -9.81" integrator="Euler"/>
  <worldbody>
    <geom name="table" type="plane" pos="0 0 {TABLE_TOP:.4f}" size="2 2 0.1" friction="{CUP_FRICTION} 0.005 {ROLL_FRIC}"
          contype="1" conaffinity="3"/>
    {pads}
    {cups}
  </worldbody>
  <actuator>{acts}</actuator>
</mujoco>'''
    return mujoco.MjModel.from_xml_string(xml)


def run(IN, OUT, render):
    r = np.load(os.path.join(IN, 'robot.npz'))
    t = r['t']; n = len(t)
    mask = cv2.imread(os.path.join(IN, 'mask_cups.png'), 0) > 127
    cup_xy = initial_cups(mask)
    model = build_model(cup_xy)
    data = mujoco.MjData(model)
    ctrl_ids = [model.actuator(f'pad{s}_{ax}').id for s in 'LR' for ax in 'xyz']
    hand = r['hand']; grip = r['gripper']
    # start: pads at the first frame's pose, cups settled
    L, R_ = pad_targets_t(0.0, t, hand, grip)
    set_pads(data, ctrl_ids, L, R_)
    for _ in range(200):
        mujoco.mj_step(model, data)
    set_pads(data, ctrl_ids, L, R_)
    mujoco.mj_forward(model, data)
    for _ in range(50):
        mujoco.mj_step(model, data)
    masks = np.zeros((n, 480, 640), bool)
    for k in range(n):
        tk = t[k]
        while data.time < tk - 1e-9:
            L, R_ = pad_targets_t(data.time, t, hand, grip)
            set_pads(data, ctrl_ids, L, R_)
            mujoco.mj_step(model, data)
        masks[k] = silhouette(model, data)
    os.makedirs(OUT, exist_ok=True)
    np.savez_compressed(os.path.join(OUT, 'masks.npz'), cups=masks)
    if render:
        render_videos(OUT, os.path.join(IN, 'first.png'), masks, n)


def set_pads(data, ctrl_ids, L, R):
    data.ctrl[ctrl_ids] = np.r_[L, R]


def pad_half(g):
    """Half-separation of the pads for a recorded opening g (m). Closed on a cup (g = 0.06)
    the pads press PRESS into the cup wall; open (g = 0.1) they clear it."""
    return (CUP_R - PRESS + PAD_HALF_T) + 0.475 * (g - 0.06)


def pad_targets_t(tt, t, hand, grip):
    """Pad targets at time tt: the hand point, pads along the world y axis, pads HAND_TO_CUP below."""
    hx = np.interp(tt, t, hand[:, 0]); hy = np.interp(tt, t, hand[:, 1])
    hz = np.interp(tt, t, hand[:, 2]); g = np.interp(tt, t, grip)
    z = hz - HAND_TO_CUP
    half = pad_half(g)
    return np.array([hx, hy + half, z]), np.array([hx, hy - half, z])


def silhouette(model, data):
    out = np.zeros((480, 640), np.uint8)
    for i in range(3):
        c = data.body(f'cup{i}').xpos
        ang = np.linspace(0, 2 * np.pi, 48, endpoint=False)
        ring = np.c_[c[0] + CUP_R * np.cos(ang), c[1] + CUP_R * np.sin(ang), np.full(48, c[2])]
        hull = cv2.convexHull(project(ring).astype(np.float32))
        cv2.fillConvexPoly(out, np.round(hull).astype(np.int32), 1)
    return out.astype(bool)


def render_videos(OUT, IN_first, masks, n):
    """camera.mp4: the table as the recorded camera sees it, with the simulated cups drawn in place.
    The robot is not simulated and is not drawn. novel.mp4: the same frames seen from another
    viewpoint (a perspective warp of the table plane)."""
    first = cv2.imread(IN_first)
    mask0 = cv2.imread(IN_first.replace('first.png', 'mask_cups.png'), 0) > 127
    bg = cv2.inpaint(first, cv2.dilate(mask0.astype(np.uint8) * 255, np.ones((7, 7), np.uint8)), 5, cv2.INPAINT_TELEA)
    H = np.array([[0.85, 0.12, 60.0], [-0.10, 0.95, 40.0], [0.0004, 0.0002, 1.0]])
    vw = cv2.VideoWriter(os.path.join(OUT, 'camera.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), 10, (640, 480))
    vn = cv2.VideoWriter(os.path.join(OUT, 'novel.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), 10, (640, 480))
    for k in range(n):
        f = bg.copy()
        m = masks[k]
        edge = m & ~cv2.erode(m.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        f[m] = (235, 235, 235)
        f[edge] = (150, 150, 150)
        vw.write(f)
        vn.write(cv2.warpPerspective(f, H, (640, 480), borderValue=(90, 90, 90)))
    vw.release(); vn.release()


if __name__ == '__main__':
    IN, OUT = sys.argv[1], sys.argv[2]
    run(IN, OUT, '--render' in sys.argv)
