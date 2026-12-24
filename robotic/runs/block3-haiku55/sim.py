"""Physics simulator of a robot gripper grasping a red block on a table.

Engine: MuJoCo. World units are metres; robot-frame state is scaled by 0.1.
The block is a free rigid cylinder on a floor plane. The gripper hand is a
dynamic body with three slide joints (x, y, z), driven by position servos that
track the recorded gripper position; two fingers are slide joints driven by
position servos whose target comes from the recorded gripper opening. The
block moves only through contact, friction and gravity: nothing is attached,
and its path is never set by a rule. (A kinematic mocap hand was tried first;
MuJoCo gives mocap bodies zero velocity, so no friction acted and nothing could
be lifted.)
The camera is a fitted pinhole camera (cam_matrix). The block silhouette is the
convex hull of the projected top and bottom circles of the cylinder.
"""
import sys, os
import numpy as np
import cv2
import mujoco

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from params import P  # fitted constants (see NOTES.md)

W = 224
SUB = 20            # mujoco steps per frame interval
DT = 0.01           # mujoco timestep per sub-step (s)
SCALE = 0.1         # metres per robot-frame unit
NCIRC = 48


# ---------------------------------------------------------------- camera
# The camera is a pinhole with 3x4 matrix M acting on sim-world points
# (metres, z up, floor at z=0): M = K [R | -R C], built from camera centre C,
# look-at point T and focal length f, principal point at the image centre.
def cam_matrix(C, T, f):
    C = np.asarray(C, float); T = np.asarray(T, float)
    fwd = T - C; fwd = fwd / np.linalg.norm(fwd)
    right = np.cross(fwd, [0, 0, 1.0]); right = right / np.linalg.norm(right)
    up = np.cross(right, fwd)
    Rm = np.stack([right, -up, fwd])
    K = np.array([[f, 0, W / 2], [0, f, W / 2], [0, 0, 1.0]])
    return K @ np.c_[Rm, -Rm @ C]


def project(X, cam):
    """X: (...,3) sim-world points -> (...,2) pixel coords."""
    X = np.asarray(X, float)
    Xh = np.concatenate([X, np.ones(X.shape[:-1] + (1,))], -1)
    q = Xh @ np.asarray(cam['M']).T
    return q[..., :2] / q[..., 2:3]


def backproject_to_plane(px, z0, cam):
    """Sim-world point (x, y, z0) whose projection is pixel px."""
    M = np.asarray(cam['M'], float)
    u, v = px
    A = np.stack([M[:, 0], M[:, 1], M[:, 2] * z0 + M[:, 3]], 1)
    h = np.linalg.solve(A, np.array([u, v, 1.0]))
    h = h / h[2]
    return np.array([h[0], h[1], z0])


def silhouette_from_cyl(top_c, bot_c, R, cam):
    """Convex hull of the projected top and bottom circles, as a bool mask."""
    ang = np.linspace(0, 2 * np.pi, NCIRC, endpoint=False)
    # cylinder axis is z; circles are horizontal
    ring = np.stack([R * np.cos(ang), R * np.sin(ang), np.zeros_like(ang)], -1)
    pts = np.concatenate([project(ring + top_c, cam), project(ring + bot_c, cam)])
    m = np.zeros((W, W), np.uint8)
    hull = cv2.convexHull(pts.astype(np.float32)).reshape(-1, 2)
    SH = 4
    cv2.fillConvexPoly(m, np.round(hull * (1 << SH)).astype(np.int32), 1, lineType=cv2.LINE_AA, shift=SH)
    return m > 0


# ---------------------------------------------------------------- mujoco model
def build_xml(p):
    R, H = p['R'], p['H']
    mu = p['mu']
    A = 0.06   # finger base offset from the hand centre (m)
    tf = 0.004
    hf = p['Hf']
    yaw_deg = np.degrees(p['theta'])
    return f"""
<mujoco>
  <option timestep="{DT/SUB:.6f}" gravity="0 0 -9.81" integrator="Euler"/>
  <default>
    <geom condim="3" friction="{mu} 0.05 0.001" solref="0.004 1" solimp="0.95 0.99 0.001"/>
  </default>
  <worldbody>
    <geom name="floor" type="plane" size="2 2 0.1" pos="0 0 0" friction="{mu} 0.05 0.001"/>
    <body name="block" pos="0 0 {H}">
      <freejoint name="bj"/>
      <geom name="blockg" type="cylinder" size="{R} {H}" mass="{p['mass']}" rgba="1 0 0 1"/>
    </body>
    <body name="hand" pos="0 0 0">
      <joint name="hx" type="slide" axis="1 0 0" damping="{p['hdamp']}"/>
      <joint name="hy" type="slide" axis="0 1 0" damping="{p['hdamp']}"/>
      <joint name="hz" type="slide" axis="0 0 1" damping="{p['hdamp']}"/>
      <geom name="hbody" type="sphere" size="0.003" mass="0.1" contype="0" conaffinity="0"/>
      <body name="fL" pos="{-A} 0 0" euler="0 0 {yaw_deg}">
        <joint name="jL" type="slide" axis="1 0 0" range="0 {A+0.05}" damping="{p['fdamp']}"/>
        <geom name="gL" type="box" size="{tf} 0.012 {hf}" mass="0.02" rgba="0.2 0.2 0.2 1"/>
      </body>
      <body name="fR" pos="{A} 0 0" euler="0 0 {yaw_deg}">
        <joint name="jR" type="slide" axis="-1 0 0" range="0 {A+0.05}" damping="{p['fdamp']}"/>
        <geom name="gR" type="box" size="{tf} 0.012 {hf}" mass="0.02" rgba="0.2 0.2 0.2 1"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <position name="ax" joint="hx" kp="{p['kh']}" ctrlrange="-10 10"/>
    <position name="ay" joint="hy" kp="{p['kh']}" ctrlrange="-10 10"/>
    <position name="az" joint="hz" kp="{p['kh']}" ctrlrange="-10 10"/>
    <position name="aL" joint="jL" kp="{p['kp']}" ctrlrange="0 {A+0.05}"/>
    <position name="aR" joint="jR" kp="{p['kp']}" ctrlrange="0 {A+0.05}"/>
  </actuator>
</mujoco>
"""


def finger_target(opening, p):
    """Half-gap target for each finger's inward travel, from recorded opening."""
    sep = p['sep0'] + p['sep1'] * opening          # finger separation (m)
    return max(0.0, (0.06 - sep / 2))              # travel from the base offset


def hand_target(state, p):
    """Sim-world hand position for a robot-frame state row."""
    return np.asarray(state[:3], float) * SCALE + np.asarray(p['off'], float)


def run(states, block_xy, p, cam, return_masks=True, info=None):
    """states: (n,7) robot-frame states. block_xy: initial block centre (m).
    Returns list of bool masks (n,W,W) of the block silhouette."""
    model = mujoco.MjModel.from_xml_string(build_xml(p))
    data = mujoco.MjData(model)
    bj = model.joint('bj').qposadr[0]
    hx = model.joint('hx').qposadr[0]; hy = model.joint('hy').qposadr[0]; hz = model.joint('hz').qposadr[0]
    jL = model.joint('jL').qposadr[0]; jR = model.joint('jR').qposadr[0]
    H = p['H']
    n = len(states)
    h0 = hand_target(states[0], p)
    data.qpos[bj:bj + 7] = [block_xy[0], block_xy[1], H, 1, 0, 0, 0]
    data.qpos[hx], data.qpos[hy], data.qpos[hz] = h0
    data.qpos[jL] = data.qpos[jR] = finger_target(states[0][6], p)
    mujoco.mj_forward(model, data)
    masks = []
    for i in range(n):
        s = states[i]
        s_next = states[min(i + 1, n - 1)]
        for k in range(SUB):
            a = k / SUB
            pos = (1 - a) * s[:3] + a * s_next[:3]
            op = (1 - a) * s[6] + a * s_next[6]
            tgt = hand_target(pos, p)
            data.ctrl[0:3] = tgt
            data.ctrl[3] = data.ctrl[4] = finger_target(op, p)
            mujoco.mj_step(model, data)
        bp = data.qpos[bj:bj + 3].copy()
        q = data.qpos[bj + 3:bj + 7]
        Rm = np.zeros(9)
        mujoco.mju_quat2Mat(Rm, q)
        ax = Rm.reshape(3, 3)[:, 2]
        hand_pos = np.array([data.qpos[hx], data.qpos[hy], data.qpos[hz]])
        if info is not None:
            info.append({'block': bp.copy(), 'axis': ax.copy(), 'hand': hand_pos.copy(),
                         'sep': finger_target(s[6], p)})
        if return_masks:
            top = bp + ax * p['H']
            bot = bp - ax * p['H']
            masks.append(silhouette_from_cyl(top, bot, p['R'], cam))
    return masks


def block_xy_from_mask(mask, p, cam):
    """Initial block centre on the table from the first-frame silhouette.
    Chooses (x,y) so that the projected silhouette best matches the mask."""
    from scipy.optimize import minimize
    ys, xs = np.nonzero(mask)
    c = np.array([xs.mean(), ys.mean()])
    x0 = backproject_to_plane(c, p['H'], cam)[:2]

    def loss(xy):
        top = np.array([xy[0], xy[1], 2 * p['H']])
        bot = np.array([xy[0], xy[1], 0.0])
        m = silhouette_from_cyl(top, bot, p['R'], cam)
        inter = (m & mask).sum(); uni = (m | mask).sum()
        return 1 - inter / max(uni, 1)
    best = minimize(loss, x0, method='Nelder-Mead', options={'xatol': 1e-4, 'fatol': 1e-5, 'maxfev': 300})
    return best.x


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('inp'); ap.add_argument('out'); ap.add_argument('--render', action='store_true')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    first = cv2.imread(os.path.join(a.inp, 'first.png'))
    mask0 = cv2.imread(os.path.join(a.inp, 'mask_block.png'), 0) > 127
    rb = np.load(os.path.join(a.inp, 'robot.npz'))
    states = np.asarray(rb['state'], float)
    p = P['phys']
    cam = P['cam']
    xy = block_xy_from_mask(mask0, p, cam)
    masks = run(states, xy, p, cam)
    masks = np.stack(masks)
    np.savez_compressed(os.path.join(a.out, 'masks.npz'), block=masks)
    if a.render:
        from render import render_videos
        render_videos(a.out, first, mask0, states, xy, p, cam)


if __name__ == '__main__':
    main()
