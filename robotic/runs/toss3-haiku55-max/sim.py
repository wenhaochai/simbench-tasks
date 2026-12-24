"""Simulator of the red-cube throw (SO-100 scene).

usage: python sim.py IN OUT [--render]
IN: first.png, mask_cube.png, robot.npz (t, joints, gripper, hand)
OUT: masks.npz (cube, bool (len(t),480,640)); with --render also camera.mp4 and novel.mp4
"""
import sys, os
import numpy as np, cv2, mujoco
from scipy.spatial.transform import Rotation as Rot

# ---- fixed scene parameters (fitted on the dev videos, see NOTES.md) ----
RV = np.array([1.1892181981070695, -1.146289891554801, 1.23531384875301])  # camera rotation vector (world -> camera)
CAM_C = np.array([-0.3091131771921558, -0.38497986814894264, 0.0935605224358211])                              # camera centre, robot base frame (m)
CAM_F = 380.81755086236126                                                               # focal length (px); principal point at image centre
CUBE_S = 0.025      # red cube side (m)
CUBE_M = 0.03       # kg
MU_C, MU_T, MU_J = 0.8, 0.5, 3.0   # friction: cube-jaw uses the larger of the two
D16 = 0.031         # jaw centre separation when gripper reads 16 (the cube width)
KD = 0.030 / 15.3   # jaw separation per gripper unit (closed = 0.7 gives ~0)
ZOFF = -0.02        # jaw centre below the hand point (jaws span hand-0.04 .. hand)
JAW_T, JAW_L, JAW_H = 0.004, 0.012, 0.02
PSI = np.deg2rad(90.0)  # jaw closing axis in the base frame
DT = 0.002

def cam_R():
    R, _ = cv2.Rodrigues(RV); return R

def project(X):
    R = cam_R(); Xc = (np.asarray(X, float) - CAM_C) @ R.T
    return np.c_[CAM_F * Xc[:, 0] / Xc[:, 2] + 320.0, CAM_F * Xc[:, 1] / Xc[:, 2] + 240.0], Xc[:, 2]

def backproject_z(u, v, z):
    R = cam_R(); d = R.T @ np.array([(u - 320.0) / CAM_F, (v - 240.0) / CAM_F, 1.0])
    t = (z - CAM_C[2]) / d[2]
    return CAM_C + t * d

def make_model(black_xy):
    h = CUBE_S / 2
    bl = ''
    if black_xy is not None:
        bl = (f'<body name="black" pos="{black_xy[0]} {black_xy[1]} {h}"><freejoint name="black_j"/>'
              f'<geom type="box" size="{h} {h} {h}" mass="{CUBE_M}" contype="3" conaffinity="3" friction="{MU_C} 0.005 0.0001" solref="0.005 1"/></body>')
    xml = f'''<mujoco><option timestep="{DT}" gravity="0 0 -9.81" integrator="Euler"/>
<worldbody>
<geom name="table" type="plane" size="2 2 0.1" pos="0 0 0" contype="1" conaffinity="1" friction="{MU_T} 0.005 0.0001"/>
<body name="cube" pos="0 0 {h}"><freejoint name="cube_j"/><geom name="cubeg" type="box" size="{h} {h} {h}" mass="{CUBE_M}" contype="3" conaffinity="3" friction="{MU_C} 0.005 0.0001" solref="0.005 1"/></body>
{bl}
<body name="jawA" pos="0 0 0.1"><freejoint name="jawA_j"/><geom type="box" size="{JAW_L} {JAW_T} {JAW_H}" mass="0.05" contype="2" conaffinity="1" friction="{MU_J} 0.005 0.0001" solref="0.005 1"/></body>
<body name="jawB" pos="0 0 0.1"><freejoint name="jawB_j"/><geom type="box" size="{JAW_L} {JAW_T} {JAW_H}" mass="0.05" contype="2" conaffinity="1" friction="{MU_J} 0.005 0.0001" solref="0.005 1"/></body>
</worldbody></mujoco>'''
    return xml

def jaw_paths(robot, ts):
    t = np.asarray(robot['t'], float); H = np.asarray(robot['hand'], float)
    G = np.asarray(robot['gripper'], float); J = np.asarray(robot['joints'], float)
    hx = np.interp(ts, t, H[:, 0]); hy = np.interp(ts, t, H[:, 1]); hz = np.interp(ts, t, H[:, 2])
    g = np.interp(ts, t, G)
    D = np.maximum(D16 + KD * (g - 16.0), 0.0)
    ax = np.c_[np.cos(PSI) * np.ones_like(hx), np.sin(PSI) * np.ones_like(hx), np.zeros_like(hx)]
    base = np.c_[hx, hy, hz + ZOFF]
    A = base + 0.5 * D[:, None] * ax; B = base - 0.5 * D[:, None] * ax
    vA = np.gradient(A, DT, axis=0); vB = np.gradient(B, DT, axis=0)
    return A, B, vA, vB

def simulate(robot, x0, y0, yaw0=0.0, black_xy=None):
    t_end = float(np.asarray(robot['t'], float)[-1])
    ts = np.arange(0.0, t_end + DT, DT)
    m = mujoco.MjModel.from_xml_string(make_model(black_xy)); d = mujoco.MjData(m)
    jid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)
    qA = m.jnt_qposadr[jid('jawA_j')]; qB = m.jnt_qposadr[jid('jawB_j')]
    dA = m.jnt_dofadr[jid('jawA_j')]; dB = m.jnt_dofadr[jid('jawB_j')]
    qc = m.jnt_qposadr[jid('cube_j')]
    d.qpos[qc:qc + 3] = [x0, y0, CUBE_S / 2]
    q = Rot.from_euler('z', yaw0).as_quat()  # x y z w
    d.qpos[qc + 3:qc + 7] = [q[3], q[0], q[1], q[2]]
    if black_xy is not None:
        qk = m.jnt_qposadr[jid('black_j')]
        d.qpos[qk:qk + 3] = [black_xy[0], black_xy[1], CUBE_S / 2]; d.qpos[qk + 3] = 1
    mujoco.mj_forward(m, d)
    A, B, vA, vB = jaw_paths(robot, ts)
    rec = np.zeros((len(ts), 7))
    for k in range(len(ts)):
        d.qpos[qA:qA + 3] = A[k]; d.qpos[qA + 3:qA + 7] = [1, 0, 0, 0]
        d.qvel[dA:dA + 3] = vA[k]; d.qvel[dA + 3:dA + 6] = 0
        d.qpos[qB:qB + 3] = B[k]; d.qpos[qB + 3:qB + 7] = [1, 0, 0, 0]
        d.qvel[dB:dB + 3] = vB[k]; d.qvel[dB + 3:dB + 6] = 0
        rec[k, :3] = d.qpos[qc:qc + 3]; rec[k, 3:] = d.qpos[qc + 3:qc + 7]
        mujoco.mj_step(m, d)
    return ts, rec, A, B

def silhouette(pos, quat, h):
    R = Rot.from_quat([quat[1], quat[2], quat[3], quat[0]]).as_matrix()
    c = np.array([[a, b, e] for a in (-h, h) for b in (-h, h) for e in (-h, h)])
    uv, z = project(c @ R.T + pos)
    return cv2.convexHull(uv.astype(np.float32)).reshape(-1, 2)

def find_black_cube(img):
    """position on the table of the black cube in first.png, or None"""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    dark = (hsv[:, :, 2] < 60).astype(np.uint8)
    dark[:330] = 0
    n, lab, st, cen = cv2.connectedComponentsWithStats(dark)
    best = None
    for i in range(1, n):
        if 150 < st[i, cv2.CC_STAT_AREA] < 4000 and cen[i][1] > 360:
            if best is None or st[i, cv2.CC_STAT_AREA] > st[best, cv2.CC_STAT_AREA]:
                best = i
    if best is None:
        return None
    u, v = cen[best]
    return backproject_z(u, v, CUBE_S / 2)[:2]

def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    render = '--render' in sys.argv
    inp, out = args[0], args[1]
    os.makedirs(out, exist_ok=True)
    img = cv2.imread(os.path.join(inp, 'first.png'))
    mk = cv2.imread(os.path.join(inp, 'mask_cube.png'), cv2.IMREAD_GRAYSCALE) > 127
    robot = dict(np.load(os.path.join(inp, 'robot.npz')))
    ys, xs = np.nonzero(mk)
    X0 = backproject_z(xs.mean(), ys.mean(), CUBE_S / 2)
    black = find_black_cube(img)
    ts, rec, A, B = simulate(robot, X0[0], X0[1], 0.0, black)
    tt = np.asarray(robot['t'], float)
    idx = np.clip(np.round(tt / DT).astype(int), 0, len(ts) - 1)
    cube = np.zeros((len(tt), 480, 640), bool)
    for i, k in enumerate(idx):
        hull = silhouette(rec[k, :3], rec[k, 3:], CUBE_S / 2)
        m8 = np.zeros((480, 640), np.uint8)
        cv2.fillConvexPoly(m8, np.round(hull).astype(np.int32), 1)
        cube[i] = m8.astype(bool)
    np.savez(os.path.join(out, 'masks.npz'), cube=cube)
    if render:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from render import render_videos
        render_videos(out, img, mk, robot, ts, rec, idx, black)

if __name__ == '__main__':
    main()
