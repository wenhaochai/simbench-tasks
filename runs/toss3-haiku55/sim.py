"""Cube-throw simulator: MuJoCo physics of a red cube, a two-finger gripper driven by the recorded
hand point and gripper opening, and the table. Camera is a fitted pinhole (fixed scene)."""
import sys, os, numpy as np, cv2, mujoco
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation as Rr

# ---- fitted constants (from dev videos, fixed camera) ----
CAM = np.array([1.28169, -1.31507, 0.92228, -0.4211, 0.15634, 0.33902, 306.30856])  # rotvec, t, f
W_, H_ = 640, 480
CX, CY = 320.0, 240.0
P = dict(hc=0.0125, mu_tab=0.7342, mu_cube=1.1797, theta=np.pi / 2, squeeze=0.002, kp=400.0,
         weld=0.01, cube_mass=0.02, open_k=0.001734, nsub=8, damp=0.0)

def cam_R_t():
    R = Rr.from_rotvec(CAM[:3]).as_matrix(); return R, CAM[3:6], CAM[6]

def project(X):
    R, t, f = cam_R_t()
    Xc = X @ R.T + t
    return np.c_[f * Xc[:, 0] / Xc[:, 2] + CX, f * Xc[:, 1] / Xc[:, 2] + CY]

def backproject_table(u, v, z):
    R, t, f = cam_R_t()
    C = -R.T @ t
    d = R.T @ np.array([(u - CX) / f, (v - CY) / f, 1.0])
    s = (z - C[2]) / d[2]
    return C + s * d

def box_corners(c, yaw, h):
    cs, sn = np.cos(yaw), np.sin(yaw)
    Rz = np.array([[cs, -sn, 0], [sn, cs, 0], [0, 0, 1]])
    L = np.array([[a, b, e] for a in (-h, h) for b in (-h, h) for e in (-h, h)])
    return L @ Rz.T + c

def silhouette(corners2d):
    m = np.zeros((H_, W_), np.uint8)
    hull = cv2.convexHull(np.round(corners2d * 16).astype(np.int32))
    cv2.fillConvexPoly(m, hull, 1, lineType=cv2.LINE_8, shift=4)
    return m.astype(bool)

def fit_initial(mask, hc):
    ys, xs = np.nonzero(mask)
    u0, v0 = xs.mean(), ys.mean()
    p0 = backproject_table(u0, v0, hc)
    best = None
    for yaw0 in np.linspace(0, np.pi / 2, 6, endpoint=False):
        def loss(q):
            c = np.r_[q[:2], hc]
            s = silhouette(project(box_corners(c, q[2], hc)))
            inter = np.logical_and(s, mask).sum(); uni = np.logical_or(s, mask).sum()
            return -inter / max(uni, 1)
        r = minimize(loss, np.r_[p0[:2], yaw0], method='Nelder-Mead',
                     options=dict(xatol=1e-4, fatol=1e-5, maxfev=300, initial_simplex=None))
        if best is None or r.fun < best.fun: best = r
    return best.x  # x, y, yaw

def fit_size(mask):
    best = None
    for hc in np.linspace(0.010, 0.022, 13):
        x = fit_initial(mask, hc)
        s = silhouette(project(box_corners(np.r_[x[:2], hc], x[2], hc)))
        iou = np.logical_and(s, mask).sum() / max(np.logical_or(s, mask).sum(), 1)
        if best is None or iou > best[0]: best = (iou, hc)
    return best[1]

def build_xml(cube_xy_yaw, hc, p):
    x0, y0, yaw = cube_xy_yaw
    qw = np.cos(yaw / 2); qz = np.sin(yaw / 2)
    th = p['theta']
    ux, uy = np.cos(th), np.sin(th)
    pad_half = 0.004; pad_lat = 0.012; pad_vert = 0.015
    qt = np.cos(th / 2); qs = np.sin(th / 2)
    # finger pads: boxes offset along u by gap/2+pad_half (slide joints)
    return f"""
<mujoco>
  <option timestep="0.0005" gravity="0 0 -9.81" integrator="Euler" cone="elliptic"/>
  <default><geom condim="3" solref="0.005 1" solimp="0.9 0.95 0.001"/></default>
  <worldbody>
    <geom name="table" type="plane" size="2 2 0.1" pos="0 0 0" contype="1" conaffinity="1" friction="{p['mu_tab']} 0.005 0.0001"/>
    <body name="cube" pos="{x0} {y0} {hc}" quat="{qw} 0 0 {qz}">
      <freejoint name="cubej"/>
      <geom name="cubeg" type="box" size="{hc} {hc} {hc}" mass="{p['cube_mass']}" contype="1" conaffinity="3" friction="{p['mu_cube']} 0.005 0.0001"/>
    </body>
    <body name="palm" pos="0 0 0.3">
      <freejoint name="palmj"/>
      <geom name="palmg" type="sphere" size="0.002" mass="0.05" contype="0" conaffinity="0"/>
      <body name="f1" pos="0 0 0">
        <joint name="j1" type="slide" axis="{ux} {uy} 0" range="-0.2 0.2" damping="0.5"/>
        <geom name="g1" type="box" size="{pad_half} {pad_lat} {pad_vert}" quat="{qt} 0 0 {qs}" contype="2" conaffinity="2" friction="{p['mu_cube']} 0.005 0.0001" mass="0.01"/>
      </body>
      <body name="f2" pos="0 0 0">
        <joint name="j2" type="slide" axis="{-ux} {-uy} 0" range="-0.2 0.2" damping="0.5"/>
        <geom name="g2" type="box" size="{pad_half} {pad_lat} {pad_vert}" quat="{qt} 0 0 {qs}" contype="2" conaffinity="2" friction="{p['mu_cube']} 0.005 0.0001" mass="0.01"/>
      </body>
    </body>
    <body name="mocap" mocap="true" pos="0 0 0.3"/>
  </worldbody>
  <contact><exclude body1="f1" body2="f2"/><exclude body1="palm" body2="f1"/><exclude body1="palm" body2="f2"/></contact>
  <equality><weld name="hold" body1="palm" body2="mocap" active="true" solref="{p['weld']} 1" solimp="0.99 0.999 0.001"/></equality>
  <actuator>
    <position name="a1" joint="j1" kp="{p['kp']}" ctrlrange="-0.2 0.2"/>
    <position name="a2" joint="j2" kp="{p['kp']}" ctrlrange="-0.2 0.2"/>
  </actuator>
</mujoco>
"""

def gap_target(g, hc, p):
    # finger centre offset (joint target) from recorded gripper value; cube width when holding ~ g=16
    # closing: jaw gap proportional to opening, holding a cube at g~16 (gap = cube width);
    # opening: gap grows linearly with g beyond the cube width
    if g <= 16.0:
        gap = 2 * hc * g / 16.0
    else:
        gap = 2 * hc + p['open_k'] * (g - 16.0)
    return max(0.0, gap / 2 + 0.004 - p['squeeze'])

def simulate(IN, hc, p, mask_fn=None):
    mask = cv2.imread(os.path.join(IN, 'mask_cube.png'), cv2.IMREAD_GRAYSCALE) > 127
    r = np.load(os.path.join(IN, 'robot.npz'))
    t = r['t'].astype(float); J = r['hand'].astype(float); G = r['gripper'].astype(float)
    cxy = fit_initial(mask, hc)
    xml = build_xml(cxy, hc, p)
    m = mujoco.MjModel.from_xml_string(xml); d = mujoco.MjData(m)
    cube_id = m.body('cube').id
    hand0 = J[0]
    d.mocap_pos[0] = hand0
    d.qpos[m.jnt_qposadr[m.joint('palmj').id]:][:3] = hand0
    d.qpos[m.jnt_qposadr[m.joint('palmj').id]:][3:7] = [1, 0, 0, 0]
    tg0 = gap_target(G[0], hc, p)
    d.qpos[m.jnt_qposadr[m.joint('j1').id]] = tg0
    d.qpos[m.jnt_qposadr[m.joint('j2').id]] = tg0
    mujoco.mj_forward(m, d)
    dt = m.opt.timestep * p['nsub']
    out = np.zeros((len(t), H_, W_), bool)
    poses = np.zeros((len(t), 8, 3))
    yaw = cxy[2]
    for i, ti in enumerate(t):
        if i > 0:
            t_prev = t[i - 1]
            n = max(1, int(round((ti - t_prev) / m.opt.timestep)))
            for k in range(n):
                a = (k + 1) / n
                hpos = J[i - 1] * (1 - a) + J[i] * a
                g = G[i - 1] * (1 - a) + G[i] * a
                d.mocap_pos[0] = hpos
                tg = gap_target(g, hc, p)
                d.ctrl[0] = tg; d.ctrl[1] = tg
                mujoco.mj_step(m, d)
        pos = d.xpos[cube_id].copy(); quat = d.xquat[cube_id].copy()
        Rm = Rr.from_quat([quat[1], quat[2], quat[3], quat[0]]).as_matrix()
        corners = (np.array([[a, b, e] for a in (-hc, hc) for b in (-hc, hc) for e in (-hc, hc)]) @ Rm.T) + pos
        poses[i] = corners
        out[i] = silhouette(project(corners))
    return out, dict(cube_xy=cxy, final=d.xpos[cube_id].copy(), corners=poses)

def main():
    IN, OUT = sys.argv[1], sys.argv[2]
    render = '--render' in sys.argv
    os.makedirs(OUT, exist_ok=True)
    mask0 = cv2.imread(os.path.join(IN, 'mask_cube.png'), cv2.IMREAD_GRAYSCALE) > 127
    P['hc'] = fit_size(mask0)
    masks, info = simulate(IN, P['hc'], P)
    np.savez_compressed(os.path.join(OUT, 'masks.npz'), cube=masks)
    print('done', masks.shape, info['cube_xy'], info['final'])
    if render:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from render import render_videos
        render_videos(IN, OUT, masks, info['corners'])

if __name__ == '__main__':
    main()
