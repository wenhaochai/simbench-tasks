"""Simulator of the SO-100 red-cube throw scene.

python sim.py IN OUT [--render]
"""
import sys, os, math
import numpy as np
import cv2
import mujoco

# ----------------------------------------------------------------------------
# Fitted constants
# ----------------------------------------------------------------------------
# camera (OpenCV convention, world = robot base frame, z up), fitted on dev videos
CAM_RVEC = np.array([1.203855974447319, -1.2842765001122312, 1.2115587577396651])
CAM_TVEC = np.array([-0.36860874603011123, 0.11031046441348587, 0.40024953518457446])
CAM_F = 519.9728961997001
CAM_C = (320.0, 240.0)
W_IMG, H_IMG = 640, 480

# SO-100 kinematics (public model), hand point = wrist + L3 along the gripper axis
PY, DSH, HSH, L1, L2, L3 = -0.0452, 0.0306, 0.119, 0.116, 0.135, 0.1601
C1, C2, C3 = -0.24378, 0.28231, -0.03854
JOINT_OFFSET_DEG = np.array([-0.545, 0.491, 2.555, -1.180, 0.0])  # fitted calibration error of the arm

P = dict(
    lag=1.0 / 30,          # video lags the recorded joints by ~1 frame
    grip_lead=0.0,         # extra lead of the gripper signal relative to the arm (s)
    interp='pchip',        # smooth (C1) interpolation of the recorded motion
    cube_s=0.0298,         # red cube side
    cube_mass=0.015,
    black_s=0.020,
    black_mass=0.010,
    mu_table=0.16,         # cube-table friction
    mu_jaw=0.35,           # cube-jaw friction (PLA on PLA)
    mu_cubes=0.5,
    solref_table=(0.004, 0.13),  # bouncy: restitution ~0.65
    solref_jaw=(0.004, 1.0),
    g_hold=17.5,           # gripper reading at which the jaw tips are exactly one cube (3 cm) apart
    jaw_bias=0.0,          # servo command offset (units of the reading)
    jaw_kp=20.0,           # Nm/rad
    jaw_kv=0.08,
    jaw_tmax=0.40,         # Nm, servo torque limit at the jaw
    dt=0.00025,
)

# gripper geometry, in the gripper frame (x = along gripper axis a, y = lateral w, z = n towards moving jaw)
FIX_JAW = dict(pos=(0.130, 0.0, -0.0205), half=(0.040, 0.010, 0.0055))
JAW_HINGE = (0.072, 0.0, 0.0205)
MOV_JAW = dict(pos=(0.058, 0.0, 0.0), half=(0.040, 0.010, 0.0055))  # relative to hinge, inner face at z=0.015 of gripper


def cam_R():
    return cv2.Rodrigues(CAM_RVEC)[0]


def project(X, R=None, t=None, f=None):
    R = cam_R() if R is None else R
    t = CAM_TVEC if t is None else t
    f = CAM_F if f is None else f
    Xc = X @ R.T + t
    return np.stack([f * Xc[:, 0] / Xc[:, 2] + CAM_C[0], f * Xc[:, 1] / Xc[:, 2] + CAM_C[1]], 1)


# ----------------------------------------------------------------------------
# Robot joint mapping
# ----------------------------------------------------------------------------
def model_angles(joints, gripper):
    """recorded (deg) -> model joint values: pan, shoulder, elbow, wrist (rad, relative), roll, jaw"""
    q = np.radians(np.atleast_2d(joints) + JOINT_OFFSET_DEG)
    t0 = -q[:, 0] - np.pi / 2
    f1 = q[:, 1] + C1
    e = -q[:, 2] + C2
    w = -q[:, 3] + C3
    roll = q[:, 4]
    jaw = np.radians(np.atleast_1d(gripper) - P['g_hold'])
    return np.stack([t0, f1, e, w, roll, jaw], 1)


# ----------------------------------------------------------------------------
# Initial state from the first frame
# ----------------------------------------------------------------------------
CUBE_V = np.array([[i, j, k] for i in (-.5, .5) for j in (-.5, .5) for k in (-.5, .5)])


def rotz(t):
    c, s = math.cos(t), math.sin(t)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])


class Sil:
    def __init__(self, mask):
        from scipy.ndimage import map_coordinates
        self.mc = map_coordinates
        cnt, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        c = max(cnt, key=len)
        pts = c[:, 0, :].astype(float)
        self.cpts = pts[np.linspace(0, len(pts) - 1, 60).astype(int)]
        edge = np.zeros(mask.shape, np.uint8)
        cv2.drawContours(edge, [c], -1, 1, 1)
        self.dt = cv2.distanceTransform(1 - edge, cv2.DIST_L2, 5)

    def res(self, uv):
        hull = cv2.convexHull(uv.astype(np.float32))
        r1 = np.array([cv2.pointPolygonTest(hull, (float(q[0]), float(q[1])), True) for q in self.cpts])
        h = hull[:, 0, :]
        h2 = np.roll(h, -1, 0)
        t = np.linspace(0, 1, 8, endpoint=False)
        bp = (h[:, None] * (1 - t[None, :, None]) + h2[:, None] * t[None, :, None]).reshape(-1, 2)
        r2 = self.mc(self.dt, [bp[:, 1], bp[:, 0]], order=1, mode='nearest')
        r2 = np.r_[r2, np.zeros(max(0, 80 - len(r2)))][:80]
        return np.r_[r1, 0.7 * r2]


def backproject(u, v, z):
    R = cam_R()
    C = -R.T @ CAM_TVEC
    d = np.array([(u - CAM_C[0]) / CAM_F, (v - CAM_C[1]) / CAM_F, 1.0]) @ R
    return C + (z - C[2]) / d[2] * d


def fit_box_on_table(mask, size, fit_size=False):
    from scipy.optimize import least_squares
    sil = Sil(mask)
    ys, xs = np.nonzero(mask)
    X0 = backproject(xs.mean(), ys.mean(), size / 2)
    best = None
    for yaw0 in (0.0, 0.4, 0.8, 1.2):
        if fit_size:
            def r(q):
                V = (CUBE_V * q[3]) @ rotz(q[2]).T + np.array([q[0], q[1], q[3] / 2])
                return sil.res(project(V))
            x0 = [X0[0], X0[1], yaw0, size]
        else:
            def r(q):
                V = (CUBE_V * size) @ rotz(q[2]).T + np.array([q[0], q[1], size / 2])
                return sil.res(project(V))
            x0 = [X0[0], X0[1], yaw0]
        try:
            rr = least_squares(r, x0, max_nfev=200)
        except Exception:
            continue
        if best is None or rr.cost < best.cost:
            best = rr
    return best.x


def detect_black(first, red_mask):
    hsv = cv2.cvtColor(first, cv2.COLOR_BGR2HSV)
    dark = (hsv[..., 2] < 70)
    dark[:280] = False
    near_red = cv2.dilate(red_mask.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    dark &= ~near_red
    h_, s_, v_ = [hsv[..., i].astype(int) for i in range(3)]
    robot = ((((h_ < 8) | (h_ > 170)) & (s_ > 110) & (v_ > 50)) | ((h_ > 95) & (h_ < 130) & (s_ > 100) & (v_ > 35))) & ~near_red
    robot = cv2.dilate(robot.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    dark = cv2.morphologyEx(dark.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, st, cen = cv2.connectedComponentsWithStats(dark)
    best = None
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if a < 250 or w < 12 or h < 12:
            continue
        fill = a / float(w * h)
        if fill < 0.5 or w > 3 * h or h > 3 * w:
            continue
        if (robot & (lab == i)).sum() > 0.05 * a:
            continue  # part of the arm (servo housings are dark too)
        # skip blobs touching the robot side of the image top-left region
        if best is None or a > st[best][4]:
            best = i
    if best is None:
        return None
    m = lab == best
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0
    x, y, w, h, a = st[best]
    touches_edge = x <= 1 or x + w >= W_IMG - 1 or y + h >= H_IMG - 1
    q = fit_box_on_table(m, P['black_s'], fit_size=False)
    if not touches_edge:
        q2 = fit_box_on_table(m, P['black_s'], fit_size=True)
        if 0.012 < q2[3] < 0.035:
            return (q2[0], q2[1], q2[2], q2[3])
    return (q[0], q[1], q[2], P['black_s'])


# ----------------------------------------------------------------------------
# MuJoCo model
# ----------------------------------------------------------------------------
def fmt(v):
    return ' '.join('%.6g' % x for x in v)


def build_xml(red, black):
    s = P['cube_s']
    hs = s / 2
    rx, ry, ryaw = red
    sr_t = fmt(P['solref_table'])
    sr_j = fmt(P['solref_jaw'])
    blk = ''
    if black is not None:
        bx, by, byaw, bs = black
        blk = f'''
    <body name="black" pos="{bx:.6g} {by:.6g} {bs/2 + 1e-4:.6g}" euler="0 0 {byaw:.6g}">
      <freejoint name="black_free"/>
      <geom name="black" type="box" size="{bs/2:.6g} {bs/2:.6g} {bs/2:.6g}" mass="{P['black_mass']}" friction="{P['mu_table']} 0.005 0.0001" condim="4" solref="{sr_t}" rgba="0.08 0.08 0.08 1"/>
    </body>'''
    fj, mj, hg = FIX_JAW, MOV_JAW, JAW_HINGE
    xml = f'''
<mujoco model="so100_cube">
  <compiler angle="radian"/>
  <option timestep="{P['dt']}" gravity="0 0 -9.81" integrator="implicitfast" cone="elliptic" impratio="10"/>
  <default>
    <geom contype="0" conaffinity="0" solimp="0.95 0.99 0.001"/>
  </default>
  <worldbody>
    <geom name="table" type="plane" size="2 2 0.01" contype="1" conaffinity="1" friction="{P['mu_table']} 0.005 0.0001" solref="{sr_t}" condim="4"/>
    <body name="pan" pos="0 {PY} 0">
      <joint name="pan" armature="10" type="hinge" axis="0 0 1"/>
      <geom type="box" pos="{DSH-0.005} 0 0.07" size="0.025 0.022 0.05" mass="0.2"/>
      <body name="upper" pos="{DSH} 0 {HSH}">
        <joint name="shoulder" armature="10" type="hinge" axis="0 -1 0"/>
        <geom type="box" pos="{L1/2} 0 0" size="{L1/2} 0.018 0.012" mass="0.1"/>
        <body name="fore" pos="{L1} 0 0">
          <joint name="elbow" armature="10" type="hinge" axis="0 -1 0"/>
          <geom type="box" pos="{L2/2} 0 0" size="{L2/2} 0.016 0.012" mass="0.1"/>
          <body name="wrist" pos="{L2} 0 0">
            <joint name="wrist" armature="10" type="hinge" axis="0 -1 0"/>
            <geom type="box" pos="0.02 0 0" size="0.022 0.018 0.014" mass="0.05"/>
            <body name="grip" pos="0 0 0">
              <joint name="roll" armature="10" type="hinge" axis="1 0 0"/>
              <geom name="gbody" type="box" pos="0.068 0 0" size="0.022 0.020 0.022" mass="0.05" contype="2" conaffinity="2"/>
              <geom name="fixjaw" type="box" pos="{fmt(fj['pos'])}" size="{fmt(fj['half'])}" mass="0.02" contype="2" conaffinity="2" friction="{P['mu_jaw']} 0.01 0.0001" solref="{sr_j}" condim="6"/>
              <body name="movjaw" pos="{fmt(hg)}">
                <joint name="jaw" type="hinge" axis="0 -1 0" armature="0.0002" damping="0.01" range="-0.35 1.4" limited="true"/>
                <geom name="movjaw" type="box" pos="{fmt(mj['pos'])}" size="{fmt(mj['half'])}" mass="0.02" contype="2" conaffinity="2" friction="{P['mu_jaw']} 0.01 0.0001" solref="{sr_j}" condim="6"/>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>
    <body name="cube" pos="{rx:.6g} {ry:.6g} {hs + 1e-4:.6g}" euler="0 0 {ryaw:.6g}">
      <freejoint name="cube_free"/>
      <geom name="cube" type="box" size="{hs} {hs} {hs}" mass="{P['cube_mass']}" contype="0" conaffinity="0" friction="{P['mu_table']} 0.005 0.0001" solref="{sr_t}" condim="6" rgba="0.8 0.05 0.05 1"/>
    </body>{blk}
  </worldbody>
  <contact>
    <pair geom1="cube" geom2="fixjaw" friction="{P['mu_jaw']} {P['mu_jaw']} 0.01 0.0001 0.0001" solref="{sr_j}" condim="6"/>
    <pair geom1="cube" geom2="movjaw" friction="{P['mu_jaw']} {P['mu_jaw']} 0.01 0.0001 0.0001" solref="{sr_j}" condim="6"/>
    <pair geom1="cube" geom2="gbody" friction="{P['mu_jaw']} {P['mu_jaw']} 0.01 0.0001 0.0001" solref="{sr_j}" condim="4"/>
    <pair geom1="cube" geom2="table" friction="{P['mu_table']} {P['mu_table']} 0.001 0 0" solref="{sr_t}" condim="6"/>
    {'<pair geom1="black" geom2="table" friction="%g %g 0.005 0.0001 0.0001" solref="%s" condim="4"/>' % (P['mu_table'], P['mu_table'], sr_t) if black is not None else ''}
    {'<pair geom1="black" geom2="cube" friction="%g %g 0.005 0.0001 0.0001" solref="%s" condim="6"/>' % (P['mu_cubes'], P['mu_cubes'], sr_t) if black is not None else ''}
    {'<pair geom1="black" geom2="fixjaw"/><pair geom1="black" geom2="movjaw"/>' if black is not None else ''}
  </contact>
  <actuator>
    <general name="jaw" joint="jaw" biastype="affine" gainprm="{P['jaw_kp']}" biasprm="0 -{P['jaw_kp']} -{P['jaw_kv']}" forcerange="-{P['jaw_tmax']} {P['jaw_tmax']}" forcelimited="true" ctrlrange="-3 3"/>
  </actuator>
</mujoco>'''
    return xml


# ----------------------------------------------------------------------------
# Simulation
# ----------------------------------------------------------------------------
DEBUG = {}


def simulate(rob, red, black):
    t = rob['t']
    n = len(t)
    J = np.asarray(rob['joints'], float)
    G = np.asarray(rob['gripper'], float)
    A = model_angles(J, G)  # (n,6)
    m = mujoco.MjModel.from_xml_string(build_xml(red, black))
    d = mujoco.MjData(m)
    arm_q = [m.joint(nm).qposadr[0] for nm in ('pan', 'shoulder', 'elbow', 'wrist', 'roll')]
    arm_v = [m.joint(nm).dofadr[0] for nm in ('pan', 'shoulder', 'elbow', 'wrist', 'roll')]
    jaw_q = m.joint('jaw').qposadr[0]
    cube_q = m.joint('cube_free').qposadr[0]
    blk_q = m.joint('black_free').qposadr[0] if black is not None else None
    dt = m.opt.timestep
    lag = P['lag']
    t0 = t[0]

    tk_ = np.asarray(t, float)
    if n >= 3 and P['interp'] == 'pchip':
        from scipy.interpolate import PchipInterpolator
        ok = np.r_[True, np.diff(tk_) > 1e-9]
        pc = PchipInterpolator(tk_[ok], A[ok], axis=0, extrapolate=False)
        pcd = pc.derivative()
    else:
        pc = None

    def target(tt, lead=0.0):
        """robot command at sim time tt: recorded motion delayed by lag, smooth interpolation"""
        x = tt - lag + lead
        if n == 1 or x <= tk_[0]:
            return A[0], np.zeros(6)
        if x >= tk_[-1]:
            return A[-1], np.zeros(6)
        if pc is not None:
            return pc(x), pcd(x)
        i = int(np.searchsorted(tk_, x, side='right')) - 1
        i = min(max(i, 0), n - 2)
        h = max(tk_[i + 1] - tk_[i], 1e-6)
        fr = (x - tk_[i]) / h
        a = A[i] * (1 - fr) + A[i + 1] * fr
        v = (A[i + 1] - A[i]) / h
        return a, v

    a0, _ = target(t0)
    d.qpos[arm_q] = a0[:5]
    d.qpos[jaw_q] = max(a0[5], -0.34)
    mujoco.mj_forward(m, d)
    DEBUG.clear()
    out_cube = np.zeros((n, 7))
    out_blk = np.zeros((n, 7))
    out_arm = np.zeros((n, 6))
    tt = t0
    bias = math.radians(P['jaw_bias'])
    for k in range(n):
        tk = t[k]
        while tt < tk - 1e-9:
            a, v = target(tt + dt)
            d.qpos[arm_q] = a[:5] - v[:5] * dt
            d.qvel[arm_v] = v[:5]
            if P['grip_lead'] != 0.0:
                a = a.copy()
                a[5] = target(tt + dt, P['grip_lead'])[0][5]
            d.ctrl[0] = a[5] - bias
            mujoco.mj_step(m, d)
            tt += dt
        a, v = target(tt)
        d.qpos[arm_q] = a[:5]
        mujoco.mj_forward(m, d)
        out_cube[k] = d.qpos[cube_q:cube_q + 7]
        cv = m.joint('cube_free').dofadr[0]
        DEBUG.setdefault('vel', []).append(d.qvel[cv:cv + 6].copy())
        if blk_q is not None:
            out_blk[k] = d.qpos[blk_q:blk_q + 7]
        out_arm[k, :5] = d.qpos[arm_q]
        out_arm[k, 5] = d.qpos[jaw_q]
    return m, out_cube, out_blk, out_arm


# ----------------------------------------------------------------------------
# Geometry for rendering (boxes in world frame)
# ----------------------------------------------------------------------------
def quat2mat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def roty(b):
    c, s = math.cos(b), math.sin(b)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rotx(b):
    c, s = math.cos(b), math.sin(b)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


RED = (0.80, 0.08, 0.06)
BLUE = (0.10, 0.20, 0.75)
DARK = (0.08, 0.08, 0.09)
WHITE = (0.85, 0.85, 0.85)


def robot_boxes(a, detail=True):
    """a = [pan, shoulder, elbow, wrist, roll, jaw]; returns list of (center, R, half, color, tag)"""
    out = []
    Rp = rotz(a[0])
    pp = np.array([0, PY, 0.0])

    def add(pos_l, half, col, R, p, tag='robot', Rl=None):
        Rw = R if Rl is None else R @ Rl
        out.append((p + R @ np.asarray(pos_l, float), Rw, np.asarray(half, float), col, tag))
    if detail:
        add((0.0, 0.0, 0.025), (0.055, 0.045, 0.025), WHITE, Rp, pp)
        add((DSH - 0.005, 0, 0.075), (0.028, 0.024, 0.05), RED, Rp, pp)
        add((DSH - 0.005, 0.0, 0.075), (0.02, 0.026, 0.035), DARK, Rp, pp)
    # shoulder frame: rotation about -y by shoulder angle
    Rs = Rp @ roty(-a[1])
    ps = pp + Rp @ np.array([DSH, 0, HSH])
    add((L1 / 2, 0, 0.004), (L1 / 2 + 0.012, 0.017, 0.013), RED, Rs, ps)
    add((L1 / 2, 0.0175, 0.004), (L1 / 2 + 0.005, 0.002, 0.012), BLUE, Rs, ps)
    Re = Rs @ roty(-a[2])
    pe = ps + Rs @ np.array([L1, 0, 0])
    add((0.0, 0, 0), (0.018, 0.024, 0.02), RED, Re, pe)
    add((L2 / 2, 0, 0), (L2 / 2 - 0.01, 0.016, 0.014), RED, Re, pe)
    add((L2 / 2, 0.0165, 0), (L2 / 2 - 0.015, 0.002, 0.012), BLUE, Re, pe)
    Rw = Re @ roty(-a[3])
    pw = pe + Re @ np.array([L2, 0, 0])
    if detail:
        # wrist-pitch servo housing at the end of the forearm, dark servo face towards -y
        add((L2 - 0.004, 0, 0.0), (0.028, 0.018, 0.022), RED, Re, pe)
        add((L2 - 0.004, -0.0185, 0.0), (0.021, 0.0015, 0.016), DARK, Re, pe)
    add((0.0, 0, 0.0), (0.016, 0.0165, 0.019), RED, Rw, pw)
    Rg = Rw @ rotx(a[4])
    add((0.05, 0, -0.004), (0.022, 0.019, 0.02), BLUE, Rg, pw)
    add((0.068, 0, 0.012), (0.018, 0.018, 0.016), RED, Rg, pw)
    add(FIX_JAW['pos'], FIX_JAW['half'], RED, Rg, pw, 'fixjaw')
    if detail:
        # the fixed jaw widens towards the wrist (visual only)
        add((0.100, 0.0, -0.034), (0.030, 0.0095, 0.016), RED, Rg, pw, 'fixjaw')
        add((0.100, -0.0105, -0.030), (0.026, 0.0012, 0.010), BLUE, Rg, pw, 'fixjaw')
        add((0.138, 0.0, -0.028), (0.012, 0.0095, 0.010), RED, Rg, pw, 'fixjaw')
    add((FIX_JAW['pos'][0] + 0.01, -0.0105, FIX_JAW['pos'][2]), (FIX_JAW['half'][0] - 0.01, 0.0012, FIX_JAW['half'][2]), BLUE, Rg, pw, 'fixjaw')
    Rj = Rg @ roty(-a[5])
    pj = pw + Rg @ np.array(JAW_HINGE)
    add(MOV_JAW['pos'], MOV_JAW['half'], RED, Rj, pj, 'movjaw')
    add((0.0, 0, 0.0), (0.012, 0.019, 0.012), DARK, Rj, pj, 'movjaw')
    return out


# ----------------------------------------------------------------------------
# Rasterizer (z-buffer, convex box faces)
# ----------------------------------------------------------------------------
BOX_FACES = [((0, 2, 3, 1), (-1, 0, 0)), ((4, 5, 7, 6), (1, 0, 0)), ((0, 1, 5, 4), (0, -1, 0)),
             ((2, 6, 7, 3), (0, 1, 0)), ((0, 4, 6, 2), (0, 0, -1)), ((1, 3, 7, 5), (0, 0, 1))]
BOX_V = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)], float)


class Raster:
    def __init__(self, R, t, f, c=CAM_C, w=W_IMG, h=H_IMG):
        self.R, self.t, self.f, self.c, self.w, self.h = R, t, f, c, w, h
        self.C = -R.T @ t

    def begin(self, roi=None):
        self.depth = np.full((self.h, self.w), np.inf, np.float32)
        self.ids = np.zeros((self.h, self.w), np.int16)
        self.col = None
        self.roi = roi  # (x0,y0,x1,y1)

    def tri(self, P3, uid, color=None):
        """P3: (3,3) camera-frame points (z>0)"""
        if np.any(P3[:, 2] < 1e-3):
            return
        u = self.f * P3[:, 0] / P3[:, 2] + self.c[0]
        v = self.f * P3[:, 1] / P3[:, 2] + self.c[1]
        x0, x1 = int(max(math.floor(u.min()), 0)), int(min(math.ceil(u.max()), self.w - 1))
        y0, y1 = int(max(math.floor(v.min()), 0)), int(min(math.ceil(v.max()), self.h - 1))
        if self.roi is not None:
            x0, y0 = max(x0, self.roi[0]), max(y0, self.roi[1])
            x1, y1 = min(x1, self.roi[2]), min(y1, self.roi[3])
        if x1 < x0 or y1 < y0:
            return
        den = (v[1] - v[2]) * (u[0] - u[2]) + (u[2] - u[1]) * (v[0] - v[2])
        if abs(den) < 1e-9:
            return
        xs = np.arange(x0, x1 + 1) + 0.5
        ys = np.arange(y0, y1 + 1) + 0.5
        X, Y = np.meshgrid(xs, ys)
        l0 = ((v[1] - v[2]) * (X - u[2]) + (u[2] - u[1]) * (Y - v[2])) / den
        l1 = ((v[2] - v[0]) * (X - u[2]) + (u[0] - u[2]) * (Y - v[2])) / den
        l2 = 1 - l0 - l1
        inside = (l0 >= -1e-6) & (l1 >= -1e-6) & (l2 >= -1e-6)
        if not inside.any():
            return
        iz = l0 / P3[0, 2] + l1 / P3[1, 2] + l2 / P3[2, 2]
        z = 1.0 / np.maximum(iz, 1e-9)
        sub = self.depth[y0:y1 + 1, x0:x1 + 1]
        upd = inside & (z < sub)
        sub[upd] = z[upd]
        self.ids[y0:y1 + 1, x0:x1 + 1][upd] = uid
        if self.col is not None and color is not None:
            self.col[y0:y1 + 1, x0:x1 + 1][upd] = color

    def box(self, center, Rw, half, uid, color=None, light=None):
        V = center + (BOX_V * half) @ Rw.T
        Vc = V @ self.R.T + self.t
        for idx, nrm in BOX_FACES:
            nw = Rw @ np.array(nrm, float)
            fc = V[list(idx)].mean(0)
            if np.dot(nw, self.C - fc) <= 0:
                continue  # back face
            col = None
            if color is not None:
                sh = 0.55 + 0.5 * max(0.0, float(np.dot(nw, light))) if light is not None else 1.0
                col = np.clip(np.array(color) * sh * 255, 0, 255)[::-1]  # BGR
            q = Vc[list(idx)]
            self.tri(q[[0, 1, 2]], uid, col)
            self.tri(q[[0, 2, 3]], uid, col)


# ----------------------------------------------------------------------------
# Masks
# ----------------------------------------------------------------------------
def cube_masks(rob_arm, cube, blk, black):
    n = len(cube)
    R, t = cam_R(), CAM_TVEC
    rs = Raster(R, t, CAM_F)
    masks = np.zeros((n, H_IMG, W_IMG), bool)
    s = P['cube_s']
    for k in range(n):
        Rc = quat2mat(cube[k, 3:7])
        V = cube[k, :3] + (CUBE_V * s) @ Rc.T
        uv = project(V, R, t)
        x0, y0 = np.floor(uv.min(0)).astype(int) - 1
        x1, y1 = np.ceil(uv.max(0)).astype(int) + 1
        x0, y0 = max(x0, 0), max(y0, 0)
        x1, y1 = min(x1, W_IMG - 1), min(y1, H_IMG - 1)
        if x1 < x0 or y1 < y0:
            continue
        rs.begin((x0, y0, x1, y1))
        rs.box(cube[k, :3], Rc, np.full(3, s / 2), 1)
        for (c, Rw, half, col, tag) in robot_boxes(rob_arm[k], detail=False):
            rs.box(c, Rw, half, 2)
        if black is not None:
            rs.box(blk[k, :3], quat2mat(blk[k, 3:7]), np.full(3, black[3] / 2), 3)
        masks[k] = rs.ids == 1
    return masks


# ----------------------------------------------------------------------------
# Video rendering
# ----------------------------------------------------------------------------
def remove_robot(first, red_mask):
    import warnings
    warnings.simplefilter('ignore')
    hsv = cv2.cvtColor(first, cv2.COLOR_BGR2HSV)
    h, s, v = [hsv[..., i].astype(int) for i in range(3)]
    red = ((h < 8) | (h > 170)) & (s > 110) & (v > 50)
    blue = (h > 95) & (h < 130) & (s > 100) & (v > 35)
    dark = (v < 60)
    m = (red | blue | dark | red_mask).astype(np.uint8)
    # robot occupies the left part; keep everything connected to the left image border
    n, lab, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(m, np.ones((7, 7), np.uint8)))
    keep = np.zeros_like(m)
    for i in range(1, n):
        x, y, w, hh, a = st[i]
        if x <= 2 or a > 3000:
            keep[lab == i] = 1
    rm = red_mask.astype(np.uint8)
    ys, xs = np.nonzero(rm)
    if len(ys):
        # the glossy table shows a reflection below the cube: remove it too
        h_c = ys.max() - ys.min()
        refl = np.zeros_like(rm)
        refl[ys.max():min(H_IMG, ys.max() + int(0.8 * h_c)), max(0, xs.min() - 4):xs.max() + 5] = 1
        rm = rm | refl
    keep = keep | cv2.dilate(rm, np.ones((9, 9), np.uint8))
    keep = cv2.dilate(keep, np.ones((9, 9), np.uint8)) > 0
    # fill each row from the nearest visible background on the same row (keeps the wall/table
    # boundary and the vignetting), then smooth the filled area a little
    out = first.astype(np.float32).copy()
    W = first.shape[1]
    for y in range(first.shape[0]):
        row = keep[y]
        if not row.any():
            continue
        free = np.nonzero(~row)[0]
        if len(free) == 0:
            continue
        xs = np.nonzero(row)[0]
        # nearest free pixel to the right if there is one, else to the left
        idx = np.searchsorted(free, xs)
        idx = np.clip(idx, 0, len(free) - 1)
        src = free[idx]
        win = np.clip(src[:, None] + np.arange(0, 24)[None, :], 0, W - 1)
        ok = ~row[win]
        for k in range(3):
            # median of a short window of free pixels next to the source (ignores the table dots)
            vals = first[y, win, k].astype(np.float32)
            vals[~ok] = np.nan
            med = np.nanmedian(vals, axis=1)
            out[y, xs, k] = np.where(np.isnan(med), out[y, xs, k], med)
    blur = cv2.GaussianBlur(out, (0, 0), 3)
    out[keep] = blur[keep]
    return np.clip(out, 0, 255).astype(np.uint8)


def light_dir():
    l = np.array([-0.35, 0.15, 1.0])
    return l / np.linalg.norm(l)


def scene_boxes(arm, cubep, blkp, black):
    out = [(c, Rw, half, col) for (c, Rw, half, col, tag) in robot_boxes(arm, detail=True)]
    s = P['cube_s']
    out.append((cubep[:3], quat2mat(cubep[3:7]), np.full(3, s / 2), (0.85, 0.05, 0.04)))
    if black is not None:
        out.append((blkp[:3], quat2mat(blkp[3:7]), np.full(3, black[3] / 2), (0.1, 0.1, 0.1)))
    return out


def shadow_polys(boxes, L, rs):
    """projected (image) polygons of the boxes' shadows on the table plane"""
    polys = []
    for (c, Rw, half, col) in boxes:
        V = c + (BOX_V * half) @ Rw.T
        if V[:, 2].max() < 0.0:
            continue
        S = V - L[None, :] * (V[:, 2:3] / L[2])
        S[:, 2] = 0.0
        Sc = S @ rs.R.T + rs.t
        if np.any(Sc[:, 2] < 1e-3):
            continue
        uv = np.stack([rs.f * Sc[:, 0] / Sc[:, 2] + rs.c[0], rs.f * Sc[:, 1] / Sc[:, 2] + rs.c[1]], 1)
        polys.append(cv2.convexHull(uv.astype(np.float32)).astype(np.int32))
    return polys


TABLE_COL = np.array([0.80, 0.74, 0.64])


def draw_table(rs, img):
    """flat table plane with a dot grid, painted directly into img (background layer)"""
    T = np.array([[-0.45, -0.85, 0], [0.30, -0.85, 0], [0.30, 0.12, 0], [-0.45, 0.12, 0]])
    Tc = T @ rs.R.T + rs.t
    uv = np.stack([rs.f * Tc[:, 0] / Tc[:, 2] + rs.c[0], rs.f * Tc[:, 1] / Tc[:, 2] + rs.c[1]], 1)
    cv2.fillConvexPoly(img, np.round(uv).astype(np.int32), tuple(float(v) for v in (TABLE_COL[::-1] * 255)), cv2.LINE_AA)
    g = np.array([[x, y, 0] for x in np.arange(-0.10, 0.11, 0.025) for y in np.arange(-0.55, -0.24, 0.025)])
    gc = g @ rs.R.T + rs.t
    gu = np.stack([rs.f * gc[:, 0] / gc[:, 2] + rs.c[0], rs.f * gc[:, 1] / gc[:, 2] + rs.c[1]], 1)
    for (u, v), z in zip(gu, gc[:, 2]):
        r = max(1, int(round(2.5 * 0.5 / max(z, 0.1))))
        cv2.circle(img, (int(round(u)), int(round(v))), r, (90, 95, 100), 1, cv2.LINE_AA)


def render_frame(rs, bg, arm, cubep, blkp, black, table=False):
    rs.begin()
    img = bg.copy()
    L = light_dir()
    if table:
        draw_table(rs, img)
    boxes = scene_boxes(arm, cubep, blkp, black)
    sh = np.zeros(img.shape[:2], np.uint8)
    for p in shadow_polys(boxes, L, rs):
        cv2.fillConvexPoly(sh, p, 255, cv2.LINE_AA)
    sh = cv2.GaussianBlur(sh, (7, 7), 0).astype(np.float32) / 255.0
    img = (img.astype(np.float32) * (1 - 0.35 * sh[..., None])).astype(np.uint8)
    rs.col = img
    for k, (c, Rw, half, col) in enumerate(boxes):
        rs.box(c, Rw, half, 2 + k, col, L)
    return rs.col


def write_video(path, frames, fps=30):
    try:
        import imageio_ffmpeg
        wr = imageio_ffmpeg.write_frames(path, (frames[0].shape[1], frames[0].shape[0]), fps=fps,
                                         codec='libx264', pix_fmt_out='yuv420p', macro_block_size=1,
                                         ffmpeg_log_level='error')
        wr.send(None)
        for f in frames:
            wr.send(np.ascontiguousarray(f[:, :, ::-1]))
        wr.close()
    except Exception:
        vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (frames[0].shape[1], frames[0].shape[0]))
        for f in frames:
            vw.write(f)
        vw.release()


def look_at(eye, target, up=(0, 0, 1)):
    eye, target, up = map(lambda x: np.asarray(x, float), (eye, target, up))
    z = target - eye
    z /= np.linalg.norm(z)
    x = np.cross(z, up)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z])
    return R, -R @ eye


def render_videos(out_dir, first, red_mask, arm, cube, blk, black):
    n = len(cube)
    bg = remove_robot(first, red_mask)
    rs = Raster(cam_R(), CAM_TVEC, CAM_F)
    frames = [render_frame(rs, bg, arm[k], cube[k], blk[k], black) for k in range(n)]
    write_video(os.path.join(out_dir, 'camera.mp4'), frames)
    # novel view: from the front-right, above the table
    R2, t2 = look_at((0.42, -0.62, 0.34), (-0.02, -0.30, 0.04))
    rs2 = Raster(R2, t2, 560.0)
    sky = np.zeros((H_IMG, W_IMG, 3), np.uint8)
    sky[:] = (205, 200, 195)
    frames = [render_frame(rs2, sky, arm[k], cube[k], blk[k], black, table=True) for k in range(n)]
    write_video(os.path.join(out_dir, 'novel.mp4'), frames)


# ----------------------------------------------------------------------------
def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    render = '--render' in sys.argv
    IN, OUT = args[0], args[1]
    os.makedirs(OUT, exist_ok=True)
    first = cv2.imread(os.path.join(IN, 'first.png'))
    red_mask = cv2.imread(os.path.join(IN, 'mask_cube.png'), cv2.IMREAD_GRAYSCALE) > 127
    rob = dict(np.load(os.path.join(IN, 'robot.npz')))
    if red_mask.sum() >= 20:
        red = fit_box_on_table(red_mask, P['cube_s'])
    else:  # no cube visible: put it at the usual pick-up place
        red = np.array([0.0, -0.225, 0.0])
    try:
        black = detect_black(first, red_mask)
    except Exception:
        black = None
    m, cube, blk, arm = simulate(rob, red, black)
    masks = cube_masks(arm, cube, blk, black)
    np.savez_compressed(os.path.join(OUT, 'masks.npz'), cube=masks)
    if render:
        render_videos(OUT, first, red_mask, arm, cube, blk, black)


if __name__ == '__main__':
    main()
