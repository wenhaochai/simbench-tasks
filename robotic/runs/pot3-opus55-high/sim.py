#!/usr/bin/env python
"""Physics simulator of the 'pot from stove to sink' scene.

python sim.py IN OUT [--render]
See NOTES.md for how it works.
"""
import os
import sys
import numpy as np
import cv2
import mujoco
from scipy.interpolate import PchipInterpolator
from scipy.optimize import least_squares

# ----------------------------------------------------------------------------------
# Camera (fitted to the dev videos: gripper tracking + pot silhouettes + vanishing points)
# robot frame -> camera: Xc = R X + t ; pinhole f, principal point, radial k1
# ----------------------------------------------------------------------------------
CAM_RV = np.array([1.9431575053, 0.35154265758, -0.19529513999])
CAM_T = np.array([-4.0559867336, 0.29110768484, 10.7365147504])
CAM_F, CAM_CX, CAM_CY, CAM_K1 = 389.50397326, 111.84184222, 110.85879371, 0.061895802355
LAG = 0.04          # s: a video frame shows the robot as recorded LAG seconds earlier
IMG = 224

# ----------------------------------------------------------------------------------
# Scene geometry, robot units (1 u ~ 0.1 m), robot frame (x right, y away, z up)
# ----------------------------------------------------------------------------------
UNIT = 0.1                      # metres per robot unit (physics runs in SI units)
POT_R = 0.548                   # outer radius
POT_H = 0.478                   # height
POT_WALL = 0.04                 # wall thickness (gripper reads 0.2/4 of full opening on it)
POT_BOTTOM = 0.04
POT_MASS = 0.08                 # kg
ROUND_RIM = True
SCENE_MU = 0.25                 # counter/sink friction
POT_MU = 0.25
HANDLE_OUT = 0.18               # handles: radial protrusion, tangential width, thickness, height
HANDLE_W = 0.30
HANDLE_T = 0.06
HANDLE_Z = 0.72 * POT_H
USE_HANDLES = False
Z_TABLE = 0.7896                # stove / counter top
Z_FLOOR = 0.0                  # sink basin floor
KITCHEN_YAW = 0.0947            # counter front edge direction in the robot frame
# sink opening corners measured in the image, back-projected on the counter plane
SINK_CORNERS = np.array([[4.232, 2.734], [6.200, 3.026], [6.357, 1.420], [4.261, 1.255]])
COUNTER_FRONT_Y = 0.25          # kitchen-frame y of counter front edge (approx.)
COUNTER_BACK_Y = 3.55           # kitchen-frame y of the back wall
COUNTER_X = (-1.5, 7.5)
FAUCET_XY = np.array([5.41, 3.45])

# gripper: the recorded point g is a point on the hand housing; finger centre (tip) is g+O_F
O_F = np.array([0.17, -0.26, -0.40])
GRIP_YAW = 0.0                  # rotation of the finger closing axis about z (rad)
FING_T = 0.12                   # finger thickness along the closing axis
FING_W = 0.22                   # finger width
FING_L = 0.45                   # finger length
S_MAX = 0.60                    # finger gap at opening 4
LINEAR_OPENING = True
OPEN_RATE = 0.5                 # opening units/s above which the gripper counts as opening
SQUEEZE = 0.004                 # m, how far the servo target lies inside the measured gap
FING_KP = 2500.0                # N/m
FING_FMAX = 25.0                # N
HOUSING = np.array([1.1, 0.8, 0.9])   # hand housing size (x, y, z)
HAND_KP = 4.0e5                 # N/m, Cartesian servo of the hand (stiff industrial arm)
HAND_KV = 2.0e3                 # N s/m
SOLREF = '0.004 1'
HAND_FMAX = 120.0               # N, force limit of the Cartesian servo


def rodr(rv):
    return cv2.Rodrigues(np.asarray(rv, float))[0]


CAM_R = rodr(CAM_RV)
CAM_C = -CAM_R.T @ CAM_T


def rotz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])


KR = rotz(KITCHEN_YAW)          # kitchen frame -> robot frame
_sk = SINK_CORNERS @ KR[:2, :2]  # corners in kitchen frame (row vec times R = R^T applied)
SINK_K = (_sk[:, 0].min() + 0.03, _sk[:, 0].max() - 0.03, _sk[:, 1].min() + 0.03, _sk[:, 1].max() - 0.03)


SINK_INSET = dict(e=0.5, w=0.25, n=0.25, s=0.25)   # floor inset of the sloped basin walls


def basin_walls():
    """sloped sink walls as boxes (kitchen frame): list of (centre, half sizes, rotation)"""
    x0, x1, y0, y1 = SINK_K
    H = Z_TABLE - Z_FLOOR
    th = 0.1
    out = []
    for side in 'ewns':
        w = SINK_INSET[side]
        L = np.hypot(w, H)
        phi = np.arctan2(w, H)
        if side in 'ew':
            sg = 1 if side == 'e' else -1
            xe = x1 if side == 'e' else x0
            mid = np.array([xe - sg * w / 2, (y0 + y1) / 2, Z_FLOOR + H / 2])
            n_in = np.array([-sg * H, 0, w]) / L
            c, s_ = np.cos(sg * phi), np.sin(sg * phi)
            R = np.array([[c, 0, s_], [0, 1, 0], [-s_, 0, c]])
            half = np.array([th / 2, (y1 - y0) / 2 + 0.3, L / 2 + 0.05])
        else:
            sg = 1 if side == 'n' else -1
            ye = y1 if side == 'n' else y0
            mid = np.array([(x0 + x1) / 2, ye - sg * w / 2, Z_FLOOR + H / 2])
            n_in = np.array([0, -sg * H, w]) / L
            a = -sg * phi
            c, s_ = np.cos(a), np.sin(a)
            R = np.array([[1, 0, 0], [0, c, -s_], [0, s_, c]])
            half = np.array([(x1 - x0) / 2 + 0.3, th / 2, L / 2 + 0.05])
        up = R @ np.array([0, 0, 1.])          # along the slope, pointing up
        out.append((mid - n_in * th / 2 - up * 0.09, half, R))
    return out


def mat2quat(R):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, float).ravel())
    return q


# ----------------------------------------------------------------------------------
# projection
# ----------------------------------------------------------------------------------
def project(X, R=CAM_R, t=CAM_T, f=CAM_F, cx=CAM_CX, cy=CAM_CY, k1=CAM_K1):
    Xc = X @ R.T + t
    z = np.maximum(Xc[..., 2], 1e-3)
    x = Xc[..., 0] / z
    y = Xc[..., 1] / z
    if k1:
        r2 = x * x + y * y
        fac = 1 + k1 * r2
        x = x * fac
        y = y * fac
    return np.stack([f * x + cx, f * y + cy], -1), Xc[..., 2]


def undistort(u, v):
    xd = (u - CAM_CX) / CAM_F
    yd = (v - CAM_CY) / CAM_F
    x, y = xd, yd
    for _ in range(20):
        fac = 1 + CAM_K1 * (x * x + y * y)
        x, y = xd / fac, yd / fac
    return x, y


def backproject(u, v, z):
    x, y = undistort(u, v)
    d = CAM_R.T @ np.array([x, y, 1.])
    lam = (z - CAM_C[2]) / d[2]
    return CAM_C + lam * d


# ----------------------------------------------------------------------------------
# start state: pot pose from the first-frame mask
# ----------------------------------------------------------------------------------
def cyl_pts(c, r, h, n=48):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ring = np.stack([r * np.cos(a), r * np.sin(a), np.zeros(n)], -1)
    return np.concatenate([c + ring, c + ring + [0, 0, h]])


def fit_start_pose(mask):
    m = mask > 0
    ys, xs = np.nonzero(m)
    cnt, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cnt = max(cnt, key=len)[:, 0, :].astype(float)
    tb = cnt[np.linspace(0, len(cnt) - 1, 80).astype(int)]
    sd = (cv2.distanceTransform((~m).astype(np.uint8), cv2.DIST_L2, 5)
          - cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 5)).astype(np.float32)

    def hull_of(c):
        uv, _ = project(cyl_pts(c, POT_R, POT_H, 64))
        return cv2.convexHull(uv.astype(np.float32))[:, 0, :]

    def res(p):
        c = np.array([p[0], p[1], Z_TABLE])
        hull = hull_of(c)
        L = np.r_[hull, hull[:1]]
        seg = np.diff(L, axis=0)
        ln = np.linalg.norm(seg, axis=1)
        cum = np.r_[0, np.cumsum(ln)]
        s = np.linspace(0, cum[-1], 80, endpoint=False)
        j = np.clip(np.searchsorted(cum, s, side='right') - 1, 0, len(seg) - 1)
        pts = (L[j] + seg[j] * ((s - cum[j]) / np.maximum(ln[j], 1e-9))[:, None]).astype(np.float32)
        a = cv2.remap(sd, pts[:, 0].reshape(-1, 1), pts[:, 1].reshape(-1, 1), cv2.INTER_LINEAR,
                      borderMode=cv2.BORDER_REPLICATE)[:, 0]
        b = np.array([cv2.pointPolygonTest(hull.reshape(-1, 1, 2), (float(q[0]), float(q[1])), True)
                      for q in tb])
        return np.r_[a, b]

    c0 = backproject(xs.mean(), ys.mean() + 0.25 * (ys.max() - ys.min()), Z_TABLE)
    sol = least_squares(res, c0[:2], loss='soft_l1', f_scale=1.5)
    if not USE_HANDLES:
        return np.array([sol.x[0], sol.x[1], Z_TABLE]), 0.0
    # refine position and yaw with the handles, maximising overlap at 4x resolution
    U = 4
    big = cv2.resize(m.astype(np.uint8), (IMG * U, IMG * U), interpolation=cv2.INTER_NEAREST) > 0
    cyl = cyl_pts(np.zeros(3), POT_R, POT_H, 64)
    hb = [box_mesh(c, h, R).reshape(-1, 3) for c, h, R in handle_boxes()]

    def sil(p):
        c = np.array([p[0], p[1], Z_TABLE])
        Rz = rotz(p[2])
        img = np.zeros((IMG * U, IMG * U), np.uint8)
        for P in [cyl] + hb:
            uv, _ = project(P @ Rz.T + c)
            cv2.fillConvexPoly(img, (cv2.convexHull((uv * U).astype(np.float32))[:, 0, :]).astype(np.int32), 1)
        return img > 0

    def cost(p):
        sm = sil(p)
        return 1 - (sm & big).sum() / max((sm | big).sum(), 1)
    yaws = np.linspace(0, np.pi, 24, endpoint=False)
    costs = [cost(np.array([sol.x[0], sol.x[1], y])) for y in yaws]
    return np.array([sol.x[0], sol.x[1], Z_TABLE]), float(yaws[int(np.argmin(costs))])


# ----------------------------------------------------------------------------------
# MuJoCo model (SI units)
# ----------------------------------------------------------------------------------
def build_xml(pot_pos, pot_yaw=0.0):
    S = UNIT
    g = []
    # pot ------------------------------------------------------------------------
    n = 32
    seg = 2 * np.pi * (POT_R - POT_WALL / 2) / n * 0.55
    pot = []
    for k in range(n):
        a = 2 * np.pi * k / n
        rr = POT_R - POT_WALL / 2
        cr = POT_WALL / 2 if ROUND_RIM else 0.0
        wh = (POT_H - 0.02 - cr) / 2
        pot.append(f'<geom type="box" size="{POT_WALL/2*S:.5f} {seg*S:.5f} {wh*S:.5f}" '
                   f'pos="{rr*np.cos(a)*S:.5f} {rr*np.sin(a)*S:.5f} {(POT_H-cr-wh)*S:.5f}" '
                   f'euler="0 0 {a:.5f}" class="pot"/>')
        if ROUND_RIM:
            da = np.pi / n * 1.1
            p0 = [rr * np.cos(a - da), rr * np.sin(a - da), POT_H - cr]
            p1 = [rr * np.cos(a + da), rr * np.sin(a + da), POT_H - cr]
            pot.append(f'<geom type="capsule" size="{cr*S:.5f}" fromto="' + ' '.join(f'{v*S:.5f}' for v in p0 + p1)
                       + '" class="pot"/>')
    pot.append(f'<geom type="cylinder" size="{(POT_R-POT_WALL)*S:.5f} {POT_BOTTOM/2*S:.5f}" '
               f'pos="0 0 {POT_BOTTOM/2*S:.5f}" class="pot"/>')
    pot.append(f'<geom type="cylinder" size="{POT_R*S*0.999:.5f} {0.012*S:.5f}" '
               f'pos="0 0 {0.012*S:.5f}" class="pot"/>')
    for c, hh, Rh in handle_boxes():
        q = mat2quat(Rh)
        pot.append(f'<geom type="box" size="{hh[0]*S:.5f} {hh[1]*S:.5f} {hh[2]*S:.5f}" '
                   f'pos="{c[0]*S:.5f} {c[1]*S:.5f} {c[2]*S:.5f}" '
                   f'quat="{q[0]:.6f} {q[1]:.6f} {q[2]:.6f} {q[3]:.6f}" class="pot"/>')
    I_zz = POT_MASS * (POT_R * S) ** 2 * 0.8
    I_xx = POT_MASS * ((POT_R * S) ** 2 / 2 + (POT_H * S) ** 2 / 12) * 0.8
    # counter (kitchen frame) ---------------------------------------------------
    x0, x1, y0, y1 = SINK_K
    X0, X1 = COUNTER_X
    Y0, Y1 = COUNTER_FRONT_Y, COUNTER_BACK_Y
    th = 0.3
    zc = Z_TABLE - th / 2

    def box(cx, cy, cz, hx, hy, hz, cls='scene'):
        return (f'<geom type="box" size="{hx*S:.5f} {hy*S:.5f} {hz*S:.5f}" '
                f'pos="{cx*S:.5f} {cy*S:.5f} {cz*S:.5f}" class="{cls}"/>')
    counter = [
        box((X0 + x0) / 2, (Y0 + Y1) / 2, zc, (x0 - X0) / 2, (Y1 - Y0) / 2, th / 2),
        box((x1 + X1) / 2, (Y0 + Y1) / 2, zc, (X1 - x1) / 2, (Y1 - Y0) / 2, th / 2),
        box((x0 + x1) / 2, (Y0 + y0) / 2, zc, (x1 - x0) / 2, (y0 - Y0) / 2, th / 2),
        box((x0 + x1) / 2, (y1 + Y1) / 2, zc, (x1 - x0) / 2, (Y1 - y1) / 2, th / 2),
        # basin floor and walls
        box((x0 + x1) / 2, (y0 + y1) / 2, Z_FLOOR - 0.1, (x1 - x0) / 2 + 0.1, (y1 - y0) / 2 + 0.1, 0.1),
        # back wall
        box((X0 + X1) / 2, Y1 + 0.1, Z_TABLE + 3, (X1 - X0) / 2, 0.1, 3),
    ]
    for c, hh, Rw in basin_walls():
        q = mat2quat(Rw)
        counter.append(f'<geom type="box" size="{hh[0]*S:.5f} {hh[1]*S:.5f} {hh[2]*S:.5f}" '
                       f'pos="{c[0]*S:.5f} {c[1]*S:.5f} {c[2]*S:.5f}" '
                       f'quat="{q[0]:.6f} {q[1]:.6f} {q[2]:.6f} {q[3]:.6f}" class="scene"/>')
    fk = KR.T @ np.r_[FAUCET_XY, 0]
    counter.append(f'<geom type="cylinder" size="{0.15*S:.5f} {1.2*S:.5f}" '
                   f'pos="{fk[0]*S:.5f} {fk[1]*S:.5f} {(Z_TABLE+1.2)*S:.5f}" class="scene"/>')
    # gripper -------------------------------------------------------------------
    ft, fw, fl = FING_T * S, FING_W * S, FING_L * S
    hx, hy, hz = HOUSING * S / 2
    qmax = S_MAX / 2 * S
    xml = f"""
<mujoco model="pot_scene">
  <compiler angle="radian"/>
  <option timestep="0.0005" gravity="0 0 -9.81" cone="elliptic" impratio="5" integrator="implicitfast"/>
  <default>
    <geom solref="{SOLREF}" solimp="0.95 0.99 0.0005" margin="0.0005"/>
    <default class="pot"><geom friction="{POT_MU} 0.005 0.0001" condim="4" rgba=".45 .65 .7 1" density="0"/></default>
    <default class="scene"><geom friction="{SCENE_MU} 0.005 0.0001" condim="3" rgba=".8 .7 .6 1"/></default>
    <default class="finger"><geom friction="1.2 0.01 0.0001" condim="6" rgba=".3 .3 .3 1" density="2000"/></default>
  </default>
  <worldbody>
    <body name="kitchen" quat="{np.cos(KITCHEN_YAW/2):.6f} 0 0 {np.sin(KITCHEN_YAW/2):.6f}">
      {''.join(counter)}
    </body>
    <body name="pot" pos="{pot_pos[0]*S:.5f} {pot_pos[1]*S:.5f} {pot_pos[2]*S + 0.0002:.5f}" quat="{np.cos(pot_yaw/2):.6f} 0 0 {np.sin(pot_yaw/2):.6f}">
      <freejoint name="pot"/>
      <inertial pos="0 0 {POT_H*0.35*S:.5f}" mass="{POT_MASS}" diaginertia="{I_xx:.3e} {I_xx:.3e} {I_zz:.3e}"/>
      {''.join(pot)}
    </body>
    <body name="hand" pos="0 0 0" gravcomp="1">
      <joint name="hx" type="slide" axis="1 0 0" damping="0" armature="0"/>
      <joint name="hy" type="slide" axis="0 1 0" damping="0" armature="0"/>
      <joint name="hz" type="slide" axis="0 0 1" damping="0" armature="0"/>
      <body name="palm" quat="{np.cos(GRIP_YAW/2):.6f} 0 0 {np.sin(GRIP_YAW/2):.6f}" gravcomp="1">
        <geom type="box" size="{hx:.5f} {hy:.5f} {hz:.5f}" pos="0 0 {fl + hz:.5f}" class="finger" rgba=".9 .9 .95 1"/>
        <body name="fl" pos="0 0 0" gravcomp="1">
          <joint name="jl" type="slide" axis="-1 0 0" range="0 {qmax:.5f}" damping="5" armature="0.01"/>
          <geom type="box" size="{ft/2:.5f} {fw/2:.5f} {fl/2:.5f}" pos="{-ft/2:.5f} 0 {fl/2:.5f}" class="finger"/>
        </body>
        <body name="fr" pos="0 0 0" gravcomp="1">
          <joint name="jr" type="slide" axis="1 0 0" range="0 {qmax:.5f}" damping="5" armature="0.01"/>
          <geom type="box" size="{ft/2:.5f} {fw/2:.5f} {fl/2:.5f}" pos="{ft/2:.5f} 0 {fl/2:.5f}" class="finger"/>
        </body>
      </body>
    </body>
  </worldbody>
  <contact>
    <exclude body1="fl" body2="fr"/>
    <exclude body1="palm" body2="fl"/>
    <exclude body1="palm" body2="fr"/>
  </contact>
  <actuator>
    <position name="ax" joint="hx" kp="{HAND_KP}" kv="{HAND_KV}" forcelimited="true" forcerange="-{HAND_FMAX} {HAND_FMAX}"/>
    <position name="ay" joint="hy" kp="{HAND_KP}" kv="{HAND_KV}" forcelimited="true" forcerange="-{HAND_FMAX} {HAND_FMAX}"/>
    <position name="az" joint="hz" kp="{HAND_KP}" kv="{HAND_KV}" forcelimited="true" forcerange="-{HAND_FMAX} {HAND_FMAX}"/>
    <position name="al" joint="jl" kp="{FING_KP}" forcerange="-{FING_FMAX} {FING_FMAX}" ctrlrange="-0.01 {qmax:.5f}"/>
    <position name="ar" joint="jr" kp="{FING_KP}" forcerange="-{FING_FMAX} {FING_FMAX}" ctrlrange="-0.01 {qmax:.5f}"/>
  </actuator>
</mujoco>
"""
    return xml


# ----------------------------------------------------------------------------------
# simulation
# ----------------------------------------------------------------------------------
def simulate(t, state, pot_pos, pot_yaw=0.0, settle=0.3):
    model = mujoco.MjModel.from_xml_string(build_xml(pot_pos, pot_yaw))
    data = mujoco.MjData(model)
    dt = model.opt.timestep
    tt = np.asarray(t, float) - t[0]
    gpos = state[:, :3].astype(float)
    opening = np.clip(state[:, 6].astype(float), 0, 4)
    if len(tt) > 1:
        ip = PchipInterpolator(tt, gpos, axis=0, extrapolate=False)
        io = (lambda x: np.interp(x, tt, opening)) if LINEAR_OPENING else PchipInterpolator(tt, opening, extrapolate=False)
    else:
        ip = io = None

    def robot_at(tau):
        if ip is None or tau <= 0:
            return gpos[0], opening[0]
        if tau >= tt[-1]:
            return gpos[-1], opening[-1]
        return ip(tau), float(io(tau))

    hx = model.joint('hx').qposadr[0]
    jl = model.joint('jl').qposadr[0]
    jr = model.joint('jr').qposadr[0]
    pj = model.joint('pot').qposadr[0]

    def set_robot(tau):
        g, o = robot_at(tau)
        g2, _ = robot_at(tau + 1e-3)
        v = (g2 - g) / 1e-3 if tau + 1e-3 < tt[-1] else np.zeros(3)
        data.ctrl[0:3] = (g + O_F + v * HAND_KV / HAND_KP) * UNIT
        half = o / 4.0 * S_MAX / 2 * UNIT
        # the recorded opening is the measured finger gap. While it is not growing the gripper is
        # commanded to close (servo target a little inside the measured gap -> grip force);
        # while it grows the gripper is commanded open and the fingers simply follow it.
        _, o2 = robot_at(tau + 0.01)
        opening_cmd = (o2 - o) / 0.01 > OPEN_RATE
        target = half if opening_cmd else max(half - SQUEEZE / 2, -0.004)
        data.ctrl[3] = target
        data.ctrl[4] = target
        return g, o

    # initial: fingers at their recorded opening, robot at first pose
    g0, o0 = set_robot(0.0)
    data.qpos[hx:hx + 3] = (g0 + O_F) * UNIT
    data.qpos[jl] = data.qpos[jr] = o0 / 4.0 * S_MAX / 2 * UNIT
    mujoco.mj_forward(model, data)
    nset = int(settle / dt)
    for _ in range(nset):
        set_robot(0.0)
        mujoco.mj_step(model, data)
    # record at video frame times (shifted by the camera lag)
    rec_t = np.maximum(tt - LAG, 0.0)
    out_pot = np.zeros((len(tt), 7))
    out_g = np.zeros((len(tt), 3))
    out_q = np.zeros((len(tt), 2))
    tau = 0.0
    k = 0
    while k < len(tt):
        while k < len(tt) and rec_t[k] <= tau + 1e-9:
            out_pot[k] = data.qpos[pj:pj + 7]
            g, _ = robot_at(rec_t[k])
            out_g[k] = data.qpos[hx:hx + 3] / UNIT - O_F
            out_q[k] = [data.qpos[jl], data.qpos[jr]]
            k += 1
        if k >= len(tt):
            break
        set_robot(tau)
        mujoco.mj_step(model, data)
        tau += dt
    pos = out_pot[:, :3] / UNIT
    quat = out_pot[:, 3:]
    return dict(pot_pos=pos, pot_quat=quat, g=out_g, q=out_q / UNIT)


def quat2mat(q):
    m = np.zeros(9)
    mujoco.mju_quat2Mat(m, np.asarray(q, float))
    return m.reshape(3, 3)


# ----------------------------------------------------------------------------------
# meshes (robot units)
# ----------------------------------------------------------------------------------
def box_mesh(center, half, R=np.eye(3)):
    s = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float)
    V = center + (s * half) @ R.T
    F = [[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
         [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]]
    return V[np.array(F)]


def pot_mesh(n=40):
    a = np.linspace(0, 2 * np.pi, n + 1)
    ro, ri = POT_R, POT_R - POT_WALL
    tris = []
    for k in range(n):
        a0, a1 = a[k], a[k + 1]
        c0, s0, c1, s1 = np.cos(a0), np.sin(a0), np.cos(a1), np.sin(a1)
        for r, z0, z1 in ((ro, 0, 0.6 * POT_H), (ro, 0.6 * POT_H, 0.8 * POT_H), (ro, 0.8 * POT_H, POT_H),
                          (ri, POT_BOTTOM, POT_H)):
            p00 = [r * c0, r * s0, z0]; p01 = [r * c1, r * s1, z0]
            p10 = [r * c0, r * s0, z1]; p11 = [r * c1, r * s1, z1]
            tris += [[p00, p01, p11], [p00, p11, p10]]
        # rim
        tris += [[[ro * c0, ro * s0, POT_H], [ro * c1, ro * s1, POT_H], [ri * c1, ri * s1, POT_H]],
                 [[ro * c0, ro * s0, POT_H], [ri * c1, ri * s1, POT_H], [ri * c0, ri * s0, POT_H]]]
        # inner bottom and outer bottom
        tris += [[[0, 0, POT_BOTTOM], [ri * c0, ri * s0, POT_BOTTOM], [ri * c1, ri * s1, POT_BOTTOM]],
                 [[0, 0, 0], [ro * c1, ro * s1, 0], [ro * c0, ro * s0, 0]]]
    return np.array(tris, float)


def handle_boxes():
    out = []
    if not USE_HANDLES:
        return out
    for a in (0.0, np.pi):
        c = np.array([(POT_R + HANDLE_OUT / 2 - 0.02) * np.cos(a), (POT_R + HANDLE_OUT / 2 - 0.02) * np.sin(a), HANDLE_Z])
        out.append((c, np.array([HANDLE_OUT / 2 + 0.02, HANDLE_W / 2, HANDLE_T / 2]), rotz(a)))
    return out


POT_TRIS = pot_mesh()
if USE_HANDLES:
    POT_TRIS = np.concatenate([POT_TRIS] + [box_mesh(c, h, R) for c, h, R in handle_boxes()])


def kitchen_box(cx, cy, cz, hx, hy, hz):
    c = KR @ np.array([cx, cy, cz])
    return box_mesh(c, np.array([hx, hy, hz]), KR)


def scene_meshes():
    """static scene as (tris, id, color) lists; ids: 2 counter, 3 sink, 4 stove, 5 faucet, 6 wall"""
    x0, x1, y0, y1 = SINK_K
    X0, X1 = COUNTER_X
    Y0, Y1 = COUNTER_FRONT_Y, COUNTER_BACK_Y
    th = 0.3
    zc = Z_TABLE - th / 2
    out = []
    wood = (215, 190, 160)
    out.append((kitchen_box((X0 + x0) / 2, (Y0 + Y1) / 2, zc, (x0 - X0) / 2, (Y1 - Y0) / 2, th / 2), 2, wood))
    out.append((kitchen_box((x1 + X1) / 2, (Y0 + Y1) / 2, zc, (X1 - x1) / 2, (Y1 - Y0) / 2, th / 2), 2, wood))
    out.append((kitchen_box((x0 + x1) / 2, (Y0 + y0) / 2, zc, (x1 - x0) / 2, (y0 - Y0) / 2, th / 2), 2, wood))
    out.append((kitchen_box((x0 + x1) / 2, (y1 + Y1) / 2, zc, (x1 - x0) / 2, (Y1 - y1) / 2, th / 2), 2, wood))
    sink = (110, 115, 120)
    zf = Z_FLOOR
    out.append((kitchen_box((x0 + x1) / 2, (y0 + y1) / 2, zf - 0.02, (x1 - x0) / 2, (y1 - y0) / 2, 0.02), 3, sink))
    hz = (Z_TABLE - zf) / 2
    zm = (Z_TABLE + zf) / 2
    for c, hh, Rw in basin_walls():
        out.append((box_mesh(KR @ c, hh, KR @ Rw), 3, sink))
    # cabinet front (below counter) and the back wall
    out.append((kitchen_box((X0 + X1) / 2, Y0 + 0.05, Z_TABLE - 4.3, (X1 - X0) / 2, 0.05, 4.0), 7, (240, 240, 240)))
    out.append((kitchen_box((X0 + X1) / 2, Y1 + 0.1, Z_TABLE + 3, (X1 - X0) / 2, 0.1, 3), 6, (40, 50, 55)))
    # stove plate (black glass)
    sv = np.array([[1.049, 3.061], [2.953, 3.574], [3.285, 1.069], [1.209, 0.83]]) @ KR[:2, :2]
    out.append((kitchen_box(sv[:, 0].mean(), sv[:, 1].mean(), Z_TABLE - 0.005,
                            (sv[:, 0].max() - sv[:, 0].min()) / 2 - 0.05, (sv[:, 1].max() - sv[:, 1].min()) / 2 - 0.1,
                            0.01), 4, (30, 32, 35)))
    # faucet
    fz = Z_TABLE
    out.append((cyl_mesh(np.r_[FAUCET_XY, fz], 0.15, 2.4), 5, (120, 120, 125)))
    out.append((box_mesh(np.r_[FAUCET_XY, fz + 2.3] + [0, -0.4, 0], np.array([0.1, 0.45, 0.1])), 5, (120, 120, 125)))
    return out


def cyl_mesh(c, r, h, n=16):
    a = np.linspace(0, 2 * np.pi, n + 1)
    tris = []
    for k in range(n):
        p0 = c + [r * np.cos(a[k]), r * np.sin(a[k]), 0]
        p1 = c + [r * np.cos(a[k + 1]), r * np.sin(a[k + 1]), 0]
        q0, q1 = p0 + [0, 0, h], p1 + [0, 0, h]
        tris += [[p0, p1, q1], [p0, q1, q0], [c + [0, 0, h], q0, q1]]
    return np.array(tris)


def robot_meshes(g, q, arm=False):
    """gripper (and optionally the arm) as triangle lists; ids 10 finger, 11 housing, 12 arm"""
    tip = g + O_F
    Rg = rotz(GRIP_YAW)
    out = []
    for sgn, qq in ((-1, q[0]), (1, q[1])):
        c = tip + Rg @ np.array([sgn * (qq + FING_T / 2), 0, FING_L / 2])
        out.append((box_mesh(c, np.array([FING_T / 2, FING_W / 2, FING_L / 2]), Rg), 10, (60, 60, 65)))
    hc = tip + [0, 0, FING_L + HOUSING[2] / 2]
    out.append((box_mesh(hc, HOUSING / 2, Rg), 11, (225, 228, 235)))
    wc = tip + [0, 0, FING_L + HOUSING[2]]
    out.append((cyl_mesh(wc, 0.42, 0.55), 11, (150, 150, 150)))
    if arm:
        out += arm_meshes(wc + [0, 0, 0.55])
    return out


ARM_BASE = np.array([0.0, 4.5, 7.0])


def arm_meshes(w):
    """simple 2-link arm from a fixed shoulder to the wrist (visual only)"""
    b = ARM_BASE
    d = w - b
    L1, L2 = 3.6, 3.6
    D = np.linalg.norm(d)
    D = min(D, L1 + L2 - 1e-3)
    a = np.arccos(np.clip((L1 ** 2 + D ** 2 - L2 ** 2) / (2 * L1 * D), -1, 1))
    u = d / np.linalg.norm(d)
    side = np.cross(u, [0, 0, 1.])
    if np.linalg.norm(side) < 1e-6:
        side = np.array([1., 0, 0])
    up = np.cross(side, u)
    up /= np.linalg.norm(up)
    elbow = b + L1 * (np.cos(a) * u + np.sin(a) * up)
    out = []
    for p0, p1, r in ((b, elbow, 0.5), (elbow, w, 0.45), (w, w + [0, 0, 0.9], 0.42)):
        out.append((seg_mesh(p0, p1, r), 12, (235, 235, 240)))
    return out


def seg_mesh(p0, p1, r, n=12):
    ax = p1 - p0
    L = np.linalg.norm(ax)
    ax = ax / max(L, 1e-9)
    t1 = np.cross(ax, [0, 0, 1.]) if abs(ax[2]) < 0.9 else np.cross(ax, [1., 0, 0])
    t1 /= np.linalg.norm(t1)
    t2 = np.cross(ax, t1)
    a = np.linspace(0, 2 * np.pi, n + 1)
    tris = []
    for k in range(n):
        o0 = r * (np.cos(a[k]) * t1 + np.sin(a[k]) * t2)
        o1 = r * (np.cos(a[k + 1]) * t1 + np.sin(a[k + 1]) * t2)
        tris += [[p0 + o0, p0 + o1, p1 + o1], [p0 + o0, p1 + o1, p1 + o0], [p0, p0 + o0, p0 + o1],
                 [p1, p1 + o1, p1 + o0]]
    return np.array(tris)


# ----------------------------------------------------------------------------------
# z-buffer rasteriser
# ----------------------------------------------------------------------------------
def rasterize(items, W, H, proj, light=None, bg=None):
    """items: list of (tris (N,3,3), id, color). proj(X)->(uv (..,2) in output px, depth).
    returns id buffer (H,W) int and colour image (H,W,3) if light is given"""
    zbuf = np.full((H, W), np.inf)
    ibuf = np.zeros((H, W), np.int16)
    img = None
    if light is not None:
        img = np.zeros((H, W, 3), np.float32) if bg is None else bg.astype(np.float32).copy()
    for tris, oid, col in items:
        uv, dep = proj(tris.reshape(-1, 3))
        uv = uv.reshape(-1, 3, 2)
        dep = dep.reshape(-1, 3)
        if light is not None:
            nrm = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
            nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
            shade = 0.55 + 0.45 * np.abs(nrm @ light)
        for k in range(len(tris)):
            if np.any(dep[k] <= 0.05):
                continue
            p = uv[k]
            xmin = max(int(np.floor(p[:, 0].min())), 0)
            xmax = min(int(np.ceil(p[:, 0].max())), W - 1)
            ymin = max(int(np.floor(p[:, 1].min())), 0)
            ymax = min(int(np.ceil(p[:, 1].max())), H - 1)
            if xmin > xmax or ymin > ymax:
                continue
            x0, y0 = p[0]
            x1, y1 = p[1]
            x2, y2 = p[2]
            den = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
            if abs(den) < 1e-12:
                continue
            ys, xs = np.mgrid[ymin:ymax + 1, xmin:xmax + 1]
            px = xs + 0.5
            py = ys + 0.5
            l0 = ((y1 - y2) * (px - x2) + (x2 - x1) * (py - y2)) / den
            l1 = ((y2 - y0) * (px - x2) + (x0 - x2) * (py - y2)) / den
            l2 = 1 - l0 - l1
            ins = (l0 >= 0) & (l1 >= 0) & (l2 >= 0)
            if not ins.any():
                continue
            z = 1.0 / (l0 / dep[k, 0] + l1 / dep[k, 1] + l2 / dep[k, 2])   # perspective-correct depth
            sub = zbuf[ymin:ymax + 1, xmin:xmax + 1]
            upd = ins & (z < sub)
            if not upd.any():
                continue
            sub[upd] = z[upd]
            ibuf[ymin:ymax + 1, xmin:xmax + 1][upd] = oid
            if img is not None:
                img[ymin:ymax + 1, xmin:xmax + 1][upd] = np.array(col, np.float32) * shade[k]
    return ibuf, img


def pot_world_tris(pos, quat):
    R = quat2mat(quat)
    return POT_TRIS @ R.T + pos


# tan band around the pot (visual only)
_band = POT_TRIS.reshape(-1, 3, 3)
_rr = np.linalg.norm(_band[:, :, :2], axis=2).min(1)
_zz = _band[:, :, 2].mean(1)
BAND_SEL = (_rr > POT_R - 0.005) & (_zz > 0.6 * POT_H) & (_zz < 0.8 * POT_H)


def pot_items(pos, quat, col):
    T = pot_world_tris(pos, quat)
    return [(T[~BAND_SEL], 1, col), (T[BAND_SEL], 1, (200, 170, 140))]


SS = 3


def cam_proj_ss(X):
    uv, d = project(X)
    return uv * SS, d


def render_masks(sim):
    scene = scene_meshes()
    # only the parts of the scene that can hide the pot matter for the mask
    scene = [s for s in scene if s[1] in (2, 3, 5, 7)]
    N = len(sim['pot_pos'])
    masks = np.zeros((N, IMG, IMG), bool)
    for k in range(N):
        items = [(pot_world_tris(sim['pot_pos'][k], sim['pot_quat'][k]), 1, None)]
        items += robot_meshes(sim['g'][k], sim['q'][k])
        items += scene
        ib, _ = rasterize(items, IMG * SS, IMG * SS, cam_proj_ss)
        m = (ib == 1).astype(np.float32)
        m = cv2.resize(m, (IMG, IMG), interpolation=cv2.INTER_AREA)
        masks[k] = m >= 0.5
    return masks


# ----------------------------------------------------------------------------------
# video rendering
# ----------------------------------------------------------------------------------
def write_video(path, frames, fps=5):
    import imageio_ffmpeg
    h, w = frames[0].shape[:2]
    wr = imageio_ffmpeg.write_frames(path, (w, h), fps=fps, codec='libx264', pix_fmt_out='yuv420p',
                                     macro_block_size=1, quality=8)
    wr.send(None)
    for f in frames:
        wr.send(np.ascontiguousarray(f.astype(np.uint8)))
    wr.close()


def render_videos(sim, first, pot_mask, outdir):
    N = len(sim['pot_pos'])
    light = np.array([0.3, -0.5, 0.8])
    light /= np.linalg.norm(light)
    # background for the recorded view: first frame with the pot and the robot removed
    m0 = (pot_mask > 0).astype(np.uint8)
    rob = np.zeros((IMG * SS, IMG * SS), np.uint8)
    ib, _ = rasterize(robot_meshes(sim['g'][0], sim['q'][0], arm=True), IMG * SS, IMG * SS, cam_proj_ss)
    rob = cv2.resize((ib > 0).astype(np.uint8), (IMG, IMG), interpolation=cv2.INTER_NEAREST)
    hole = cv2.dilate(np.maximum(m0, rob), np.ones((5, 5), np.uint8))
    bg = cv2.inpaint(first, hole, 5, cv2.INPAINT_TELEA)
    pot_col = np.array(cv2.mean(first, mask=m0)[:3])
    bg_ss = cv2.resize(bg, (IMG * SS, IMG * SS), interpolation=cv2.INTER_LINEAR)
    frames = []
    for k in range(N):
        items = pot_items(sim['pot_pos'][k], sim['pot_quat'][k], pot_col / 0.85)
        items += robot_meshes(sim['g'][k], sim['q'][k], arm=True)
        # static scene only as invisible occluders (their colour comes from the background)
        occ = [s for s in scene_meshes() if s[1] in (2, 3, 7)]
        ib, img = rasterize(items + occ, IMG * SS, IMG * SS, cam_proj_ss, light=light, bg=bg_ss)
        sel = np.isin(ib, (2, 3, 7))
        img[sel] = bg_ss[sel]
        frames.append(np.clip(cv2.resize(img, (IMG, IMG), interpolation=cv2.INTER_AREA), 0, 255))
    write_video(os.path.join(outdir, 'camera.mp4'), frames)

    # novel view: from the front right, higher up
    W2 = H2 = 320
    C2 = np.array([9.5, -4.0, 8.0])
    T2 = np.array([3.4, 2.2, 0.8])
    z = T2 - C2
    z /= np.linalg.norm(z)
    xax = np.cross(z, [0, 0, 1.])
    xax /= np.linalg.norm(xax)
    yax = np.cross(z, xax)
    R2 = np.stack([xax, yax, z])
    t2 = -R2 @ C2

    def proj2(X):
        uv, d = project(X, R=R2, t=t2, f=330.0, cx=W2 / 2, cy=H2 / 2, k1=0.0)
        return uv * 2, d
    scene = scene_meshes()
    frames = []
    for k in range(N):
        items = pot_items(sim['pot_pos'][k], sim['pot_quat'][k], pot_col / 0.85)
        items += robot_meshes(sim['g'][k], sim['q'][k], arm=True)
        items += scene
        bgc = np.zeros((H2 * 2, W2 * 2, 3), np.float32)
        bgc[:] = (25, 28, 32)
        _, img = rasterize(items, W2 * 2, H2 * 2, proj2, light=light, bg=bgc)
        img = cv2.resize(img, (W2, H2), interpolation=cv2.INTER_AREA)
        img = np.clip(img, 0, 255).astype(np.uint8)
        cv2.putText(img, f't={k/5:.1f}s', (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230, 230, 230), 1)
        frames.append(img)
    write_video(os.path.join(outdir, 'novel.mp4'), frames)


# ----------------------------------------------------------------------------------
def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    render = '--render' in sys.argv
    inp, out = args[0], args[1]
    os.makedirs(out, exist_ok=True)
    rb = np.load(os.path.join(inp, 'robot.npz'))
    t, state = rb['t'], rb['state']
    first = cv2.cvtColor(cv2.imread(os.path.join(inp, 'first.png')), cv2.COLOR_BGR2RGB)
    pmask = cv2.imread(os.path.join(inp, 'mask_pot.png'), cv2.IMREAD_GRAYSCALE)
    pot0, yaw0 = fit_start_pose(pmask > 127)
    sim = simulate(t, state, pot0, yaw0)
    masks = render_masks(sim)
    np.savez_compressed(os.path.join(out, 'masks.npz'), pot=masks)
    if render:
        render_videos(sim, first, pmask, out)


if __name__ == '__main__':
    main()
