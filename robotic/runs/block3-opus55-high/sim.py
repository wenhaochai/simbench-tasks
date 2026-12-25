"""Physics simulator of the red-block grasping scene.

python sim.py IN OUT [--render]

World frame: robot frame (units of 0.1 m, i.e. robot.npz units), shifted by a constant offset so
that the reported gripper position is a fixed point of the gripper (fitted together with the camera).
Physics runs in MuJoCo in metres (world units * 0.1).
"""
import os, sys, numpy as np, cv2
import mujoco
from scipy.interpolate import PchipInterpolator
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation as Rot, Slerp

# ----------------------------------------------------------------------------------------------
# fitted constants (see NOTES.md)
CAM = np.array([2.035696, 0.0263989, -0.0152090, -4.184380, -0.471709, 10.696868, 406.087,
                112.0, 112.0, -0.0887566])          # rvec(3) tvec(3) f cx cy k1
BLOCK_A = 0.17508      # apothem of the octagonal block (units)
BLOCK_H = 0.43412      # height (units)
TABLE_Z = -0.79481     # table plane height (units, world frame)
LAG = 0.0454           # video frame i shows the robot at t_i - LAG
REFL_K = 0.1589        # visible depth of the table reflection of the block (units)
REFL_A = 0.9729        # reflection width factor
REST_TOL = 0.005       # block counts as resting on the table (first-frame silhouette reused)
REFL_FADE = 8.0        # reflection shrinks quickly once the block is lifted
# gripper geometry relative to the reported position p (units)
FING_X = -0.065        # closing centre, x offset
FING_Y = (0.06, 0.36)  # pad extent along y
FING_Z = (-0.78, -0.40)  # pad extent along z
FING_T = 0.08          # pad thickness (along closing axis)
PALM = dict(x=(-0.62, 0.50), y=(0.10, 0.50), z=(-0.36, -0.28))   # black base under the body
BODY = dict(x=(-0.60, 0.48), y=(0.00, 0.50), z=(-0.28, 1.00))    # white gripper body
REF_ORI = np.array([1.8, 0.0, 0.9])   # reference orientation (deg/100), gripper pointing down
# physics
S = 0.1                # metres per unit
BLOCK_MASS = 0.04
MU_TABLE = 0.5
MU_PAD = 0.6
GRIP_F = 20.0
DT = 0.001
OPT_EXTRA = 'cone="elliptic" impratio="10" integrator="implicitfast"'
GEOM_DEFAULT = 'solref="0.004 1" solimp="0.95 0.99 0.001"'
SUB = 1


def rotz(t):
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])


def prism(a=BLOCK_A, h=BLOCK_H, n=8):
    rc = a / np.cos(np.pi / n); ang = np.pi / n + 2 * np.pi * np.arange(n) / n
    xy = np.c_[rc * np.cos(ang), rc * np.sin(ang)]
    return np.r_[np.c_[xy, -h / 2 * np.ones(n)], np.c_[xy, h / 2 * np.ones(n)]]


def prism_planes(a=BLOCK_A, h=BLOCK_H, n=8):
    ang = 2 * np.pi * np.arange(n) / n
    N = np.r_[np.c_[np.cos(ang), np.sin(ang), np.zeros(n)], [[0, 0, 1], [0, 0, -1]]]
    c = np.r_[np.full(n, a), h / 2, h / 2]
    return N, c


def box_planes(lo, hi):
    N = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1.]])
    c = np.array([hi[0], -lo[0], hi[1], -lo[1], hi[2], -lo[2]])
    return N, c


def box_verts(lo, hi):
    return np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])


# ----------------------------------------------------------------------------------------------
class Camera:
    def __init__(self, p=CAM, W=224, H=224):
        self.R = cv2.Rodrigues(np.asarray(p[:3], float))[0]; self.t = np.asarray(p[3:6], float)
        self.f, self.cx, self.cy = p[6], p[7], p[8]; self.k1 = p[9] if len(p) > 9 else 0.0
        self.C = -self.R.T @ self.t; self.W, self.H = W, H

    def proj(self, X):
        Y = np.atleast_2d(X) @ self.R.T + self.t
        z = Y[:, 2]
        u = Y[:, 0] / z; v = Y[:, 1] / z
        k = 1 + self.k1 * (u * u + v * v)
        return np.c_[self.f * u * k + self.cx, self.f * v * k + self.cy], z

    def rays(self, px, py):
        """world ray directions through pixel coordinates"""
        ud = (px - self.cx) / self.f; vd = (py - self.cy) / self.f
        u, v = ud.copy(), vd.copy()
        for _ in range(8):
            k = 1 + self.k1 * (u * u + v * v); u = ud / k; v = vd / k
        d = np.stack([u, v, np.ones_like(u)], -1) @ self.R
        return d


def ray_convex(C, D, N, c):
    """entry distance of rays C + s D into convex {X: N X <= c}; inf if missed"""
    nd = D @ N.T                       # (...,F)
    nc = N @ C                         # (F,)
    num = c - nc
    with np.errstate(divide='ignore', invalid='ignore'):
        s = num / nd
    enter = np.where(nd < 0, s, -np.inf).max(-1)
    exit_ = np.where(nd > 0, s, np.inf).min(-1)
    par_ok = np.where(np.abs(nd) < 1e-12, num >= 0, True).all(-1)
    hit = (enter <= exit_) & (exit_ > 0) & par_ok
    return np.where(hit, np.maximum(enter, 0), np.inf)


def transform_planes(N, c, R, t):
    """planes of the convex set R X + t"""
    N2 = N @ R.T
    return N2, c + N2 @ t


# ----------------------------------------------------------------------------------------------
def load_robot(path):
    d = np.load(path)
    t = np.asarray(d['t'], float).ravel(); st = np.asarray(d['state'], float).reshape(len(t), -1)
    return t, st


class RobotTraj:
    def __init__(self, t, st):
        # strictly increasing knots for the splines
        t = np.asarray(t, float).copy()
        for i in range(1, len(t)):
            if t[i] <= t[i - 1]:
                t[i] = t[i - 1] + 1e-4
        self.t0, self.t1 = t[0], t[-1]
        if len(t) >= 2:
            self.pos = PchipInterpolator(t, st[:, :3], axis=0, extrapolate=False)
            self.gap = PchipInterpolator(t, st[:, 6], extrapolate=False)
        else:
            self.pos = lambda x: np.repeat(st[:1, :3], np.size(x), 0).reshape(np.shape(x) + (3,))
            self.gap = lambda x: np.full(np.shape(x), st[0, 6])
        self.st = st; self.tt = t
        ref = self.ori_mat(REF_ORI)
        rots = Rot.from_matrix(np.array([self.ori_mat(o) @ ref.T for o in st[:, 3:6]]))
        self.rots = rots
        self.slerp = Slerp(t, rots) if len(t) >= 2 else None

    @staticmethod
    def ori_mat(o):
        r, p, y = np.deg2rad(np.asarray(o) * 100.0)
        return Rot.from_euler('ZYX', [y, p, r]).as_matrix()

    def __call__(self, tq):
        tq = np.clip(tq, self.t0, self.t1)
        p = np.asarray(self.pos(tq), float); g = float(self.gap(tq))
        R = self.slerp([tq]).as_matrix()[0] if self.slerp is not None else self.rots[0].as_matrix()
        return p, g, R


# gripper parts as convex boxes in the hand frame (units, relative to p); fingers depend on gap
def gripper_parts(gap_units):
    q = gap_units / 2
    parts = []
    for sgn in (-1, 1):
        x_in = FING_X + sgn * q; x_out = x_in + sgn * FING_T
        lo = [min(x_in, x_out), FING_Y[0], FING_Z[0]]; hi = [max(x_in, x_out), FING_Y[1], FING_Z[1]]
        parts.append(('finger', lo, hi))
    parts.append(('palm', [PALM['x'][0], PALM['y'][0], PALM['z'][0]], [PALM['x'][1], PALM['y'][1], PALM['z'][1]]))
    parts.append(('body', [BODY['x'][0], BODY['y'][0], BODY['z'][0]], [BODY['x'][1], BODY['y'][1], BODY['z'][1]]))
    return parts


# rotation pivot (approximate tool centre point between the finger tips), hand frame
PIVOT = np.array([FING_X, 0.5 * (FING_Y[0] + FING_Y[1]), FING_Z[0]])


def hand_pose(p, R):
    """origin and rotation of the hand frame in the world: X_world = Rh X_hand + oh"""
    return p + PIVOT - R @ PIVOT, R


# ----------------------------------------------------------------------------------------------
def fit_initial_block(cam, mask):
    """fit block (x, y, yaw) on the table to the first-frame mask (with reflection)"""
    from scipy.ndimage import binary_fill_holes
    m = binary_fill_holes(mask > 0).astype(np.float32)
    ys, xs = np.nonzero(m)
    if len(xs) == 0:
        return np.array([3.5, -1.8, 0.0])
    # initial guess: back-project top-centre of the mask onto the plane at block mid height
    def backproject(px, py, z):
        d = cam.rays(np.array([px]), np.array([py]))[0]
        s = (z - cam.C[2]) / d[2]
        return cam.C + s * d
    g = backproject(xs.mean(), ys.min() + 0.35 * (ys.max() - ys.min()), TABLE_Z + BLOCK_H * 0.75)
    x0, y0 = g[0], g[1]
    pad = 6
    bx0, by0 = max(xs.min() - pad, 0), max(ys.min() - pad, 0)
    bx1, by1 = min(xs.max() + pad + 1, cam.W), min(ys.max() + pad + 1, cam.H)
    mm = m[by0:by1, bx0:bx1]

    def L(x):
        s = render_soft(cam, x, (bx0, by0, bx1, by1))
        return 1 - np.minimum(s, mm).sum() / max(np.maximum(s, mm).sum(), 1e-6)
    best = None
    for yaw in np.linspace(0, np.pi / 4, 3, endpoint=False):
        r = minimize(L, [x0, y0, yaw], method='Powell', options={'xtol': 1e-4, 'ftol': 1e-7})
        if best is None or r.fun < best.fun:
            best = r
    return best.x


def render_soft(cam, x, box, ss=3):
    """soft silhouette of resting block + reflection inside pixel box (polygon fill)"""
    bx0, by0, bx1, by1 = box
    Rm = rotz(x[2])
    V1 = prism() @ Rm.T + [x[0], x[1], TABLE_Z + BLOCK_H / 2]
    V2 = prism(BLOCK_A * REFL_A, REFL_K) @ Rm.T + [x[0], x[1], TABLE_Z - REFL_K / 2]
    out = np.zeros(((by1 - by0) * ss, (bx1 - bx0) * ss), np.uint8)
    for V in (V1, V2):
        q, _ = cam.proj(V)
        q = (q - [bx0, by0]) * ss
        hull = cv2.convexHull(q.astype(np.float32)).reshape(-1, 2)
        cv2.fillConvexPoly(out, np.round(hull * 16).astype(np.int32), 1, lineType=cv2.LINE_8, shift=4)
    return out.reshape(by1 - by0, ss, bx1 - bx0, ss).mean((1, 3))


# ----------------------------------------------------------------------------------------------
def build_model(block0, p0, g0):
    A, Hh = BLOCK_A * S, BLOCK_H * S
    V = prism(A, Hh)
    verts = ' '.join(f'{v:.6f}' for v in V.ravel())
    bx, by, yaw = block0
    bq = Rot.from_euler('z', yaw).as_quat()[[3, 0, 1, 2]]
    fy = 0.5 * (FING_Y[0] + FING_Y[1]) * S; fz = 0.5 * (FING_Z[0] + FING_Z[1]) * S
    hy = 0.5 * (FING_Y[1] - FING_Y[0]) * S; hz = 0.5 * (FING_Z[1] - FING_Z[0]) * S; ht = FING_T * S / 2

    def boxgeom(d, name, rgba):
        c = [(d[k][0] + d[k][1]) / 2 * S for k in 'xyz']; h = [(d[k][1] - d[k][0]) / 2 * S for k in 'xyz']
        return (f'<geom name="{name}" type="box" pos="{c[0]} {c[1]} {c[2]}" size="{h[0]} {h[1]} {h[2]}" '
                f'rgba="{rgba}" friction="{MU_PAD} 0.01 0.0001" condim="4"/>')
    xml = f"""
<mujoco model="grasp">
  <option timestep="{DT}" gravity="0 0 -9.81" {OPT_EXTRA}/>
  <default><geom {GEOM_DEFAULT}/></default>
  <asset><mesh name="oct" vertex="{verts}"/></asset>
  <worldbody>
    <geom name="table" type="plane" pos="0 0 {TABLE_Z * S}" size="3 3 0.1" friction="{MU_TABLE} 0.005 0.0001" condim="4"/>
    <body name="block" pos="{bx * S} {by * S} {TABLE_Z * S + Hh / 2 + 1e-5}" quat="{bq[0]} {bq[1]} {bq[2]} {bq[3]}">
      <freejoint/>
      <geom name="blk" type="mesh" mesh="oct" mass="{BLOCK_MASS}" friction="{MU_TABLE} 0.005 0.0001" condim="4" rgba="0.9 0.1 0.1 1"/>
    </body>
    <body name="hand" pos="0 0 0" gravcomp="1">
      <joint name="hx" type="slide" axis="1 0 0"/><joint name="hy" type="slide" axis="0 1 0"/><joint name="hz" type="slide" axis="0 0 1"/>
      <joint name="hb" type="ball"/>
      <inertial pos="0 0 0" mass="5" diaginertia="0.05 0.05 0.05"/>
      {boxgeom(PALM, 'palm', '0.1 0.1 0.1 1')}
      {boxgeom(BODY, 'gbody', '0.9 0.9 0.9 1')}
      <body name="fl" gravcomp="1" pos="{FING_X * S} {fy} {fz}">
        <joint name="jl" type="slide" axis="-1 0 0" range="0 0.05" damping="5" armature="0.01"/>
        <geom name="padl" type="box" pos="{-ht} 0 0" size="{ht} {hy} {hz}" mass="0.05" friction="{MU_PAD} 0.01 0.0001" condim="4" rgba="0.1 0.1 0.1 1"/>
      </body>
      <body name="fr" gravcomp="1" pos="{FING_X * S} {fy} {fz}">
        <joint name="jr" type="slide" axis="1 0 0" range="0 0.05" damping="5" armature="0.01"/>
        <geom name="padr" type="box" pos="{ht} 0 0" size="{ht} {hy} {hz}" mass="0.05" friction="{MU_PAD} 0.01 0.0001" condim="4" rgba="0.1 0.1 0.1 1"/>
      </body>
    </body>
  </worldbody>
  <contact><exclude body1="world" body2="hand"/><exclude body1="hand" body2="fl"/><exclude body1="hand" body2="fr"/><exclude body1="fl" body2="fr"/></contact>
  <equality><joint joint1="jl" joint2="jr" polycoef="0 1 0 0 0" solref="0.002 1"/></equality>
  <actuator><position name="grip" joint="jr" kp="{GRIP_F / 0.002}" kv="40" forcerange="{-GRIP_F} {GRIP_F}" ctrlrange="-0.01 0.05"/></actuator>
</mujoco>"""
    return mujoco.MjModel.from_xml_string(xml)


def simulate(traj, frame_t, block0):
    p0, g0, R0 = traj(frame_t[0] - LAG)
    m = build_model(block0, p0, g0)
    d = mujoco.MjData(m)
    bid = m.body('block').id
    jl, jr = m.joint('jl').qposadr[0], m.joint('jr').qposadr[0]

    hq = [m.joint(n).qposadr[0] for n in ('hx', 'hy', 'hz', 'hb')]
    hv = [m.joint(n).dofadr[0] for n in ('hx', 'hy', 'hz', 'hb')]

    def set_robot(tq, init=False):
        p, g, R = traj(tq)
        oh, Rh = hand_pose(p, R)
        p2, _, R2 = traj(tq + DT)
        oh2, Rh2 = hand_pose(p2, R2)
        d.qpos[hq[0]:hq[0] + 3] = oh * S
        d.qpos[hq[3]:hq[3] + 4] = Rot.from_matrix(Rh).as_quat()[[3, 0, 1, 2]]
        d.qvel[hv[0]:hv[0] + 3] = (oh2 - oh) * S / DT
        d.qvel[hv[3]:hv[3] + 3] = Rot.from_matrix(Rh.T @ Rh2).as_rotvec() / DT
        half = g * 0.01 / 2          # opening value ~ finger gap in cm
        d.ctrl[0] = half
        if init:
            d.qpos[jl] = d.qpos[jr] = float(np.clip(half, 0.0, 0.05))
        return p, g, R
    set_robot(frame_t[0] - LAG, init=True)
    mujoco.mj_forward(m, d)
    # the real block cannot start inside the gripper: if the fitted start pose interpenetrates it,
    # move the start pose horizontally away from the hand until it is free (start-state fit only)
    blk_geom = m.geom('blk').id
    for _ in range(40):
        pen = [d.contact[k] for k in range(d.ncon)
               if blk_geom in (d.contact[k].geom1, d.contact[k].geom2)
               and m.geom_bodyid[d.contact[k].geom1 if d.contact[k].geom2 == blk_geom else d.contact[k].geom2] != 0
               and d.contact[k].dist < -0.001]
        if not pen:
            break
        away = d.qpos[0:2] - d.xpos[m.body('hand').id][:2]
        away = away / max(np.linalg.norm(away), 1e-9)
        d.qpos[0:2] += away * 0.002
        mujoco.mj_forward(m, d)
    # let the block settle on the table with the robot frozen
    for _ in range(int(0.05 / DT)):
        set_robot(frame_t[0] - LAG - 1.0)
        mujoco.mj_step(m, d)
    d.qvel[:6] = 0
    poses, robot = [], []
    t = frame_t[0]
    for i, tf in enumerate(frame_t):
        while t < tf - 1e-9:
            set_robot(t + DT - LAG)
            mujoco.mj_step(m, d)
            t += DT
        pos = d.xpos[bid] / S; Rb = d.xmat[bid].reshape(3, 3).copy()
        poses.append((pos.copy(), Rb))
        p, g, R = traj(tf - LAG)
        robot.append((p, g, R, d.qpos[jr] / S * 2))
    return poses, robot


# ----------------------------------------------------------------------------------------------
def rest_keypoints(pos, Rb):
    """3D points of the block and its reflection used to map the first-frame silhouette"""
    V = prism() @ Rb.T + pos
    Vr = V.copy(); Vr[:, 2] = 2 * TABLE_Z - Vr[:, 2]
    return np.r_[V, Vr]


def render_masks(cam, poses, robot, ss=2, mask0=None):
    T = len(poses)
    out = np.zeros((T, cam.H, cam.W), bool)
    Nb, cb = prism_planes()
    Vb = prism()
    use0 = False
    if mask0 is not None and mask0.any():
        # the observed first-frame silhouette is used as the block's appearance while it rests on the table
        pos0, R0 = poses[0]
        q0, _ = cam.proj(rest_keypoints(pos0, R0))
        use0 = True
    for i, ((pos, Rb), (p, g, R, gap_sim)) in enumerate(zip(poses, robot)):
        bodies = [(transform_planes(Nb, cb, Rb, pos), Vb @ Rb.T + pos)]
        resting = ((Vb @ Rb.T + pos)[:, 2].min() - TABLE_Z < REST_TOL) and Rb[2, 2] > np.cos(np.radians(2.0))
        # reflection: mirror image of the part of the block within REFL_K of the table
        lift = (Vb @ Rb.T + pos)[:, 2].min() - TABLE_Z
        rk = REFL_K - max(lift, 0) * REFL_FADE
        refl = None
        if rk > 0.01 and abs(Rb[2, 2]) > 0.9:
            Nr, cr = prism_planes(BLOCK_A * REFL_A, rk)
            zc = TABLE_Z - lift - rk / 2
            refl = (transform_planes(Nr, cr, rotz(np.arctan2(Rb[1, 0], Rb[0, 0])), np.array([pos[0], pos[1], zc])),
                    prism(BLOCK_A * REFL_A, rk) @ rotz(np.arctan2(Rb[1, 0], Rb[0, 0])).T + [pos[0], pos[1], zc])
        oh, Rh = hand_pose(p, R)
        occ = []
        for name, lo, hi in gripper_parts(gap_sim):
            N, c = box_planes(lo, hi)
            occ.append(transform_planes(N, c, Rh, oh))
        allv = bodies[0][1] if refl is None else np.r_[bodies[0][1], refl[1]]
        q, z = cam.proj(allv)
        if (z <= 0).any():
            continue
        x0 = int(max(np.floor(q[:, 0].min()) - 1, 0)); x1 = int(min(np.ceil(q[:, 0].max()) + 2, cam.W))
        y0 = int(max(np.floor(q[:, 1].min()) - 1, 0)); y1 = int(min(np.ceil(q[:, 1].max()) + 2, cam.H))
        if use0 and resting:
            q1, _ = cam.proj(rest_keypoints(pos, Rb))
            Aff = np.linalg.lstsq(np.c_[q0, np.ones(len(q0))], q1, rcond=None)[0].T
            warped = cv2.warpAffine(mask0.astype(np.float32), Aff, (cam.W, cam.H), flags=cv2.INTER_LINEAR) > 0.5
            ys, xs = np.nonzero(warped)
            if len(xs):
                x0 = min(x0, xs.min()); x1 = max(x1, xs.max() + 1); y0 = min(y0, ys.min()); y1 = max(y1, ys.max() + 1)
                PX, PY = np.meshgrid(np.arange(x0, x1) + 0.0, np.arange(y0, y1) + 0.0)
                D = cam.rays(PX, PY)
                sb = ray_convex(cam.C, D, *bodies[0][0])
                zc = (cam.R @ pos + cam.t)[2]
                sb = np.where(np.isfinite(sb), sb, zc)
                so = np.full(sb.shape, np.inf)
                for N, c in occ:
                    so = np.minimum(so, ray_convex(cam.C, D, N, c))
                vv = warped[y0:y1, x0:x1] & (sb < so)
                out[i, y0:y1, x0:x1] = vv if vv.any() else warped[y0:y1, x0:x1]
                continue
        if x1 <= x0 or y1 <= y0:
            continue
        o = (np.arange(ss) + 0.5) / ss - 0.5
        px = (np.arange(x0, x1)[:, None] + o[None]).ravel(); py = (np.arange(y0, y1)[:, None] + o[None]).ravel()
        PX, PY = np.meshgrid(px, py)
        D = cam.rays(PX, PY)
        sb = ray_convex(cam.C, D, *bodies[0][0])
        if refl is not None:
            sr = ray_convex(cam.C, D, *refl[0])
            sr = np.where(np.isfinite(sb), np.inf, sr)
        so = np.full(sb.shape, np.inf)
        for N, c in occ:
            so = np.minimum(so, ray_convex(cam.C, D, N, c))
        vis = np.isfinite(sb) & (sb < so)
        if refl is not None:
            vis |= np.isfinite(sr) & (sr < so)
        v = vis.reshape(y1 - y0, ss, x1 - x0, ss).mean((1, 3)) >= 0.5
        if not v.any():
            # fully hidden in the model: an empty mask is the costliest error if a sliver is visible,
            # so fall back to the unoccluded silhouette
            v = np.isfinite(sb).reshape(y1 - y0, ss, x1 - x0, ss).mean((1, 3)) >= 0.5
        out[i, y0:y1, x0:x1] = v
    return out


# blue tape markers on the table as seen in the calibration videos (pixel centroids)
MARKERS = np.array([[152.5, 151.1], [20.7, 187.5], [191.7, 195.8]])


def camera_shift(first):
    """small image shift of the camera if all table markers moved consistently (else zero)"""
    hsv = cv2.cvtColor(first, cv2.COLOR_RGB2HSV)
    blue = ((hsv[..., 0] > 90) & (hsv[..., 0] < 115) & (hsv[..., 1] > 120) & (hsv[..., 2] > 100)).astype(np.uint8)
    n, lab, st, cen = cv2.connectedComponentsWithStats(blue)
    cands = [cen[k] for k in range(1, n) if st[k, 4] > 150]
    if len(cands) < 3:
        return np.zeros(2)
    cands = np.array(cands)
    sh = []
    for mk in MARKERS:
        dd = np.linalg.norm(cands - mk, axis=1); k = dd.argmin()
        if dd[k] > 20:
            return np.zeros(2)
        sh.append(cands[k] - mk)
    sh = np.array(sh)
    if np.ptp(sh, axis=0).max() > 1.5 or np.linalg.norm(sh.mean(0)) < 1.0:
        return np.zeros(2)
    return sh.mean(0)


# ----------------------------------------------------------------------------------------------
def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    render = '--render' in sys.argv
    IN, OUT = args[0], args[1]
    os.makedirs(OUT, exist_ok=True)
    first = cv2.cvtColor(cv2.imread(os.path.join(IN, 'first.png')), cv2.COLOR_BGR2RGB)
    mask = cv2.imread(os.path.join(IN, 'mask_block.png'), cv2.IMREAD_GRAYSCALE)
    t, st = load_robot(os.path.join(IN, 'robot.npz'))
    camp = CAM.copy(); camp[7:9] += camera_shift(first)
    cam = Camera(camp, first.shape[1], first.shape[0])
    block0 = fit_initial_block(cam, mask)
    traj = RobotTraj(t, st)
    poses, robot = simulate(traj, t, block0)
    masks = render_masks(cam, poses, robot, mask0=mask > 0)
    np.savez_compressed(os.path.join(OUT, 'masks.npz'), block=masks)
    if render:
        import render as rnd
        rnd.render_all(OUT, first, mask, cam, poses, robot, t)


if __name__ == '__main__':
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    main()
