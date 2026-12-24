"""Block-on-table simulator for the robot grasp scene.

usage: python sim.py IN OUT [--render]

World units: the robot frame (1 unit ~ 0.1 m). MuJoCo runs in metres (x 0.1).
The camera is a fixed pinhole fitted once on three recordings (see NOTES.md).
The block is a rigid cylinder on a table. The gripper is a hand on three actuated slide
joints (position servos) that follows the tool centre point (TCP) of robot.npz, with two
finger pads on position servos. The hand is a dynamic body, so contact and friction see
its motion. Everything that moves the block is contact and friction in MuJoCo.
"""
import sys, os, argparse
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
import cv2
import mujoco

cv2.setNumThreads(1)

# ---- fixed camera (fitted; world = robot units) ----
_RV = np.array([-4.201899246864594, 0.11564783535610192, -0.013497836982592293])
_TV = np.array([-4.817206061460085, -4.328017685520241, 11.899735281011434])
_F = 919.9864201440507
_D = np.array([0.5800453041162299, 6.4588759899852075, -8.791230201281635])
_CX = _CY = 112.0
R_CAM = cv2.Rodrigues(_RV)[0]
# gauge: the block centre sits at the TCP at grasp
T_CAM = R_CAM @ _D + _TV
W = 224

# ---- block (fitted from the first frames) ----
RB = 0.18          # radius, units
HB = 0.46          # height, units
Z_REST = 0.1554    # centre height on the table, units
MASS = 0.04        # kg

# ---- gripper ----
G_OPEN_SCALE = 0.00527   # half-gap (m) per unit of opening, inner face
FING_HALF_T = 0.002      # finger half thickness (m)
FING_HALF_Y = 0.025
FING_HALF_Z = 0.030
HAND_HALF = (0.035, 0.030, 0.020)
HAND_OFF_Z = 0.050       # hand centre above the TCP (m)
GRIP_KP = 9000.0         # finger servo gain (N/m)
HAND_KP = 3000.0         # hand position servo gain (N/m)
PAD_SOLREF = 0.002
PAD_SOLIMP = "0.99 0.999 0.0001"
PAD_CONDIM = 3
SOLVER_ITERS = 60
OCCLUDE_HAND = False
OCCLUDE_PADS = True
HAND_DAMP = 20.0
MU_BLOCK = 1.0
MU_TABLE = 0.6
S = 0.1                  # metres per unit


def project(X):
    """X: (...,3) world units -> (...,2) pixel coordinates."""
    X = np.asarray(X, float)
    Xc = X @ R_CAM.T + T_CAM
    z = Xc[..., 2:3]
    return np.concatenate([_F * Xc[..., 0:1] / z + _CX, _F * Xc[..., 1:2] / z + _CY], -1)


def backproject_z(uv, z0):
    """pixel -> world point on plane z = z0 (units)."""
    C = -R_CAM.T @ T_CAM
    dc = np.array([(uv[0] - _CX) / _F, (uv[1] - _CY) / _F, 1.0])
    dw = R_CAM.T @ dc
    s = (z0 - C[2]) / dw[2]
    return C + s * dw


def poly_mask(pts2d, shape=(W, W)):
    m = np.zeros(shape, np.uint8)
    hull = cv2.convexHull(np.round(pts2d * 16).astype(np.int32))
    cv2.fillPoly(m, [hull], 1, shift=4)
    return m.astype(bool)


def cyl_pts(center, R, H, n=40, xmat=None):
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    xy = np.stack([R * np.cos(th), R * np.sin(th)], 1)
    top = np.hstack([xy, np.full((n, 1), H / 2)])
    bot = np.hstack([xy, np.full((n, 1), -H / 2)])
    L = np.vstack([top, bot])
    if xmat is not None:
        L = L @ xmat.T
    return L + center


def cyl_mask(center, R=RB, H=HB, xmat=None):
    return poly_mask(project(cyl_pts(np.asarray(center, float), R, H, xmat=xmat)))


def _red_pixels(first):
    """Fallback block mask from colour, used only if mask_block.png is empty."""
    hsv = cv2.cvtColor(first, cv2.COLOR_BGR2HSV)
    return ((hsv[..., 0] < 10) | (hsv[..., 0] > 170)) & (hsv[..., 1] > 120) & (hsv[..., 2] > 60)


def fit_start(mask0, R=None, H=None):
    """Start position of the block on the table, from the centroid of its first-frame mask.

    The camera was calibrated on visible centroids, so the same statistic is used here:
    the centroid is back-projected onto the plane of the block's centre at rest."""
    R = RB if R is None else R
    H = HB if H is None else H
    ys, xs = np.nonzero(mask0)
    if len(xs) == 0:
        return np.array([4.0, -1.5, Z_REST]), 0.0
    uv = np.array([xs.mean(), ys.mean()])
    g = backproject_z(uv, Z_REST)
    m = cyl_mask([g[0], g[1], Z_REST], R, H)
    iou = (m & mask0).sum() / max(1, (m | mask0).sum())
    return np.array([g[0], g[1], Z_REST]), iou


def half_gap(opening):
    """Finger centre distance from the TCP (m). The inner faces close to 1.5 mm inside
    the block's radius at an opening of 3.4 (the value seen while holding the block)."""
    g = (RB * S - 0.0015) / 3.4
    return g * float(opening) + FING_HALF_T


def build_model(table_top_units, start_xyz):
    ztop = table_top_units * S
    hx, hy, hz = HAND_HALF
    g0 = half_gap(8.0)
    xml = f"""
<mujoco model="grasp">
  <option timestep="0.001" gravity="0 0 -9.81" iterations="{SOLVER_ITERS}" tolerance="0" integrator="implicitfast"/>
  <worldbody>
    <geom name="table" type="box" size="1.0 1.0 0.1" pos="0 0 {ztop - 0.1:.6f}" friction="{MU_TABLE} 0.01 0.001" contype="2" conaffinity="1"/>
    <body name="block" pos="{start_xyz[0]*S:.6f} {start_xyz[1]*S:.6f} {start_xyz[2]*S:.6f}">
      <freejoint name="bj"/>
      <geom name="block_g" type="cylinder" size="{RB*S:.6f} {HB*S/2:.6f}" mass="{MASS}" friction="{MU_BLOCK} 0.01 0.001" rgba="0.9 0.1 0.1 1"/>
    </body>
    <body name="hand" pos="0 0 0">
      <joint name="hx" type="slide" axis="1 0 0" damping="{HAND_DAMP}" armature="0.02"/>
      <joint name="hy" type="slide" axis="0 1 0" damping="{HAND_DAMP}" armature="0.02"/>
      <joint name="hz" type="slide" axis="0 0 1" damping="{HAND_DAMP}" armature="0.02"/>
      <geom name="hand_g" type="box" size="{hx} {hy} {hz}" pos="0 0 {HAND_OFF_Z}" mass="0.05" contype="4" conaffinity="1" rgba="0.9 0.9 0.9 1"/>
      <body name="fl" pos="{-g0:.6f} 0 0">
        <joint name="jl" type="slide" axis="1 0 0" range="-0.05 0.05" damping="2" armature="0.02"/>
        <geom name="fl_g" type="box" size="{FING_HALF_T} {FING_HALF_Y} {FING_HALF_Z}" mass="0.01" friction="{MU_BLOCK} 0.01 0.001" contype="4" conaffinity="1" solref="{PAD_SOLREF} 1" solimp="{PAD_SOLIMP}" condim="{PAD_CONDIM}" rgba="0.2 0.2 0.2 1"/>
      </body>
      <body name="fr" pos="{g0:.6f} 0 0">
        <joint name="jr" type="slide" axis="-1 0 0" range="-0.05 0.05" damping="2" armature="0.02"/>
        <geom name="fr_g" type="box" size="{FING_HALF_T} {FING_HALF_Y} {FING_HALF_Z}" mass="0.01" friction="{MU_BLOCK} 0.01 0.001" contype="4" conaffinity="1" solref="{PAD_SOLREF} 1" solimp="{PAD_SOLIMP}" condim="{PAD_CONDIM}" rgba="0.2 0.2 0.2 1"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <position name="ax" joint="hx" kp="{HAND_KP}" ctrlrange="-5 5"/>
    <position name="ay" joint="hy" kp="{HAND_KP}" ctrlrange="-5 5"/>
    <position name="az" joint="hz" kp="{HAND_KP}" ctrlrange="-5 5"/>
    <position name="al" joint="jl" kp="{GRIP_KP}" ctrlrange="-0.05 0.05"/>
    <position name="ar" joint="jr" kp="{GRIP_KP}" ctrlrange="-0.05 0.05"/>
  </actuator>
</mujoco>
"""
    return mujoco.MjModel.from_xml_string(xml)


def simulate(robot, start_xyz, table_top_units=Z_REST - HB / 2, occlude=False, want_geom=False):
    """Run the scene for the recorded robot motion.
    Returns masks (n, W, W) bool, plus per-frame geometry if want_geom."""
    t = np.asarray(robot["t"], float)
    st = np.asarray(robot["state"], float)
    n = len(t)
    xyz0, op0 = _target(t, st, t[0])
    model = build_model(table_top_units, start_xyz)
    data = mujoco.MjData(model)
    bid = model.body("block").id
    hand_id = model.body("hand").id
    g0 = half_gap(8.0)
    dt = model.opt.timestep
    qadr = [model.jnt_qposadr[model.joint(j).id] for j in ("hx", "hy", "hz")]
    for k, q in enumerate(qadr):
        data.qpos[q] = xyz0[k] * S
    fq = [model.jnt_qposadr[model.joint(j).id] for j in ("jl", "jr")]
    hg = half_gap(op0)
    for q in fq:
        data.qpos[q] = g0 - hg
    data.ctrl[:] = list(xyz0 * S) + [g0 - hg, g0 - hg]
    mujoco.mj_forward(model, data)
    for _ in range(300):  # settle the hand and fingers at the start pose
        mujoco.mj_step(model, data)
    masks = np.zeros((n, W, W), bool)
    geo = []
    sim_t = 0.0
    for i in range(n):
        while sim_t < t[i] - 1e-9:
            xyz, op = _target(t, st, sim_t)
            hg = half_gap(op)
            data.ctrl[:] = list(xyz * S) + [g0 - hg, g0 - hg]
            mujoco.mj_step(model, data)
            sim_t += dt
        xyz, op = _target(t, st, t[i])
        hg = half_gap(op)
        data.ctrl[:] = list(xyz * S) + [g0 - hg, g0 - hg]
        mujoco.mj_forward(model, data)
        pos = data.xpos[bid] / S
        xmat = data.xmat[bid].reshape(3, 3)
        if not (np.all(np.isfinite(pos)) and np.all(np.isfinite(xmat))):
            masks[i] = masks[i - 1] if i > 0 else False
            continue
        m = cyl_mask(pos, RB, HB, xmat=xmat)
        if occlude:
            m = m & ~occluder_mask(data, model, g0)
        masks[i] = m
        if want_geom:
            geo.append(dict(block=pos.copy(), xmat=xmat.copy(), hand=(data.xpos[hand_id] / S).copy(),
                            fl=(data.xpos[model.body('fl').id] / S).copy(),
                            fr=(data.xpos[model.body('fr').id] / S).copy(), opening=op))
    return (masks, geo) if want_geom else masks


def _target(t, st, tt):
    xyz = np.array([np.interp(tt, t, st[:, k]) for k in range(3)])
    op = float(np.clip(np.interp(tt, t, st[:, 6]), 0.0, 8.5))
    return xyz, op


def occluder_mask(data, model, g0):
    """Pixels covered by the hand and fingers (they hide the block)."""
    out = np.zeros((W, W), bool)
    hx, hy, hz = HAND_HALF
    hpos = data.xpos[model.body("hand").id] / S
    corners = np.array([[sx * hx, sy * hy, sz * hz + HAND_OFF_Z] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) / S
    if OCCLUDE_HAND:
        out |= poly_mask(project(corners + hpos))
    for name in (("fl", "fr") if OCCLUDE_PADS else ()):
        bp = data.xpos[model.body(name).id] / S
        fx, fy, fz = FING_HALF_T, FING_HALF_Y, FING_HALF_Z
        c = np.array([[sx * fx, sy * fy, sz * fz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) / S
        out |= poly_mask(project(c + bp))
    return out


def load_case(folder):
    st = np.load(os.path.join(folder, "robot.npz"))
    robot = {"t": st["t"], "state": st["state"]}
    first = cv2.imread(os.path.join(folder, "first.png"), cv2.IMREAD_COLOR)
    mask0 = cv2.imread(os.path.join(folder, "mask_block.png"), cv2.IMREAD_GRAYSCALE) > 127
    return robot, first, mask0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inp")
    ap.add_argument("out")
    ap.add_argument("--render", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    robot, first, mask0 = load_case(a.inp)
    if not mask0.any():
        mask0 = _red_pixels(first)
    start, _ = fit_start(mask0)
    res = simulate(robot, start, want_geom=a.render)
    masks, geo = res if a.render else (res, None)
    np.savez_compressed(os.path.join(a.out, "masks.npz"), block=masks)
    if a.render:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import render
        render.write_videos(a.out, robot, first, mask0, geo)


if __name__ == "__main__":
    main()
