"""Physics simulator of the mug-on-tree scene (see NOTES.md).

usage: python sim.py IN OUT [--render]
IN: first.png, mask_mug.png, robot.npz.  OUT: masks.npz (+ camera.mp4, novel.mp4 with --render).
"""
import sys, os, time
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
import cv2
import mujoco
cv2.setNumThreads(1)

# ---------------- scene constants (fitted once on the dev videos) ----------------
CAM_F = 507.6328                                   # focal length [px], principal point at image centre
CAM_RV = np.array([2.2896, -0.8962, 0.2780])      # camera rotation (Rodrigues), base frame -> camera
CAM_T = np.array([0.2511, -0.4330, 1.5386])       # camera translation
TOOL_TIP = np.array([-0.0334, 0.0572, 0.2127])     # centre of the finger pads in the flange frame (fitted on dev grasps)
W, H = 640, 360

MUG_R = 0.041       # mug outer radius [m]
MUG_H = 0.092       # mug height [m]
MUG_HL = 0.030      # handle reach beyond the wall [m]
MUG_HW = 0.012      # handle half width [m]
HANDLE_Z0 = 0.20    # handle spans this fraction of the height
HANDLE_Z1 = 0.82
MUG_MASS = 0.25     # kg
MU_MUG = 0.9        # friction of the mug surface
MU_PAD = 1.0        # friction of the finger pads
MU_TABLE = 0.7
PAD_S_OPEN = 0.075  # half separation of the pads when fully open
PAD_S_CLOSED = 0.0               # pads are driven past the mug; the force limit sets the grip
DT = 0.001

def _cam():
    Rc, _ = cv2.Rodrigues(CAM_RV.astype(np.float64))
    K = np.array([[CAM_F, 0, W / 2.], [0, CAM_F, H / 2.], [0, 0, 1.]])
    return Rc, K
RC, KC = _cam()

def project(X):
    Xc = X @ RC.T + CAM_T
    uv = Xc @ KC.T
    return uv[:, :2] / uv[:, 2:3]

def quat_from_R(R):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, R.ravel())
    return q

def R_from_quat(q):
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, q)
    return R.reshape(3, 3)

# ---------------- mug silhouette model ----------------
_th = np.linspace(0, 2 * np.pi, 48, endpoint=False)
_s = np.linspace(0, 1, 10)
def mug_local_points():
    """Points of the mug (axis = local z, handle along local +x) for the silhouette."""
    pts = [np.c_[MUG_R * np.cos(_th), MUG_R * np.sin(_th), np.full_like(_th, 0.0)],
           np.c_[MUG_R * np.cos(_th), MUG_R * np.sin(_th), np.full_like(_th, MUG_H)]]
    zt, zb = HANDLE_Z1 * MUG_H, HANDLE_Z0 * MUG_H
    xo = MUG_R + MUG_HL
    for w in [-MUG_HW, MUG_HW]:
        pts.append(np.c_[MUG_R * 0.8 + (xo - MUG_R * 0.8) * _s, np.full_like(_s, w), np.full_like(_s, zt)])
        pts.append(np.c_[np.full_like(_s, xo), np.full_like(_s, w), zb + (zt - zb) * _s])
        pts.append(np.c_[MUG_R * 0.8 + (xo - MUG_R * 0.8) * _s, np.full_like(_s, w), np.full_like(_s, zb)])
    return np.vstack(pts)
_LOC = mug_local_points()

def mug_silhouette(pos, R, shape=(H, W)):
    P = _LOC @ R.T + pos
    uv = project(P)
    m = np.zeros(shape, np.uint8)
    hull = cv2.convexHull(np.round(uv * 16).astype(np.int32).reshape(-1, 1, 2))
    cv2.fillConvexPoly(m, hull, 1, lineType=cv2.LINE_8, shift=4)
    return m.astype(bool)

def _iou(a, b):
    return (a & b).sum() / max(1, (a | b).sum())

def _pixel_to_table(u, v, z=None):
    """Intersect the camera ray through pixel (u, v) with the plane z (default: mug mid-height)."""
    z = MUG_H / 2 if z is None else z
    d_cam = np.array([(u - W / 2.) / CAM_F, (v - H / 2.) / CAM_F, 1.0])
    d = RC.T @ d_cam
    o = -RC.T @ CAM_T
    if abs(d[2]) < 1e-9:
        return np.array([0.0, 0.0])
    s_ = (z - o[2]) / d[2]
    return (o + s_ * d)[:2]

def fit_start_pose(mask):
    """Fit the mug's position (x, y) on the table and its handle direction to the first-frame mask."""
    ys, xs = np.nonzero(mask)
    cu, cv_ = xs.mean(), ys.mean()
    c_xy = _pixel_to_table(cu, cv_)
    best = None
    for x0 in np.linspace(c_xy[0] - 0.08, c_xy[0] + 0.08, 13):
        for y0 in np.linspace(c_xy[1] - 0.08, c_xy[1] + 0.08, 13):
            for yaw in np.linspace(0, 2 * np.pi, 12, endpoint=False):
                pos = np.array([x0, y0, 0.0])
                s = _iou(mug_silhouette(pos, _rotz(yaw)), mask)
                if best is None or s > best[0]:
                    best = (s, x0, y0, yaw)
    _, x0, y0, yaw = best
    f = lambda v: -_iou(mug_silhouette(np.array([v[0], v[1], 0.0]), _rotz(v[2])), mask)
    xbest, _ = _nm(f, np.array([x0, y0, yaw]), step=np.array([0.01, 0.01, 0.2]), iters=400)
    return xbest[0], xbest[1], xbest[2]

def _rotz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])

def _nm(f, x0, step, iters=300):
    """Small Nelder-Mead (no scipy needed)."""
    n = len(x0)
    sim = [np.array(x0, float)]
    for i in range(n):
        v = np.array(x0, float); v[i] += step[i]; sim.append(v)
    vals = [f(v) for v in sim]
    for _ in range(iters):
        o = np.argsort(vals); sim = [sim[i] for i in o]; vals = [vals[i] for i in o]
        c = np.mean(sim[:-1], axis=0)
        xr = c + (c - sim[-1]); fr = f(xr)
        if fr < vals[0]:
            xe = c + 2 * (c - sim[-1]); fe = f(xe)
            if fe < fr: sim[-1], vals[-1] = xe, fe
            else: sim[-1], vals[-1] = xr, fr
        elif fr < vals[-2]:
            sim[-1], vals[-1] = xr, fr
        else:
            xc = c + 0.5 * (sim[-1] - c); fc = f(xc)
            if fc < vals[-1]: sim[-1], vals[-1] = xc, fc
            else:
                for i in range(1, n + 1):
                    sim[i] = sim[0] + 0.5 * (sim[i] - sim[0]); vals[i] = f(sim[i])
    i = int(np.argmin(vals))
    return sim[i], vals[i]

# ---------------- physics ----------------
TREE = dict(  # static tree (board, post, branches), base frame metres; fitted on the first frames of the dev videos
    board=((-0.5107, 0.0270, 0.0), 0.09),        # centre of the board (x, y, z of its top surface), half size
    post_top=(-0.5107, 0.0270, 0.50),
    branches=[  # (p0, p1, radius)
        ((np.float64(-0.5107), np.float64(0.027), np.float64(0.3027)), (np.float64(-0.6026), np.float64(0.1131), np.float64(0.3027)), 0.01),
        ((np.float64(-0.5107), np.float64(0.027), np.float64(0.21)), (np.float64(-0.4989), np.float64(-0.0416), np.float64(0.21)), 0.01),
        ((np.float64(-0.5107), np.float64(0.027), np.float64(0.1477)), (np.float64(-0.3888), np.float64(0.0491), np.float64(0.1477)), 0.01),
        ((np.float64(-0.5107), np.float64(0.027), np.float64(0.1255)), (np.float64(-0.5936), np.float64(0.0857), np.float64(0.1255)), 0.01),
    ],
)

def _mat_to_xml_pos(p):
    return " ".join(f"{v:.6f}" for v in p)

def build_model(mug_xy, mug_yaw, tree=TREE, mug_mass=MUG_MASS):
    R_mug = _rotz(mug_yaw)
    q_mug = quat_from_R(R_mug)
    bl = []
    # handle: capsules along a C-shape in the mug's local x-z plane (handle along local +x)
    zt, zb = HANDLE_Z1 * MUG_H, HANDLE_Z0 * MUG_H
    xo = MUG_R + MUG_HL
    rc = 0.0035
    segs = [((MUG_R * 0.8, 0, zt), (xo, 0, zt)), ((xo, 0, zt), (xo, 0, zb)), ((xo, 0, zb), (MUG_R * 0.8, 0, zb))]
    hgeoms = "\n".join(
        f'<geom type="capsule" fromto="{a[0]:.5f} {a[1]:.5f} {a[2]:.5f} {b[0]:.5f} {b[1]:.5f} {b[2]:.5f}" size="{rc}" contype="1" conaffinity="1" mass="0.01" friction="{MU_MUG} 0.005 0.0001" rgba="0.2 0.8 0.2 1"/>'
        for a, b in segs)
    xml_tree = []
    b0, bs = tree["board"]
    xml_tree.append(f'<geom name="board" type="box" pos="{b0[0]:.5f} {b0[1]:.5f} {b0[2]-0.006:.5f}" size="{bs} {bs} 0.006" friction="0.6 0.005 0.0001" rgba="0.8 0.7 0.5 1"/>')
    p0 = tree["post_top"]
    xml_tree.append(f'<geom name="post" type="capsule" fromto="{b0[0]:.5f} {b0[1]:.5f} {b0[2]:.5f} {p0[0]:.5f} {p0[1]:.5f} {p0[2]:.5f}" size="0.012" friction="0.6 0.005 0.0001" rgba="0.8 0.7 0.5 1"/>')
    for i, (a, b, rr) in enumerate(tree["branches"]):
        xml_tree.append(f'<geom name="branch{i}" type="capsule" fromto="{a[0]:.5f} {a[1]:.5f} {a[2]:.5f} {b[0]:.5f} {b[1]:.5f} {b[2]:.5f}" size="{rr}" friction="0.6 0.005 0.0001" rgba="0.8 0.7 0.5 1"/>')
    xml = f"""
<mujoco model="scene">
  <option timestep="{DT}" gravity="0 0 -9.81" integrator="Euler" cone="pyramidal" noslip_iterations="20"/>
  <default><geom condim="4" solref="0.004 1" solimp="0.95 0.99 0.001"/></default>
  <worldbody>
    <geom name="table" type="plane" size="3 3 0.1" pos="0 0 0" friction="{MU_TABLE} 0.005 0.0001" rgba="0.3 0.3 0.3 1"/>
    {''.join(xml_tree)}
    <body name="mug" pos="{mug_xy[0]:.6f} {mug_xy[1]:.6f} 0.0" quat="{q_mug[0]:.6f} {q_mug[1]:.6f} {q_mug[2]:.6f} {q_mug[3]:.6f}">
      <freejoint name="mug_free"/>
      <geom name="mug_body" type="cylinder" pos="0 0 {MUG_H/2}" size="{MUG_R} {MUG_H/2}" contype="3" conaffinity="3" mass="{mug_mass*0.85:.5f}" friction="{MU_MUG} 0.005 0.0001" rgba="0.2 0.8 0.2 1"/>
      {hgeoms}
    </body>
    <body name="mocap" mocap="true" pos="0 0 0.5"/>
    <body name="hand" pos="0 0 0.5">
      <freejoint name="hand_free"/>
      <geom name="hand_g" type="sphere" size="0.01" mass="0.3" contype="0" conaffinity="0"/>
      <body name="padL" pos="{-PAD_S_OPEN:.5f} 0 0">
        <joint name="jL" type="slide" axis="1 0 0" range="-0.12 0.12" damping="5"/>
        <geom name="padL_g" type="box" size="0.005 0.012 0.020" contype="2" conaffinity="2" mass="0.02" friction="{MU_PAD} 0.005 0.0001" rgba="1 0.5 0 1"/>
      </body>
      <body name="padR" pos="{PAD_S_OPEN:.5f} 0 0">
        <joint name="jR" type="slide" axis="1 0 0" range="-0.12 0.12" damping="5"/>
        <geom name="padR_g" type="box" size="0.005 0.012 0.020" contype="2" conaffinity="2" mass="0.02" friction="{MU_PAD} 0.005 0.0001" rgba="1 0.5 0 1"/>
      </body>
    </body>
  </worldbody>
  <equality>
    <weld name="hand_weld" body1="hand" body2="mocap" solref="0.004 1" solimp="0.99 0.999 0.0001"/>
  </equality>
  <actuator>
    <position name="aL" joint="jL" kp="500" kv="20" forcerange="-6 6" ctrlrange="-0.12 0.12"/>
    <position name="aR" joint="jR" kp="500" kv="20" forcerange="-6 6" ctrlrange="-0.12 0.12"/>
  </actuator>
</mujoco>
"""
    return xml

def pad_target(g):
    """Half separation of the pads for a gripper command g (0 closed .. 0.11 open)."""
    a = np.clip(g / 0.11, 0.0, 1.0)
    return PAD_S_CLOSED + (PAD_S_OPEN - PAD_S_CLOSED) * a

def pad_ctrl(s):
    """Joint targets: pad L sits at -s and pad R at +s along the tool x axis; joints are zero when open."""
    return PAD_S_OPEN - s, s - PAD_S_OPEN

def interp_hand(t, th, H, Rm):
    """Hand position and rotation at time t (linear in position; rotation via nearest-frame SVD blend)."""
    i = int(np.searchsorted(th, t, side="right") - 1)
    i = min(max(i, 0), len(th) - 1)
    if i >= len(th) - 1:
        return H[-1], Rm[-1]
    a = (t - th[i]) / (th[i + 1] - th[i])
    p = (1 - a) * H[i] + a * H[i + 1]
    M = (1 - a) * Rm[i] + a * Rm[i + 1]
    U, _, Vt = np.linalg.svd(M)
    Rn = U @ Vt
    if np.linalg.det(Rn) < 0:
        U[:, -1] *= -1; Rn = U @ Vt
    return p, Rn

LAST_EXTRAS = []

def simulate(robot, mug_xy, mug_yaw, tree=TREE, mug_mass=MUG_MASS):
    t = np.asarray(robot["t"], float)
    H = np.asarray(robot["hand"], float)
    Rm = np.asarray(robot["hand_rot"], float)
    g = np.asarray(robot["gripper"], float)
    model = mujoco.MjModel.from_xml_string(build_model(mug_xy, mug_yaw, tree, mug_mass))
    data = mujoco.MjData(model)
    mug_id = model.body("mug").id
    hand_id = model.body("hand").id
    padL_id = model.body("padL").id
    padR_id = model.body("padR").id
    extras = []
    # Initial: mug on the table, hand at its first pose, pads open
    p0, R0 = interp_hand(t[0], t, H, Rm)
    data.mocap_pos[0] = p0 + R0 @ TOOL_TIP; data.mocap_quat[0] = np.array([1., 0, 0, 0])
    data.qpos[model.joint('hand_free').qposadr[0]:model.joint('hand_free').qposadr[0] + 3] = data.mocap_pos[0]
    data.qpos[model.joint('hand_free').qposadr[0] + 3:model.joint('hand_free').qposadr[0] + 7] = [1, 0, 0, 0]
    data.ctrl[0], data.ctrl[1] = pad_ctrl(pad_target(g[0]))
    mujoco.mj_forward(model, data)
    poses = []
    sim_t = 0.0
    for i in range(len(t)):
        while sim_t < t[i] - 1e-9:
            p, R = interp_hand(sim_t, t, H, Rm)
            gg = g[min(int(np.searchsorted(t, sim_t, side="right") - 1), len(g) - 1)]
            data.mocap_pos[0] = p + R @ TOOL_TIP
            data.mocap_quat[0] = np.array([1., 0, 0, 0])
            data.ctrl[0], data.ctrl[1] = pad_ctrl(pad_target(gg))
            mujoco.mj_step(model, data)
            sim_t += DT
        poses.append((data.xpos[mug_id].copy(), data.xmat[mug_id].reshape(3, 3).copy()))
        extras.append((data.xpos[padL_id].copy(), data.xpos[padR_id].copy(), data.xpos[hand_id].copy()))
    global LAST_EXTRAS
    LAST_EXTRAS = extras
    return poses


# ---------------- rendering for --render ----------------
ROBOT_DH = [  # UR5 standard DH: (d, a, alpha)
    (0.089159, 0.0, np.pi / 2), (0.0, -0.425, 0.0), (0.0, -0.39225, 0.0),
    (0.10915, 0.0, np.pi / 2), (0.09465, 0.0, -np.pi / 2), (0.0823, 0.0, 0.0)]

def arm_points(q):
    """Base-frame positions of the UR5 joints (for drawing the arm only)."""
    pts = [np.zeros(3)]
    T = np.eye(4)
    for (d, a, al), th in zip(ROBOT_DH, q):
        ct, st, ca, sa = np.cos(th), np.sin(th), np.cos(al), np.sin(al)
        A = np.array([[ct, -st * ca, st * sa, a * ct],
                      [st, ct * ca, -ct * sa, a * st],
                      [0, sa, ca, d], [0, 0, 0, 1.]])
        T = T @ A
        pts.append(T[:3, 3].copy())
    return np.array(pts)

def make_camera(kind):
    """(Rc, K, t) for the recorded camera, or a clearly different viewpoint."""
    if kind == "camera":
        return RC, KC, CAM_T
    C0 = -RC.T @ CAM_T
    target = np.array([-0.45, -0.2, 0.10])
    d0 = C0 - target
    ang = np.deg2rad(85.0)
    c, s_ = np.cos(ang), np.sin(ang)
    d1 = np.array([c * d0[0] - s_ * d0[1], s_ * d0[0] + c * d0[1], d0[2]])
    C1 = target + d1
    z = target - C1; z /= np.linalg.norm(z)
    x = np.cross(z, np.array([0, 0, 1.0])); x /= np.linalg.norm(x)
    y = np.cross(z, x)
    Rn = np.vstack([x, y, z])
    return Rn, KC, -Rn @ C1

def _proj_with(cam, X):
    Rc, K, t = cam
    Xc = X @ Rc.T + t
    uv = Xc @ K.T
    return uv[:, :2] / uv[:, 2:3], Xc[:, 2]

def _fill_hull(img, pts2d, color):
    hull = cv2.convexHull(np.round(pts2d * 16).astype(np.int32).reshape(-1, 1, 2))
    cv2.fillConvexPoly(img, hull, color, lineType=cv2.LINE_AA, shift=4)

def _draw_segment(img, a2, b2, color, thick):
    cv2.line(img, tuple(np.round(a2).astype(int)), tuple(np.round(b2).astype(int)), color, thick, cv2.LINE_AA)

def render_video(path, poses, extras, q_all, cam, background, tree_on, fps=10):
    import imageio
    w = imageio.get_writer(path, fps=fps, codec="libx264", pixelformat="yuv420p", macro_block_size=1)
    box = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float)
    box = box * np.array([0.005, 0.012, 0.020])
    for i in range(len(poses)):
        img = background.copy()
        pos, R = poses[i]
        # tree (only drawn for the novel view; the recorded view shows it in the background)
        if tree_on:
            b0, bs = TREE["board"]
            corners = np.array([[b0[0] + dx * bs, b0[1] + dy * bs, b0[2]] for dx in (-1, 1) for dy in (-1, 1)])
            hull2 = _proj_with(cam, corners)[0]
            _fill_hull(img, hull2, (120, 170, 200))
            for (a, b, rr) in TREE["branches"] + [((TREE["post_top"]), (TREE["board"][0]), 0.012)]:
                a = np.asarray(a, float); b = np.asarray(b, float)
                p2, dep = _proj_with(cam, np.vstack([a, b]))
                _draw_segment(img, p2[0], p2[1], (120, 170, 200), max(2, int(round(2 * rr * cam[1][0, 0] / max(0.3, dep.min())))))
        # mug: green silhouette with the model's shape
        P = _LOC @ R.T + pos
        uv, _ = _proj_with(cam, P)
        _fill_hull(img, uv, (70, 200, 90))
        # gripper pads and hand
        pL, pR, hand = extras[i]
        for pc in (pL, pR):
            cc = box + pc
            uv2, _ = _proj_with(cam, cc)
            _fill_hull(img, uv2, (0, 140, 255))
        # arm: polyline through the UR5 joints
        A = arm_points(q_all[i])
        A2, dep = _proj_with(cam, A)
        for j in range(len(A) - 1):
            _draw_segment(img, A2[j], A2[j + 1], (200, 200, 200), max(3, int(round(0.06 * cam[1][0, 0] / max(0.3, dep[j])))))
        w.append_data(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    w.close()

# ---------------- driver ----------------
def render_masks(poses):
    out = np.zeros((len(poses), H, W), bool)
    for i, (pos, R) in enumerate(poses):
        out[i] = mug_silhouette(pos, R)
    return out

def main(argv):
    if len(argv) < 3:
        print(__doc__); return 2
    inp, outd = argv[1], argv[2]
    render = "--render" in argv
    os.makedirs(outd, exist_ok=True)
    robot = dict(np.load(os.path.join(inp, "robot.npz")))
    mask0 = cv2.imread(os.path.join(inp, "mask_mug.png"), 0) > 127
    try:
        x0, y0, yaw0 = fit_start_pose(mask0)
        poses = simulate(robot, (x0, y0), yaw0)
        extras = list(LAST_EXTRAS)
        masks = render_masks(poses)
    except Exception as exc:  # never leave the output empty: keep the mug where it started
        print("simulation failed, writing the start mask for every frame:", exc, file=sys.stderr)
        n = len(np.asarray(robot["t"]))
        masks = np.repeat(mask0[None], n, 0)
        poses, extras = None, None
    np.savez_compressed(os.path.join(outd, "masks.npz"), mug=masks)
    print("wrote", os.path.join(outd, "masks.npz"), masks.shape, flush=True)
    if render and poses is not None:
        q_all = np.asarray(robot["joints"], float)
        first = cv2.imread(os.path.join(inp, "first.png"), cv2.IMREAD_COLOR)
        grow = cv2.dilate(mask0.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        bg = cv2.inpaint(first, grow.astype(np.uint8) * 255, 5, cv2.INPAINT_TELEA)
        render_video(os.path.join(outd, "camera.mp4"), poses, extras, q_all, make_camera("camera"), bg, tree_on=False)
        print("wrote camera.mp4", flush=True)
        gray = np.full((H, W, 3), (95, 95, 95), np.uint8)
        render_video(os.path.join(outd, "novel.mp4"), poses, extras, q_all, make_camera("novel"), gray, tree_on=True)
        print("wrote novel.mp4", flush=True)
    return 0

if __name__ == "__main__":
    sys.exit(main(sys.argv))
