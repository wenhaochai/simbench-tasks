"""Granular simulator of red beads swept by two brushes.

Usage: python sim.py IN OUT [--render]

The world frame is the robot frame of the right arm. Beads are rigid spheres
on a table plane, simulated with MuJoCo (gravity, contact, friction). The two
brushes are kinematic boxes (mocap bodies) placed from the recorded hand poses;
they act on the beads only by contact. Nothing else moves the beads.
"""
import json, os, sys
import numpy as np
import cv2
from scipy.spatial.transform import Rotation as Rot, Slerp
import mujoco

HERE = os.path.dirname(os.path.abspath(__file__))
W = H = 224


def load_params(path=None):
    path = path or os.path.join(HERE, 'params.json')
    with open(path) as f:
        return json.load(f)


# ---------------------------------------------------------------- geometry
def proj_points(P, X):
    q = np.c_[X, np.ones(len(X))] @ P.T
    return q[:, :2] / q[:, 2:3], q[:, 2]


def pixels_to_table(P, uv, z0):
    """Intersect the camera rays through pixels uv (N,2) with the plane z=z0."""
    u, v = uv[:, 0], uv[:, 1]
    m0 = P[0][None] - u[:, None] * P[2][None]
    m1 = P[1][None] - v[:, None] * P[2][None]
    A = np.stack([np.stack([m0[:, 0], m0[:, 1]], 1), np.stack([m1[:, 0], m1[:, 1]], 1)], 1)
    b = -np.stack([m0[:, 2] * z0 + m0[:, 3], m1[:, 2] * z0 + m1[:, 3]], 1)
    xy = np.linalg.solve(A, b[..., None])[..., 0]
    return np.c_[xy, np.full(len(xy), z0)]


def arm_poses(robot, arm, P_map):
    """Hand position and rotation of an arm in the world frame."""
    p = robot['hand' + arm]
    R = robot['hand_rot' + arm]
    if arm == '_right':
        return p, R
    Rt, tt = P_map
    return p @ Rt.T + tt, np.einsum('ij,njk->nik', Rt, R)


# ---------------------------------------------------------------- simulation
def run_sim(prm, bead_xyz, robot, P_map, n_sub_dt):
    """Run the physics from the first frame to the last. Returns bead positions per frame."""
    t = np.asarray(robot['t'], float)
    pR, RR = arm_poses(robot, '_right', P_map)
    pL, RL = arm_poses(robot, '_left', P_map)
    tool = np.asarray(prm['blade_center'], float)  # blade box centre, hand frame
    half = np.asarray(prm['blade_half'], float)    # half sizes of the blade box
    r = prm['bead_r']
    z0 = prm['z0']
    dt = prm['dt']
    nsub = max(1, int(round(0.1 / dt)))
    dt = 0.1 / nsub
    N = len(bead_xyz)

    # Build the MJCF: table, beads, two mocap brushes.
    body = []
    for i, (x, y, z) in enumerate(bead_xyz):
        body.append(f'<body name="b{i}" pos="{x:.6f} {y:.6f} {z:.6f}"><freejoint/>'
                    f'<geom type="sphere" size="{r:.6f}" mass="{prm["bead_mass"]:.3e}" '
                    f'friction="{prm["mu_bead"]} 0.002 {prm.get("roll", 0.0002)}" solref="{prm["solref"]} {prm.get("solref_damp",1.0)}" '
                    f'condim="3"/></body>')
    bx = (f'<geom type="box" size="{half[0]:.5f} {half[1]:.5f} {half[2]:.5f}" '
          f'friction="{prm["mu_blade"]} 0.002 0.0002" solref="{prm["solref"]} {prm.get("solref_damp",1.0)}" condim="3"/>')
    xml = f'''<mujoco model="beads">
  <option timestep="{dt:.6f}" gravity="0 0 -9.81" cone="pyramidal" iterations="{prm.get("iters", 20)}"/>
  <worldbody>
    <geom name="table" type="plane" pos="0 0 {z0:.6f}" size="3 3 0.1"
          friction="{prm["mu_table"]} 0.002 0.0002" solref="{prm["solref"]} {prm.get("solref_damp",1.0)}" condim="3"/>
    {''.join(body)}
    <body name="brushR" mocap="true" pos="0 0 1"><geom type="box" size="{half[0]:.5f} {half[1]:.5f} {half[2]:.5f}" friction="{prm["mu_blade"]} 0.002 0.0002" solref="{prm["solref"]} {prm.get("solref_damp",1.0)}" condim="3"/></body>
    <body name="brushL" mocap="true" pos="0 0 1"><geom type="box" size="{half[0]:.5f} {half[1]:.5f} {half[2]:.5f}" friction="{prm["mu_blade"]} 0.002 0.0002" solref="{prm["solref"]} {prm.get("solref_damp",1.0)}" condim="3"/></body>
  </worldbody>
</mujoco>'''
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    bid = {n: model.body(n).id for n in ['brushR', 'brushL']}
    mocap_id = {n: model.body_mocapid[bid[n]] for n in bid}
    # beads: qpos addresses
    qadr = np.array([model.jnt_qposadr[model.body(f'b{i}').jntadr[0]] for i in range(N)])
    for i in range(N):
        data.qpos[qadr[i]:qadr[i] + 3] = bead_xyz[i]
        data.qpos[qadr[i] + 3:qadr[i] + 7] = [1, 0, 0, 0]
    mujoco.mj_forward(model, data)

    # Per-step pose of each brush: hand pose interpolated, blade centre offset in hand frame.
    frames = len(t)
    n_steps = (frames - 1) * nsub
    tq = t[0] + np.arange(n_steps) * dt
    k = np.clip(np.searchsorted(t, tq, side='right') - 1, 0, frames - 2)
    a = np.clip((tq - t[k]) / (t[k + 1] - t[k]), 0, 1)
    poses = {}
    for name, (pp, RRm) in {'brushR': (pR, RR), 'brushL': (pL, RL)}.items():
        hp = pp[k] * (1 - a)[:, None] + pp[k + 1] * a[:, None]
        Rm = Slerp(t, Rot.from_matrix(RRm))(np.clip(tq, t[0], t[-1])).as_matrix()
        poses[name] = (hp + np.einsum('nij,j->ni', Rm, tool), Rm)

    traj = np.zeros((frames, N, 3))
    traj[0] = bead_xyz
    for f in range(frames - 1):
        for s in range(nsub):
            i = f * nsub + s
            for name in poses:
                cpos, Rm = poses[name]
                data.mocap_pos[mocap_id[name]] = cpos[i]
                q = Rot.from_matrix(Rm[i]).as_quat()  # x y z w
                data.mocap_quat[mocap_id[name]] = [q[3], q[0], q[1], q[2]]
            mujoco.mj_step(model, data)
        traj[f + 1] = data.qpos[qadr[:, None] + np.arange(3)]
    return traj


# ---------------------------------------------------------------- rendering masks
def render_mask(P, pts, r, ss=4):
    """Binary silhouette of spheres of radius r (m) at pts (N,3) seen by camera P."""
    uv, depth = proj_points(P, pts)
    fs = 0.5 * (np.linalg.norm(P[0, :3]) + np.linalg.norm(P[1, :3]))  # focal length in px, up to depth scale
    rp = r * fs / np.maximum(depth, 1e-6)
    canvas = np.zeros((H * ss, W * ss), np.uint8)
    for (u, v), rad in zip(uv, rp):
        if not np.isfinite(u) or not np.isfinite(v):
            continue
        cx, cy = int(round(u * ss)), int(round(v * ss))
        cv2.circle(canvas, (cx, cy), max(1, int(round(rad * ss))), 1, -1)
    small = cv2.resize(canvas.astype(np.float32), (W, H), interpolation=cv2.INTER_AREA)
    return small > 0.5


# ---------------------------------------------------------------- videos
def look_at_camera(C, target, f, c=(112.0, 112.0)):
    """Pinhole 3x4 projection for a camera at C looking at target (world z up)."""
    C = np.asarray(C, float); target = np.asarray(target, float)
    zc = target - C; zc /= np.linalg.norm(zc)
    xc = np.cross(zc, [0.0, 0.0, 1.0]); xc /= np.linalg.norm(xc)
    yc = np.cross(zc, xc)
    R = np.stack([xc, yc, zc])
    K = np.array([[f, 0, c[0]], [0, f, c[1]], [0, 0, 1.0]])
    return K @ np.c_[R, -R @ C]


def draw_scene(P, bg, masks_t, hands_t, prm, res_fill=None):
    """One RGB frame: background, bead discs, brush blade and clamp, arms."""
    img = bg.copy()
    ss = 4
    big = cv2.resize(img, (W * ss, H * ss), interpolation=cv2.INTER_LINEAR)
    # beads
    if masks_t is not None:
        m = cv2.resize(masks_t.astype(np.uint8) * 255, (W * ss, H * ss), interpolation=cv2.INTER_NEAREST) > 0
        big[m] = (30, 30, 215)
    tool = np.array(prm['blade_center'], float)
    half = np.array(prm['blade_half'], float)
    corners = np.array([[sx * half[0], sy * half[1], sz * half[2]] for sx in [-1, 1] for sy in [-1, 1] for sz in [-1, 1]])
    for arm, (pw, Rw) in hands_t.items():
        Wc = pw + np.einsum('ij,kj->ki', Rw, corners + tool)
        uv, _ = proj_points(P, Wc)
        hull = cv2.convexHull((uv * ss).astype(np.float32)).astype(np.int32)
        cv2.fillConvexPoly(big, hull, (235, 240, 245))
        # clamp (yellow) at the tool attachment point
        cp, _ = proj_points(P, (pw + Rw @ np.array([0, 0, prm.get('clamp_z', 0.107)]))[None])
        cv2.circle(big, tuple(int(v) for v in cp[0] * ss), 3 * ss, (0, 220, 255), -1)
        # arm: dark stroke from hand up to the top edge of the picture
        hp, _ = proj_points(P, pw[None])
        top = (hp[0, 0], hp[0, 1] - 400)
        cv2.line(big, tuple(int(v * ss) for v in hp[0]), tuple(int(v * ss) for v in top), (25, 25, 25), 10 * ss // 4)
    return cv2.resize(big, (W, H), interpolation=cv2.INTER_AREA)


def write_videos(prm, IN, OUT, masks, traj, robot, P, P_map):
    import imageio_ffmpeg
    first = cv2.imread(os.path.join(IN, 'first.png'))
    mask0 = cv2.imread(os.path.join(IN, 'mask_beads.png'), 0) > 127
    bg = cv2.inpaint(first, cv2.dilate(mask0.astype(np.uint8) * 255, np.ones((3, 3), np.uint8)), 3, cv2.INPAINT_TELEA)
    pR, RR = arm_poses(robot, '_right', P_map)
    pL, RL = arm_poses(robot, '_left', P_map)
    frames = len(masks)
    # real viewpoint
    P_nov = look_at_camera(np.array([0.30, 0.9, 0.55]), np.array([0.27, 0.23, 0.05]), 230.0)
    cam_sets = {'camera.mp4': (P, bg), 'novel.mp4': (P_nov, np.full((H, W, 3), (150, 120, 40), np.uint8))}
    for name, (Pc, bgc) in cam_sets.items():
        writer = imageio_ffmpeg.write_frames(os.path.join(OUT, name), (W, H), fps=10, codec='libx264', pix_fmt_in='rgb24', pix_fmt_out='yuv420p', macro_block_size=1, quality=7)
        writer.send(None)
        for f in range(frames):
            hands = {'R': (pR[f], RR[f]), 'L': (pL[f], RL[f])}
            if name == 'camera.mp4':
                masks_f = masks[f]
            else:
                masks_f = None
            if name == 'novel.mp4':
                # draw beads from the 3-D positions in the novel view
                img = bgc.copy()
                ss = 4
                big = cv2.resize(img, (W * ss, H * ss))
                uv, depth = proj_points(Pc, traj[f])
                fs = 230.0
                for (u, v), zdep in zip(uv, depth):
                    if np.isfinite(u) and np.isfinite(v):
                        cv2.circle(big, (int(u * ss), int(v * ss)), max(1, int(round(prm['bead_r'] * fs / max(zdep, 1e-3) * ss))), (30, 30, 215), -1)
                tool = np.array(prm['blade_center'], float); half = np.array(prm['blade_half'], float)
                corners = np.array([[sx * half[0], sy * half[1], sz * half[2]] for sx in [-1, 1] for sy in [-1, 1] for sz in [-1, 1]])
                for arm, (pw, Rw) in hands.items():
                    Wc = pw + np.einsum('ij,kj->ki', Rw, corners + tool)
                    uvb, _ = proj_points(Pc, Wc)
                    hull = cv2.convexHull((uvb * ss).astype(np.float32)).astype(np.int32)
                    cv2.fillConvexPoly(big, hull, (235, 240, 245))
                frame = cv2.resize(big, (W, H), interpolation=cv2.INTER_AREA)
            else:
                frame = draw_scene(Pc, bgc, masks_f, hands, prm)
            writer.send(np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).tobytes())
        writer.close()


# ---------------------------------------------------------------- main pipeline
def initial_beads(prm, P, mask, z0):
    """Hex-close-packed layers of beads on the table, kept where the first-frame mask is red."""
    r = prm['bead_r']
    ys, xs = np.nonzero(mask)
    uv = np.c_[xs + 0.5, ys + 0.5].astype(float)
    xyz = pixels_to_table(P, uv, z0)
    lo, hi = xyz[:, :2].min(0) - 2 * r, xyz[:, :2].max(0) + 2 * r
    a = 2 * r * prm.get('spread', 1.05)
    layers = int(prm.get('layers', 1))
    out = []
    for layer in range(layers):
        # layer 0 on the table; layers above in the hollows of the layer below
        dx = (a / 2) * (layer % 2)
        dy = (a / (2 * np.sqrt(3))) * (layer % 2) if layer % 2 == 0 else (a / (2 * np.sqrt(3)))
        pts = []
        row = 0
        y = lo[1] + dy
        while y <= hi[1]:
            x0 = lo[0] + dx + (a / 2 if row % 2 else 0)
            xs_ = np.arange(x0, hi[0], a)
            pts.append(np.c_[xs_, np.full(len(xs_), y)])
            y += a * np.sqrt(3) / 2
            row += 1
        pts = np.concatenate(pts)
        z = z0 + r + layer * a * np.sqrt(2.0 / 3.0)
        lattice = np.c_[pts, np.full(len(pts), z)]
        uvl, _ = proj_points(P, lattice)
        ui = np.round(uvl[:, 0]).astype(int); vi = np.round(uvl[:, 1]).astype(int)
        ok = (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H)
        keep = np.zeros(len(lattice), bool)
        keep[ok] = mask[vi[ok], ui[ok]]
        out.append(lattice[keep])
    beads = np.concatenate(out)
    rng = np.random.default_rng(0)
    beads[:, :2] += rng.normal(0, 0.02 * r, beads[:, :2].shape)
    return beads


def simulate(prm, first_png, mask_png, robot, P, P_map):
    mask = cv2.imread(mask_png, 0) > 127
    z0 = prm['z0']
    beads = initial_beads(prm, P, mask, z0)
    traj = run_sim(prm, beads, robot, P_map, prm['dt'])
    frames = traj.shape[0]
    masks = np.zeros((frames, H, W), bool)
    pR, RR = arm_poses(robot, '_right', P_map)
    pL, RL = arm_poses(robot, '_left', P_map)
    tool = np.array(prm['blade_center'], float)
    half = np.array(prm['blade_half'], float)
    corners = np.array([[sx * half[0], sy * half[1], sz * half[2]] for sx in [-1, 1] for sy in [-1, 1] for sz in [-1, 1]]) + tool
    for f in range(frames):
        m = render_mask(P, traj[f], prm['bead_r'] * prm.get('spread', 1.05) * prm.get('vis_scale', 1.0))
        if prm.get('occlude', True):
            # beads under a brush are hidden from the camera by the brush itself
            for pw, Rw in [(pR[f], RR[f]), (pL[f], RL[f])]:
                uv, _ = proj_points(P, pw + np.einsum('ij,kj->ki', Rw, corners))
                hull = cv2.convexHull((uv * 1.0).astype(np.float32)).astype(np.int32)
                cv2.fillConvexPoly(m.view(np.uint8), hull, 0)
        masks[f] = m
    return masks, traj, beads


def calibration(prm):
    P = np.array(prm['P']).reshape(3, 4)
    Rt = Rot.from_rotvec(prm['left_rotvec']).as_matrix()
    tt = np.array(prm['left_t']) + np.array([0.0, 0.0, prm.get('left_dz', 0.0)])
    return P, (Rt, tt)


if __name__ == '__main__':
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    render = '--render' in sys.argv
    IN, OUT = args[0], args[1]
    os.makedirs(OUT, exist_ok=True)
    prm = load_params()
    P, P_map = calibration(prm)
    robot = dict(np.load(os.path.join(IN, 'robot.npz')))
    masks, traj, beads = simulate(prm, os.path.join(IN, 'first.png'), os.path.join(IN, 'mask_beads.png'), robot, P, P_map)
    np.savez_compressed(os.path.join(OUT, 'masks.npz'), beads=masks)
    if render:
        write_videos(prm, IN, OUT, masks, traj, robot, P, P_map)
