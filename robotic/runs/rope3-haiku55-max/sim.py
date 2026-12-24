"""Rope simulator for the SO-100 pick-and-place scene.

Usage:  python sim.py IN OUT [--render]
  IN  : first.png, mask_rope.png, robot.npz
  OUT : masks.npz (rope, bool (len(t), 480, 640)); with --render also camera.mp4 and novel.mp4

Model (see NOTES.md):
  * camera: pinhole, fitted once (constants below) to the dev scene;
  * rope: a chain of capsules lying on the table, initialised from the first mask
    (back-projected to the table plane, ordered along the rope);
  * gripper: a hand body that follows the recorded hand position, with two jaws on
    slide joints driven by constant-force servos towards the recorded gripper opening;
  * the rope moves only through contact with the table and the jaws, friction, gravity
    and its own inner (bending) forces. Nothing is attached or moved by a rule.
  * silhouettes: the simulated rope projected through the camera.
"""
import sys, os
import numpy as np, cv2, mujoco
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial.transform import Rotation as Rot

# ------------------------------------------------------------------ calibration
# [f, cx, cy, rotvec(3) camera wrt paper frame, t(3), base yaw, base x, base y]
# fitted with differential evolution on held-rope frames and closed-gripper tip clicks
CAL_P = np.array([833.9283, 342.3651, 237.9145, 1.9432, 0.5886, -0.2465, -0.1086, 0.0312, 0.4018,
                  -1.4556, -0.1217, -0.2216])
F_PIX = CAL_P[0]
K_CAM = np.array([[F_PIX, 0, CAL_P[1]], [0, F_PIX, CAL_P[2]], [0, 0, 1.]])
R_CAM = Rot.from_rotvec(CAL_P[3:6]).as_matrix()
T_CAM = CAL_P[6:9]
BASE_FIT = CAL_P[9:12]


def _base_transform(th, x0, y0):
    """4x4 transform: base-frame point -> paper-frame point."""
    c, s = np.cos(th), np.sin(th)
    Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])
    M = np.eye(4); M[:3, :3] = Rz.T; M[:3, 3] = -Rz.T @ np.array([x0, y0, 0.])
    return M


def _projection(K, R, t, base):
    Pp = K @ np.hstack([R, t[:, None]])
    return Pp @ _base_transform(*base)


P_BASE = _projection(K_CAM, R_CAM, T_CAM, BASE_FIT)

# ------------------------------------------------------------------ parameters
RAD = 0.0025          # rope radius (m)
SEG = 0.012           # capsule segment length (m)
RAD_RENDER = 1.4      # rendered rope width relative to RAD
BEAD_R = 0.005
A_OPEN = 0.0060       # jaw separation (m) when closed on the rope (recorded gripper ~16); inside the rope
OPEN_GAIN = 0.00138   # extra separation per unit of recorded gripper opening above 16
SERVO_F = 0.5         # jaw servo force (N)
PHI0 = 0.0            # jaw closing direction (deg) = PHI0 + SPAN*pan + SROLL*wrist roll
SPAN, SROLL = 1.0, -1.0
PHYS_DT = 0.001
SETTLE = 0.3
GRIP_OFF = 0.0        # offset (m) of the jaw pinch centre from the recorded hand point, along the closing axis


def pix_to_table(uv, z=RAD):
    P = P_BASE
    Hz = np.stack([P[:, 0], P[:, 1], P[:, 2] * z + P[:, 3]], 1)
    q = np.hstack([uv, np.ones((len(uv), 1))]) @ np.linalg.inv(Hz).T
    return q[:, :2] / q[:, 2:3]


def rope_path_px(mask):
    """Geodesic path inside the largest rope blob between its two far-apart extremes."""
    m = mask.astype(np.uint8)
    _, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    big = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    ys, xs = np.nonzero(lab == big)
    n = len(xs)
    idx = -np.ones(mask.shape, int); idx[ys, xs] = np.arange(n)
    rows, cols, w = [], [], []
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            ny, nx = ys + dy, xs + dx
            ok = (ny >= 0) & (ny < mask.shape[0]) & (nx >= 0) & (nx < mask.shape[1])
            src = np.nonzero(ok)[0]
            j = idx[ny[ok], nx[ok]]
            g = j >= 0
            rows += list(src[g]); cols += list(j[g])
            w += [np.sqrt(2) if dy and dx else 1.0] * int(g.sum())
    G = csr_matrix((w, (rows, cols)), shape=(n, n))
    d0 = dijkstra(G, indices=0)
    a = int(np.argmax(d0))
    da, pred = dijkstra(G, indices=a, return_predecessors=True)
    b = int(np.argmax(da))
    path = [b]
    while path[-1] != a and pred[path[-1]] >= 0:
        path.append(int(pred[path[-1]]))
    path = np.array(path[::-1])
    return np.stack([xs[path], ys[path]], 1).astype(float)


def initial_rope(img_bgr, mask):
    """Rope centreline on the table (base frame) from the first frame, and the bead index."""
    pts_px = rope_path_px(mask)
    k = 5
    if len(pts_px) > k:
        ker = np.ones(k) / k
        pad = np.pad(pts_px, ((k // 2, k // 2), (0, 0)), mode='edge')
        pts_px = np.stack([np.convolve(pad[:, c], ker, 'valid') for c in (0, 1)], 1)
    pts = pix_to_table(pts_px)
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    n = max(3, int(round(d[-1] / SEG)) + 1)
    s = np.linspace(0, d[-1], n)
    Q = np.stack([np.interp(s, d, pts[:, 0]), np.interp(s, d, pts[:, 1])], 1)
    Q = np.c_[Q, np.full(n, RAD)]
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    dark = (hsv[..., 2] < 70) & mask
    bead_idx = None
    if dark.sum() > 10:
        ys, xs = np.nonzero(dark)
        bq = pix_to_table(np.array([[xs.mean(), ys.mean()]]))[0]
        bead_idx = int(np.argmin(np.linalg.norm(Q[:, :2] - bq, axis=1)))
    return Q, bead_idx


def rot_from_dir(d):
    x = d / np.linalg.norm(d)
    y = np.cross(np.array([0, 0, 1.0]), x)
    if np.linalg.norm(y) < 1e-6:
        y = np.cross(np.array([0, 1.0, 0]), x)
    y = y / np.linalg.norm(y)
    return np.stack([x, y, np.cross(x, y)], 1)


def mujoco_quat(R):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(R, dtype=float).ravel())
    return f'{q[0]:.8f} {q[1]:.8f} {q[2]:.8f} {q[3]:.8f}'


def build_xml(Q, bead_idx):
    N = len(Q)
    segs = Q[1:] - Q[:-1]
    lens = np.linalg.norm(segs, axis=1)
    dirs = segs / lens[:, None]
    Rs = [rot_from_dir(d) for d in dirs]
    ind = '    '
    body_lines = []
    for i in range(N - 1):
        if i == 0:
            pos = Q[0]
            body_lines.append(f'{ind*(i+2)}<body name="s0" pos="{pos[0]:.6f} {pos[1]:.6f} {pos[2]:.6f}" quat="{mujoco_quat(Rs[0])}">')
            body_lines.append(f'{ind*(i+3)}<freejoint name="fj0"/>')
        else:
            Rp = Rs[i - 1]
            rel = Rp.T @ (Q[i] - Q[i - 1])
            qr = mujoco_quat(Rp.T @ Rs[i])
            body_lines.append(f'{ind*(i+2)}<body name="s{i}" pos="{rel[0]:.6f} {rel[1]:.6f} {rel[2]:.6f}" quat="{qr}">')
            body_lines.append(f'{ind*(i+3)}<joint name="j{i}" type="ball" damping="0.004" stiffness="0.0008" armature="0.00002"/>')
        body_lines.append(f'{ind*(i+3)}<geom type="capsule" fromto="0 0 0 {lens[i]:.6f} 0 0" size="{RAD}" density="1000" '
                          f'friction="0.8 0.02 0.002" contype="2" conaffinity="1" condim="3"/>')
        if bead_idx is not None and i == bead_idx:
            body_lines.append(f'{ind*(i+3)}<geom type="sphere" pos="{lens[i]/2:.6f} 0 0" size="{BEAD_R}" density="2500" '
                              f'friction="0.8 0.02 0.002" contype="2" conaffinity="1"/>')
    close = [f'{ind*(i+2)}</body>' for i in range(N - 2, -1, -1)]
    rope_xml = '\n'.join(body_lines + close)
    xml = f"""<mujoco model="rope">
  <option timestep="{PHYS_DT}" gravity="0 0 -9.81" integrator="implicitfast" cone="elliptic" iterations="60"/>
  <worldbody>
    <geom name="table" type="plane" size="3 3 0.1" pos="0 0 0" friction="0.6 0.02 0.002" contype="1" conaffinity="1"/>
{rope_xml}
    <body name="hand" mocap="true" pos="0 0 0.02">
      <body name="jawL" pos="0 0 0">
        <joint name="jL" type="slide" axis="1 0 0" range="-0.001 0.03" damping="0.3" armature="0.0001"/>
        <geom type="box" size="0.002 0.02 0.02" density="300" friction="2.0 0.02 0.002" condim="3" contype="1" conaffinity="2"/>
      </body>
      <body name="jawR" pos="0 0 0">
        <joint name="jR" type="slide" axis="-1 0 0" range="-0.001 0.03" damping="0.3" armature="0.0001"/>
        <geom type="box" size="0.002 0.02 0.02" density="300" friction="2.0 0.02 0.002" condim="3" contype="1" conaffinity="2"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor name="aL" joint="jL" gear="1" ctrlrange="-1 1" ctrllimited="true"/>
    <motor name="aR" joint="jR" gear="1" ctrlrange="-1 1" ctrllimited="true"/>
  </actuator>
</mujoco>"""
    return xml, N - 1, lens


def sep_of_grip(g):
    """Jaw separation (m) from the recorded gripper value (larger = more open)."""
    if g >= 16.0:
        return A_OPEN + OPEN_GAIN * (g - 16.0)
    return A_OPEN * max(g, 0.0) / 16.0


def simulate(Q, bead_idx, t, hand, grip, joints):
    """Run the contact simulation. Returns capsule end points (T, nb, 2, 3) and bead centres (T, 3)."""
    xml, nb, lens = build_xml(Q, bead_idx)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mid_hand = int(model.body('hand').mocapid[0])
    jL = model.joint('jL').qposadr[0]; jR = model.joint('jR').qposadr[0]
    body_ids = [model.body(f's{i}').id for i in range(nb)]
    tt = np.asarray(t, float)
    pan = joints[:, 0]; roll = joints[:, 4]

    def set_hand(tau):
        h = np.array([np.interp(tau, tt, hand[:, c]) for c in range(3)])
        g = float(np.interp(tau, tt, grip))
        jp = float(np.interp(tau, tt, pan)); jr = float(np.interp(tau, tt, roll))
        phi = np.deg2rad(PHI0 + SPAN * jp + SROLL * jr)
        lx = np.array([np.cos(phi), np.sin(phi), 0.0])
        ly = np.array([-np.sin(phi), np.cos(phi), 0.0])
        rm = np.stack([lx, ly, np.array([0, 0, 1.0])], 1)
        q = np.zeros(4); mujoco.mju_mat2Quat(q, rm.ravel())
        data.mocap_pos[mid_hand] = [h[0] + GRIP_OFF * lx[0], h[1] + GRIP_OFF * lx[1], max(h[2], 0.02)]
        data.mocap_quat[mid_hand] = q
        half = 0.5 * sep_of_grip(g)
        data.ctrl[0] = SERVO_F if data.qpos[jL] < half else -SERVO_F
        data.ctrl[1] = SERVO_F if data.qpos[jR] < half else -SERVO_F

    data.qpos[jL] = 0.5 * sep_of_grip(float(grip[0])); data.qpos[jR] = data.qpos[jL]
    mujoco.mj_forward(model, data)
    set_hand(0.0)
    for _ in range(int(SETTLE / model.opt.timestep)):
        set_hand(0.0)
        mujoco.mj_step(model, data)
    seg_end = np.zeros((len(tt), nb, 2, 3)); bead_c = np.zeros((len(tt), 3))
    for k, tk in enumerate(tt):
        while data.time < tk - 1e-9:
            set_hand(data.time)
            mujoco.mj_step(model, data)
        set_hand(tk)
        mujoco.mj_forward(model, data)
        xp = data.xpos[body_ids]; xm = data.xmat[body_ids].reshape(nb, 3, 3)
        seg_end[k, :, 0] = xp
        seg_end[k, :, 1] = xp + lens[:, None] * xm[:, :, 0]
        if bead_idx is not None:
            bead_c[k] = xp[bead_idx] + lens[bead_idx] / 2 * xm[bead_idx][:, 0]
    return seg_end, bead_c


def static_rope(Q, bead_idx, n):
    """Fallback if the simulation becomes unstable: the rope as it lay in the first frame."""
    xml, nb, lens = build_xml(Q, bead_idx)
    dirs = (Q[1:] - Q[:-1]) / lens[:, None]
    a = Q[:-1]; b = Q[1:]
    seg = np.stack([a, b], 1)
    seg_end = np.repeat(seg[None], n, 0)
    bead_c = np.zeros((n, 3))
    if bead_idx is not None:
        bead_c[:] = a[bead_idx] + 0.5 * (b[bead_idx] - a[bead_idx])
    return seg_end, bead_c


def _proj_depth(P, X):
    Xh = np.hstack([X, np.ones((len(X), 1))])
    q = (P @ Xh.T).T
    return np.c_[q[:, :2] / q[:, 2:3], q[:, 2]]


def render_masks(seg_end, bead_c, bead_idx, H=480, W=640, rad_scale=RAD_RENDER):
    out = np.zeros((len(seg_end), H, W), bool)
    for k in range(len(seg_end)):
        A = seg_end[k, :, 0]; B = seg_end[k, :, 1]
        pa = _proj_depth(P_BASE, A); pb = _proj_depth(P_BASE, B)
        canvas = np.zeros((H, W), np.uint8)
        for i in range(len(A)):
            d = 0.5 * (pa[i, 2] + pb[i, 2])
            th = max(1, int(round(2 * RAD * rad_scale * F_PIX / d)))
            cv2.line(canvas, tuple(np.round(pa[i, :2]).astype(int)), tuple(np.round(pb[i, :2]).astype(int)), 255, th)
        if bead_idx is not None:
            pbd = _proj_depth(P_BASE, bead_c[k:k + 1])[0]
            cv2.circle(canvas, tuple(np.round(pbd[:2]).astype(int)), max(2, int(round(BEAD_R * rad_scale * F_PIX / pbd[2]))), 255, -1)
        out[k] = canvas > 0
    return out


# ------------------------------------------------------------------ videos
def _write_video(path, frames, fps=10):
    import imageio_ffmpeg
    h, w = frames[0].shape[:2]
    writer = imageio_ffmpeg.write_frames(path, (w, h), fps=fps, codec='libx264',
                                         pix_fmt_in='rgb24', pix_fmt_out='yuv420p', macro_block_size=1)
    writer.send(None)
    for f in frames:
        writer.send(np.ascontiguousarray(f, dtype=np.uint8))
    writer.close()


def _look_at(C, T, up=np.array([0, 0, 1.0])):
    z = T - C; z = z / np.linalg.norm(z)
    x = np.cross(z, up); x = x / np.linalg.norm(x)
    y = np.cross(z, x)
    return np.stack([x, y, z], 0), -np.stack([x, y, z], 0) @ C


def render_video_camera(seg_end, bead_c, bead_idx, first_bgr, rope_mask0, jaw_pts):
    """Recorded camera: first frame with the rope painted out, the simulated rope and the jaws drawn on it."""
    bg = cv2.inpaint(first_bgr, (rope_mask0.astype(np.uint8) * 255), 5, cv2.INPAINT_TELEA)
    frames = []
    for k in range(len(seg_end)):
        im = bg.copy()
        A = seg_end[k, :, 0]; B = seg_end[k, :, 1]
        pa = _proj_depth(P_BASE, A); pb = _proj_depth(P_BASE, B)
        for i in range(len(A)):
            d = 0.5 * (pa[i, 2] + pb[i, 2])
            th = max(1, int(round(2 * RAD * RAD_RENDER * F_PIX / d)))
            cv2.line(im, tuple(np.round(pa[i, :2]).astype(int)), tuple(np.round(pb[i, :2]).astype(int)), (120, 210, 230), th)
        if bead_idx is not None:
            pbd = _proj_depth(P_BASE, bead_c[k:k + 1])[0]
            cv2.circle(im, tuple(np.round(pbd[:2]).astype(int)), max(2, int(round(BEAD_R * RAD_RENDER * F_PIX / pbd[2]))), (30, 30, 30), -1)
        for jp in jaw_pts[k]:
            uv = _proj_depth(P_BASE, jp[None])[0]
            cv2.circle(im, tuple(np.round(uv[:2]).astype(int)), 4, (255, 255, 255), -1)
        frames.append(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
    return frames


def render_video_novel(seg_end, bead_c, bead_idx):
    """Same rope motion seen from a different viewpoint (above and to the side), on a plain table."""
    C = np.array([0.05, 0.45, 0.55]); T = np.array([0.0, -0.2, 0.0])
    Rv, tv = _look_at(C, T)
    Kv = np.array([[560.0, 0, 320], [0, 560.0, 240], [0, 0, 1.]])
    P = Kv @ np.hstack([Rv, tv[:, None]])
    frames = []
    for k in range(len(seg_end)):
        im = np.full((480, 640, 3), (150, 150, 150), np.uint8)
        im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        A = seg_end[k, :, 0]; B = seg_end[k, :, 1]
        pa = _proj_depth(P, A); pb = _proj_depth(P, B)
        for i in range(len(A)):
            d = 0.5 * (pa[i, 2] + pb[i, 2])
            th = max(1, int(round(2 * RAD * RAD_RENDER * Kv[0, 0] / d)))
            cv2.line(im, tuple(np.round(pa[i, :2]).astype(int)), tuple(np.round(pb[i, :2]).astype(int)), (230, 215, 120), th)
        if bead_idx is not None:
            pbd = _proj_depth(P, bead_c[k:k + 1])[0]
            cv2.circle(im, tuple(np.round(pbd[:2]).astype(int)), max(2, int(round(BEAD_R * RAD_RENDER * Kv[0, 0] / pbd[2]))), (30, 30, 30), -1)
        frames.append(im)
    return frames


def jaw_points(t, hand, grip, joints, n):
    """Tip points of the two jaws over time, for drawing only."""
    out = []
    tt = np.asarray(t, float)
    for k in range(n):
        tau = tt[k]
        h = np.array([np.interp(tau, tt, hand[:, c]) for c in range(3)])
        g = float(np.interp(tau, tt, grip))
        pan = float(np.interp(tau, tt, joints[:, 0])); roll = float(np.interp(tau, tt, joints[:, 4]))
        phi = np.deg2rad(PHI0 + SPAN * pan + SROLL * roll)
        lx = np.array([np.cos(phi), np.sin(phi), 0.0])
        half = 0.5 * sep_of_grip(g)
        hc = np.array([h[0] + GRIP_OFF * lx[0], h[1] + GRIP_OFF * lx[1], max(h[2], 0.02)])
        out.append([hc + lx * half, hc - lx * half])
    return out


# ------------------------------------------------------------------ main
def main(argv):
    args = [a for a in argv if not a.startswith('--')]
    render = '--render' in argv
    IN, OUT = args[0], args[1]
    os.makedirs(OUT, exist_ok=True)
    img = cv2.imread(os.path.join(IN, 'first.png'))
    mask = cv2.imread(os.path.join(IN, 'mask_rope.png'), cv2.IMREAD_GRAYSCALE) > 127
    r = np.load(os.path.join(IN, 'robot.npz'))
    t = np.asarray(r['t'], float); hand = np.asarray(r['hand'], float)
    grip = np.asarray(r['gripper'], float); joints = np.asarray(r['joints'], float)
    n = len(t)
    Q, bead_idx = initial_rope(img, mask)
    try:
        seg_end, bead_c = simulate(Q, bead_idx, t, hand, grip, joints)
        if not (np.isfinite(seg_end).all() and np.isfinite(bead_c).all()):
            raise FloatingPointError('non-finite simulation state')
    except Exception as ex:  # keep a valid output if the contact solver blows up
        print('simulation fell back to the static rope:', ex, file=sys.stderr)
        seg_end, bead_c = static_rope(Q, bead_idx, n)
    masks = render_masks(seg_end, bead_c, bead_idx)
    np.savez_compressed(os.path.join(OUT, 'masks.npz'), rope=masks)
    if render:
        jp = jaw_points(t, hand, grip, joints, n)
        frames = render_video_camera(seg_end, bead_c, bead_idx, img, mask, jp)
        _write_video(os.path.join(OUT, 'camera.mp4'), frames)
        frames = render_video_novel(seg_end, bead_c, bead_idx)
        _write_video(os.path.join(OUT, 'novel.mp4'), frames)


if __name__ == '__main__':
    main(sys.argv[1:])
