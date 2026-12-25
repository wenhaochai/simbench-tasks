"""Block-pushing simulator: T-shaped block on a table, pushed by a stick tip.

usage: python sim.py IN OUT [--render]
"""
import os, sys
import numpy as np
import cv2
import mujoco
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation as Rot

# ---- fitted constants (see NOTES.md) ----
CAM = np.array([2.75729249e+02, 1.77883499e+00, 1.84139982e+00, -6.83476342e-01,
                9.83618397e-02, -3.63026383e-01, 1.20385186e+00])
DIMS = np.array([0.15414003, 0.03327839, 0.11621976, 0.04458232])  # bar len, bar width, stem len, height
PHYS = np.array([1.0, 0.2, 0.013, 0.03])    # mu_table, mu_stick, stick radius, mass

H, W = 240, 320


def camera_matrix(p):
    f, rx, ry, rz, tx, ty, tz = p
    K = np.array([[f, 0, 160.], [0, f, 120.], [0, 0, 1.]])
    R = Rot.from_rotvec([rx, ry, rz]).as_matrix()
    return K @ np.hstack([R, np.array([tx, ty, tz])[:, None]])


P_CAM = camera_matrix(CAM)


def proj(X, P=None):
    P = P_CAM if P is None else P
    Xh = np.hstack([X, np.ones((len(X), 1))])
    q = (P @ Xh.T).T
    return q[:, :2] / q[:, 2:3]


def boxes_of(dims):
    a, b, c, h = dims
    ycm = (a * b - c * c) / (2 * (a + c))  # centroid offset of the T
    bar = ((0, b / 2 - ycm), (a / 2, b / 2))
    stem = ((0, -c / 2 - ycm), (b / 2, c / 2))
    return [bar, stem], h


def corners(dims, pose):
    x, y, th = pose
    B, h = boxes_of(dims)
    cs, sn = np.cos(th), np.sin(th)
    out = []
    for (cx, cy), (hx, hy) in B:
        pts = []
        for sx in (-1, 1):
            for sy in (-1, 1):
                for z in (0, h):
                    lx = cx + sx * hx
                    ly = cy + sy * hy
                    pts.append((x + cs * lx - sn * ly, y + sn * lx + cs * ly, z))
        out.append(np.array(pts))
    return out


def mask_of(dims, pose, P=None):
    m = np.zeros((H, W), np.uint8)
    for C in corners(dims, pose):
        uv = proj(C, P)
        hull = cv2.convexHull(np.round(uv * 16).astype(np.int32))
        cv2.fillConvexPoly(m, hull, 1, lineType=cv2.LINE_8, shift=4)
    return m.astype(bool)


def iou(a, b):
    return (a & b).sum() / max(1, (a | b).sum())


def fit_initial_pose(mask):
    """Pose (x, y, theta) on the table whose silhouette matches the first-frame mask."""
    ys, xs = np.nonzero(mask)
    Pm = P_CAM[:, [0, 1, 3]]
    q = np.linalg.inv(Pm) @ np.array([xs.mean(), ys.mean(), 1.])
    xy = q[:2] / q[2]
    best = None
    for th0 in np.linspace(-np.pi, np.pi, 24, endpoint=False):
        r = minimize(lambda p: -iou(mask_of(DIMS, p), mask),
                     [xy[0], xy[1], th0], method='Nelder-Mead',
                     options={'xatol': 1e-4, 'fatol': 1e-5, 'maxiter': 400})
        if best is None or r.fun < best.fun:
            best = r
    return best.x


def simulate(pose0, t, tip, dt=0.001):
    """Physics: block free body on a table, stick tip = kinematic sphere driven by the robot."""
    mu_t, mu_s, rs, mass = PHYS[:4]
    tors = PHYS[4] if len(PHYS) > 4 else 0.001
    a, b, c, h = DIMS
    ycm = (a * b - c * c) / (2 * (a + c))
    xml = f"""
<mujoco model="t">
<option timestep="{dt}" gravity="0 0 -9.81" integrator="Euler" cone="pyramidal" impratio="1"/>
<default><geom condim="3" solref="0.005 1" solimp="0.95 0.99 0.001"/></default>
<worldbody>
 <geom name="table" type="plane" size="2 2 0.1" pos="0 0 0" friction="{mu_t} 0.005 {tors}"/>
 <body name="block" pos="0 0 {h / 2}">
  <freejoint name="bj"/>
  <geom name="bar" type="box" size="{a / 2} {b / 2} {h / 2}" pos="0 {b / 2 - ycm} 0" mass="{mass * a * b / (a * b + b * c)}" friction="{mu_t} 0.005 {tors}"/>
  <geom name="stem" type="box" size="{b / 2} {c / 2} {h / 2}" pos="0 {-c / 2 - ycm} 0" mass="{mass * b * c / (a * b + b * c)}" friction="{mu_t} 0.005 {tors}"/>
 </body>
 <body name="stick" mocap="true" pos="0 0 {rs}">
  <geom name="tip" type="sphere" size="{rs}" friction="{mu_s} 0.005 {tors}" mass="0.01"/>
 </body>
</worldbody>
</mujoco>"""
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    bj = m.joint('bj').qposadr[0]
    mid = m.body('stick').mocapid[0]
    x, y, th = pose0
    d.qpos[bj:bj + 7] = [x, y, h / 2, np.cos(th / 2), 0, 0, np.sin(th / 2)]
    d.mocap_pos[mid] = [tip[0, 0], tip[0, 1], rs]
    mujoco.mj_forward(m, d)
    out = np.zeros((len(t), 3))
    cur = 0.0
    for i, ti in enumerate(t):
        while cur < ti - 1e-9:
            j = int(np.clip(np.searchsorted(t, cur, side='right') - 1, 0, max(len(t) - 2, 0)))
            if len(t) > 1:
                fr = np.clip((cur - t[j]) / max(t[j + 1] - t[j], 1e-9), 0, 1)
                p = tip[j] * (1 - fr) + tip[min(j + 1, len(t) - 1)] * fr
            else:
                p = tip[0]
            d.mocap_pos[mid] = [p[0], p[1], rs]
            mujoco.mj_step(m, d)
            cur += dt
        q = d.qpos[bj:bj + 7]
        out[i] = [q[0], q[1], 2 * np.arctan2(q[6], q[3])]
    return out


def main(argv):
    if len(argv) < 3:
        print(__doc__)
        return 1
    IN, OUT = argv[1], argv[2]
    render = '--render' in argv
    os.makedirs(OUT, exist_ok=True)
    first = cv2.imread(os.path.join(IN, 'first.png'))
    mask = cv2.imread(os.path.join(IN, 'mask_T.png'), 0) > 127
    r = np.load(os.path.join(IN, 'robot.npz'))
    t = r['t'].astype(float)
    tip = r['tip'].astype(float)
    pose0 = fit_initial_pose(mask)
    poses = simulate(pose0, t, tip)
    masks = np.array([mask_of(DIMS, p) for p in poses])
    np.savez_compressed(os.path.join(OUT, 'masks.npz'), T=masks)
    if render:
        render_videos(OUT, first, mask, t, tip, poses, masks)
    return 0


# ---------------- rendering ----------------
STICK_LEN = 0.30  # visible stick length above the tip (m), drawn vertically


def draw_stick(img, P, tip_xy):
    n = 20
    zs = np.linspace(0, STICK_LEN, n)
    X = np.stack([np.full(n, tip_xy[0]), np.full(n, tip_xy[1]), zs], 1)
    pts = np.round(proj(X, P) * 16).astype(np.int32)
    cv2.polylines(img, [pts], False, (45, 45, 45), thickness=3, lineType=cv2.LINE_AA, shift=4)


def draw_block(img, dims, pose, P):
    for C in corners(dims, pose):
        uv = proj(C, P)
        hull = cv2.convexHull(np.round(uv * 16).astype(np.int32))
        cv2.fillConvexPoly(img, hull, (40, 40, 175), lineType=cv2.LINE_AA, shift=4)
    for C in corners(dims, pose):
        uv = proj(C, P)
        top = uv[1::2]  # vertices with z = h
        ht = cv2.convexHull(np.round(top * 16).astype(np.int32))
        cv2.fillConvexPoly(img, ht, (60, 60, 220), lineType=cv2.LINE_AA, shift=4)


def rotated_view(P, pivot, phi):
    c, s = np.cos(phi), np.sin(phi)
    Rz = np.eye(4)
    Rz[:2, :2] = [[c, -s], [s, c]]
    T1 = np.eye(4); T1[:3, 3] = -pivot
    T2 = np.eye(4); T2[:3, 3] = pivot
    return P @ (T2 @ Rz @ T1)


def write_video(path, frames):
    import imageio.v2 as iio
    w = iio.get_writer(path, fps=10, codec='libx264', quality=8,
                       pixelformat='yuv420p', macro_block_size=1)
    for f in frames:
        w.append_data(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    w.close()


def render_videos(OUT, first, mask, t, tip, poses, masks):
    # camera view: first frame with the block painted out as background
    m0 = cv2.dilate(mask.astype(np.uint8) * 255, np.ones((5, 5), np.uint8))
    bg = cv2.inpaint(first, m0, 5, cv2.INPAINT_TELEA)
    cam_frames = []
    for i in range(len(t)):
        img = bg.copy()
        mk = masks[i]
        img[mk] = (50, 50, 190)
        draw_stick(img, P_CAM, tip[i])
        cam_frames.append(img)
    write_video(os.path.join(OUT, 'camera.mp4'), cam_frames)
    # novel view: same motion, scene rotated 60 deg about the table centre, plain table
    P2 = rotated_view(P_CAM, np.array([0.55, -0.05, 0.0]), np.radians(60))
    shade = np.linspace(0.92, 1.0, H)[:, None, None]
    base = (np.full((H, W, 3), 205.0) * shade).astype(np.uint8)
    novel = []
    for i in range(len(t)):
        img = base.copy()
        draw_block(img, DIMS, poses[i], P2)
        draw_stick(img, P2, tip[i])
        novel.append(img)
    write_video(os.path.join(OUT, 'novel.mp4'), novel)


if __name__ == '__main__':
    sys.exit(main(sys.argv))
