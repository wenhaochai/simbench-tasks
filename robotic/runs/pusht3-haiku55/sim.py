"""T-block pushing simulator.

python sim.py IN OUT [--render]

Physics: a T-shaped rigid block (two boxes) lies on a table plane in MuJoCo with
gravity and Coulomb friction. The robot stick is a sphere driven kinematically
through the recorded tip positions (table metres); it acts on the block only by
contact. Nothing else moves the block.
Vision: table (X,Y) metres -> image pixels by a fitted homography H. The block
silhouette is the projection of its footprint polygons.
"""
import sys, os, math
import numpy as np
import cv2
import mujoco
from scipy.optimize import minimize

H_BLOCK = 0.04   # block height (m), fixed
DT = 0.002       # physics step (s)

# Fitted on /task/dev (see NOTES.md). Homography rows: [[h00,h01,h02],[h10,h11,h12],[h20,h21,1]]
PARAMS = dict(
    Hp=[5.959831, 319.083822, 179.183019, 246.813358, -6.545366, -3.657281, -0.044918, 0.00087],
    L=0.15937, w=0.05536, s=0.11270, kz=19.6904,
    mu_t=1.0391, mu_p=0.5009, r=0.00949,
)


def homography(Hp):
    h = np.append(np.asarray(Hp, float), 1.0)
    return h.reshape(3, 3)


def table_to_px(H, xy):
    xy = np.asarray(xy, float).reshape(-1, 2)
    p = np.c_[xy, np.ones(len(xy))] @ H.T
    return p[:, :2] / p[:, 2:3]


def px_to_table(H, px):
    return table_to_px(np.linalg.inv(H), px)


def rects(geo):
    """Local rectangles (cx, cy, hx, hy) of the T: bar on top, stem below."""
    L, w, s = geo['L'], geo['w'], geo['s']
    return [(0.0, w / 2, L / 2, w / 2), (0.0, -s / 2, w / 2, s / 2)]


def centroid_local_y(geo):
    L, w, s = geo['L'], geo['w'], geo['s']
    a1, a2 = L * w, w * s
    return (a1 * w / 2 - a2 * s / 2) / (a1 + a2)


def world_polys(pose, geo):
    x, y, th = pose
    c, s_ = math.cos(th), math.sin(th)
    R = np.array([[c, -s_], [s_, c]])
    out = []
    for cx, cy, hx, hy in rects(geo):
        loc = np.array([[cx - hx, cy - hy], [cx + hx, cy - hy], [cx + hx, cy + hy], [cx - hx, cy + hy]])
        out.append(loc @ R.T + np.array([x, y]))
    return out


def render_mask(poses, geo, H, shape=(240, 320)):
    """Silhouette: each rectangle's convex hull of its bottom and top footprints.
    The top is shifted up in the image by kz px per metre of height (side faces show)."""
    kz = geo.get('kz', 0.0)
    masks = np.zeros((len(poses),) + shape, bool)
    for k, pose in enumerate(poses):
        m = np.zeros(shape, np.uint8)
        for poly in world_polys(pose, geo):
            px = table_to_px(H, poly)
            pts = np.concatenate([px, px + np.array([0.0, -kz * H_BLOCK])])
            hull = cv2.convexHull(np.round(pts * 16).astype(np.int32))
            cv2.fillPoly(m, [hull], 1, shift=4)
        masks[k] = m.astype(bool)
    return masks


def pose_from_mask(mask, geo, H):
    """Start pose (x, y, theta) in table coordinates fitted to a mask."""
    rr, cc = np.nonzero(mask)
    c_tab = px_to_table(H, np.c_[cc.mean(), rr.mean()])[0]
    gy = centroid_local_y(geo)
    def pose_of(q):
        dx, dy, th = q
        # centroid of the T sits at (c_tab + (dx,dy)); body origin is offset by R(th)*g
        c, s_ = math.cos(th), math.sin(th)
        ox = c_tab[0] + dx - (-s_ * gy)
        oy = c_tab[1] + dy - (c * gy)
        return (ox, oy, th)
    def loss(q):
        m = render_mask([pose_of(q)], geo, H)[0]
        inter = np.logical_and(m, mask).sum()
        uni = np.logical_or(m, mask).sum()
        return 1 - inter / max(uni, 1)
    best = []
    for th in np.deg2rad(np.arange(0, 360, 3.0)):
        best.append((loss((0, 0, th)), th))
    best.sort()
    res = None
    for _, th in best[:4]:
        r_ = minimize(loss, [0, 0, th], method='Nelder-Mead',
                      options=dict(xatol=1e-4, fatol=1e-5, initial_simplex=None, maxiter=300))
        if res is None or r_.fun < res.fun:
            res = r_
    return pose_of(res.x), res.fun


def build_xml(geo, mu_t, mu_p, r):
    h = H_BLOCK
    rs = []
    for i, (cx, cy, hx, hy) in enumerate(rects(geo)):
        rs.append(f'<geom name="blk{i}" type="box" size="{hx:.5f} {hy:.5f} {h/2:.5f}" pos="{cx:.5f} {cy:.5f} 0" '
                  f'friction="{mu_t:.4f} 0.005 0.0001" density="1000"/>')
    return f'''<mujoco model="tblock">
  <option timestep="{DT}" gravity="0 0 -9.81" integrator="Euler"/>
  <worldbody>
    <geom name="table" type="plane" size="2 2 0.1" pos="0 0 0" friction="{mu_t:.4f} 0.005 0.0001"/>
    <body name="block" pos="0 0 {h/2}">
      <freejoint name="bj"/>
      {' '.join(rs)}
    </body>
    <body name="pusher" mocap="true" pos="0 0 {h/2}">
      <geom name="pusher" type="sphere" size="{r:.5f}" density="1"/>
    </body>
  </worldbody>
  <contact>
    <pair geom1="blk0" geom2="pusher" friction="{mu_p:.4f} {mu_p:.4f} 0.005 0.0001 0.0001"/>
    <pair geom1="blk1" geom2="pusher" friction="{mu_p:.4f} {mu_p:.4f} 0.005 0.0001 0.0001"/>
  </contact>
</mujoco>'''


def simulate(geo, mu_t, mu_p, r, pose0, tips, t):
    """Returns poses (N,3) of the block body origin (x, y, theta) at each frame time."""
    model = mujoco.MjModel.from_xml_string(build_xml(geo, mu_t, mu_p, r))
    data = mujoco.MjData(model)
    bid = model.body('block').id
    mid = model.body_mocapid[model.body('pusher').id]
    x0, y0, th0 = pose0
    data.qpos[0:3] = [x0, y0, H_BLOCK / 2]
    data.qpos[3:7] = [math.cos(th0 / 2), 0, 0, math.sin(th0 / 2)]
    tips = np.asarray(tips, float)
    z = H_BLOCK / 2
    data.mocap_pos[mid] = [tips[0, 0], tips[0, 1], z]
    mujoco.mj_forward(model, data)
    poses = np.zeros((len(t), 3))

    def read():
        p = data.xpos[bid]
        q = data.xquat[bid]
        yaw = 2 * math.atan2(q[3], q[0])
        return (p[0], p[1], yaw)

    poses[0] = read()
    for k in range(1, len(t)):
        n = max(1, int(round((t[k] - t[k - 1]) / DT)))
        for j in range(n):
            a = (j + 1) / n
            tp = tips[k - 1] + a * (tips[k] - tips[k - 1])
            data.mocap_pos[mid] = [tp[0], tp[1], z]
            mujoco.mj_step(model, data)
        poses[k] = read()
    return poses


def load_inputs(folder):
    img_mask = cv2.imread(os.path.join(folder, 'mask_T.png'), 0)
    mask = img_mask > 127
    rb = np.load(os.path.join(folder, 'robot.npz'))
    return mask, np.asarray(rb['t'], float), np.asarray(rb['tip'], float)


def run(folder, out, render, P=PARAMS):
    first = cv2.imread(os.path.join(folder, 'first.png'))
    mask, t, tips = load_inputs(folder)
    H = homography(P['Hp'])
    geo = dict(L=P['L'], w=P['w'], s=P['s'], kz=P['kz'])
    pose0, _ = pose_from_mask(mask, geo, H)
    poses = simulate(geo, P['mu_t'], P['mu_p'], P['r'], pose0, tips, t)
    T = render_mask(poses, geo, H)
    os.makedirs(out, exist_ok=True)
    np.savez_compressed(os.path.join(out, 'masks.npz'), T=T)
    if render:
        write_videos(first, mask, poses, tips, geo, H, out, t)


def write_videos(first, mask, poses, tips, geo, H, out, t):
    """camera.mp4: the recorded view. Background is the first frame with the block
    removed (inpainted); the predicted block and the stick (from the table tip up to
    the arm, schematic) are drawn on it. novel.mp4: the same motion seen from a
    different, top-down-like viewpoint (rotated, own scale), on a plain table."""
    import imageio.v2 as imageio
    fps = 10
    dil = cv2.dilate(mask.astype(np.uint8) * 255, np.ones((5, 5), np.uint8))
    bg = cv2.inpaint(first, dil, 5, cv2.INPAINT_TELEA)
    red = np.array([40, 40, 200], np.uint8)  # BGR
    # novel viewpoint: affine table->image, fitted to the workspace of this run
    pts = np.concatenate([np.concatenate(world_polys(p, geo)) for p in poses] + [np.asarray(tips, float)])
    lo, hi = pts.min(0), pts.max(0)
    ang = math.radians(35.0)
    Rn = np.array([[math.cos(ang), -math.sin(ang)], [math.sin(ang), math.cos(ang)]])
    ctr = (lo + hi) / 2
    ext = np.abs((pts - ctr) @ Rn.T).max(0)
    sc = 0.85 * min(160 / max(ext[0], 1e-6), 120 / max(ext[1], 1e-6))
    def to_nov(xy):
        return ((np.asarray(xy, float) - ctr) @ Rn.T) * sc + np.array([160.0, 120.0])
    cam, nov = [], []
    for k, pose in enumerate(poses):
        f = bg.copy()
        m = render_mask([pose], geo, H)[0]
        f[m] = red
        tp = table_to_px(H, tips[k])[0]
        top = (int(tp[0]), int(max(tp[1] - 70, 0)))
        cv2.line(f, top, (int(tp[0]), int(tp[1])), (60, 60, 60), 5)
        cv2.circle(f, (int(tp[0]), int(tp[1])), 3, (30, 30, 30), -1)
        cam.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
        g = np.full((240, 320, 3), 235, np.uint8)
        for poly in world_polys(pose, geo):
            q = np.round(to_nov(poly) * 16).astype(np.int32)
            cv2.fillPoly(g, [q], (200, 40, 40), shift=4)
        q = to_nov(tips[k])
        cv2.circle(g, (int(q[0]), int(q[1])), 4, (30, 30, 30), -1)
        nov.append(cv2.cvtColor(g, cv2.COLOR_BGR2RGB))
    for name, fr in [('camera.mp4', cam), ('novel.mp4', nov)]:
        w = imageio.get_writer(os.path.join(out, name), fps=fps, codec='libx264', quality=7, macro_block_size=1)
        for f in fr:
            w.append_data(f)
        w.close()


if __name__ == '__main__':
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(1)
    run(sys.argv[1], sys.argv[2], '--render' in sys.argv)
