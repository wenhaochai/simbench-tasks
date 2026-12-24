#!/usr/bin/env python
"""Pushing simulator for the red T-block on the table.

usage: python sim.py IN OUT [--render]

IN  : first.png, mask_T.png, robot.npz (t, tip)
OUT : masks.npz (T, bool (len(t), 240, 320)); with --render also camera.mp4 and novel.mp4

Model (see NOTES.md):
  * fixed camera (pinhole, recovered from a table-plane homography fitted on the dev stick tips)
  * the T block is a rigid body with two boxes (bar + stem) on a table plane, gravity on,
    friction (elliptic Coulomb cone) with the table and with the stick
  * the stick is a vertical capsule whose position and velocity are prescribed from the recorded
    tip (metres); it acts on the block only through contact and friction
  * the block's first pose is fitted to mask_T; the silhouette is the projection of its 3D boxes
"""
import argparse
import os

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import mujoco  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

cv2.setNumThreads(1)

# ---------------- calibration (fitted on /task/dev) ----------------
# table (x, y) in metres -> image (u, v) in pixels
H = np.array([[-8.88534271e+01, 2.34648801e+02, 1.80293690e+02],
              [1.18207394e+02, -1.87039689e-01, 2.91564920e+01],
              [-5.29259182e-01, -2.25783358e-02, 1.00000000e+00]])
F = 290.99774943735935          # focal length (px), principal point at the image centre
CX, CY = 160.0, 120.0
# T block: bar length, bar width, stem length, stem width, height (m)
DIMS = np.array([0.1506, 0.0371, 0.1130, 0.0374, 0.0303])
# physics (fitted on /task/dev)
PHYS = dict(dt=0.001, dens=1000.0, mu_t=0.1367, mu_s=0.7891, rs=0.0125,
            dx=0.0, dy=-0.004, stick_top=0.15)
RENDER_STICK_TOP = 0.15


def camera():
    K = np.array([[F, 0, CX], [0, F, CY], [0, 0, 1.0]])
    B = np.linalg.inv(K) @ H
    lam = 1 / np.linalg.norm(B[:, 0])
    if B[2, 2] < 0:
        lam = -lam
    r1, r2, t = lam * B[:, 0], lam * B[:, 1], lam * B[:, 2]
    R = np.c_[r1, r2, np.cross(r1, r2)]
    U, _, Vt = np.linalg.svd(R)
    R = U @ Vt
    C = -R.T @ t
    if C[2] < 0:  # world z (table normal) points toward the camera
        R = R @ np.diag([1, 1, -1])
        C = -R.T @ t
    return K, R, t, C


K_CAM, R_CAM, T_CAM, C_CAM = camera()


def proj3(X, K=K_CAM, R=R_CAM, t=T_CAM):
    Xc = X @ R.T + t
    uv = Xc @ K.T
    return uv[:, :2] / uv[:, 2:3]


def centroid(dims):
    Lb, Wb, Ls, Ws, h = dims
    a1, a2 = Lb * Wb, Ws * Ls
    return (a1 * np.array([0, Wb / 2]) + a2 * np.array([0, -Ls / 2])) / (a1 + a2)


def boxes(dims):
    """Boxes of the T as (centre xy, half x, half y) in a frame centred on the block centroid."""
    Lb, Wb, Ls, Ws, h = dims
    c = centroid(dims)
    out = []
    for (ax0, ax1, ay0, ay1) in [(-Lb / 2, Lb / 2, 0.0, Wb), (-Ws / 2, Ws / 2, -Ls, 0.0)]:
        cen = np.array([(ax0 + ax1) / 2, (ay0 + ay1) / 2]) - c
        out.append((cen, (ax1 - ax0) / 2, (ay1 - ay0) / 2))
    return out


def rot(th):
    return np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])


def silhouette(dims, x0, y0, th, shape=(240, 320)):
    """Projected silhouette of the block at table pose (x0, y0, yaw th)."""
    h = dims[4]
    Rz = rot(th)
    m = np.zeros(shape, np.uint8)
    for cen, hx, hy in boxes(dims):
        corners = []
        for sx in (-1, 1):
            for sy in (-1, 1):
                for z in (0.0, h):
                    q = Rz @ (cen + np.array([sx * hx, sy * hy])) + np.array([x0, y0])
                    corners.append([q[0], q[1], z])
        uv = np.clip(proj3(np.array(corners)), -1e4, 1e4)
        hull = cv2.convexHull(np.round(uv * 16).astype(np.int32))
        cv2.fillConvexPoly(m, hull, 1, lineType=cv2.LINE_8, shift=4)
    return m.astype(bool)


def iou(a, b):
    return (a & b).sum() / max(1, (a | b).sum())


def pix2table(u, v):
    q = np.linalg.inv(H) @ np.array([u, v, 1.0])
    return q[:2] / q[2]


def fit_first_pose(mask, dims=DIMS):
    """Fit the block's table pose (x, y, yaw) to the first-frame mask."""
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:  # no block visible in the first frame: start from a neutral pose
        return np.array([0.5, 0.0, 0.0])
    q = pix2table(xs.mean(), ys.mean())
    best = (-1.0, None)
    for th in np.linspace(0, 2 * np.pi, 72, endpoint=False):
        s = iou(silhouette(dims, q[0], q[1], th), mask)
        if s > best[0]:
            best = (s, (q[0], q[1], th))
    z0 = np.array(best[1])
    r = minimize(lambda z: 1 - iou(silhouette(dims, z[0], z[1], z[2]), mask), z0,
                 method='Nelder-Mead', options={'maxfev': 600, 'xatol': 1e-5, 'fatol': 1e-6})
    return r.x


# ---------------- physics ----------------
def build_xml(p, dims):
    """MuJoCo model: table plane, T block (2 boxes, free body), stick (two slide joints)."""
    Lb, Wb, Ls, Ws, h = dims
    geoms = ''
    for i, (cen, hx, hy) in enumerate(boxes(dims)):
        geoms += (f'<geom name="blk{i}" type="box" size="{hx:.5f} {hy:.5f} {h / 2:.5f}" '
                  f'pos="{cen[0]:.5f} {cen[1]:.5f} {h / 2:.5f}" density="{p["dens"]}" '
                  f'contype="1" conaffinity="3"/>')
    # pair friction = (slide, slide, torsional, rolling, rolling); condim 3 ignores torsion and rolling
    fr_t = f'{p["mu_t"]} {p["mu_t"]} 0.002 0.004 0.0005'
    fr_s = f'{p["mu_s"]} {p["mu_s"]} 0.002 0.0005 0.0005'
    return f'''<mujoco model="tblock">
  <option timestep="{p['dt']}" gravity="0 0 -9.81" integrator="Euler" cone="elliptic" impratio="1" iterations="100"/>
  <default><geom solimp="0.9 0.95 0.001" condim="3"/></default>
  <worldbody>
    <geom name="table" type="plane" size="2 2 0.1" pos="0 0 0" contype="1" conaffinity="1"/>
    <body name="blk" pos="0 0 0">
      <freejoint name="bj"/>
      {geoms}
    </body>
    <body name="stick" pos="0 0 0">
      <joint name="sx" type="slide" axis="1 0 0"/>
      <joint name="sy" type="slide" axis="0 1 0"/>
      <geom name="stk" type="capsule" fromto="0 0 {p['rs']} 0 0 {p['stick_top']}" size="{p['rs']}" mass="20" contype="2" conaffinity="2"/>
    </body>
  </worldbody>
  <contact>
    <pair geom1="table" geom2="blk0" friction="{fr_t}"/>
    <pair geom1="table" geom2="blk1" friction="{fr_t}"/>
    <pair geom1="stk" geom2="blk0" friction="{fr_s}"/>
    <pair geom1="stk" geom2="blk1" friction="{fr_s}"/>
  </contact>
</mujoco>'''


def simulate(p, dims, pose0, tip, t):
    """Run the push. The stick is driven by the recorded tip (metres) with its velocity, so friction
    sees the real sliding of the stick along the block. Returns block poses (N,3): x, y, yaw."""
    model = mujoco.MjModel.from_xml_string(build_xml(p, dims))
    data = mujoco.MjData(model)
    x0, y0, th = pose0
    data.qpos[0:3] = [x0, y0, 0.0]
    data.qpos[3:7] = [np.cos(th / 2), 0, 0, np.sin(th / 2)]
    qx = model.joint('sx').qposadr[0]; qy = model.joint('sy').qposadr[0]
    vx_ = model.joint('sx').dofadr[0]; vy_ = model.joint('sy').dofadr[0]
    N = len(t)
    poses = np.zeros((N, 3))
    tipx = tip[:, 0] + p['dx']
    tipy = tip[:, 1] + p['dy']

    def record(k):
        q = data.qpos
        poses[k] = [q[0], q[1], 2 * np.arctan2(q[6], q[3])]
    data.qpos[qx] = tipx[0]; data.qpos[qy] = tipy[0]
    mujoco.mj_forward(model, data)
    record(0)
    for k in range(N - 1):
        T = t[k + 1] - t[k]
        if not T > 0:
            T, n, vx, vy = 1.0, 1, 0.0, 0.0
        else:
            n = max(1, int(round(T / p['dt'])))
            vx = (tipx[k + 1] - tipx[k]) / T
            vy = (tipy[k + 1] - tipy[k]) / T
        for s in range(n):
            a = s / n
            data.qpos[qx] = tipx[k] + a * (tipx[k + 1] - tipx[k])
            data.qpos[qy] = tipy[k] + a * (tipy[k + 1] - tipy[k])
            data.qvel[vx_] = vx
            data.qvel[vy_] = vy
            mujoco.mj_step(model, data)
            if not np.all(np.isfinite(data.qpos)):  # numerical blow-up: hold the last good pose
                poses[k + 1:] = poses[k]
                return poses
        record(k + 1)
    return poses


# ---------------- rendering ----------------
def block_faces(dims, x0, y0, th):
    """Top-face and full-hull polygons (3D corners) of each box, world frame."""
    h = dims[4]
    Rz = rot(th)
    out = []
    for cen, hx, hy in boxes(dims):
        top = []
        for sx, sy in [(-1, -1), (1, -1), (1, 1), (-1, 1)]:
            q = Rz @ (cen + np.array([sx * hx, sy * hy])) + np.array([x0, y0])
            top.append([q[0], q[1], h])
        out.append(np.array(top))
    return out


def draw_block(img, K, R, t, dims, pose, face_col, top_col):
    x0, y0, th = pose
    for top in block_faces(dims, x0, y0, th):
        bot = top.copy(); bot[:, 2] = 0.0
        allc = np.vstack([top, bot])
        uv = np.round(np.clip(proj3(allc, K, R, t), -1e4, 1e4) * 16).astype(np.int32)
        hull = cv2.convexHull(uv)
        cv2.fillConvexPoly(img, hull, face_col, lineType=cv2.LINE_AA, shift=4)
        tuv = np.round(np.clip(proj3(top, K, R, t), -1e4, 1e4) * 16).astype(np.int32)
        cv2.fillConvexPoly(img, tuv, top_col, lineType=cv2.LINE_AA, shift=4)


def draw_stick(img, K, R, t, tip_xy, rs, top_h, col):
    base = np.array([[tip_xy[0], tip_xy[1], 0.0]])
    top = np.array([[tip_xy[0], tip_xy[1], top_h]])
    cam = (base @ R.T + t)[0]
    depth = cam[2]
    uv = proj3(np.vstack([base, top]), K, R, t)
    th_px = max(2, int(round(2 * rs * K[0, 0] / depth)))
    p0 = tuple(int(round(v)) for v in uv[0]); p1 = tuple(int(round(v)) for v in uv[1])
    cv2.line(img, p0, p1, col, th_px, cv2.LINE_AA)
    cv2.circle(img, p0, max(1, th_px // 2), (20, 20, 20), -1, cv2.LINE_AA)


def cam_look_at(pos, target, f, w=320, h=240):
    up = np.array([0, 0, 1.0])
    fwd = target - pos; fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, up); right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    R = np.vstack([right, down, fwd])
    K = np.array([[f, 0, w / 2.0], [0, f, h / 2.0], [0, 0, 1.0]])
    return K, R, -R @ pos


def write_video(path, frames):
    import imageio.v2 as iio
    w = iio.get_writer(path, fps=10, codec='libx264', quality=8, pixelformat='yuv420p',
                       macro_block_size=1)
    for fr in frames:
        w.append_data(np.ascontiguousarray(fr[:, :, ::-1]))  # BGR -> RGB
    w.close()


def render_camera(first_bgr, mask, tip0, poses, tip, p):
    """Recorded camera view: first frame as background (block and stick removed), block and stick on top."""
    bg_mask = cv2.dilate(mask.astype(np.uint8) * 255, np.ones((5, 5), np.uint8))
    gray = cv2.cvtColor(first_bgr, cv2.COLOR_BGR2GRAY)
    u0, v0 = tip0
    stick = np.zeros(gray.shape, np.uint8)
    x1, x2 = int(max(0, u0 - 14)), int(min(gray.shape[1], u0 + 14))
    y1, y2 = int(max(0, v0 - 70)), int(min(gray.shape[0], v0 + 5))
    stick[y1:y2, x1:x2] = (gray[y1:y2, x1:x2] < 90).astype(np.uint8) * 255
    stick = cv2.dilate(stick, np.ones((3, 3), np.uint8))
    bg = cv2.inpaint(first_bgr, cv2.bitwise_or(bg_mask, stick), 5, cv2.INPAINT_TELEA)
    frames = []
    for k in range(len(poses)):
        img = bg.copy()
        draw_block(img, K_CAM, R_CAM, T_CAM, DIMS, poses[k], (40, 40, 170), (60, 60, 215))
        draw_stick(img, K_CAM, R_CAM, T_CAM, (tip[k, 0] + p['dx'], tip[k, 1] + p['dy']),
                   p['rs'], RENDER_STICK_TOP, (70, 70, 70))
        frames.append(img)
    return frames


def render_novel(poses, tip, p):
    """Same motion from a different viewpoint (side, elevated), synthetic table."""
    target = np.array([0.55, -0.05, 0.0])
    # the recorded camera looks from +x; this one looks from the side (+y), higher and closer
    pos = target + np.array([0.25, 0.85, 0.65])
    K, R, t = cam_look_at(pos, target, 300.0)
    frames = []
    for k in range(len(poses)):
        img = np.full((240, 320, 3), 232, np.uint8)
        # table grid, z = 0
        for gx in np.arange(0.0, 1.01, 0.1):
            a = proj3(np.array([[gx, -0.6, 0.0], [gx, 0.4, 0.0]]), K, R, t)
            cv2.line(img, tuple(np.round(a[0]).astype(int)), tuple(np.round(a[1]).astype(int)), (205, 205, 205), 1, cv2.LINE_AA)
        for gy in np.arange(-0.6, 0.41, 0.1):
            a = proj3(np.array([[0.0, gy, 0.0], [1.0, gy, 0.0]]), K, R, t)
            cv2.line(img, tuple(np.round(a[0]).astype(int)), tuple(np.round(a[1]).astype(int)), (205, 205, 205), 1, cv2.LINE_AA)
        draw_block(img, K, R, t, DIMS, poses[k], (40, 40, 170), (60, 60, 215))
        draw_stick(img, K, R, t, (tip[k, 0] + p['dx'], tip[k, 1] + p['dy']), p['rs'], RENDER_STICK_TOP, (70, 70, 70))
        frames.append(img)
    return frames


# ---------------- main ----------------
def load_robot(path):
    r = np.load(path)
    t = np.asarray(r['t'], float)
    tip = np.asarray(r['tip'], float).reshape(len(t), 2)
    for j in range(2):  # fill any gaps by holding the last valid value
        col = tip[:, j]
        bad = ~np.isfinite(col)
        if bad.any():
            good = np.where(~bad)[0]
            col[bad] = np.interp(np.where(bad)[0], good, col[good]) if len(good) else 0.0
    return t, tip


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('IN')
    ap.add_argument('OUT')
    ap.add_argument('--render', action='store_true')
    a = ap.parse_args()
    os.makedirs(a.OUT, exist_ok=True)
    first = cv2.imread(os.path.join(a.IN, 'first.png'), cv2.IMREAD_COLOR)
    mask = cv2.imread(os.path.join(a.IN, 'mask_T.png'), cv2.IMREAD_GRAYSCALE) > 127
    t, tip = load_robot(os.path.join(a.IN, 'robot.npz'))
    pose0 = fit_first_pose(mask)
    poses = simulate(PHYS, DIMS, pose0, tip, t)
    T = np.stack([silhouette(DIMS, *p) for p in poses]).astype(bool)
    np.savez(os.path.join(a.OUT, 'masks.npz'), T=T)
    if a.render:
        u0, v0 = (lambda q: (q[0] / q[2], q[1] / q[2]))(H @ np.array([tip[0, 0], tip[0, 1], 1.0]))
        frames = render_camera(first, mask, (u0, v0), poses, tip, PHYS)
        write_video(os.path.join(a.OUT, 'camera.mp4'), frames)
        frames = render_novel(poses, tip, PHYS)
        write_video(os.path.join(a.OUT, 'novel.mp4'), frames)


if __name__ == '__main__':
    main()
