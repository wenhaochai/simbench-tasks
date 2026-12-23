"""Ball simulator for the MMK2 tennis-racket scene.

usage: python sim.py IN OUT [--render]

Physics: MuJoCo. The table is a static box; the ball is a free sphere; the two
robot hands are kinematic (mocap) trays that follow the recorded wrist
positions. The ball is moved only by gravity and contact/friction with the
table and the trays. Nothing is attached to the hands.
"""
import os, sys
import numpy as np
import cv2
import mujoco

# ---- fitted camera: affine map from robot frame (x, y, z) to image (u, v) ----
# uv = [x, y, z, 1] @ CAM_A, fitted once on the carry phase of the dev videos
CAM_A = np.array([[-1162.4622, -438.9961],
                  [-1941.8214, 590.2684],
                  [-115.6452, -1281.4666],
                  [1169.1092, 1989.6621]])
# scale of the ball: the silhouette of a sphere under this map has area
# pi * r^2 * s1 * s2, with s1, s2 the singular values of the linear part
_s = np.linalg.svd(CAM_A[:3].T, compute_uv=False)
PX_PER_M = float(np.sqrt(_s[0] * _s[1]))

SHIFT = 0          # the wrist record and the video are in step (fitted)
TRAY_HT = 0.004    # half thickness of the trays
TRAY_HALF = 0.06   # half size of the trays
WALL_HALF = 0.012  # half height of the rim of the right palm (a shallow cup)
MU = 3.0           # friction of ball on trays and table
# offset of the left tray (racket) from the left wrist (fitted on dev 1)
LEFT_TRAY_OFF = np.array([0.073, -0.288])


def project(X):
    """World points (..., 3) -> image points (..., 2)."""
    X = np.asarray(X, float)
    uv = np.c_[X.reshape(-1, 3), np.ones(X.size // 3)] @ CAM_A
    return uv[0] if X.ndim == 1 else uv


def backproject_plane(uv, z):
    """World point on the plane Z = z that the affine camera sees at uv."""
    # u = x*A00 + y*A10 + z*A20 + A30 ; v = x*A01 + y*A11 + z*A21 + A31
    Mxy = np.array([[CAM_A[0, 0], CAM_A[1, 0]], [CAM_A[0, 1], CAM_A[1, 1]]])
    rhs = np.array([uv[0] - z * CAM_A[2, 0] - CAM_A[3, 0],
                    uv[1] - z * CAM_A[2, 1] - CAM_A[3, 1]])
    x, y = np.linalg.solve(Mxy, rhs)
    return np.array([x, y, z])


def disc_mask(uv, rad_px, shape=(480, 640)):
    m = np.zeros(shape, bool)
    if rad_px <= 0:
        return m
    x0 = int(max(0, np.floor(uv[0] - rad_px - 1))); x1 = int(min(shape[1], np.ceil(uv[0] + rad_px + 2)))
    y0 = int(max(0, np.floor(uv[1] - rad_px - 1))); y1 = int(min(shape[0], np.ceil(uv[1] + rad_px + 2)))
    if x1 <= x0 or y1 <= y0:
        return m
    yy, xx = np.mgrid[y0:y1, x0:x1]
    m[y0:y1, x0:x1] = (xx + 0.5 - uv[0]) ** 2 + (yy + 0.5 - uv[1]) ** 2 <= rad_px ** 2
    return m


def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    render = '--render' in sys.argv
    IN, OUT = args[0], args[1]
    os.makedirs(OUT, exist_ok=True)

    first = cv2.imread(os.path.join(IN, 'first.png'))
    ball_m = cv2.imread(os.path.join(IN, 'mask_ball.png'), 0) > 127
    rob = np.load(os.path.join(IN, 'robot.npz'))
    t = rob['t']; N = len(t)
    hr = rob['hand_right']; hl = rob['hand_left']
    # wrist track, optionally shifted in time (SHIFT, 0 on dev)
    idx = np.clip(np.arange(N) + SHIFT, 0, N - 1)
    hr_s = hr[idx]; hl_s = hl[idx]

    # ---- start state from the first frame ----
    ys, xs = np.nonzero(ball_m)
    uv0 = np.array([xs.mean() + 0.5, ys.mean() + 0.5])
    rho0 = np.sqrt(ball_m.sum() / np.pi)          # apparent radius, px
    r = rho0 / PX_PER_M                           # ball radius, m
    # grasp: the right palm reaches the ball, then the hand lifts (first lift
    # of the wrist above its start height, a few frames earlier)
    lift = np.nonzero(hr_s[:, 2] > hr_s[0, 2] + 0.03)[0]
    G = max(0, (lift[0] if len(lift) else N // 2) - 2)
    z_c0 = hr_s[G, 2]                             # ball centre height = palm height at grasp
    X0 = backproject_plane(uv0, z_c0)
    z_table = z_c0 - r                            # table top: the ball rests on it
    # the palm is a tray under the ball at grasp; it follows the wrist
    dR = np.r_[X0[:2] - hr_s[G, :2], 0.0]

    # ---- MuJoCo model ----
    xml = f"""
<mujoco model="scene">
  <option timestep="0.001" gravity="0 0 -9.81" integrator="Euler"/>
  <worldbody>
    <geom name="table" type="box" size="2 2 0.1" pos="0 0 {z_table - 0.1:.5f}"
          contype="1" conaffinity="1" friction="{MU} 0.005 0.0001" solref="0.003 1"/>
    <body name="trayR" mocap="true" pos="0 0 0">
      <geom type="box" size="{TRAY_HALF} {TRAY_HALF} {TRAY_HT}" contype="2" conaffinity="2"
            friction="{MU} 0.005 0.0001" solref="0.003 1"/>
      <geom type="box" size="0.004 {TRAY_HALF} {WALL_HALF}" pos="{TRAY_HALF} 0 {TRAY_HT + WALL_HALF}"
            contype="2" conaffinity="2" friction="{MU} 0.005 0.0001" solref="0.003 1"/>
      <geom type="box" size="0.004 {TRAY_HALF} {WALL_HALF}" pos="-{TRAY_HALF} 0 {TRAY_HT + WALL_HALF}"
            contype="2" conaffinity="2" friction="{MU} 0.005 0.0001" solref="0.003 1"/>
      <geom type="box" size="{TRAY_HALF} 0.004 {WALL_HALF}" pos="0 {TRAY_HALF} {TRAY_HT + WALL_HALF}"
            contype="2" conaffinity="2" friction="{MU} 0.005 0.0001" solref="0.003 1"/>
      <geom type="box" size="{TRAY_HALF} 0.004 {WALL_HALF}" pos="0 -{TRAY_HALF} {TRAY_HT + WALL_HALF}"
            contype="2" conaffinity="2" friction="{MU} 0.005 0.0001" solref="0.003 1"/>
    </body>
    <body name="trayL" mocap="true" pos="0 0 0">
      <geom type="box" size="{TRAY_HALF} {TRAY_HALF} {TRAY_HT}" contype="2" conaffinity="2"
            friction="{MU} 0.005 0.0001" solref="0.003 1"/>
    </body>
    <body name="ball" pos="{X0[0]:.5f} {X0[1]:.5f} {X0[2]:.5f}">
      <freejoint name="ball_free"/>
      <geom name="ball" type="sphere" size="{r:.5f}" mass="0.06" contype="3" conaffinity="3"
            friction="{MU} 0.005 0.0001" solref="0.003 1"/>
    </body>
  </worldbody>
</mujoco>
"""
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mid_R = model.body('trayR').mocapid[0]
    mid_L = model.body('trayL').mocapid[0]
    DT = 0.001

    def tray_targets(i):
        # right palm: lies under the ball from the grasp on; before the grasp it
        # waits there; it can only push the ball up (its top never goes below
        # the table) and follows the wrist sideways and up
        xy = hr_s[i, :2] + dR[:2] if i >= G else hr_s[G, :2] + dR[:2]
        lift_h = max(0.0, hr_s[i, 2] - hr_s[G, 2]) if i >= G else 0.0
        pR = np.r_[xy, z_table - TRAY_HT + lift_h]
        pL = np.r_[hl_s[i, :2] + LEFT_TRAY_OFF, z_table - TRAY_HT]
        return pR, pL

    pR0, pL0 = tray_targets(0)
    data.mocap_pos[mid_R] = pR0
    data.mocap_pos[mid_L] = pL0
    mujoco.mj_forward(model, data)

    ball_pos = np.zeros((N, 3))
    ball_pos[0] = data.qpos[:3]
    for i in range(1, N):
        pa, qa = tray_targets(i - 1)
        pb, qb = tray_targets(i)
        SUB = max(1, int(round((t[i] - t[i - 1]) / DT)))   # steps per record sample
        for s in range(1, SUB + 1):
            a = s / SUB
            data.mocap_pos[mid_R] = (1 - a) * pa + a * pb
            data.mocap_pos[mid_L] = (1 - a) * qa + a * qb
            mujoco.mj_step(model, data)
        ball_pos[i] = data.qpos[:3]

    # ---- silhouettes ----
    masks = np.zeros((N, 480, 640), bool)
    for i in range(N):
        masks[i] = disc_mask(project(ball_pos[i]), rho0)
    np.savez_compressed(os.path.join(OUT, 'masks.npz'), ball=masks)

    if render:
        render_videos(OUT, first, ball_m, ball_pos, rho0, r, N)


def render_videos(OUT, first, ball_m, ball_pos, rho0, r, N):
    fps = 10
    # background: the first frame with the ball removed; ball colour from it
    grow = cv2.dilate(ball_m.astype(np.uint8), np.ones((5, 5), np.uint8))
    bg_cam = cv2.inpaint(first, grow * 255, 5, cv2.INPAINT_TELEA)
    col = first[ball_m].reshape(-1, 3).astype(float).mean(0)
    # shaded ball on the recorded view
    def draw(img, uv, rad):
        if rad < 1:
            return
        x0 = int(max(0, uv[0] - rad - 2)); x1 = int(min(img.shape[1], uv[0] + rad + 3))
        y0 = int(max(0, uv[1] - rad - 2)); y1 = int(min(img.shape[0], uv[1] + rad + 3))
        if x1 <= x0 or y1 <= y0:
            return
        yy, xx = np.mgrid[y0:y1, x0:x1]
        d2 = ((xx + 0.5 - uv[0]) ** 2 + (yy + 0.5 - uv[1]) ** 2) / rad ** 2
        inside = d2 <= 1
        nz = np.sqrt(np.clip(1 - d2, 0, 1))
        shade = 0.45 + 0.55 * nz
        patch = img[y0:y1, x0:x1].astype(float)
        new = col[None, None, :] * shade[..., None]
        patch[inside] = new[inside]
        img[y0:y1, x0:x1] = np.clip(patch, 0, 255).astype(np.uint8)

    w_cam = cv2.VideoWriter(os.path.join(OUT, 'camera.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), fps, (640, 480))
    for i in range(N):
        img = bg_cam.copy()
        draw(img, project(ball_pos[i]), rho0)
        w_cam.write(img)
    w_cam.release()

    # novel view: a pinhole camera orbiting the scene (55 deg away, higher)
    F_N = 520.0
    centre = np.array([0.62, -0.05, 1.10])
    az, el, dist = np.deg2rad(55.0), np.deg2rad(35.0), 0.55
    cam_pos = centre + dist * np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    fwd = centre - cam_pos; fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0, 0, 1.0]); right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    Rn = np.stack([right, down, fwd]); Tn = -Rn @ cam_pos
    Kn = np.array([[F_N, 0, 320.0], [0, F_N, 240.0], [0, 0, 1.0]])
    bg = np.full((480, 640, 3), (120, 90, 70), np.uint8)
    grid = np.zeros((480, 640, 3), np.uint8)
    for k in range(0, 640, 40):
        cv2.line(grid, (k, 0), (k, 479), (70, 60, 50), 1)
    for k in range(0, 480, 40):
        cv2.line(grid, (0, k), (639, k), (70, 60, 50), 1)
    bg = cv2.addWeighted(bg, 1.0, grid, 1.0, 0)
    w_n = cv2.VideoWriter(os.path.join(OUT, 'novel.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), fps, (640, 480))
    for i in range(N):
        img = bg.copy()
        Xc = ball_pos[i] @ Rn.T + Tn
        p = Xc @ Kn.T
        draw(img, p[:2] / p[2], F_N * r / Xc[2])
        w_n.write(img)
    w_n.release()


if __name__ == '__main__':
    main()
