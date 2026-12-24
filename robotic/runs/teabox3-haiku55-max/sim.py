"""Tea-box door simulator. See NOTES.md for the model and what was fitted.

Run:  python sim.py IN OUT [--render]
IN has first.png, mask_door.png, robot.npz. OUT gets masks.npz (and camera.mp4, novel.mp4 with --render).

The upper door is a rigid flap on a horizontal hinge along its bottom edge. Its
only degree of freedom is the opening angle th. th is advanced by a semi-implicit
Euler integration of the torques on the flap: gravity on its centre of mass (it
rests against the closed stop of the box), a hinge damper, an open stop, and a
penalty contact between a hook point (the gripper tip, computed from the recorded
joints by a fitted arm chain) and a handle point on the flap. The flap is moved
only by these forces. The start pose of the box and door is fitted to the first frame.
"""
import os
import sys
import numpy as np
import cv2
import imageio
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation as Rot

# ---- constants fitted on the three dev videos ------------------------------
F_PX = 600.0                      # focal length (px); principal point at the image centre
CX, CY = 320.0, 240.0
W_DOOR = 0.2736                       # door width (m), hinge along its bottom edge
H_DOOR = 0.2045                       # door height (m)
ARM_P = np.array([ 1.907563e-01, -5.343150e-02,  9.604812e-01,  1.153436e+02,  1.003706e+02,  3.010750e+00, -1.463608e+01,  3.017568e-01,  2.201980e-01,  1.290892e-01,  7.657971e-02,  1.009248e-01, -8.046495e+01])          # base xyz (camera frame), yaw offset, 3 joint offsets, 4 lengths, tip roll r, roll offset
ARM_S = np.array([1, -1, 1, 1, -1])          # joint direction signs
DYN = np.array([1.056419e-01, 5.246640e-02, 2.363570e-01, 4.006586e-02, 4.760386e-01, 0.000000e+00, 2.012272e-02, 1.075720e-02, 6.589309e+01, 2.000000e+03])              # handle xyz (door frame), hook+handle radius, gravity, latch (unused, 0), damping, inertia, open stop (deg), contact stiffness
POSE_MEAN = np.array([ 1.053824,  1.227163, -1.43247 , -0.249246, -0.033949,  1.071254])  # rotation vector and translation of the closed door (camera frame), dev average
# ---------------------------------------------------------------------------

AXIS = np.array([-1.0, 0.0, 0.0])    # hinge axis in the door frame
E_DOWN = np.array([0.0, 1.0, 0.0])   # image-down: gravity direction in the camera frame
E1 = np.array([1.0, 0.0, 0.0])
E2 = np.array([0.0, 0.0, 1.0])
UP = np.array([0.0, -1.0, 0.0])


def rodrigues(a, th):
    a = a / np.linalg.norm(a)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def project(Pc, f=F_PX):
    z = np.maximum(Pc[..., 2], 1e-4)
    return np.stack([f * Pc[..., 0] / z + CX, f * Pc[..., 1] / z + CY], -1)


def arm_points(q, p=ARM_P, s=ARM_S):
    """Arm joints in camera coordinates: (n, 5, 3) = base, elbow, wrist, hand, gripper tip."""
    B = p[0:3]
    a0 = p[3]
    a1, a2, a3 = p[4], p[5], p[6]
    L1, L2, L3, L4 = p[7], p[8], p[9], p[10]
    r, a4 = p[11], p[12]
    phi = np.deg2rad(s[0] * q[:, 0] + a0)
    fwd = np.cos(phi)[:, None] * E1 + np.sin(phi)[:, None] * E2
    al1 = np.deg2rad(s[1] * q[:, 1] + a1)
    al2 = al1 + np.deg2rad(s[2] * q[:, 2] + a2)
    al3 = al2 + np.deg2rad(s[3] * q[:, 3] + a3)

    def d(al):
        return np.sin(al)[:, None] * fwd + np.cos(al)[:, None] * UP
    P0 = np.broadcast_to(B, (len(q), 3))
    P1 = P0 + L1 * d(al1)
    P2 = P1 + L2 * d(al2)
    P3 = P2 + L3 * d(al3)
    lat = np.cross(UP, fwd)
    beta = np.deg2rad(s[4] * q[:, 4] + a4)
    T = P3 + L4 * d(al3) + r * (np.cos(beta)[:, None] * lat + np.sin(beta)[:, None] * fwd)
    return np.stack([P0, P1, P2, P3, T], 1)


def door_corners(th, W=W_DOOR, H=H_DOOR):
    C = np.array([[0, 0, 0], [W, 0, 0], [W, 0, H], [0, 0, H]], float)
    return C @ rodrigues(AXIS, th).T      # door frame


def door_mask(th, R, t, W=W_DOOR, H=H_DOOR, shape=(480, 640)):
    uv = project(door_corners(th, W, H) @ R.T + t)
    m = np.zeros(shape, np.uint8)
    cv2.fillPoly(m, [np.round(uv * 16).astype(np.int32)], 1, lineType=cv2.LINE_8, shift=4)
    return m.astype(bool)


def iou(a, b):
    u = np.logical_or(a, b).sum()
    return np.logical_and(a, b).sum() / max(u, 1)


def fit_start_pose(mask0):
    """Closed-door pose (rotation vector, translation) fitted to the first-frame mask."""
    x0 = POSE_MEAN.copy()

    def loss(x):
        R = Rot.from_rotvec(x[:3]).as_matrix()
        return 1.0 - iou(door_mask(0.0, R, x[3:6]), mask0)
    starts = [x0]
    for dx, dz in [(-0.03, 0.0), (0.03, 0.0), (0.0, -0.03), (0.0, 0.03)]:
        y = x0.copy()
        y[3] += dx
        y[5] += dz
        starts.append(y)
    best = None
    for y in starts:
        r = minimize(loss, y, method='Nelder-Mead',
                     options={'maxfev': 700, 'adaptive': True, 'xatol': 1e-5, 'fatol': 1e-6})
        if best is None or r.fun < best.fun:
            best = r
    x = best.x
    return Rot.from_rotvec(x[:3]).as_matrix(), x[3:6]


def simulate_door(tip_cam, R, t, times, dt=0.002):
    """Opening angle (rad) of the door at each frame time.
    tip_cam: (n, 3) hook centre per frame (camera frame); t: door translation; times: (n,) seconds."""
    h0 = DYN[0:3]
    rr, G, ks, cd, I = DYN[3], DYN[4], DYN[5], DYN[6], DYN[7]
    tmax, kc = np.deg2rad(DYN[8]), DYN[9]
    times = np.asarray(times, float)
    n = len(times)
    if n == 0:
        return np.zeros(0)
    Hd = (tip_cam - t) @ R                       # hook centre in the closed door frame
    grid = np.arange(0.0, times[-1] + dt, dt)
    hook_grid = np.stack([np.interp(grid, times, Hd[:, j]) for j in range(3)], 1)
    rCom = np.array([W_DOOR / 2, 0.0, H_DOOR / 2])
    gd = G * (R.T @ E_DOWN)                      # gravity in the door frame
    ax = AXIS / np.linalg.norm(AXIS)
    th, w = 0.0, 0.0
    out = np.zeros(n)
    k = 0
    for i, tau in enumerate(grid):
        while k < n and times[k] <= tau + 1e-9:
            out[k] = th
            k += 1
        if k >= n:
            break
        hook = hook_grid[i]
        Rt = rodrigues(ax, th)
        handle = Rt @ h0
        d = handle - hook
        dist = np.linalg.norm(d) + 1e-9
        pen = rr - dist
        tau_t = 0.0
        if pen > 0:
            F = kc * pen * d / dist
            tau_t += ax @ np.cross(handle, F)
        tau_t += ax @ np.cross(Rt @ rCom, gd)
        tau_t += -ks * th - cd * w
        if th > tmax:
            tau_t += -kc * 0.5 * (th - tmax) - 0.5 * cd * 10 * w
        if th < 0.0:
            tau_t += -kc * 0.5 * th - 0.5 * cd * 10 * w
        w += dt * tau_t / I
        th += dt * w
    while k < n:
        out[k] = th
        k += 1
    return out


# ---- rendering (only with --render) ----------------------------------------
def _draw_arm(canvas, uv, col_arm=(35, 35, 35), col_tip=(40, 120, 240)):
    pts = np.round(uv).astype(np.int32)
    cv2.polylines(canvas, [pts[:4]], False, col_arm, 7, cv2.LINE_AA)
    cv2.polylines(canvas, [pts[3:5]], False, col_arm, 5, cv2.LINE_AA)
    for p in pts[:4]:
        cv2.circle(canvas, tuple(int(v) for v in p), 5, (70, 70, 70), -1, cv2.LINE_AA)
    cv2.circle(canvas, tuple(int(v) for v in pts[4]), 10, col_tip, -1, cv2.LINE_AA)


def clean_background(first_bgr):
    """First frame with the robot painted out above the table (inpainted), used as the camera background."""
    hsv = cv2.cvtColor(first_bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0].astype(int), hsv[..., 1].astype(int), hsv[..., 2].astype(int)
    orange = ((h <= 20) | (h >= 170)) & (s >= 110) & (v >= 70)
    dark = v < 90
    yy, xx = np.mgrid[0:first_bgr.shape[0], 0:first_bgr.shape[1]]
    m = (orange | dark) & (yy < 318) & (xx > 395)
    m = cv2.morphologyEx(m.astype(np.uint8) * 255, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    m = cv2.dilate(m, np.ones((7, 7), np.uint8))
    return cv2.inpaint(first_bgr, m, 9, cv2.INPAINT_TELEA)


def render_videos(first_bgr, mask0, R, t, th, arm, out_dir):
    n = len(th)
    door_col = tuple(int(v) for v in first_bgr[mask0].mean(0)) if mask0.any() else (120, 140, 160)
    bg = clean_background(first_bgr)
    cam_frames = []
    for k in range(n):
        canvas = bg.copy()
        uv = project(door_corners(th[k]) @ R.T + t)
        cv2.fillPoly(canvas, [np.round(uv).astype(np.int32)], door_col, lineType=cv2.LINE_AA)
        cv2.polylines(canvas, [np.round(uv).astype(np.int32)], True, (60, 60, 60), 1, cv2.LINE_AA)
        _draw_arm(canvas, project(arm[k]))
        cam_frames.append(canvas[:, :, ::-1])
    # novel view: from the other side of the box, looking at the door in the door frame
    Dfr = 1.05
    centre = np.array([W_DOOR / 2, 0.0, H_DOOR / 2])
    az = np.deg2rad(55.0)
    pos = centre + Dfr * np.array([np.sin(az), np.cos(az) * 0.9, 0.25])
    fwd = centre - pos
    fwd /= np.linalg.norm(fwd)
    up = np.array([0.0, 0.0, 1.0])
    rgt = np.cross(fwd, up)
    rgt /= np.linalg.norm(rgt)
    dwn = np.cross(fwd, rgt)

    def to_novel(Pd):
        Q = Pd - pos
        return np.stack([Q @ rgt, Q @ dwn, Q @ fwd], -1)
    nov_frames = []
    box = np.array([[x, y, z] for x in (-0.03, W_DOOR + 0.03) for y in (-0.25, 0.0) for z in (-0.22, H_DOOR + 0.02)])
    for k in range(n):
        canvas = np.full((480, 640, 3), (226, 222, 216), np.uint8)
        cv2.rectangle(canvas, (0, 400), (640, 480), (190, 190, 190), -1)
        Pb = to_novel(np.array([[0.0, 0.0, -0.22], [W_DOOR, 0.0, -0.22], [W_DOOR, 0.0, 0.0], [0.0, 0.0, 0.0]]))
        lower = project(to_novel(np.array([[0.0, 0.0, -0.22], [W_DOOR, 0.0, -0.22], [W_DOOR, 0.0, 0.0], [0.0, 0.0, 0.0]])), f=420.0)
        cv2.fillPoly(canvas, [np.round(lower).astype(np.int32)], (200, 160, 60), lineType=cv2.LINE_AA)
        door_nov = project(to_novel(door_corners(th[k]) @ np.eye(3).T), f=420.0)
        cv2.fillPoly(canvas, [np.round(door_nov).astype(np.int32)], door_col, lineType=cv2.LINE_AA)
        cv2.polylines(canvas, [np.round(door_nov).astype(np.int32)], True, (60, 60, 60), 1, cv2.LINE_AA)
        arm_d = (arm[k] - t) @ R
        _draw_arm(canvas, project(to_novel(arm_d), f=420.0))
        nov_frames.append(canvas[:, :, ::-1])
    os.makedirs(out_dir, exist_ok=True)
    for name, frames in [('camera.mp4', cam_frames), ('novel.mp4', nov_frames)]:
        wr = imageio.get_writer(os.path.join(out_dir, name), fps=10, codec='libx264', quality=7,
                                macro_block_size=1, pixelformat='yuv420p')
        for fr in frames:
            wr.append_data(np.ascontiguousarray(fr))
        wr.close()


def main():
    IN, OUT = sys.argv[1], sys.argv[2]
    render = '--render' in sys.argv[3:]
    r = np.load(os.path.join(IN, 'robot.npz'))
    joints = np.asarray(r['joints'], float)
    n = len(r['t'])
    first = cv2.imread(os.path.join(IN, 'first.png'), cv2.IMREAD_COLOR)
    m0 = cv2.imread(os.path.join(IN, 'mask_door.png'), cv2.IMREAD_GRAYSCALE) > 127
    os.makedirs(OUT, exist_ok=True)
    if n == 0:
        np.savez_compressed(os.path.join(OUT, 'masks.npz'), door=np.zeros((0, 480, 640), bool))
        return
    R, t = fit_start_pose(m0)
    arm = arm_points(joints)
    tip = arm[:, 4]
    th = simulate_door(tip, R, t, np.asarray(r['t'], float))
    door = np.zeros((n, 480, 640), bool)
    for k in range(n):
        door[k] = door_mask(th[k], R, t)
    os.makedirs(OUT, exist_ok=True)
    np.savez_compressed(os.path.join(OUT, 'masks.npz'), door=door)
    if render:
        render_videos(first, m0, R, t, th, arm, OUT)


if __name__ == '__main__':
    main()
