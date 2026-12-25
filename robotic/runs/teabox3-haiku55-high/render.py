"""Rendering for --render: camera.mp4 (the recorded view, robot included) and
novel.mp4 (the same motion from another viewpoint). Drawn with OpenCV from the
simulated door pose and the forward-kinematic arm chain."""
import os

import cv2
import numpy as np

import sim


def arm_points(q):
    """2D image points of base, shoulder, elbow, wrist and tip for each frame, and 3D points."""
    L1, L2, L3, Dt, h0, o2, o3, o4, o5 = sim.FK
    s = sim.SIGNS
    qq = np.deg2rad(np.asarray(q, float))
    yaw = s[0] * qq[:, 0]
    phi1 = s[1] * (qq[:, 1] - np.deg2rad(o2))
    phi2 = phi1 + s[2] * (qq[:, 2] - np.deg2rad(o3))
    U = lambda ph: np.stack([np.sin(ph), np.cos(ph)], 1)
    z0 = np.full(len(q), h0)
    W1 = np.stack([L1 * U(phi1)[:, 0], z0 + L1 * U(phi1)[:, 1]], 1)
    W2 = W1 + L2 * U(phi2)
    wrist, tip = sim.fk_chain(q)
    base = np.zeros((len(q), 3))

    def lift(r, z):
        return np.stack([r * np.cos(yaw), r * np.sin(yaw), z], 1)

    sh3 = lift(np.zeros(len(q)), np.full(len(q), h0))
    el3 = lift(W1[:, 0], W1[:, 1])
    wr3 = lift(W2[:, 0], W2[:, 1])
    return [base, sh3, el3, wr3, tip]


def look_camera(orbit_deg, dist, f2, center):
    """camera orbiting the scene about the vertical (z) axis; our world z points down."""
    C0 = sim.cam_center()
    v = C0 - center
    a = np.radians(orbit_deg)
    Rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1.0]])
    C2 = center + Rz @ v * (dist / np.linalg.norm(v))
    fwd = center - C2
    fwd = fwd / np.linalg.norm(fwd)
    upw = np.array([0, 0, -1.0])
    right = np.cross(fwd, upw)
    right = right / np.linalg.norm(right)
    down = np.cross(fwd, right)
    R2 = np.stack([right, down, fwd])
    return R2, C2, f2


def project_look(X, cam):
    R2, C2, f2 = cam
    Xc = (np.atleast_2d(X) - C2) @ R2.T
    return np.stack([f2 * Xc[:, 0] / Xc[:, 2] + 320, f2 * Xc[:, 1] / Xc[:, 2] + 240], 1), Xc[:, 2]


def robot_pixels(first_bgr):
    """dark and orange pixels of the arm in the first frame (above the table line)."""
    hsv = cv2.cvtColor(first_bgr, cv2.COLOR_BGR2HSV)
    orange = (((hsv[..., 0] <= 18) | (hsv[..., 0] >= 172)) & (hsv[..., 1] >= 120) & (hsv[..., 2] >= 80))
    dark = hsv[..., 2] < 90
    m = np.zeros(first_bgr.shape[:2], bool)
    m[30:330, 380:600] = True
    return (orange | dark) & m


def background(first_bgr, door_mask):
    """first frame with the door and the arm removed (inpainted)."""
    rob = robot_pixels(first_bgr)
    m = (door_mask | rob).astype(np.uint8) * 255
    m = cv2.dilate(m, np.ones((7, 7), np.uint8))
    return cv2.inpaint(first_bgr, m, 7, cv2.INPAINT_TELEA)


def draw_robot(img, pts2, gripper_open):
    base, sh, el, wr, tip = pts2
    pl = np.round(np.array([base, sh, el, wr, tip])).astype(np.int32)
    for a, b, th in [(0, 1, 9), (1, 2, 11), (2, 3, 9), (3, 4, 7)]:
        cv2.line(img, tuple(pl[a]), tuple(pl[b]), (30, 30, 34), th, cv2.LINE_AA)
    for p in pl[1:4]:
        cv2.circle(img, tuple(p), 6, (60, 60, 64), -1, cv2.LINE_AA)
    d = pl[4] - pl[3]
    ang = np.degrees(np.arctan2(d[1], d[0]))
    ax = (16, 9) if gripper_open < 10 else (12, 12)
    cv2.ellipse(img, tuple(pl[4]), ax, ang, 0, 360, (40, 90, 230), -1, cv2.LINE_AA)


def write_videos(src, out, G, thetas, H, q, g, m0):
    first = cv2.imread(os.path.join(src, "first.png"))
    T = len(thetas)
    door_pts = [sim.door_points(G, t) for t in thetas]
    door_uv = [sim.cam_proj(p) for p in door_pts]
    door_col = tuple(int(c) for c in np.median(first[m0], axis=0))
    arm = arm_points(q)
    arm2 = [sim.cam_proj(p) for p in arm]          # per point (T,2)
    bg = background(first, m0)
    # camera view: while the door is closed the first frame is shown unchanged
    frames = []
    for t in range(T):
        if thetas[t] < 1e-9:
            img = first.copy()
        else:
            img = bg.copy()
            hull = cv2.convexHull(np.round(door_uv[t]).astype(np.int32).reshape(-1, 2))
            cv2.fillConvexPoly(img, hull, door_col, cv2.LINE_AA)
        draw_robot(img, [arm2[k][t] for k in range(5)], g[t])
        frames.append(img)
    _write(os.path.join(out, "camera.mp4"), frames)
    # novel view: orbit 55 degrees around the scene, plain background
    center = np.array([2.0, 0.0, -4.0])
    cam = look_camera(55.0, 9.0, 600.0, center)
    frames = []
    for t in range(T):
        img = np.full((480, 640, 3), (206, 206, 200), np.uint8)
        uv, _ = project_look(door_pts[t], cam)
        cv2.fillConvexPoly(img, cv2.convexHull(np.round(uv).astype(np.int32)), door_col, cv2.LINE_AA)
        pts = [project_look(arm[k][t:t + 1], cam)[0][0] for k in range(5)]
        draw_robot(img, pts, g[t])
        frames.append(img)
    _write(os.path.join(out, "novel.mp4"), frames)


def _write(path, frames, fps=10):
    h, w = frames[0].shape[:2]
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for f in frames:
        vw.write(f)
    vw.release()
