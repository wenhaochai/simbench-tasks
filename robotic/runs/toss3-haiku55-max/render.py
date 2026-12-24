"""Videos for --render: camera.mp4 (the recorded view: first frame as background, the simulated red cube and gripper jaws drawn on it)
and novel.mp4 (same simulated motion from a different viewpoint, plain table)."""
import os
import numpy as np, cv2
from scipy.spatial.transform import Rotation as Rot

def _look_at(C, target, up=(0, 0, 1.0)):
    z = target - C; z = z / np.linalg.norm(z)
    x = np.cross(z, up); x = x / np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.vstack([x, y, z])  # camera rows: right, down, forward (same convention as sim.project)
    return R

def _project_custom(X, R, C, f, cx=320.0, cy=240.0):
    Xc = (np.asarray(X, float) - C) @ R.T
    z = np.maximum(Xc[:, 2], 1e-6)
    return np.c_[f * Xc[:, 0] / z + cx, f * Xc[:, 1] / z + cy]

def _box_hull(center, quat, half, proj):
    R = Rot.from_quat([quat[1], quat[2], quat[3], quat[0]]).as_matrix()
    c = np.array([[a, b, e] for a in (-half[0], half[0]) for b in (-half[1], half[1]) for e in (-half[2], half[2])])
    uv = proj(c @ R.T + center)
    return cv2.convexHull(uv.astype(np.float32)).reshape(-1, 2)

def _background(img, mk):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    sat = ((hsv[:, :, 1] > 90) & (hsv[:, :, 2] > 40)).astype(np.uint8) * 255
    sat = cv2.dilate(sat, np.ones((7, 7), np.uint8))
    sat[mk.astype(bool)] = 255
    return cv2.inpaint(img, sat, 5, cv2.INPAINT_TELEA)

def render_videos(out, img, mk, robot, ts, rec, idx, black=None):
    import sim as S
    n = len(idx)
    A, B, vA, vB = S.jaw_paths(robot, ts)
    h = S.CUBE_S / 2
    bg = _background(img, mk)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    fps = 30.0
    vw = cv2.VideoWriter(os.path.join(out, 'camera.mp4'), fourcc, fps, (640, 480))
    proj_cam = lambda X: S.project(X)[0]
    for i in range(n):
        k = idx[i]
        f = bg.copy()
        hA = _box_hull(A[k], np.array([1, 0, 0, 0.]), (S.JAW_L, S.JAW_T, S.JAW_H), proj_cam)
        hB = _box_hull(B[k], np.array([1, 0, 0, 0.]), (S.JAW_L, S.JAW_T, S.JAW_H), proj_cam)
        hc = S.silhouette(rec[k, :3], rec[k, 3:], h)
        cv2.fillConvexPoly(f, np.round(hc).astype(np.int32), (40, 40, 205))
        cv2.fillConvexPoly(f, np.round(hA).astype(np.int32), (40, 40, 205))
        cv2.fillConvexPoly(f, np.round(hB).astype(np.int32), (200, 90, 30))
        vw.write(f)
    vw.release()
    # novel viewpoint: orbit the camera 60 degrees around the table centre, plain table background
    tbl = np.median(img[430:470, 60:600].reshape(-1, 3), axis=0).astype(np.uint8)
    C0 = S.CAM_C.copy(); target = np.array([0.0, -0.25, 0.0])
    ang = np.deg2rad(60.0)
    rot = np.array([[np.cos(ang), -np.sin(ang), 0], [np.sin(ang), np.cos(ang), 0], [0, 0, 1.0]])
    Cn = target + rot @ (C0 - target)
    Rn = _look_at(Cn, target)
    f_n = 1.5 * S.CAM_F
    proj_n = lambda X: _project_custom(X, Rn, Cn, f_n)
    vw = cv2.VideoWriter(os.path.join(out, 'novel.mp4'), fourcc, fps, (640, 480))
    for i in range(n):
        k = idx[i]
        f = np.full((480, 640, 3), tbl, np.uint8)
        hA = _box_hull(A[k], np.array([1, 0, 0, 0.]), (S.JAW_L, S.JAW_T, S.JAW_H), proj_n)
        hB = _box_hull(B[k], np.array([1, 0, 0, 0.]), (S.JAW_L, S.JAW_T, S.JAW_H), proj_n)
        hc = _box_hull(rec[k, :3], rec[k, 3:], (h, h, h), proj_n)
        if black is not None:
            hb = _box_hull(np.array([black[0], black[1], h]), np.array([1, 0, 0, 0.]), (h, h, h), proj_n)
            cv2.fillConvexPoly(f, np.round(hb).astype(np.int32), (35, 35, 35))
        cv2.fillConvexPoly(f, np.round(hc).astype(np.int32), (40, 40, 205))
        cv2.fillConvexPoly(f, np.round(hA).astype(np.int32), (40, 40, 205))
        cv2.fillConvexPoly(f, np.round(hB).astype(np.int32), (200, 90, 30))
        vw.write(f)
    vw.release()
