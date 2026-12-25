"""SO-100 red-cube throwing simulator.

Usage:
    python sim.py IN OUT [--render]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import cv2
import imageio_ffmpeg
import mujoco
import numpy as np
from scipy.interpolate import interp1d

from model import DEFAULT_PARAMS, build_xml, cam_intrinsics, jaw_target_rad

H, W = 480, 640
FPS = 30


def load_params(path: str | None = None) -> dict:
    p = dict(DEFAULT_PARAMS)
    if path is None:
        cand = os.path.join(os.path.dirname(os.path.abspath(__file__)), "params.json")
        if os.path.exists(cand):
            path = cand
    if path is not None and os.path.exists(path):
        with open(path, "r") as f:
            p.update(json.load(f))
    return p


def _project_cube_mask(cx: float, cy: float, yaw: float, s: float, z0: float, R: np.ndarray, tv: np.ndarray, f_px: float) -> np.ndarray:
    h = s / 2.0
    local = np.array([
        [-h, -h, 0.0], [ h, -h, 0.0], [ h,  h, 0.0], [-h,  h, 0.0],
        [-h, -h, s  ], [ h, -h, s  ], [ h,  h, s  ], [-h,  h, s  ],
    ], dtype=float)
    cn, sn = float(np.cos(yaw)), float(np.sin(yaw))
    Rz = np.array([[cn, -sn, 0.0], [sn, cn, 0.0], [0.0, 0.0, 1.0]], dtype=float)
    pts = (Rz @ local.T).T + np.array([cx, cy, z0], dtype=float)
    pc = (R @ pts.T).T + tv
    if (pc[:, 2] <= 0.05).any():
        return np.zeros((H, W), dtype=bool)
    u = f_px * pc[:, 0] / pc[:, 2] + W * 0.5
    v = f_px * pc[:, 1] / pc[:, 2] + H * 0.5
    hull = cv2.convexHull(np.column_stack([u, v]).astype(np.float32)).astype(np.int32)
    m = np.zeros((H, W), dtype=np.uint8)
    cv2.fillConvexPoly(m, hull, 1)
    return m.astype(bool)


def fit_resting_cube_pose(mask: np.ndarray, side: float, params: dict) -> tuple[float, float, float]:
    """Fit (x, y, yaw) of a cube resting flat on z = z_table using fast coarse-to-fine IoU grid search."""
    pos = np.asarray(params["cam_pos"], float)
    R = np.asarray(params["cam_R"], float)
    tv = -R @ pos
    f_px, cx0, cy0 = cam_intrinsics(params)
    z0 = float(params["z_table"])

    ys, xs = np.where(mask)
    if len(xs) == 0:
        raise ValueError("Empty cube mask")
    dw = R.T @ np.array([(xs.mean() - cx0) / f_px, (ys.max() - cy0) / f_px, 1.0])
    t_hit = (z0 - pos[2]) / dw[2] if abs(dw[2]) > 1e-6 else 0.5
    p0 = pos + max(t_hit, 0.1) * dw

    # Work on tight ROI crop for speed
    y0, y1 = max(0, int(ys.min()) - 24), min(H, int(ys.max()) + 24)
    x0, x1 = max(0, int(xs.min()) - 24), min(W, int(xs.max()) + 24)
    tm = mask[y0:y1, x0:x1]
    hh, ww = tm.shape
    h = side / 2.0
    local = np.array([
        [-h, -h, 0.0], [ h, -h, 0.0], [ h,  h, 0.0], [-h,  h, 0.0],
        [-h, -h, side], [ h, -h, side], [ h,  h, side], [-h,  h, side],
    ], dtype=float)

    def iou_at(cx: float, cy: float, yaw: float) -> float:
        cn, sn = float(np.cos(yaw)), float(np.sin(yaw))
        Rz = np.array([[cn, -sn, 0.0], [sn, cn, 0.0], [0.0, 0.0, 1.0]], dtype=float)
        pts = (Rz @ local.T).T + np.array([cx, cy, z0], dtype=float)
        pc = (R @ pts.T).T + tv
        if (pc[:, 2] <= 0.05).any():
            return 0.0
        u = f_px * pc[:, 0] / pc[:, 2] + cx0 - x0
        v = f_px * pc[:, 1] / pc[:, 2] + cy0 - y0
        hull = cv2.convexHull(np.column_stack([u, v]).astype(np.float32)).astype(np.int32)
        m = np.zeros((hh, ww), dtype=np.uint8)
        cv2.fillConvexPoly(m, hull, 1)
        mb = m.astype(bool)
        inter = int((mb & tm).sum())
        union = int((mb | tm).sum())
        return inter / max(union, 1)

    best_iou = -1.0
    bx, by, byaw = float(p0[0]), float(p0[1]), 0.0
    # Stage 1: global coarse search over yaw in [-pi/4, pi/4) and xy around ray intersection
    for yaw in np.linspace(-np.pi / 4.0, np.pi / 4.0, 13, endpoint=False):
        for dx in np.linspace(-0.025, 0.025, 7):
            for dy in np.linspace(-0.015, 0.015, 5):
                sc = iou_at(p0[0] + dx, p0[1] + dy, yaw)
                if sc > best_iou:
                    best_iou = sc
                    bx, by, byaw = float(p0[0] + dx), float(p0[1] + dy), float(yaw)

    # Stage 2: coordinate refinement to sub-mm / sub-degree precision
    for step_xy, step_a in ((0.004, 0.06), (0.0015, 0.025), (0.0006, 0.01)):
        for _ in range(3):
            improved = False
            for ddx in (-step_xy, 0.0, step_xy):
                for ddy in (-step_xy, 0.0, step_xy):
                    for dda in (-step_a, 0.0, step_a):
                        if ddx == 0.0 and ddy == 0.0 and dda == 0.0:
                            continue
                        sc = iou_at(bx + ddx, by + ddy, byaw + dda)
                        if sc > best_iou:
                            best_iou = sc
                            bx, by, byaw = bx + ddx, by + ddy, byaw + dda
                            improved = True
            if not improved:
                break

    byaw = ((byaw + np.pi / 4.0) % (np.pi / 2.0)) - np.pi / 4.0
    return float(bx), float(by), float(byaw)


def detect_black_cube(first_bgr: np.ndarray, red_mask: np.ndarray, params: dict) -> tuple[float, float, float] | None:
    """Detect optional black cube sitting on the table in first.png and fit its 3D pose."""
    gray = cv2.cvtColor(first_bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(first_bgr, cv2.COLOR_BGR2HSV)
    # Black cube is very dark on the table region (below wall edge y >= 310)
    dark = (gray < 58) & (hsv[:, :, 2] < 65)
    dark[:310, :] = False
    # Exclude robot arm region (saturated red/blue pixels) and the red cube itself
    arm_col = ((hsv[:, :, 1] > 90) & (hsv[:, :, 2] > 50)).astype(np.uint8)
    excl = cv2.dilate((arm_col | red_mask.astype(np.uint8)), np.ones((15, 15), np.uint8)) > 0
    dark[excl] = False
    dark = cv2.morphologyEx(dark.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(dark)
    best_k = -1
    best_area = 0
    for k in range(1, n):
        a = int(stats[k, cv2.CC_STAT_AREA])
        x, y, w, h = int(stats[k, 0]), int(stats[k, 1]), int(stats[k, 2]), int(stats[k, 3])
        if a > 500 and 18 <= w <= 120 and 18 <= h <= 120 and a > best_area:
            best_area = a
            best_k = k
    if best_k < 0:
        return None
    bm = (lbl == best_k)
    return fit_resting_cube_pose(bm, float(params["s_blk"]), params)


def _write_mp4(path: str, frames_rgb: list[np.ndarray], fps: int = FPS) -> None:
    writer = imageio_ffmpeg.write_frames(
        path,
        size=(W, H),
        fps=fps,
        codec="libx264",
        pix_fmt_in="rgb24",
        pix_fmt_out="yuv420p",
        macro_block_size=None,
        ffmpeg_log_level="error",
    )
    writer.send(None)
    for fr in frames_rgb:
        writer.send(fr.tobytes())
    writer.close()


def simulate(
    in_dir: str,
    out_dir: str | None = None,
    render: bool = False,
    params: dict | None = None,
    return_states: bool = False,
) -> dict:
    """Run one continuous physics simulation from robot.npz and first frame."""
    if params is None:
        params = load_params()

    first_bgr = cv2.imread(os.path.join(in_dir, "first.png"), cv2.IMREAD_COLOR)
    if first_bgr is None:
        raise FileNotFoundError(os.path.join(in_dir, "first.png"))
    mask_cube = cv2.imread(os.path.join(in_dir, "mask_cube.png"), cv2.IMREAD_GRAYSCALE) > 127
    robot = np.load(os.path.join(in_dir, "robot.npz"))
    t = np.asarray(robot["t"], dtype=float)
    joints = np.asarray(robot["joints"], dtype=float)
    gripper = np.asarray(robot["gripper"], dtype=float)
    n_frames = len(t)

    # Fit start state purely from the first frame
    red_pose = fit_resting_cube_pose(mask_cube, float(params["s_red"]), params)
    blk_pose = detect_black_cube(first_bgr, mask_cube, params)

    # Build MuJoCo scene
    xml = build_xml(red_pose, blk_pose, params=params, render_mode=render)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)

    # Initialize robot joints at t[0] (shifted by constant hardware latency if calibrated)
    dt_frame = float(np.median(np.diff(t))) if n_frames > 1 else 1.0 / FPS
    lag_s = float(params["lag_frames"]) * dt_frame

    fj = interp1d(t, joints, axis=0, kind="linear", bounds_error=False, fill_value=(joints[0], joints[-1]))
    fg = interp1d(t, gripper, kind="linear", bounds_error=False, fill_value=(gripper[0], gripper[-1]))

    def target_q(ts: float) -> tuple[np.ndarray, float]:
        tq = ts + lag_s
        jq = np.radians(fj(tq))
        gq = jaw_target_rad(float(fg(tq)), params)
        return jq, gq

    j0, g0 = target_q(t[0])
    data.qpos[:5] = j0
    data.qpos[5] = g0
    data.qvel[:6] = 0.0
    data.ctrl[:5] = j0
    data.ctrl[5] = g0
    mujoco.mj_forward(model, data)

    # Settle cubes gently onto table for 50 ms at initial robot pose (no robot motion)
    dt = float(model.opt.timestep)
    for _ in range(int(round(0.05 / dt))):
        data.ctrl[:5] = j0
        data.ctrl[5] = g0
        mujoco.mj_step(model, data)

    red_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "red_cube_g")
    red_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "red_cube")

    # Renderers (created lazily only if needed)
    seg_rend = mujoco.Renderer(model, H, W)
    seg_rend.enable_segmentation_rendering()
    rgb_rend = mujoco.Renderer(model, H, W) if render else None

    masks = np.zeros((n_frames, H, W), dtype=bool)
    cam_frames: list[np.ndarray] = []
    nov_frames: list[np.ndarray] = []
    red_pos_hist = np.zeros((n_frames, 3), dtype=float)
    red_quat_hist = np.zeros((n_frames, 4), dtype=float)

    t_sim = float(t[0])
    for fi in range(n_frames):
        t_target = float(t[fi])
        while t_sim < t_target - 1e-9:
            t_next = min(t_sim + dt, t_target)
            jq, gq = target_q(0.5 * (t_sim + t_next))
            data.ctrl[:5] = jq
            data.ctrl[5] = gq
            mujoco.mj_step(model, data)
            t_sim = t_next

        # Segmentation mask: visible red cube pixels (occluded by robot & black cube)
        seg_rend.update_scene(data, camera="cam")
        seg = seg_rend.render()
        masks[fi] = (seg[:, :, 0] == red_gid) & (seg[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM))

        red_pos_hist[fi] = data.xpos[red_bid]
        red_quat_hist[fi] = data.xquat[red_bid]

        if render and rgb_rend is not None:
            rgb_rend.update_scene(data, camera="cam")
            cam_frames.append(rgb_rend.render().copy())
            rgb_rend.update_scene(data, camera="novel")
            nov_frames.append(rgb_rend.render().copy())

    seg_rend.close()
    if rgb_rend is not None:
        rgb_rend.close()

    if out_dir is not None:
        os.makedirs(out_dir, exist_ok=True)
        np.savez_compressed(os.path.join(out_dir, "masks.npz"), cube=masks)
        if render:
            _write_mp4(os.path.join(out_dir, "camera.mp4"), cam_frames, fps=FPS)
            _write_mp4(os.path.join(out_dir, "novel.mp4"), nov_frames, fps=FPS)

    res = {"masks": masks, "red_pose0": red_pose, "blk_pose0": blk_pose}
    if return_states:
        res["red_pos"] = red_pos_hist
        res["red_quat"] = red_quat_hist
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description="SO-100 red cube simulator")
    ap.add_argument("in_dir", help="Input folder containing first.png, mask_cube.png, robot.npz")
    ap.add_argument("out_dir", help="Output folder")
    ap.add_argument("--render", action="store_true", help="Also write camera.mp4 and novel.mp4")
    args = ap.parse_args()
    simulate(args.in_dir, args.out_dir, render=args.render)


if __name__ == "__main__":
    main()
