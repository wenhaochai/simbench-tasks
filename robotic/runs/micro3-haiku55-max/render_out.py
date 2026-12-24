"""Renders camera.mp4 (fixed camera, first frame as background, door warped by the
homography of the planar door face, robot hands drawn as projected spheres) and novel.mp4
(a rotated camera around the same door and hands)."""
import os, math
import numpy as np
import cv2
import imageio_ffmpeg

FPS = 10


def _writer(path, size):
    w = imageio_ffmpeg.write_frames(path, size, fps=FPS, codec='libx264', pix_fmt_in='bgr24', pix_fmt_out='yuv420p', macro_block_size=1)
    w.send(None)
    return w


def _face_corners(q, sim):
    """Camera-facing face of the door (x = +T/2 in the door frame), 4 corners, door frame."""
    W, H, T = sim.W_DOOR, sim.H_DOOR, sim.T_DOOR
    loc = np.array([[T / 2, y, sz * H / 2] for y in (0, W) for sz in (-1, 1)])
    hinge = np.array([0, -W / 2, 0.0])
    return hinge + (sim.rotz(-q) @ loc.T).T


def _hand_pixels(P, K, R, C):
    Xc = (R @ (P - C).T).T
    uv = (K @ Xc.T).T
    return uv[:, :2] / uv[:, 2:3], Xc[:, 2]


def write(inp, out, qs, robot, times):
    import sim
    first = cv2.imread(os.path.join(inp, 'first.png'))
    dmask = cv2.imread(os.path.join(inp, 'mask_door.png'), cv2.IMREAD_GRAYSCALE) > 127
    H_img, W_img = first.shape[:2]
    # background: first frame with the closed door removed
    ker = np.ones((7, 7), np.uint8)
    inpaint_mask = cv2.dilate(dmask.astype(np.uint8), ker) * 255
    bg = cv2.inpaint(first, inpaint_mask, 5, cv2.INPAINT_TELEA)
    f0 = _face_corners(0.0, sim)
    src_uv, _ = sim.project(f0)
    HL, HR = sim.hands_in_door_frame(robot)
    rh = 0.05  # drawing radius of a hand (m); the contact radius of the physics is larger
    # ---- camera.mp4
    path = os.path.join(out, 'camera.mp4')
    wr = _writer(path, (W_img, H_img))
    dbool = dmask
    for i, q in enumerate(qs):
        dst_uv, _ = sim.project(_face_corners(q, sim))
        Hm = cv2.getPerspectiveTransform(src_uv.astype(np.float32), dst_uv.astype(np.float32))
        warped = cv2.warpPerspective(first, Hm, (W_img, H_img), flags=cv2.INTER_LINEAR)
        sil = sim.door_mask_from_first(dbool, q)  # same silhouette as the scored masks
        frame = bg.copy()
        frame[sil] = warped[sil]
        for P in (HL[i], HR[i]):
            uv, z = _hand_pixels(P[None], sim.K_CAM, sim.R_CAM, sim.C_CAM)
            if z[0] <= 0.05:
                continue
            r = max(4, int(rh * sim.K_CAM[0, 0] / z[0]))
            c = (int(round(uv[0, 0])), int(round(uv[0, 1])))
            cv2.circle(frame, c, r, (35, 35, 35), -1, lineType=cv2.LINE_AA)
        wr.send(np.ascontiguousarray(frame))
    wr.close()
    # ---- novel.mp4: other viewpoint, plain background
    path = os.path.join(out, 'novel.mp4')
    wr = _writer(path, (W_img, H_img))
    K2 = sim.K_CAM.copy()
    C0 = sim.C_CAM
    ang = math.radians(-55.0)
    Rot = sim.rotz(ang)
    C2 = Rot @ (C0 * 0 + np.array([0.9, -0.15, 0.55]))  # new camera position (door frame)
    fwd = np.array([0.0, 0.0, 0.0]) - C2
    fwd /= np.linalg.norm(fwd)
    xr = np.cross(fwd, np.array([0, 0, 1.0]))
    xr /= np.linalg.norm(xr)
    yd = np.cross(fwd, xr)
    R2 = np.stack([xr, yd, fwd], 0)
    K2[0, 0] = K2[1, 1] = 520.0
    K2[0, 2] = W_img / 2
    K2[1, 2] = H_img / 2
    for i, q in enumerate(qs):
        frame = np.full((H_img, W_img, 3), (205, 205, 200), np.uint8)
        cv2.rectangle(frame, (0, int(H_img * 0.72)), (W_img, H_img), (190, 190, 186), -1)
        W, H = sim.W_DOOR, sim.H_DOOR
        # microwave body behind the door (door frame: x in [-0.45, 0])
        body = np.array([[x, y, z] for x in (-0.45, 0.0) for y in (-W / 2 - 0.02, W / 2 + 0.12) for z in (-H / 2 - 0.02, H / 2 + 0.02)])
        def proj2(P):
            Xc = (R2 @ (P - C2).T).T
            uv = (K2 @ Xc.T).T
            return uv[:, :2] / uv[:, 2:3], Xc[:, 2]
        uvb, zb = proj2(body)
        if (zb > 0.05).all():
            hb = cv2.convexHull(np.round(uvb).astype(np.int32).reshape(-1, 1, 2))
            cv2.fillPoly(frame, [hb], (222, 220, 210))
        dp = np.array(sim.door_corners(q))
        uvd, zd = proj2(dp)
        if (zd > 0.05).all():
            hd = cv2.convexHull(np.round(uvd).astype(np.int32).reshape(-1, 1, 2))
            cv2.fillPoly(frame, [hd], (240, 238, 230))
            cv2.polylines(frame, [hd], True, (120, 120, 120), 2)
        for P in (HL[i], HR[i]):
            uv, z = proj2(P[None])
            if z[0] > 0.05:
                r = max(4, int(rh * K2[0, 0] / z[0]))
                cv2.circle(frame, (int(round(uv[0, 0])), int(round(uv[0, 1]))), r, (35, 35, 35), -1, lineType=cv2.LINE_AA)
        wr.send(np.ascontiguousarray(frame))
    wr.close()
