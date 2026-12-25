"""Rendering of the simulated scene: recorded-camera view and a novel view (own z-buffer rasterizer)."""
import os
import numpy as np
import cv2
import raster
import yam

H_IMG, W_IMG = 480, 640
LIGHT = np.array([0.3, -0.2, 1.0]); LIGHT = LIGHT / np.linalg.norm(LIGHT)


def tri_normals(T):
    n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    return n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12)


def vertex_normals(V, tris):
    n = np.cross(V[tris[:, 1]] - V[tris[:, 0]], V[tris[:, 2]] - V[tris[:, 0]])
    vn = np.zeros_like(V)
    for k in range(3):
        np.add.at(vn, tris[:, k], n)
    return vn / (np.linalg.norm(vn, axis=1, keepdims=True) + 1e-12)


def make_background(first, mask, cam, robot, F, tris_fn):
    """first frame with the towel and the robot (rendered at its start pose) inpainted away."""
    rt, _ = tris_fn(0)
    _, idm = raster.zbuffer(cam.project(rt), np.arange(len(rt)), H_IMG, W_IMG)
    rm = (idm >= 0).astype(np.uint8)
    m = ((mask > 127).astype(np.uint8) | rm)
    m = cv2.dilate(m, np.ones((9, 9), np.uint8))
    small = cv2.resize(first, (320, 240)); ms = cv2.resize(m, (320, 240), interpolation=cv2.INTER_NEAREST)
    bg = cv2.inpaint(small, ms, 5, cv2.INPAINT_TELEA)
    bg = cv2.resize(bg, (W_IMG, H_IMG))
    bg = cv2.GaussianBlur(bg, (0, 0), 1.0)
    out = first.copy(); out[m > 0] = bg[m > 0]
    return out


def sample_bilinear(img, u, v):
    h, w = img.shape[:2]
    u = np.clip(u, 0, w - 1.001); v = np.clip(v, 0, h - 1.001)
    x0 = np.floor(u).astype(int); y0 = np.floor(v).astype(int)
    fx = (u - x0)[:, None]; fy = (v - y0)[:, None]
    I = img.astype(float)
    return (I[y0, x0] * (1 - fx) * (1 - fy) + I[y0, x0 + 1] * fx * (1 - fy) +
            I[y0 + 1, x0] * (1 - fx) * fy + I[y0 + 1, x0 + 1] * fx * fy)


def shade_scene(cam, towel_V, tris, uv_tex, tex, robot_T, robot_C, bg, eye):
    """returns BGR image: towel (textured from tex via uv_tex per vertex) and robot (flat colours)."""
    Nt = len(tris)
    TT = towel_V[tris]
    allT = np.concatenate([TT, robot_T]) if len(robot_T) else TT
    P = cam.project(allT)
    dep, idm = raster.zbuffer(P, np.arange(len(allT)), H_IMG, W_IMG)
    img = bg.copy()
    # robot: flat shading
    rsel = idm >= Nt
    if rsel.any():
        n = tri_normals(robot_T)
        view = robot_T.mean(1) - eye; view /= np.linalg.norm(view, axis=1, keepdims=True)
        n = np.where((n * view).sum(1, keepdims=True) > 0, -n, n)
        lam = 0.45 + 0.55 * np.clip(n @ LIGHT, 0, 1)
        col = robot_C * lam[:, None]
        img[rsel] = np.clip(col[idm[rsel] - Nt], 0, 255).astype(np.uint8)
    tsel = (idm >= 0) & (idm < Nt)
    if tsel.any():
        ys, xs = np.nonzero(tsel); tid = idm[ys, xs]
        p = P[tid]  # (k,3,3)
        fx = xs + 0.5; fy = ys + 0.5
        ax, ay = p[:, 0, 0], p[:, 0, 1]; bx, by = p[:, 1, 0], p[:, 1, 1]; cx, cy = p[:, 2, 0], p[:, 2, 1]
        A = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
        A = np.where(np.abs(A) < 1e-9, 1e-9, A)
        w0 = ((bx - fx) * (cy - fy) - (by - fy) * (cx - fx)) / A
        w1 = ((cx - fx) * (ay - fy) - (cy - fy) * (ax - fx)) / A
        w2 = 1 - w0 - w1
        uvt = uv_tex[tris[tid]]
        u = w0 * uvt[:, 0, 0] + w1 * uvt[:, 1, 0] + w2 * uvt[:, 2, 0]
        v = w0 * uvt[:, 0, 1] + w1 * uvt[:, 1, 1] + w2 * uvt[:, 2, 1]
        col = sample_bilinear(tex, u, v)
        vn = vertex_normals(towel_V, tris)
        nrm = w0[:, None] * vn[tris[tid, 0]] + w1[:, None] * vn[tris[tid, 1]] + w2[:, None] * vn[tris[tid, 2]]
        nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12
        pos = TT[tid].mean(1)
        view = pos - eye; view /= np.linalg.norm(view, axis=1, keepdims=True)
        back = (nrm * view).sum(1) > 0
        nrm[back] *= -1
        lam = 0.72 + 0.28 * np.clip(nrm @ LIGHT, 0, 1) / LIGHT[2]
        lam = np.clip(lam, 0.55, 1.06)
        lam[back] *= 0.85
        img[ys, xs] = np.clip(col * lam[:, None], 0, 255).astype(np.uint8)
    return img


def towel_texture(first, mask, cam, V0):
    """texture = first frame with the towel colour pushed outward past the mask border; per-vertex uv."""
    m = (mask > 127).astype(np.uint8)
    tex = first.copy()
    # extend towel colours outside the mask so that edge texels stay orange
    inv = (1 - m).astype(np.uint8)
    tex = cv2.inpaint(tex, cv2.dilate(m, np.ones((15, 15), np.uint8)) & inv, 7, cv2.INPAINT_TELEA)
    uv = cam.project(V0)[:, :2] - 0.5
    return tex, uv


def novel_camera(cam_cls_lookat, P):
    return cam_cls_lookat([1.25, -1.05, 0.75], [0.45, -0.25, 0.05], 520.0)


def table_background(cam, w=W_IMG, h=H_IMG):
    """synthetic floor/table image for the novel view: light grey plane with a faint grid."""
    ys, xs = np.mgrid[0:h, 0:w]
    d = np.stack([(xs + 0.5 - cam.K[0, 2]) / cam.K[0, 0], (ys + 0.5 - cam.K[1, 2]) / cam.K[1, 1], np.ones_like(xs, float)], -1)
    d = d @ cam.R
    s = -cam.C[2] / np.where(np.abs(d[..., 2]) < 1e-9, -1e-9, d[..., 2])
    hit = s > 0
    X = cam.C[0] + s * d[..., 0]; Y = cam.C[1] + s * d[..., 1]
    img = np.zeros((h, w, 3), np.uint8); img[:] = (70, 60, 55)
    g = (np.abs((X * 10) - np.round(X * 10)) < 0.02) | (np.abs((Y * 10) - np.round(Y * 10)) < 0.02)
    base = np.clip(205 - 25 * np.sqrt((X - 0.4) ** 2 + (Y + 0.25) ** 2), 120, 210)
    for c in range(3):
        ch = np.where(hit, base - 25 * g, 70 if c else 80)
        img[..., c] = ch
    return img


def render_videos(OUT, first, mask, cam, robot, V, F, tris, B, P):
    import imageio
    from sim import robot_tris_frame, look_at_camera
    tex, uv = towel_texture(first, mask, cam, V[0])
    bg = make_background(first, mask, cam, robot, F, lambda k: robot_tris_frame(robot, k, F, B))
    ncam = novel_camera(look_at_camera, P)
    nbg = table_background(ncam)
    w1 = imageio.get_writer(os.path.join(OUT, 'camera.mp4'), fps=10, codec='libx264', quality=8, macro_block_size=1)
    w2 = imageio.get_writer(os.path.join(OUT, 'novel.mp4'), fps=10, codec='libx264', quality=8, macro_block_size=1)
    for k in range(len(V)):
        rt, rc = robot_tris_frame(robot, k, F, B)
        im = shade_scene(cam, V[k], tris, uv, tex, rt, rc, bg, cam.C)
        w1.append_data(im[:, :, ::-1])
        im2 = shade_scene(ncam, V[k], tris, uv, tex, rt, rc, nbg, ncam.C)
        cv2.putText(im2, 'novel view', (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        w2.append_data(im2[:, :, ::-1])
    w1.close(); w2.close()
