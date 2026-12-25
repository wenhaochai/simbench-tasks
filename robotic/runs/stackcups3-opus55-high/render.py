"""Video rendering (camera view and a novel view) by analytic ray casting of the simulated scene."""
import os
import numpy as np
import cv2
from raycast import rays, cast, normals
from prims import robot_prims, cup_prims

H, W = 480, 640
LIGHT = np.array([0.12, -0.08, 1.0]); LIGHT /= np.linalg.norm(LIGHT)
ALB = {'cup': np.array([222, 228, 228.]), 'dark': np.array([28, 28, 30.]), 'silver': np.array([185, 185, 190.])}


class Writer:
    def __init__(self, path, fps=10):
        self.path = path; self.w = None
        try:
            import imageio_ffmpeg
            self.gen = imageio_ffmpeg.write_frames(path, (W, H), fps=fps, codec='libx264', pix_fmt_out='yuv420p',
                                                   macro_block_size=8, ffmpeg_log_level='error',
                                                   output_params=['-preset', 'veryfast', '-threads', '1', '-crf', '20'])
            self.gen.send(None); self.kind = 'ff'
        except Exception:
            self.kind = 'cv'
            self.w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (W, H))

    def add(self, bgr):
        if self.kind == 'ff': self.gen.send(np.ascontiguousarray(bgr[:, :, ::-1]))
        else: self.w.write(bgr)

    def close(self):
        if self.kind == 'ff': self.gen.close()
        else: self.w.release()


def look_at(eye, target, f=520.0, up=(0, 0, 1)):
    eye = np.asarray(eye, float); z = np.asarray(target, float) - eye; z /= np.linalg.norm(z)
    x = np.cross(z, up); x /= np.linalg.norm(x); y = np.cross(z, x)
    R = np.stack([x, y, z])  # world -> cam rows
    return dict(f=f, cx=W / 2, cy=H / 2, R=R, C=eye, k1=0.0)


def shade(prims, cls, o, D, t, idx, base):
    img = base.copy()
    N = normals(o, D, t, idx, prims)
    lam = np.clip(N @ LIGHT, 0, 1)
    V = -D
    Hh = LIGHT[None, :] + V; Hh /= np.linalg.norm(Hh, axis=1, keepdims=True)
    spec = np.clip((N * Hh).sum(1), 0, 1) ** 30
    for i, c in enumerate(cls):
        m = idx == i
        if not m.any(): continue
        a = ALB[c]
        ks = {'cup': 25, 'dark': 60, 'silver': 80}[c]
        img[m] = a[None, :] * (0.5 + 0.5 * lam[m, None]) + ks * spec[m, None]
    return img


def shadow_factor(P, L, prims, valid):
    """0.62 where the point P (on the table) sees an object toward the light L, else 1"""
    f = np.ones(len(P))
    if not valid.any(): return f
    O = P[valid] + L * 1e-4
    Dl = np.tile(L, (len(O), 1))
    t, idx = cast(O, Dl, prims)
    f[valid] = np.where(idx >= 0, 0.72, 1.0)
    return f


def frame_prims(P, cups_k, fing_k, q_k):
    cp = cup_prims(cups_k, P['cup'])
    rp, rc = robot_prims(q_k, fing_k, P['geo'], with_cls=True)
    return cp + rp, ['cup'] * len(cp) + rc


def render_view(P, cam, cups, fingers, qs, path, bg=None, table_tex=None, frames=None):
    """bg: background image for the recorded camera; table_tex: (img, cam0) to texture the table in a novel view"""
    vs, us = np.mgrid[0:H, 0:W]
    o, D = rays(cam, us.ravel().astype(float), vs.ravel().astype(float))
    tz = P['table_z']
    # table hit points
    with np.errstate(divide='ignore', invalid='ignore'):
        tt = (tz - o[2]) / D[:, 2]
    on_table = tt > 0
    Pt = o + D * np.where(on_table, tt, 0)[:, None]
    if bg is not None:
        base0 = bg.reshape(-1, 3).astype(float)
    else:
        base0 = np.full((H * W, 3), 120.0)
        img0, cam0 = table_tex
        from sim import project
        uv, z = project(cam0, Pt)
        ok = on_table & (z > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < W - 1) & (uv[:, 1] >= 0) & (uv[:, 1] < H - 1)
        samp = cv2.remap(img0, uv[:, 0].astype(np.float32).reshape(H, W), uv[:, 1].astype(np.float32).reshape(H, W),
                         cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).reshape(-1, 3).astype(float)
        # fade texture outside the recorded field of view to a plain table colour
        mean = img0.reshape(-1, 3).mean(0)
        base0[on_table] = mean
        base0[ok] = samp[ok]
        # sky / far
        base0[~on_table] = (200, 195, 190)
    wr = Writer(path) if frames is None else None
    outs = []
    # shadows at 1/8 resolution (soft anyway)
    S = 8
    sv, su = np.mgrid[0:H:S, 0:W:S]
    so, sD = rays(cam, su.ravel().astype(float) + (S - 1) / 2, sv.ravel().astype(float) + (S - 1) / 2)
    with np.errstate(divide='ignore', invalid='ignore'):
        stt = (tz - so[2]) / sD[:, 2]
    sval = stt > 0
    sP = so + sD * np.where(sval, stt, 0)[:, None]
    from sim import prim_bbox
    from raycast import hit
    pix = np.arange(H * W).reshape(H, W)
    for k in (range(len(cups)) if frames is None else frames):
        prims, cls = frame_prims(P, cups[k], fingers[k], qs[k])
        # ray cast, each primitive only inside its image bounding box
        t = np.full(H * W, np.inf); idx = np.full(H * W, -1)
        for i, p in enumerate(prims):
            b = prim_bbox(cam, p)
            if b is None:
                sel = pix.ravel()
            else:
                if not np.all(np.isfinite(b)): continue
                u0, v0 = max(int(b[0]), 0), max(int(b[1]), 0)
                u1, v1 = min(int(np.ceil(b[2])), W - 1), min(int(np.ceil(b[3])), H - 1)
                if u1 < u0 or v1 < v0: continue
                sel = pix[v0:v1 + 1, u0:u1 + 1].ravel()
            th = hit(o, D[sel], p)
            mm = th < t[sel]; t[sel[mm]] = th[mm]; idx[sel[mm]] = i
        sf = shadow_factor(sP, LIGHT, prims, sval).reshape(sv.shape).astype(np.float32)
        sf = cv2.GaussianBlur(cv2.resize(sf, (W, H), interpolation=cv2.INTER_LINEAR), (0, 0), 4)
        base = base0 * sf.reshape(-1, 1)
        img = shade(prims, cls, o, D, t, idx, base)
        im8 = np.clip(img, 0, 255).astype(np.uint8).reshape(H, W, 3)
        if wr is None: outs.append(im8)
        else: wr.add(im8)
    if wr is None: return outs
    wr.close()


def clean_background(first, mask0):
    """first frame with the cups (and their contact shadows) painted out with table texture"""
    m = cv2.dilate((mask0 > 0).astype(np.uint8), np.ones((25, 25), np.uint8))
    bg = cv2.inpaint(first, m, 15, cv2.INPAINT_TELEA).astype(np.float32)
    # re-add carpet-like texture: high-pass of the surrounding table, tiled by random shifts
    hp = first.astype(np.float32) - cv2.GaussianBlur(first.astype(np.float32), (0, 0), 3)
    rng = np.random.default_rng(0)
    ys, xs = np.nonzero(m)
    if len(ys):
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        hh, ww = y1 - y0, x1 - x0
        for _ in range(20):
            sy = rng.integers(0, H - hh); sx = rng.integers(0, W - ww)
            patch_m = m[sy:sy + hh, sx:sx + ww]
            if patch_m.any(): continue
            bg[y0:y1, x0:x1][m[y0:y1, x0:x1] > 0] += hp[sy:sy + hh, sx:sx + ww][m[y0:y1, x0:x1] > 0]
            break
    return np.clip(bg, 0, 255).astype(np.uint8)


NOVEL_EYE, NOVEL_TGT, NOVEL_F = (0.78, -0.40, 0.40), (0.27, 0.03, 0.15), 440


def render_videos(P, cam, first, mask0, cups, fingers, qs, OUT):
    bg = clean_background(first, mask0)
    render_view(P, cam, cups, fingers, qs, os.path.join(OUT, 'camera.mp4'), bg=bg)
    nov = look_at(NOVEL_EYE, NOVEL_TGT, f=NOVEL_F)
    render_view(P, nov, cups, fingers, qs, os.path.join(OUT, 'novel.mp4'), table_tex=(bg, cam))
