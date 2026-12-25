"""Video rendering (recorded camera with first-frame texture, and a novel viewpoint)."""
import numpy as np, math, cv2
import mujoco
from render import raster


def undistort_rays(cam, H=480, W=640):
    u, v = np.meshgrid(np.arange(W) + 0.0, np.arange(H) + 0.0)
    x = (u - cam.cx) / cam.f; y = (v - cam.cy) / cam.f
    xu, yu = x.copy(), y.copy()
    for _ in range(15):
        d = 1 + cam.k1 * (xu * xu + yu * yu); xu = x / d; yu = y / d
    rc = np.stack([xu, yu, np.ones_like(xu)], -1)
    return rc @ cam.R   # world directions (not normalised)


def tri_buffers(cam, T, H=480, W=640):
    uv = cam.proj(T.reshape(-1, 3)).reshape(-1, 3, 2)
    z = cam.tocam(T.reshape(-1, 3))[:, 2].reshape(-1, 3)
    return raster(uv, z, np.arange(len(T)), H, W)


def write_video(path, frames, fps=10):
    try:
        import imageio_ffmpeg
        h, w = frames[0].shape[:2]
        wr = imageio_ffmpeg.write_frames(path, (w, h), fps=fps, codec='libx264', pix_fmt_out='yuv420p', macro_block_size=8, quality=7)
        wr.send(None)
        for f in frames:
            wr.send(np.ascontiguousarray(f[:, :, ::-1]))
        wr.close()
    except Exception:
        h, w = frames[0].shape[:2]
        vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
        for f in frames: vw.write(f)
        vw.release()


def geom_colors(m):
    """synthetic colours (BGR) per geom"""
    col = np.zeros((m.ngeom, 3))
    for g in range(m.ngeom):
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ''
        b = m.geom_bodyid[g]; bname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or ''
        if name.startswith('rope'): c = (235, 235, 235)
        elif name in ('palm',) or name.startswith('jaw'): c = (40, 100, 235)
        elif bname in ('pan', 'upper', 'fore', 'wrist', 'hand') or name == 'rbase': c = (45, 45, 50)
        elif name == 'drawer': c = (200, 170, 90)
        elif name.startswith('qd'): c = (55, 80, 110)
        elif name == 'door_front': c = (150, 175, 190)
        elif bname in ('box', 'door'): c = (125, 160, 190)
        else: c = (128, 128, 128)
        col[g] = c
    return col


LIGHT = np.array([0.35, -0.45, 0.82]); LIGHT /= np.linalg.norm(LIGHT)


def shade_tris(T, base):
    n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    s = 0.45 + 0.55 * np.abs(n @ LIGHT)
    return np.clip(base * s[:, None], 0, 255)


class CameraRenderer:
    """Renders the recorded camera view: background = first frame with the movable things removed,
    box/door faces textured from the first frame where they were visible, everything else shaded."""

    def __init__(s, cam, first, GM, m, st0, geoms):
        s.cam, s.first, s.GM, s.m, s.geoms = cam, first, GM, m, geoms
        s.rays = undistort_rays(cam)
        s.col = geom_colors(m)
        s.st0 = st0
        T0, I0 = GM.world_tris(st0['geom_xpos'], st0['geom_xmat'], geoms)
        zb0, tb0 = tri_buffers(cam, T0)
        s.id0 = np.where(tb0 >= 0, I0[np.maximum(tb0, 0)], -1)
        s.zb0 = zb0
        # textured = geoms of box and door bodies (not the rope / robot)
        s.tex_ok = np.zeros(m.ngeom, bool)
        for g in geoms:
            bname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g]) or ''
            if bname in ('box', 'door'): s.tex_ok[g] = True
        # background: remove everything rendered at frame 0 (dilated) + dark/orange robot pixels near it
        movable = s.id0 >= 0
        rob = np.zeros_like(movable)
        ROBOT = ('pan', 'upper', 'fore', 'wrist', 'hand', 'jaw_a', 'jaw_b')
        for g in geoms:
            bname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g]) or ''
            gname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ''
            if bname in ROBOT or gname == 'rbase': rob |= s.id0 == g
        rob = cv2.dilate(rob.astype(np.uint8), np.ones((31, 31), np.uint8)) > 0
        hsv = cv2.cvtColor(first, cv2.COLOR_BGR2HSV)
        darkor = ((hsv[..., 2] < 90) | ((hsv[..., 1] > 120) & ((hsv[..., 0] < 20) | (hsv[..., 0] > 170))))
        ys, xs = np.nonzero(rob)
        box_r = np.zeros_like(rob)
        if len(xs):
            box_r[max(ys.min() - 10, 0):min(ys.max() + 10, 479), max(xs.min() - 10, 0):min(xs.max() + 10, 639)] = True
        robmask = rob | (darkor & box_r)
        robmask[min(475, int(np.percentile(ys, 99)) if len(ys) else 479):, :] &= False
        hole = (cv2.dilate(movable.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) | robmask
        small = cv2.resize(first, (320, 240)); hs = cv2.resize(hole.astype(np.uint8), (320, 240), interpolation=cv2.INTER_NEAREST)
        bg = cv2.inpaint(small, hs, 5, cv2.INPAINT_TELEA)
        bg = cv2.resize(bg, (640, 480), interpolation=cv2.INTER_LINEAR)
        s.bg = np.where(hole[..., None], bg, first)

    def frame(s, st):
        m = s.m
        T, I = s.GM.world_tris(st['geom_xpos'], st['geom_xmat'], s.geoms)
        zb, tb = tri_buffers(s.cam, T)
        img = s.bg.copy()
        hit = tb >= 0
        if not hit.any(): return img
        tri = tb[hit]; gid = I[tri]
        base = s.col[gid]
        Ts = shade_tris(T, np.ones((len(T), 3)))[:, 0]
        colr = base * Ts[tri][:, None]
        # texture lookup for box/door geoms
        tex = s.tex_ok[gid]
        if tex.any():
            ys, xs = np.nonzero(hit)
            ys, xs, tri_t, g_t = ys[tex], xs[tex], tri[tex], gid[tex]
            A = T[tri_t, 0]; nrm = np.cross(T[tri_t, 1] - A, T[tri_t, 2] - A)
            r = s.rays[ys, xs]
            den = np.einsum('ij,ij->i', nrm, r)
            sdist = np.einsum('ij,ij->i', nrm, A - s.cam.C) / np.where(np.abs(den) < 1e-12, 1e-12, den)
            X = s.cam.C + sdist[:, None] * r
            gp = st['geom_xpos'][g_t]; gM = st['geom_xmat'][g_t].reshape(-1, 3, 3)
            xl = np.einsum('nji,nj->ni', gM, X - gp)
            gp0 = s.st0['geom_xpos'][g_t]; gM0 = s.st0['geom_xmat'][g_t].reshape(-1, 3, 3)
            X0 = gp0 + np.einsum('nij,nj->ni', gM0, xl)
            p0 = s.cam.proj(X0)
            u0 = np.clip(np.round(p0[:, 0]).astype(int), 0, 639); v0 = np.clip(np.round(p0[:, 1]).astype(int), 0, 479)
            inside = (p0[:, 0] >= 0) & (p0[:, 0] < 640) & (p0[:, 1] >= 0) & (p0[:, 1] < 480)
            vis = inside & (s.id0[v0, u0] == g_t)
            z0 = s.cam.tocam(X0)[:, 2]
            vis &= np.abs(z0 - s.zb0[v0, u0]) < 0.01
            sub = colr[tex]
            sub[vis] = s.first[v0[vis], u0[vis]]
            colr[tex] = sub
        img[hit] = np.clip(colr, 0, 255).astype(np.uint8)
        return img


class NovelRenderer:
    def __init__(s, cam, GM, m, geoms, W=640, H=480):
        s.cam, s.GM, s.m, s.geoms, s.W, s.H = cam, GM, m, geoms, W, H
        s.col = geom_colors(m)
        g = np.linspace(0, 1, H)[:, None, None]
        s.bg = (np.array([235, 225, 215]) * (1 - g) + np.array([200, 195, 190]) * g).astype(np.uint8) * np.ones((1, W, 1), np.uint8)
        # table quad
        L = 0.9
        c = np.array([0.0, 0.5, 0])
        V = np.array([[c[0] - L, c[1] - L, 0], [c[0] + L, c[1] - L, 0], [c[0] + L, c[1] + L, 0], [c[0] - L, c[1] + L, 0]])
        tris = []
        nn = 12
        for i in range(nn):
            for j in range(nn):
                a = c + np.array([-L + 2 * L * i / nn, -L + 2 * L * j / nn, 0]); dx = np.array([2 * L / nn, 0, 0]); dy = np.array([0, 2 * L / nn, 0])
                tris += [[a, a + dx, a + dx + dy], [a, a + dx + dy, a + dy]]
        s.table = np.array(tris)

    def frame(s, st):
        T, I = s.GM.world_tris(st['geom_xpos'], st['geom_xmat'], s.geoms)
        Tall = np.concatenate([s.table, T]); nT = len(s.table)
        uv = s.cam.proj(Tall.reshape(-1, 3)).reshape(-1, 3, 2); z = s.cam.tocam(Tall.reshape(-1, 3))[:, 2].reshape(-1, 3)
        cols = np.concatenate([np.tile([[60, 60, 65]], (nT, 1)), s.col[I]])
        cols = shade_tris(Tall, cols)
        # subtle checker (per cell, not per triangle)
        cell = (np.arange(nT) // 2)
        cols[:nT][((cell // 12) + (cell % 12)) % 2 == 1] *= 0.93
        img = s.bg.copy()
        raster(uv, z, np.arange(len(Tall)), s.H, s.W, img=img, colors=cols.astype(np.uint8))
        return img
