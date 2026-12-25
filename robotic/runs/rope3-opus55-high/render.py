"""--render: camera.mp4 (recorded view) and novel.mp4 (a second viewpoint)."""
import os
import numpy as np
import cv2
from raster import Raster
from robot import robot_parts, draw_parts
from scene import look_at_camera, PAPER, chain_points

ROPE_COL = (118, 168, 178)   # BGR, pale yellow rope
NUT_COL = (35, 35, 38)


def _writer(path, w=640, h=480, fps=10):
    try:
        import imageio_ffmpeg
        gen = imageio_ffmpeg.write_frames(path, (w, h), fps=fps, codec='libx264', pix_fmt_out='yuv420p',
                                          macro_block_size=8, quality=7)
        gen.send(None)

        class W:
            def write(self, bgr):
                gen.send(np.ascontiguousarray(bgr[..., ::-1]))

            def close(self):
                gen.close()
        return W()
    except Exception:
        vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))

        class W2:
            def write(self, bgr):
                vw.write(bgr)

            def close(self):
                vw.release()
        return W2()


def clean_background(img, mask, cam, J0, g0):
    """first frame without the rope and (roughly) without the robot, by inpainting"""
    ras = Raster(cam, want_color=False)
    draw_parts(ras, robot_parts(J0, g0), ident=2)
    rob = (ras.id == 2).astype(np.uint8)
    rob = cv2.dilate(rob, np.ones((9, 9), np.uint8))
    rope = cv2.dilate((mask > 0).astype(np.uint8), np.ones((7, 7), np.uint8))
    hole = ((rob > 0) | (rope > 0)).astype(np.uint8)
    small = cv2.resize(img, (320, 240), interpolation=cv2.INTER_AREA)
    hs = cv2.resize(hole, (320, 240), interpolation=cv2.INTER_NEAREST)
    fill = cv2.inpaint(small, hs, 7, cv2.INPAINT_TELEA)
    fill = cv2.resize(fill, (640, 480), interpolation=cv2.INTER_LINEAR)
    fill = cv2.GaussianBlur(fill, (5, 5), 0)
    out = img.copy()
    out[hole > 0] = fill[hole > 0]
    # the rope alone can be inpainted at full resolution for a sharper table
    if True:
        r_only = ((rope > 0) & (rob == 0)).astype(np.uint8)
        full = cv2.inpaint(img, r_only, 5, cv2.INPAINT_TELEA)
        out[r_only > 0] = full[r_only > 0]
    return out


def table_valid(img, mask, cam, J0, g0):
    """pixels of the first frame that show the bare table top (not the wall, robot or rope)"""
    H, W = img.shape[:2]
    ys, xs = np.mgrid[0:H, 0:W]
    ok = ys > 104 + 0.05 * (xs - 250)          # below the back-splash edge of this set-up
    ok &= ~((xs < 270) & (ys < 200))           # robot base / cables corner
    ras = Raster(cam, want_color=False)
    draw_parts(ras, robot_parts(J0, g0), ident=2)
    ok &= cv2.dilate((ras.id == 2).astype(np.uint8), np.ones((25, 25), np.uint8)) == 0
    ok &= cv2.dilate((mask > 0).astype(np.uint8), np.ones((9, 9), np.uint8)) == 0
    return ok


def table_texture(img, cam, z0, valid=None):
    """sample the table/paper appearance on a grid of the table plane from the first frame"""
    xs = np.linspace(-1.0, 1.0, 801)
    ys = np.linspace(-1.3, 0.7, 801)
    X, Y = np.meshgrid(xs, ys)
    Pw = np.stack([X, Y, np.full_like(X, z0)], -1)
    uv, z = cam.project(Pw.reshape(-1, 3))
    uv = uv.reshape(X.shape + (2,)).astype(np.float32)
    tex = cv2.remap(img, uv[..., 0], uv[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    ok = (uv[..., 0] >= 0) & (uv[..., 0] < 639) & (uv[..., 1] >= 0) & (uv[..., 1] < 479) & (z.reshape(X.shape) > 0)
    if valid is not None:
        vt = cv2.remap(valid.astype(np.uint8), uv[..., 0], uv[..., 1], cv2.INTER_NEAREST,
                       borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0
        ok &= vt
    # unseen table parts: granite-like speckle drawn from the seen (non-paper) table pixels
    pool = tex[ok & (tex.mean(-1) < 165)]
    if len(pool) < 50:
        pool = np.array([[150, 150, 150]], np.uint8)
    rng = np.random.default_rng(0)
    fill = pool[rng.integers(len(pool), size=X.shape)]
    fill = cv2.GaussianBlur(fill, (3, 3), 0)
    okf = cv2.GaussianBlur(ok.astype(np.float32), (7, 7), 0)[..., None]
    tex = (tex * okf + fill * (1 - okf)).astype(np.uint8)
    return tex, (xs[0], xs[-1], ys[0], ys[-1])


def draw_table(ras, tex, ext, z0):
    """textured table plane by inverse mapping every pixel onto the plane"""
    cam = ras.cam
    H, W = cam.h, cam.w
    ys, xs = np.mgrid[0:H, 0:W]
    uv = np.stack([xs.ravel(), ys.ravel()], 1).astype(float)
    P = cam.backproject_plane(uv, z0)
    d = P - cam.center
    depth = (cam.to_cam(P))[:, 2]
    ok = depth > 0
    x0, x1, y0, y1 = ext
    tx = (P[:, 0] - x0) / (x1 - x0) * (tex.shape[1] - 1)
    ty = (P[:, 1] - y0) / (y1 - y0) * (tex.shape[0] - 1)
    col = cv2.remap(tex, tx.reshape(H, W).astype(np.float32), ty.reshape(H, W).astype(np.float32), cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REPLICATE)
    sky = np.array([200, 205, 210], np.float32)
    dist = np.linalg.norm(d, axis=1).reshape(H, W)
    fade = np.clip((dist - 0.7) / 0.6, 0, 1)[..., None]
    img = col.astype(np.float32) * (1 - fade) + sky * fade
    img[~ok.reshape(H, W)] = sky
    ras.col[:] = img
    z = np.where(ok, depth, np.inf).reshape(H, W).astype(np.float32)
    ras.z[:] = z


def render_videos(OUT, img, mask, cam, states, rope, sim, robot):
    from sim import rope_primitives, draw_rope, P
    J0, g0 = states[0]['J'], states[0]['g']
    bg = clean_background(img, mask, cam, J0, g0)
    # ---------- recorded viewpoint
    w = _writer(os.path.join(OUT, 'camera.mp4'))
    for st in states:
        ras = Raster(cam, background=bg)
        ras.z[:] = 10.0
        draw_parts(ras, robot_parts(st['J'], st['jaw'] / sim_jawk()), ident=2)
        draw_rope(ras, rope_primitives(st, rope, sim.seg_len, sim.knots), ident=1, color=ROPE_COL, bead_color=NUT_COL)
        w.write(ras.image())
    w.close()
    # ---------- novel viewpoint: from the front-right, higher up
    tex, ext = table_texture(bg, cam, P['table_z'] - 0.0075, table_valid(img, mask, cam, J0, g0))
    ncam = look_at_camera(eye=(0.42, -0.62, 0.36), target=(0.0, -0.22, 0.05), f=470.0)
    w = _writer(os.path.join(OUT, 'novel.mp4'))
    base = Raster(ncam)
    draw_table(base, tex, ext, P['table_z'] - 0.0075)
    for st in states:
        ras = Raster(ncam)
        ras.col[:] = base.col; ras.z[:] = base.z
        draw_parts(ras, robot_parts(st['J'], st['jaw'] / sim_jawk()), ident=2)
        draw_rope(ras, rope_primitives(st, rope, sim.seg_len, sim.knots), ident=1, color=ROPE_COL, bead_color=NUT_COL)
        im = ras.image()
        cv2.putText(im, 'novel view (simulated)', (10, 470), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (40, 40, 40), 1, cv2.LINE_AA)
        w.write(im)
    w.close()


def sim_jawk():
    from scene import JAW_K
    return JAW_K
