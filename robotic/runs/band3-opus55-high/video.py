"""Videos of the simulated run: camera.mp4 (recording camera) and novel.mp4 (another viewpoint).

Everything moving is rendered from the simulation state (robot boxes from forward kinematics,
band ribbon from the simulated nodes).  For camera.mp4 the static background (table, board,
pegs) is the first frame with the band and the robot painted out; static pegs still occlude
moving things through the peg depth map.  novel.mp4 is fully synthetic.
"""
import numpy as np
import cv2

import scene as S
import render as R
from camera import Cam

W, H = 640, 480
LIGHT = np.array([0.3, -0.4, 1.0])
LIGHT /= np.linalg.norm(LIGHT)


# ----------------------------------------------------------------------------- helpers
def _purple(img):
    h = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    return (h[..., 0] >= 108) & (h[..., 0] <= 152) & (h[..., 1] > 60) & (h[..., 2] > 50)


def _writer(path):
    try:
        import imageio_ffmpeg
        w = imageio_ffmpeg.write_frames(path, (W, H), fps=10, codec='libx264', pix_fmt_out='yuv420p',
                                        macro_block_size=16, ffmpeg_log_level='error')
        w.send(None)

        def send(frame_bgr):
            w.send(np.ascontiguousarray(frame_bgr[..., ::-1]))

        return send, w.close
    except Exception:
        vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*'mp4v'), 10, (W, H))
        return vw.write, vw.release


def _shade(V, F, base, light=LIGHT, two_sided=True):
    """per-triangle BGR colours with Lambert shading"""
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    d = n @ light
    d = np.abs(d) if two_sided else np.clip(d, 0, 1)
    k = 0.35 + 0.65 * d
    return np.clip(np.asarray(base, float)[None] * k[:, None], 0, 255)


class Layer:
    """accumulates triangles with colours, then rasterises into colour + depth"""

    def __init__(self):
        self.P, self.Z, self.F, self.C = [], [], [], []
        self.n = 0

    def add(self, cam, V, F, colours):
        uv, z = cam.project(V)
        self.P.append(uv)
        self.Z.append(z)
        self.F.append(F + self.n)
        self.C.append(colours)
        self.n += len(V)

    def draw(self, zbuf, img):
        if not self.F:
            return
        P = np.concatenate(self.P)
        Z = np.concatenate(self.Z)
        F = np.concatenate(self.F)
        C = np.concatenate(self.C)
        ib = np.full((H, W), -1, np.int64)
        R.raster_tris(P, Z, F, zbuf, ib, np.arange(len(F)))
        m = ib >= 0
        img[m] = C[ib[m]].astype(np.uint8)


def _robot_layer(layer, cam, meshes, colour=(200, 60, 95)):
    for V, F in meshes:
        layer.add(cam, V, F, _shade(V, F, colour))


def _band_layer(layer, cam, x, N, colour=(235, 240, 240)):
    import scene as S
    A, B = x[:N], x[N:]
    w = S.BAND.get('render_widen', 0.0)
    if w:
        mid = 0.5 * (A + B)
        A, B = mid + (A - mid) * (1 + w), mid + (B - mid) * (1 + w)
    V = np.concatenate([A, B])
    i = np.arange(N)
    j = (i + 1) % N
    F = np.concatenate([np.c_[i, j, N + j], np.c_[i, N + j, N + i]])
    layer.add(cam, V, F, _shade(V, F, colour))


def _peg_meshes():
    import sim
    out = []
    for p0, ax, L, r in sim.peg_parts():
        out.append(R.cyl_mesh(p0, ax, L, r, 32))
    return out


# ----------------------------------------------------------------------------- views
def novel_camera():
    """oblique view from the front-left, looking at the peg board"""
    C = np.array([0.02, -0.42, 0.20])
    T = np.array([0.30, 0.0, 0.0])
    f = T - C
    f /= np.linalg.norm(f)
    r = np.cross(f, [0, 0, 1.0])
    r /= np.linalg.norm(r)
    d = np.cross(f, r)
    Rm = np.stack([r, d, f])
    rv, _ = cv2.Rodrigues(Rm)
    return Cam(np.r_[rv.ravel(), -Rm @ C, 520.0, 0.0, 0.0, 320, 240])


def _grid_quad(o, a, b, n):
    s = np.linspace(0, 1, n + 1)
    V = (o[None, None] + s[:, None, None] * a[None, None] + s[None, :, None] * b[None, None]).reshape(-1, 3)
    F = []
    for i in range(n):
        for j in range(n):
            k = i * (n + 1) + j
            F += [[k, k + 1, k + n + 2], [k, k + n + 2, k + n + 1]]
    return V, np.array(F)


def _static_novel(cam):
    img = np.full((H, W, 3), (205, 200, 195), np.uint8)
    zb = np.full((H, W), np.inf)
    L = Layer()
    tz = S.TABLE_Z
    # table
    V, F = _grid_quad(np.array([-0.1, -0.45, tz]), np.array([0.55, 0, 0]), np.array([0, 0.9, 0]), 16)
    L.add(cam, V, F, np.tile([[70, 72, 74]], (len(F), 1)).astype(float))
    # board (vertical plane at BOARD_X)
    bx = S.BOARD_X
    V, F = _grid_quad(np.array([bx, -0.25, tz]), np.array([0, 0.5, 0]), np.array([0, 0, 0.3]), 8)
    L.add(cam, V, F, np.tile([[40, 40, 42]], (len(F), 1)).astype(float))
    for V, F in _peg_meshes():
        L.add(cam, V, F, _shade(V, F, (90, 190, 40)))
    # subdivide big quads would be nicer; the rasteriser handles large triangles fine
    L.draw(zb, img)
    return img, zb


def _static_camera(cam, first, mask_band, robot0=None):
    m = cv2.dilate(_purple(first).astype(np.uint8), np.ones((9, 9), np.uint8))
    m |= cv2.dilate((mask_band > 0).astype(np.uint8), np.ones((15, 15), np.uint8))   # band + its shadow
    if robot0 is not None:
        # the robot as drawn in frame 0 (cables etc. are not purple), generously dilated
        zr = np.full((H, W), np.inf)
        for V, F in robot0:
            uv, z = cam.project(V)
            R.raster_tris(uv, z, F, zr)
        m |= cv2.dilate(np.isfinite(zr).astype(np.uint8), np.ones((25, 25), np.uint8))
    bg = cv2.inpaint(first, m, 7, cv2.INPAINT_TELEA)
    zb = np.full((H, W), np.inf)
    for V, F in _peg_meshes():
        uv, z = cam.project(V)
        R.raster_tris(uv, z, F, zb)
    return bg, zb


def render_all(OUT, cam, first, mask_band, states, FRs, FJs, N):
    import os
    import sim
    ncam = novel_camera()
    bg_c, zs_c = _static_camera(cam, first, mask_band, sim.robot_meshes(FRs[0], FJs[0]))
    bg_n, zs_n = _static_novel(ncam)
    send_c, close_c = _writer(os.path.join(OUT, 'camera.mp4'))
    send_n, close_n = _writer(os.path.join(OUT, 'novel.mp4'))
    for f in range(len(states)):
        meshes = sim.robot_meshes(FRs[f], FJs[f])
        for cm, bg, zs, send in ((cam, bg_c, zs_c, send_c), (ncam, bg_n, zs_n, send_n)):
            img = bg.copy()
            zb = zs.copy()
            L = Layer()
            _robot_layer(L, cam=cm, meshes=meshes)
            _band_layer(L, cm, states[f], N)
            L.draw(zb, img)
            cv2.putText(img, '%.1f s' % (f * 0.1), (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            send(img)
    close_c()
    close_n()
