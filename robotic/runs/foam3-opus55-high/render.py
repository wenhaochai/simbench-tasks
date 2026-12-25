"""Video rendering: camera.mp4 (recorded viewpoint) and novel.mp4 (another viewpoint)."""
import os
import numpy as np
import cv2
import scene as S

FPS = 10


def _writer(path, w, h):
    try:
        import imageio_ffmpeg
        wr = imageio_ffmpeg.write_frames(path, (w, h), fps=FPS, codec='libx264', pix_fmt_out='yuv420p',
                                         macro_block_size=8, quality=7)
        wr.send(None)
        return ('ff', wr)
    except Exception:
        return ('cv', cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*'mp4v'), FPS, (w, h)))


def _write(wr, rgb):
    kind, w = wr
    if kind == 'ff':
        w.send(np.ascontiguousarray(rgb))
    else:
        w.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))


def _close(wr):
    kind, w = wr
    if kind == 'ff':
        w.close()
    else:
        w.release()


NOVEL = dict(lookat=np.array([0.45, 0.0, 0.10]), distance=1.25, azimuth=-70.0, elevation=-22.0)


def novel_camera():
    """same viewpoint as NOVEL (free camera), as a rotation + eye for the software fallback."""
    tgt = NOVEL['lookat']
    az, el = np.radians(NOVEL['azimuth']), np.radians(NOVEL['elevation'])
    fwd = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    eye = tgt - NOVEL['distance'] * fwd
    z = tgt - eye
    z /= np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z])
    return R, eye


def background_from_first(first_bgr, mask_foam, robot_mask):
    """first frame with the box and the robot painted out (used behind the rendered scene)."""
    hole = cv2.dilate(mask_foam.astype(np.uint8), np.ones((9, 9), np.uint8))
    hole |= cv2.dilate(robot_mask.astype(np.uint8), np.ones((21, 21), np.uint8))
    return cv2.inpaint(first_bgr, hole * 255, 7, cv2.INPAINT_TELEA)


def render_videos(sc, rob, xpos, xmat, qbox, inp, out, robot_mask0=None):
    import mujoco
    m, d = sc.m, sc.d
    n = len(rob['t'])
    first = cv2.imread(os.path.join(inp, 'first.png'))
    mask0 = cv2.imread(os.path.join(inp, 'mask_foam.png'), cv2.IMREAD_GRAYSCALE) > 127
    qtraj = sc.qall
    try:
        renderer = mujoco.Renderer(m, S.H, S.W)
        gl = True
    except Exception:
        gl = False
    if robot_mask0 is None:
        robot_mask0 = np.zeros_like(mask0)
    bg = background_from_first(first, mask0, robot_mask0)
    bg_rgb = cv2.cvtColor(bg, cv2.COLOR_BGR2RGB)
    Rn, eyen = novel_camera()
    freecam = mujoco.MjvCamera()
    freecam.type = mujoco.mjtCamera.mjCAMERA_FREE
    freecam.lookat[:] = NOVEL['lookat']
    freecam.distance = NOVEL['distance']
    freecam.azimuth = NOVEL['azimuth']
    freecam.elevation = NOVEL['elevation']
    wr_c = _writer(os.path.join(out, 'camera.mp4'), S.W, S.H)
    wr_n = _writer(os.path.join(out, 'novel.mp4'), S.W, S.H)
    for i in range(n):
        d.qpos[:] = qtraj[i]
        mujoco.mj_forward(m, d)
        if gl:
            renderer.update_scene(d, camera='rec')
            rgb = renderer.render().copy()
            renderer.enable_segmentation_rendering()
            renderer.update_scene(d, camera='rec')
            seg = renderer.render()[..., 0].copy()
            renderer.disable_segmentation_rendering()
            obj = np.isin(seg, sc.foam_geoms + sc.robot_geoms)
            frame = bg_rgb.copy()
            frame[obj] = rgb[obj]
            # novel view: full synthetic render from a free camera
            renderer.update_scene(d, camera=freecam)
            nov = renderer.render().copy()
        else:
            frame, nov = _soft_render(sc, xpos[i], xmat[i], bg_rgb, Rn, eyen)
        cv2.putText(frame, f't={rob["t"][i]-rob["t"][0]:.1f}s sim', (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (255, 255, 0), 1, cv2.LINE_AA)
        cv2.putText(nov, 'novel view', (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 1, cv2.LINE_AA)
        _write(wr_c, frame)
        _write(wr_n, nov)
    _close(wr_c)
    _close(wr_n)


def _soft_render(sc, xpos, xmat, bg_rgb, Rn, eyen):
    """fallback without OpenGL: flat-shaded z-buffer render."""
    import raster
    out = []
    for (R, eye, base) in [(S.CAM_R, S.CAM_EYE, bg_rgb), (Rn, eyen, None)]:
        t = -R @ eye
        zb = np.full((S.H, S.W), np.inf)
        ib = np.full((S.H, S.W), -1, np.int32)
        geoms = sc.foam_geoms + sc.robot_geoms
        T, I = sc.world_tris(geoms, xpos, xmat)
        if base is None:
            tb = raster.box_mesh([0.75, 0.6, 0.01]) + [0.45, 0, S.TABLE_Z - 0.01]
            T = np.concatenate([T, tb])
            I = np.concatenate([I, np.full(len(tb), -2)])
        uv, z = S.project(T.reshape(-1, 3), R, t)
        P = np.c_[uv, z].reshape(-1, 3, 3)
        # shade by face normal
        nrm = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
        nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12
        shade = 0.45 + 0.55 * np.abs(nrm[:, 2])
        tid = np.arange(len(T))
        raster.rasterize(P, tid, zb, ib)
        img = (np.zeros((S.H, S.W, 3), np.uint8) + np.array([40, 40, 48], np.uint8)) if base is None else base.copy()
        hit = ib >= 0
        g = I[ib[hit]]
        col = np.where(np.isin(g, sc.foam_geoms)[:, None], [[240, 242, 250]],
                       np.where((g == -2)[:, None], [[180, 140, 100]], [[30, 30, 34]]))
        img[hit] = np.clip(col * shade[ib[hit]][:, None], 0, 255).astype(np.uint8)
        out.append(img)
    return out[0], out[1]
