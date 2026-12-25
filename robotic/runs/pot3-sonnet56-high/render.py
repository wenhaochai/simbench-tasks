"""Videos. camera.mp4: the input's first frame as background (robot and pot removed with the
stored clean plate), the simulated pot and the recorded robot drawn on top with the
z-buffer. novel.mp4: everything from the 3D model, seen from another place."""
import os
import numpy as np
import cv2
import imageio_ffmpeg
import params as P
import meshes
import masks
import raster
import physics

LIGHT = np.array([0.25, -0.55, 0.80])
LIGHT = LIGHT / np.linalg.norm(LIGHT)


def shade(tris, cols, cam, ambient=0.66, diffuse=0.42, spec=0.0):
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
    view = cam.pos - tris.mean(1)
    n *= np.where((n * view).sum(1) < 0, -1.0, 1.0)[:, None]     # face the camera
    k = ambient + diffuse * np.clip(n @ LIGHT, 0, 1)
    return np.clip(cols * k[:, None], 0, 255)


def draw(cam, depth, image, tris, cols, **kw):
    """Draw coloured triangles with the depth test into image; returns the touched pixels."""
    ids = np.full((cam.h, cam.w), -1, np.int32)
    raster.raster(cam, tris, depth, ids, np.arange(len(tris)))
    m = ids >= 0
    if m.any():
        image[m] = shade(tris, cols, cam, **kw)[ids[m]]
    return m


class Video:
    def __init__(self, path, size):
        self.w = imageio_ffmpeg.write_frames(path, size, fps=5, codec='libx264', pix_fmt_in='rgb24',
                                             pix_fmt_out='yuv420p', macro_block_size=8,
                                             output_params=['-crf', '17', '-threads', '1'])
        self.w.send(None)

    def add(self, bgr):
        self.w.send(np.ascontiguousarray(np.clip(bgr, 0, 255).astype(np.uint8)[:, :, ::-1]))

    def close(self):
        self.w.close()


def robot_parts(res, k):
    hp, R = res['hand_pos'][k], res['hand_mat'][k]
    gt, gc = meshes.gripper(*res['gap'][k])
    gt = masks.place(gt, hp, R)
    wrist = hp + R @ (P.GRIP + physics.tool_rotation().apply([0, 0, 2.75]))
    at, ac = meshes.arm(wrist, hp)
    return np.concatenate([gt, at]), np.concatenate([gc, ac])


def pot_mesh(first, mask, res):
    """Pot mesh whose colours are taken from the pot's pixels in the first frame."""
    pix = first[mask].astype(float) if mask.any() else np.zeros((0, 3))
    cols = dict(body=np.array(meshes.TEAL, float), band=np.array(meshes.TAN, float),
                inner=np.array(meshes.TEAL_IN, float))
    if len(pix) > 50:
        warm = pix[:, 2] - pix[:, 0]                      # red minus blue: wood against teal
        if (warm < 0).sum() > 30:
            cols['body'] = np.median(pix[warm < 0], 0)
            cols['inner'] = cols['body'] * 0.86
        if (warm > 8).sum() > 30:
            cols['band'] = np.median(pix[warm > 8], 0)
    t, c = meshes.pot(cols)
    # shade the pot at its start pose and scale its colours to match the first frame
    cam = raster.Camera(ss=1)
    drawn = np.zeros((cam.h, cam.w, 3), np.float32)
    seen = draw(cam, masks.static_depth(cam), drawn, masks.place(t, res['pot_pos'][0], res['pot_mat'][0]), c,
                ambient=0.72, diffuse=0.34) & mask
    if seen.sum() > 50:
        gain = first[seen].astype(float).mean(0) / np.maximum(drawn[seen].mean(0), 1.0)
        c = np.clip(c * np.clip(gain, 0.8, 1.35), 0, 255)
    return t, c


def background(first, mask, res, cam1):
    """First frame without robot and pot."""
    plate = cv2.imread(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'plate.png'))
    rt, _ = robot_parts(res, 0)
    d = np.zeros((cam1.h, cam1.w))
    raster.raster(cam1, rt, d)
    hole = cv2.dilate((d > 0).astype(np.uint8), np.ones((7, 7), np.uint8))
    hole |= cv2.dilate(mask.astype(np.uint8), np.ones((5, 5), np.uint8))
    # match the plate's brightness and colour to this recording
    keep = (hole == 0)
    gain = np.median((first[keep].astype(float) + 1) / (plate[keep].astype(float) + 1), 0)
    plate = np.clip(plate * gain, 0, 255)
    w = cv2.GaussianBlur(hole.astype(np.float32), (0, 0), 1.0)
    w = np.maximum(w, hole.astype(np.float32))[..., None]
    return first * (1 - w) + plate * w


def surface_below(pos):
    x, y, z = pos
    sx0, sy0, sx1, sy1, _ = P.SINK
    if sx0 < x < sx1 and sy0 < y < sy1:
        return P.Z_SINK
    return P.Z_COUNTER


def shadow(cam, static, pot_t, pos):
    """Soft contact shadow of the pot on whatever is below it."""
    z = surface_below(pos)
    flat = pot_t.copy()
    flat[..., 2] = z + 0.012
    height = max(pos[2] - z, 0.0)
    flat[..., 0] += 0.10 * height
    flat[..., 1] += 0.18 * height
    d = static.copy()
    ids = np.zeros((cam.h, cam.w), np.uint8)
    raster.raster(cam, flat, d, ids, np.ones(len(flat), np.uint8))
    a = cv2.GaussianBlur(ids.astype(np.float32), (0, 0), (1.2 + 0.8 * height) * cam.ss)
    return a * 0.30 / (1 + 0.35 * height)


def camera_video(path, res, first, mask):
    cam = raster.Camera(ss=3)
    cam1 = raster.Camera(ss=1)
    static = masks.static_depth(cam)
    bg = background(first, mask, res, cam1).astype(np.float32)
    bg_big = cv2.resize(bg, (cam.w, cam.h), interpolation=cv2.INTER_LINEAR)
    pt, pc = pot_mesh(first, mask, res)
    out = Video(path, (224, 224))
    for k in range(len(res['pot_pos'])):
        place = masks.place(pt, res['pot_pos'][k], res['pot_mat'][k])
        sh = shadow(cam, static, place, res['pot_pos'][k])
        sh = cv2.resize(sh, (224, 224), interpolation=cv2.INTER_AREA)
        base = bg * (1 - sh[..., None])
        d = static.copy()
        layer = np.zeros((cam.h, cam.w, 3), np.float32)
        rt, rc = robot_parts(res, k)
        m = draw(cam, d, layer, place, pc, ambient=0.72, diffuse=0.34)
        m |= draw(cam, d, layer, rt, rc, ambient=0.90, diffuse=0.20)
        a = cv2.resize(m.astype(np.float32), (224, 224), interpolation=cv2.INTER_AREA)[..., None]
        col = cv2.resize(layer * m[..., None], (224, 224), interpolation=cv2.INTER_AREA)
        frame = base * (1 - a) + col
        out.add(cv2.GaussianBlur(frame.astype(np.float32), (0, 0), 0.35))
    out.close()


def novel_camera(ss=2):
    return raster.Camera.look_at((11.8, -3.6, 5.4), (3.1, 3.0, -0.45), f=900, size=448, ss=ss)


def novel_video(path, res, first, mask):
    cam = novel_camera()
    sky = np.linspace(0, 1, cam.h)[:, None, None]
    canvas = (np.array((120, 116, 112.0)) * (1 - sky) + np.array((78, 74, 72.0)) * sky) * np.ones((1, cam.w, 1))
    canvas = canvas.astype(np.float32)
    static = np.zeros((cam.h, cam.w))
    for part in (meshes.cabinet(), meshes.counter_top(), meshes.sink_bowl(), meshes.sink_rim(), meshes.stove()):
        draw(cam, static, canvas, *part)
    pt, pc = pot_mesh(first, mask, res)
    out = Video(path, (448, 448))
    for k in range(len(res['pot_pos'])):
        place = masks.place(pt, res['pot_pos'][k], res['pot_mat'][k])
        img = canvas.copy()
        sh = shadow(cam, static, place, res['pot_pos'][k])
        img *= (1 - sh[..., None])
        d = static.copy()
        draw(cam, d, img, place, pc)
        draw(cam, d, img, *robot_parts(res, k), ambient=0.74, diffuse=0.30)
        out.add(cv2.resize(img, (448, 448), interpolation=cv2.INTER_AREA))
    out.close()
