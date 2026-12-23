"""Videos: camera.mp4 (the recorded camera) and novel.mp4 (another viewpoint)."""
import numpy as np, cv2, imageio_ffmpeg
from scene import *

SIZE = 448

def clean_table(first, mask, robot, lag):
    """The first frame with the beads and both brushes painted out."""
    cam = Camera()
    hole = cv2.dilate(mask.astype(np.uint8) * 255, np.ones((7, 7), np.uint8))
    rob = np.zeros((224, 224), np.uint8)
    for arm in (0, 1):
        draw_solids(rob, cam, robot_solids(robot, arm, lag), color=255)
    rob = cv2.dilate(rob, np.ones((13, 13), np.uint8))
    # brush pixels of the real image: bright or unsaturated pixels next to the drawn robot
    hsv = cv2.cvtColor(first, cv2.COLOR_RGB2HSV)
    notblue = ((hsv[..., 1] < 110) | (hsv[..., 0] < 75) | (hsv[..., 0] > 115)).astype(np.uint8) * 255
    near = cv2.dilate(rob, np.ones((21, 21), np.uint8))
    near[190:] = 0
    red = (((hsv[..., 0] < 10) | (hsv[..., 0] > 160)) & (hsv[..., 1] > 90)).astype(np.uint8) * 255
    hole = hole | rob | cv2.dilate(notblue & near, np.ones((5, 5), np.uint8)) | cv2.dilate(red, np.ones((5, 5), np.uint8))
    return cv2.inpaint(first, hole, 6, cv2.INPAINT_TELEA)

def draw_beads(img, cam, X, rad, draw_r, grains):
    """Each simulated bead is drawn as a small clump of granules covering the disc that masks.npz uses."""
    z = cam.depth(X)
    uv = cam.project(X)
    rr = draw_r * rad * cam.f / np.maximum(z, 0.05) * cam.size / 224.0
    ok = (z > 0.05) & (uv > -5).all(1) & (uv < cam.size + 5).all(1)
    idx = np.nonzero(ok)[0]
    idx = idx[np.argsort(-z[idx])]
    U = np.round(uv * 16).astype(int).tolist()
    R1 = np.round(rr * 16).astype(int).tolist()
    off, shade = grains
    for i in idx.tolist():
        (x, y), r = U[i], R1[i]
        sh = shade[i]
        cv2.circle(img, (x, y), r * 7 // 8, (int(215 * sh[0]), 4, int(32 * sh[0])), -1, cv2.LINE_AA, 4)
        for (ox, oy), s in zip(off[i], sh[1:]):
            c = (x + int(ox * r), y + int(oy * r))
            cv2.circle(img, c, r * 3 // 8, (min(255, int(238 * s)), int(10 * s), int(38 * s)), -1, cv2.LINE_AA, 4)

class Novel:
    """A view from the side of the table; the table texture is the cleaned first frame put on the table plane."""
    def __init__(self, table_img):
        centre = np.array([0.34, -0.27, TABLE + 0.02])
        self.cam = look_at(centre + np.array([0.50, -0.24, 0.46]), centre, 235.0, SIZE)
        c = self.cam
        ys, xs = np.mgrid[0:SIZE, 0:SIZE]
        u = (np.stack([xs, ys], -1).reshape(-1, 2) * 224.0 / SIZE - 112) / c.f
        d = np.c_[u, np.ones(len(u))] @ c.R
        t = (TABLE - c.pos[2]) / np.where(np.abs(d[:, 2]) < 1e-9, -1e-9, d[:, 2])
        X = c.pos + d * t[:, None]
        real = Camera()
        Q = X @ real.R.T + real.t
        uv = real.project(X)
        r2 = ((Q[:, :2] / np.maximum(Q[:, 2:], 0.03)) ** 2).sum(1)
        inside = (t > 0) & (Q[:, 2] > 0.05) & (r2 < 1.2) & (uv > 1).all(1) & (uv < 222).all(1)
        m = uv.astype(np.float32).reshape(SIZE, SIZE, 2)
        bg = cv2.remap(table_img, m[..., 0], m[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        out = np.zeros_like(bg)
        out[:] = (150, 150, 155)
        # the table outside the recorded picture
        onplane = (t > 0) & (X[:, 0] > -0.08) & (X[:, 0] < 0.66) & (X[:, 1] > -0.72) & (X[:, 1] < 0.14)
        out[onplane.reshape(SIZE, SIZE)] = (30, 140, 165)
        out[inside.reshape(SIZE, SIZE)] = bg[inside.reshape(SIZE, SIZE)]
        self.background = out

def writer(path, size):
    w = imageio_ffmpeg.write_frames(path, (size, size), fps=10, quality=8, macro_block_size=8,
                                    output_params=['-threads', '1'])
    w.send(None)
    return w

def render(out_dir, first, mask, robot, X, rad, draw_r, lag):
    table = clean_table(first, mask, robot, lag)
    cam = Camera(size=SIZE)
    nov = Novel(table)
    bg = cv2.resize(table, (SIZE, SIZE), interpolation=cv2.INTER_CUBIC)
    rng = np.random.default_rng(1)
    ang = rng.uniform(0, 2 * np.pi, (len(rad), 1)) + np.arange(5) * 2 * np.pi / 5
    dist = rng.uniform(0.45, 0.68, (len(rad), 5))
    grains = (np.stack([np.cos(ang) * dist, np.sin(ang) * dist], -1).tolist(), rng.uniform(0.82, 1.1, (len(rad), 6)).tolist())
    views = [('camera.mp4', cam, bg), ('novel.mp4', nov.cam, nov.background)]
    ws = [writer(f'{out_dir}/{n}', SIZE) for n, _, _ in views]
    for k in range(len(X)):
        solids = [s for arm in (0, 1) for s in robot_solids(robot, arm, k + lag)]
        for w, (_, c, back) in zip(ws, views):
            img = back.copy()
            # drawn size of the beads is slightly above their contact size, as fitted to the camera
            draw_beads(img, c, X[k], rad, draw_r, grains)
            draw_solids(img, c, solids)
            w.send(np.ascontiguousarray(img))
    for w in ws:
        w.close()
