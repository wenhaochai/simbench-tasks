"""Videos of one simulation run: the recorded camera and a different viewpoint.

The only picture used is the given first frame: the band and the resting arm are painted out of it, and the result is the
static background of the camera view and the texture of the table in the other view."""
import os
import numpy as np, cv2, imageio_ffmpeg
from world import *
from mesh import *

SS = 2   # supersampling

def scaled(cam):
    R, t, f = cam
    return R, t, f * SS

def rasterise(cam, parts):
    """parts: (triangles, colour, flat). Returns id image, shade image and colour table."""
    c = Canvas(640 * SS, 480 * SS)
    colors = [np.zeros(3)]
    for tr, col, flat in parts:
        colors.append(col)
        n = np.cross(tr[:, 1] - tr[:, 0], tr[:, 2] - tr[:, 0])
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
        lit = np.abs(n @ LIGHT)
        c.draw(scaled(cam), tr, len(colors) - 1, 0.82 + 0.18 * lit if flat else 0.55 + 0.45 * lit, centre=(320 * SS, 240 * SS))
    return c, np.array(colors)

def paint(c, colors, bg_big):
    img = bg_big.copy()
    m = c.id > 0
    img[m] = np.clip(colors[c.id[m]] * c.shade[m, None], 0, 255)
    return cv2.resize(img, (640, 480), interpolation=cv2.INTER_AREA).round().astype(np.uint8)

def clean_background(P, first_bgr, mask, joints, grip):
    cam = camera(P)
    robot = Canvas()
    for tr, _ in robot_mesh(P, joints[0], grip[0]):
        robot.draw(cam, tr, 1)
    hsv = cv2.cvtColor(first_bgr, cv2.COLOR_BGR2HSV)
    purple = (hsv[..., 0] > 108) & (hsv[..., 0] < 155) & (hsv[..., 1] > 80)
    near = cv2.dilate((robot.id > 0).astype(np.uint8), np.ones((31, 31), np.uint8)) > 0
    hole = (near & (purple | (robot.id > 0))) | (cv2.dilate(mask.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0)
    hole = cv2.dilate(hole.astype(np.uint8), np.ones((5, 5), np.uint8))
    return cv2.inpaint(first_bgr, hole, 5, cv2.INPAINT_TELEA)

def look_at(eye, target, f):
    eye = np.array(eye, float)
    z = np.array(target, float) - eye; z /= np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1]); x /= np.linalg.norm(x)
    R = np.stack([x, np.cross(z, x), z])
    return R, -R @ eye, f

def novel_background(P, cam2, bg_bgr):
    """Sky gradient plus the table, textured from the cleaned first frame."""
    cam = camera(P)
    pil = Canvas()
    for tr, _ in pillar_mesh(P):
        pil.draw(cam, tr, 1)
    hsv = cv2.cvtColor(bg_bgr, cv2.COLOR_BGR2HSV)
    green = (hsv[..., 0] > 55) & (hsv[..., 0] < 95) & (hsv[..., 1] > 120) & (hsv[..., 2] > 60)
    hole = cv2.dilate(((pil.id > 0) | green).astype(np.uint8), np.ones((15, 15), np.uint8))
    tex = cv2.inpaint(bg_bgr, hole, 5, cv2.INPAINT_TELEA)
    out = np.tile(np.linspace(175, 95, 480)[:, None, None], (1, 640, 3))
    u, v = np.meshgrid(np.arange(640.), np.arange(480.))
    R, t, f = cam2
    eye = -R.T @ t
    d = np.stack([(u - 320) / f, (v - 240) / f, np.ones_like(u)], -1) @ R
    s = (P['zf'] - eye[2]) / np.minimum(d[..., 2], -1e-6)
    X = eye + d * s[..., None]
    floor = (d[..., 2] < -1e-3) & (X[..., 0] < P['xw']) & (X[..., 0] > -0.1) & (np.abs(X[..., 1]) < 0.42)
    uv = project(cam, X).astype(np.float32)
    samp = cv2.remap(tex, uv[..., 0], uv[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    wood = np.median(bg_bgr[:, 20:80].reshape(-1, 3), axis=0) * 0.92
    inside = (uv[..., 0] >= 0) & (uv[..., 0] < 640) & (uv[..., 1] >= 0) & (uv[..., 1] < 480)
    out[floor] = wood
    out[floor & inside] = samp[floor & inside]
    return out.astype(np.uint8)

def writer(path):
    w = imageio_ffmpeg.write_frames(path, (640, 480), fps=10, codec='libx264', pix_fmt_in='bgr24', quality=7,
                                    macro_block_size=8, output_params=['-threads', '1'], ffmpeg_log_level='error')
    w.send(None)
    return w

def bgr(c):
    return np.asarray(c, float)[::-1]

def frames(P, X, joints, grip, first_bgr, mask):
    """Yields (camera view, novel view) for every frame."""
    cam = camera(P)
    cam2 = look_at([-0.02, -0.37, 0.33], [0.25, 0.01, 0.0], 640)
    bg = clean_background(P, first_bgr, mask, joints, grip)
    big = cv2.resize(bg, (640 * SS, 480 * SS)).astype(float)
    big2 = cv2.resize(novel_background(P, cam2, bg), (640 * SS, 480 * SS)).astype(float)
    pils = pillar_mesh(P)
    zf, xw = P['zf'], P['xw']
    def quad(p):
        p = np.array(p, float)
        return np.array([p[[0, 1, 2]], p[[0, 2, 3]]])
    wall = [(quad([[xw + .002, -0.17, zf], [xw + .002, 0.20, zf], [xw + .002, 0.20, 0.17], [xw + .002, -0.17, 0.17]]), bgr(DARK) * 0.6, True)]
    for y in np.arange(-0.15, 0.19, 0.03):
        for z in np.arange(zf + 0.02, 0.16, 0.03):
            wall.append((cylinder((xw + .001, y, z), (xw + .002, y, z), 0.0025, 8), bgr((8, 9, 10)), True))
    for i in range(len(X)):
        robot = [(tr, bgr(col), False) for tr, col in robot_mesh(P, joints[i], grip[i])]
        ribbon = [(band_mesh(P, X[i], cam), bgr(WHITE), True)]
        # recorded view: pillar pixels stay those of the photograph, they only hide what is behind them
        c, col = rasterise(cam, [(tr, np.zeros(3), True) for tr, _ in pils] + robot + ribbon)
        c.id[(c.id > 0) & (c.id <= len(pils))] = 0
        a = paint(c, col, big)
        ribbon2 = [(band_mesh(P, X[i], cam2), bgr(WHITE), True)]
        c, col = rasterise(cam2, wall + [(tr, bgr(cl), False) for tr, cl in pils] + robot + ribbon2)
        yield a, paint(c, col, big2)

def render(P, X, joints, grip, first_bgr, mask, outdir):
    w1, w2 = writer(os.path.join(outdir, 'camera.mp4')), writer(os.path.join(outdir, 'novel.mp4'))
    for a, b in frames(P, X, joints, grip, first_bgr, mask):
        w1.send(np.ascontiguousarray(a)); w2.send(np.ascontiguousarray(b))
    w1.close(); w2.close()
