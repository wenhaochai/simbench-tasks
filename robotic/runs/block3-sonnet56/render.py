"""camera.mp4 and novel.mp4: the simulated states drawn with a small z-buffer renderer.
The only picture used is first.png of the run (table, curtain and colours)."""
import numpy as np, cv2, imageio_ffmpeg
from scipy.spatial.transform import Rotation as R
import core

S = 3            # supersampling
SIZE = 224
TABLE_EDGE_ROW = 105   # image row where the table meets the curtain

class Cam:
    def __init__(self, Rm, t, f):
        self.R, self.t, self.f = Rm, t, f
        self.C = -Rm.T @ t
    def project(self, X):
        Xc = X @ self.R.T + self.t
        return self.f * Xc[..., :2] / np.maximum(Xc[..., 2:], 0.1) + SIZE / 2, Xc[..., 2]

def look_at(C, target, f):
    z = target - C; z = z / np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1.0]); x /= np.linalg.norm(x)
    Rm = np.stack([x, np.cross(z, x), z])
    return Cam(Rm, -Rm @ C, f)

MAIN = Cam(core.CAM_R, core.CAM_t, core.FOCAL)

# ---------------- meshes: lists of (vertices, faces, colour RGB, shaded) ----------------
def extrude_y(outline, y0, y1):
    n = len(outline)
    V = np.array([[x, y, z] for y in (y0, y1) for x, z in outline], float)
    F = [[i, (i + 1) % n, (i + 1) % n + n, i + n] for i in range(n)]
    return V, F + [list(range(n)), list(range(2 * n - 1, n - 1, -1))]

def tube(a, b, r, n=16):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = (b - a) / np.linalg.norm(b - a)
    u = np.cross(d, [0, 1.0, 0] if abs(d[1]) < 0.9 else [1.0, 0, 0]); u /= np.linalg.norm(u)
    v = np.cross(d, u)
    ang = np.arange(n) * 2 * np.pi / n
    ring = r * (np.cos(ang)[:, None] * u + np.sin(ang)[:, None] * v)
    V = np.r_[a + ring, b + ring]
    F = [[i, (i + 1) % n, (i + 1) % n + n, i + n] for i in range(n)]
    return V, F + [list(range(n)), list(range(n, 2 * n))]

def ball(c, r, n=14, m=8):
    la = np.linspace(-np.pi / 2, np.pi / 2, m); lo = np.arange(n) * 2 * np.pi / n
    V = np.array([[r * np.cos(a) * np.cos(o), r * np.cos(a) * np.sin(o), r * np.sin(a)] for a in la for o in lo]) + c
    F = [[i * n + j, i * n + (j + 1) % n, (i + 1) * n + (j + 1) % n, (i + 1) * n + j] for i in range(m - 1) for j in range(n)]
    return V, F

WHITE, SILVER, BLACK, DARK, GREY = (255, 255, 250), (188, 196, 200), (22, 22, 24), (60, 62, 66), (170, 172, 172)

def gripper(P, gap):
    """Gripper parts in coordinates relative to the gripper position."""
    out = []
    face = [(-0.34, 0.62), (0.36, 0.62), (0.47, 0.68), (0.52, 0.82), (0.53, 1.20), (0.47, 1.66),
            (-0.40, 1.66), (-0.47, 1.30), (-0.50, 0.82), (-0.45, 0.68)]
    out.append((*extrude_y(face, -0.07, 0.42), WHITE, 0.25))
    out.append((*core.box((-0.46, -0.03, 0.44), (0.50, 0.30, 0.64)), BLACK, 0.5))
    for x, z, col in [(-0.34, 1.37, DARK), (0.34, 1.39, DARK), (-0.41, 1.19, DARK), (0.41, 1.21, DARK),
                      (-0.41, 0.86, DARK), (0.41, 0.88, DARK), (-0.46, 0.56, GREY), (0.56, 0.62, GREY),
                      (-0.34, 0.43, GREY), (0.45, 0.42, GREY)]:
        out.append((*tube((x, -0.085, z), (x, -0.06, z), 0.035 if col == DARK else 0.055, 8), col, 0.1))
    out.append((*tube((0.11, 0.17, 1.64), (0.12, 0.17, 1.72), 0.30), BLACK, 0.3))
    out.append((*tube((0.12, 0.17, 1.72), (0.12, 0.17, 2.36), 0.33, 24), SILVER, 0.9))
    out.append((*tube((-0.34, 0.1, 1.97), (-0.2, 0.1, 1.97), 0.05, 8), SILVER, 0.8))
    for side in (-1, 1):
        V, F = core.finger_boxes(P, side, gap)
        lo, hi = V.min(0), V.max(0)
        inner = hi[0] if side < 0 else lo[0]
        out.append((*core.box(lo, hi), BLACK, 0.4))
        out.append((*core.box((inner - 0.035, lo[1] - 0.012, lo[2] + 0.03), (inner + 0.035, lo[1], hi[2])), SILVER, 0.5))
    return out

def arm(p):
    """White arm, roughly: wrist above the gripper, a level forearm toward the base, then down to it."""
    wrist = p + [0.12, 0.17, 3.05]
    base = np.array([0.0, 0.4, 0.0])
    back = (base - wrist) * [1, 1, 0]; back /= np.linalg.norm(back)
    elbow = wrist + 1.45 * back + [0, 0, -0.05]
    shoulder = base + [0, 0, 1.4]
    out = [(*tube(p + [0.12, 0.17, 2.36], wrist, 0.38, 24), WHITE, 0.25), (*ball(wrist, 0.40), WHITE, 0.25)]
    for a, b, r in ((wrist, elbow, 0.38), (elbow, shoulder, 0.40), (shoulder, base + [0, 0, -0.3], 0.55)):
        out.append((*tube(a, b, r, 20), WHITE, 0.25))
    out.append((*ball(elbow, 0.62), WHITE, 0.25))
    out.append((*ball(shoulder, 0.62), WHITE, 0.25))
    return out

def scene(frame, P, block_colour):
    pos, Rb, gp, gR, gap = frame
    V, F = core.prism(P['r'], P['h'])
    parts = [(V @ Rb.T + pos, F, block_colour, 0.55)]
    parts += [(V @ gR.T + gp, F, c, k) for V, F, c, k in gripper(P, gap)]
    return parts + arm(gp)

# ---------------- drawing ----------------
LIGHT = np.array([-0.25, -0.55, 0.8]); LIGHT /= np.linalg.norm(LIGHT)

def shade(Vw, f, colour, k, cam, centre):
    a, b, c = Vw[f[0]], Vw[f[1]], Vw[f[2]]
    n = np.cross(b - a, c - a); n /= np.linalg.norm(n) + 1e-12
    if n @ (Vw[f].mean(0) - centre) < 0: n = -n
    lit = max(n @ LIGHT, 0)
    return np.clip(np.array(colour) * (1 - k + k * (0.45 + 0.8 * lit)), 0, 255)

def draw(cam, parts, background):
    zbuf = np.zeros((SIZE * S, SIZE * S)); ids = np.zeros((SIZE * S, SIZE * S), np.int32)
    colours = [(0, 0, 0)]
    for V, F, col, k in parts:
        uv, z = cam.project(V)
        if (z < 0.3).any(): continue
        uv = uv * S + (S - 1) / 2
        centre = V.mean(0)
        for f in F:
            colours.append(shade(V, f, col, k, cam, centre))
            core.raster(zbuf, ids, uv[f], z[f], len(colours) - 1)
    img = np.repeat(np.repeat(background, S, 0), S, 1).astype(np.float32)
    on = ids > 0
    img[on] = np.array(colours, np.float32)[ids[on]]
    return cv2.resize(img, (SIZE, SIZE), interpolation=cv2.INTER_AREA)

def shadow(img, cam, frame, P, zt):
    """Soft contact shadows of block and gripper on the table."""
    pos, Rb, gp, gR, gap = frame
    mask = np.zeros(img.shape[:2], np.float32)
    V, _ = core.prism(P['r'] * 1.15, P['h'])
    items = [(V @ Rb.T + pos, pos[2] - zt)]
    V2, _ = core.box((-0.45, -0.1, 0.0), (0.45, 0.35, 0.5))
    items.append((V2 + gp, gp[2] - zt))
    for W, height in items:
        W = W.copy(); W[:, 2] = zt
        uv, z = cam.project(W)
        if (z < 0.3).any(): continue
        m = np.zeros_like(mask)
        cv2.fillConvexPoly(m, cv2.convexHull(uv.astype(np.int32)), float(0.55 * np.exp(-max(height, 0) * 0.7)))
        mask = np.maximum(mask, m)
    mask = cv2.GaussianBlur(mask, (0, 0), 3)
    return img * (1 - mask[..., None])

# ---------------- background from the first frame ----------------
def clean_plate(rgb, frame0, P, block_mask):
    """first.png with robot and block painted out."""
    black = np.zeros((SIZE, SIZE, 3), np.float32)
    robot = draw(MAIN, scene(frame0, P, (255, 255, 255))[1:], black).sum(2) > 30
    near = cv2.dilate(robot.astype(np.uint8), np.ones((13, 13), np.uint8)) > 0
    bright = (rgb.min(2) > 120) & near
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    bright &= hsv[..., 1] < 90      # keep the blue tape
    top = np.zeros_like(near); top[:60, :75] = True
    bright |= (rgb.min(2) > 150) & (hsv[..., 1] < 70) & top
    hole = cv2.dilate(robot.astype(np.uint8), np.ones((5, 5), np.uint8)) | cv2.dilate(bright.astype(np.uint8), np.ones((5, 5), np.uint8))
    hole &= ~((hsv[..., 1] > 150) & (hsv[..., 0] > 90) & (hsv[..., 0] < 125)).astype(np.uint8) & 1
    near_block = cv2.dilate(block_mask.astype(np.uint8), np.ones((13, 13), np.uint8)) > 0
    reddish = near_block & (hsv[..., 1] > 110) & ((hsv[..., 0] < 25) | (hsv[..., 0] > 165))
    hole |= cv2.dilate((block_mask | reddish).astype(np.uint8), np.ones((7, 7), np.uint8))
    return cv2.inpaint(rgb, hole, 4, cv2.INPAINT_TELEA)

def block_colour(rgb, mask):
    core_px = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    return tuple(np.median(rgb[core_px if core_px.any() else mask], 0))

class Room:
    """Table plane and curtain wall, textured from the clean plate, for any viewpoint."""
    RES = 50.0   # texels per unit

    def __init__(self, plate, zt):
        self.zt = zt
        ray = MAIN.R.T @ np.array([0, (TABLE_EDGE_ROW - SIZE / 2) / MAIN.f, 1])
        self.yf = (MAIN.C + ray * (zt - MAIN.C[2]) / ray[2])[1]
        tcol = np.median(plate[180:, :].reshape(-1, 3), 0)
        ccol = np.median(plate[50:90, 130:].reshape(-1, 3), 0)
        big = cv2.resize(plate, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
        self.planes = []
        for origin, eu, ev, lu, lv, fill in (
                (np.array([-7.0, self.yf - 14, zt]), np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), 24.0, 14.0, tcol),
                (np.array([-7.0, self.yf, zt + 9]), np.array([1.0, 0, 0]), np.array([0, 0, -1.0]), 24.0, 9.0, ccol)):
            u = np.arange(int(lu * self.RES)) / self.RES; v = np.arange(int(lv * self.RES)) / self.RES
            X = origin + u[None, :, None] * eu + v[:, None, None] * ev
            uv, z = MAIN.project(X)
            uv = (uv * 4 + 1.5).astype(np.float32)
            tex = cv2.remap(big, uv[..., 0], uv[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT).astype(np.float32)
            inside = ((uv > 0) & (uv < SIZE * 4 - 1)).all(2).astype(np.float32)
            alpha = cv2.GaussianBlur(cv2.erode(inside, np.ones((25, 25), np.uint8)), (0, 0), 8)[..., None]
            tex = tex * alpha + fill.astype(np.float32) * (1 - alpha)
            self.planes.append((origin, eu, ev, tex))

    def view(self, cam):
        img = np.full((SIZE * S, SIZE * S, 3), 18, np.float32)
        K = np.array([[cam.f * S, 0, SIZE * S / 2], [0, cam.f * S, SIZE * S / 2], [0, 0, 1]])
        for origin, eu, ev, tex in self.planes[::-1]:
            H = K @ np.c_[cam.R @ eu / self.RES, cam.R @ ev / self.RES, cam.R @ origin + cam.t]
            warp = cv2.warpPerspective(tex, H, (SIZE * S, SIZE * S))
            m = cv2.warpPerspective(np.ones(tex.shape[:2], np.float32), H, (SIZE * S, SIZE * S))
            img = img * (1 - m[..., None]) + warp * m[..., None]
        return cv2.resize(img, (SIZE, SIZE), interpolation=cv2.INTER_AREA)

def write(path, frames):
    w = imageio_ffmpeg.write_frames(path, (SIZE, SIZE), fps=5, quality=8, macro_block_size=16)
    w.send(None)
    for f in frames:
        w.send(np.ascontiguousarray(np.clip(f, 0, 255).astype(np.uint8)))
    w.close()

def videos(out, frames, rgb, mask, P):
    zt = P['zc'] - P['h'] / 2
    col = block_colour(rgb, mask)
    plate = clean_plate(rgb, frames[0], P, mask).astype(np.float32)
    write(f'{out}/camera.mp4', (draw(MAIN, scene(f, P, col), shadow(plate, MAIN, f, P, zt)) for f in frames))
    room = Room(plate.astype(np.uint8), zt)
    target = np.array([3.7, -1.4, 0.7])
    a, e = np.radians(-38), np.radians(33)      # azimuth and elevation; the recording camera is near -90 and 28
    cam = look_at(target + 9.5 * np.array([np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.sin(e)]), target, 390.0)
    back = room.view(cam)
    write(f'{out}/novel.mp4', (draw(cam, scene(f, P, col), shadow(back, cam, f, P, zt)) for f in frames))
