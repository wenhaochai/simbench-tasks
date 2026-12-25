"""Videos: the recorded camera (objects drawn over a clean plate recovered from first.png) and a new viewpoint
(table and wall rebuilt in 3D and textured with that plate)."""
import os
import numpy as np
import cv2
import imageio_ffmpeg
from scipy.spatial.transform import Rotation as R
import scene as S
import raycast as rc
import vision
from robot_model import Arm

WALL_X = 0.335                                   # the wall stands behind the table
# far edge of the table as seen by the recorded (fixed) camera, measured in the image: (u, v)
EDGE = np.array([(0, 327), (20, 321), (60, 311), (100, 305), (180, 300), (260, 298), (400, 295), (640, 290)], float)
LIGHT = np.array([-0.30, -0.12, 0.95]) / np.linalg.norm([-0.30, -0.12, 0.95])
RED_CUBE = (170, 4, 2)
BLACK_CUBE = (19, 18, 16)


def clean_plate(img, red, black, cam, arm, q0, jaw0):
    """first.png without the arm, its cable, the cubes and their reflections."""
    robot = np.isfinite(rc.depth_map(cam, arm.posed(q0, jaw0))).astype(np.uint8)
    k = lambda n: np.ones((n, n), np.uint8)
    hole = cv2.dilate(robot, k(9))
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    h, s, v = hsv[..., 0].astype(int), hsv[..., 1], hsv[..., 2]
    strong = (((h < 10) | (h > 165)) & (s > 110)) | ((h > 100) & (h < 135) & (s > 120) & (v > 45))
    n, lab = cv2.connectedComponents((strong | (hole > 0)).astype(np.uint8))
    for i in np.unique(lab[hole > 0]):
        if i:
            hole[lab == i] = 1
    xs = np.nonzero(robot)[1]
    if len(xs):
        # cable and wires hang left of the gripper: take thin dark or reddish structures near the arm
        near = cv2.dilate(robot, k(45)) > 0
        grey = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        detail = cv2.morphologyEx(grey, cv2.MORPH_BLACKHAT, k(9)) > 14
        detail[300:] = False                    # the printed dots on the table stay
        hole[near & detail] = 1
        close = cv2.dilate(robot, k(21)) > 0
        hole[close & ((v < 75) | strong)] = 1
    hole[:, :6] |= hole[:, 6:7]
    for m in (red, black):
        if m is not None:
            g = cv2.dilate(m.astype(np.uint8), k(9))
            ys, xs = np.nonzero(m)
            if len(ys):
                shift = int((ys.max() - ys.min()) * 0.75)
                M = np.float32([[1, 0, 0], [0, 1, shift]])
                g |= cv2.warpAffine(g, M, (S.W, S.H))        # reflection in the glossy table
            hole |= g
    hole = cv2.dilate(hole, k(3))
    return restore_dots(fill_hole(img, hole), hole), hole


# pixel positions of the dots printed on the table (measured once; the camera and table never move)
DOTS = np.array([
    (87.7, 412.5), (92.2, 403.5), (101.8, 390.7), (114.0, 378.5), (121.1, 369.1),
    (125.5, 410.9), (132.1, 400.0), (141.7, 388.2), (146.7, 377.1), (152.8, 367.2),
    (162.2, 409.5), (170.0, 398.0), (173.8, 385.6), (179.9, 374.2), (179.5, 365.6),
    (208.9, 406.6), (211.3, 395.6), (211.9, 382.0), (214.4, 372.1), (221.1, 362.1),
    (255.3, 406.4), (253.6, 393.5), (249.5, 381.2), (250.9, 370.8), (255.5, 360.5),
    (299.3, 404.7), (297.5, 393.0), (296.4, 380.9), (295.6, 369.9), (291.1, 360.1),
    (345.8, 401.3), (338.6, 390.7), (343.0, 378.2), (337.9, 368.6), (331.8, 359.1),
    (391.1, 398.1), (384.8, 386.1), (381.6, 376.0), (378.2, 367.8), (376.5, 357.9),
    (442.1, 393.6), (437.1, 384.0), (425.6, 374.1), (417.9, 366.3), (411.5, 357.5),
    (246.5, 347.6), (446.1, 340.5)])


def restore_dots(plate, hole):
    """Repaint the table dots that were hidden, each copied from the nearest visible dot of this image."""
    def patch_hole(p):
        x, y = int(round(p[0])), int(round(p[1]))
        return hole[y - 4:y + 5, x - 6:x + 7]

    seen = [d for d in DOTS if not patch_hole(d).any()]
    out = plate.astype(np.float32)
    if not seen:
        return plate
    for d in DOTS:
        if not patch_hole(d).any():
            continue
        src = min(seen, key=lambda q: np.hypot(*(q - d)))
        a = cv2.getRectSubPix(plate.astype(np.float32), (13, 9), (float(src[0]), float(src[1])))
        ring = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]])
        ratio = np.clip(a / np.maximum(np.median(ring, 0), 1.0), 0.3, 1.2)
        x, y = int(np.floor(d[0])), int(np.floor(d[1]))
        shift = np.float32([[1, 0, d[0] - x], [0, 1, d[1] - y]])
        ratio = cv2.warpAffine(ratio, shift, (13, 9), borderValue=(1, 1, 1))
        m = hole[y - 4:y + 5, x - 6:x + 7, None] > 0
        out[y - 4:y + 5, x - 6:x + 7] *= np.where(m, ratio, 1.0)
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


def fill_hole(img, hole):
    """Fill the removed pixels with smooth colour fields fitted separately to the wall and to the table."""
    u, v = np.meshgrid(np.arange(S.W), np.arange(S.H))
    line = np.interp(u, EDGE[:, 0], EDGE[:, 1])
    above = v < line
    out = cv2.inpaint(img, hole * 255, 5, cv2.INPAINT_TELEA).astype(np.float32)
    x, y = u / S.W - 0.5, v / S.H - 0.5
    # the arm always covers the left border, so the fields are extrapolated there: keep them low order in x
    basis = np.stack([np.ones_like(x), x, y, x * x, x * y, y * y, x * y * y, y ** 3], -1)
    margin = cv2.dilate(hole, np.ones((5, 5), np.uint8)) == 0
    fields = []
    for region in (above, ~above):
        use = region & margin & (u > 14)
        use &= cv2.erode(region.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        if use.sum() < 500:
            fields.append(out)
            continue
        A, B = basis[use][::7], img[use][::7].astype(float)
        w = np.ones(len(A), bool)
        for _ in range(3):
            coef = np.linalg.lstsq(A[w], B[w], rcond=None)[0]
            w = np.abs(A @ coef - B).max(1) < 9
            if w.sum() < 200:
                w[:] = True
        fields.append(basis @ coef)
    wall_share = np.clip((line - v) / 6 + 0.5, 0, 1)[..., None]      # the edge is soft in the videos
    model = fields[0] * wall_share + fields[1] * (1 - wall_share)
    alpha = cv2.GaussianBlur(cv2.dilate(hole, np.ones((7, 7), np.uint8)).astype(np.float32), (0, 0), 3)
    alpha = np.maximum(alpha, hole.astype(np.float32))
    out = out * (1 - alpha[..., None]) + model * alpha[..., None]
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


class Painter:
    """Draws the posed solids of one frame into an image (2x supersampled inside their bounding box)."""
    def __init__(self, cam):
        self.cam = cam
        self.big = rc.Camera(cam.pos, cam.Rwc, cam.f * 2, cam.cx * 2 + 0.5, cam.cy * 2 + 0.5, cam.k1,
                             cam.W * 2, cam.H * 2)

    def draw(self, img, posed, depth_limit=None, alpha=1.0, where=None):
        cam = self.big
        boxes = []
        for s, Rm, t in posed:
            pts = s.V @ Rm.T + t
            if ((pts - cam.pos) @ cam.Rwc[2]).min() < 0.03:
                continue
            uv = cam.project(pts)
            boxes.append((uv.min(0), uv.max(0)))
        if not boxes:
            return img
        lo = np.min([b[0] for b in boxes], 0); hi = np.max([b[1] for b in boxes], 0)
        x0, y0 = max(int(lo[0]) // 2 * 2 - 2, 0), max(int(lo[1]) // 2 * 2 - 2, 0)
        x1, y1 = min(int(hi[0]) // 2 * 2 + 4, cam.W), min(int(hi[1]) // 2 * 2 + 4, cam.H)
        if x0 >= x1 or y0 >= y1:
            return img
        depth = np.full((y1 - y0, x1 - x0), np.inf)
        col = np.zeros((y1 - y0, x1 - x0, 3), np.float32)
        for s, Rm, t in posed:
            h = rc.hit(cam, s, Rm, t)
            if h is None:
                continue
            sy, sx, z, n = h
            ax0, ax1 = max(sx.start, x0), min(sx.stop, x1)
            ay0, ay1 = max(sy.start, y0), min(sy.stop, y1)
            if ax0 >= ax1 or ay0 >= ay1:
                continue
            a = (slice(ay0 - y0, ay1 - y0), slice(ax0 - x0, ax1 - x0))
            b = (slice(ay0 - sy.start, ay1 - sy.start), slice(ax0 - sx.start, ax1 - sx.start))
            m = z[b] < depth[a]
            if not m.any():
                continue
            depth[a][m] = z[b][m]
            nn = n[b][m]
            shade = 0.76 + 0.25 * np.clip(nn @ LIGHT, 0, 1)
            spec = 14 * np.clip(nn @ LIGHT, 0, 1) ** 6
            col[a][m] = np.clip(s.color * shade[:, None] + spec[:, None], 0, 255)
        cover = np.isfinite(depth).astype(np.float32)
        w, h_ = (x1 - x0) // 2, (y1 - y0) // 2
        cover = cv2.resize(cover, (w, h_), interpolation=cv2.INTER_AREA)
        col = cv2.resize(col, (w, h_), interpolation=cv2.INTER_AREA)
        sl = (slice(y0 // 2, y0 // 2 + h_), slice(x0 // 2, x0 // 2 + w))
        a = cover * alpha
        c = col * alpha
        if where is not None:
            a = a * where[sl]; c = c * where[sl][..., None]
        img[sl] = img[sl] * (1 - a[..., None]) + c
        return img


def mirror(posed, z):
    """The posed solids reflected in the plane z (for the reflection in the table)."""
    M = np.diag([1.0, 1.0, -1.0])
    out = []
    for s, Rm, t in posed:
        V = (s.V @ Rm.T + t) @ M + [0, 0, 2 * z]
        out.append((rc.Solid(V, s.color), np.eye(3), np.zeros(3)))
    return out


def shadow_layer(cam, posed, z):
    """Soft shadow on the table: every solid flattened along the light direction."""
    layer = np.zeros((cam.H, cam.W), np.float32)
    for s, Rm, t in posed:
        V = s.V @ Rm.T + t
        height = max(float(V[:, 2].mean()) - z, 0.0)
        P = V - LIGHT * ((V[:, 2:] - z) / LIGHT[2])
        if ((P - cam.pos) @ cam.Rwc[2]).min() < 0.1:
            continue
        hull = cv2.convexHull(cam.project(P).astype(np.float32))
        if np.abs(hull).max() > 5000:
            continue
        strength = 0.34 * np.exp(-height / 0.16)
        tmp = np.zeros_like(layer)
        cv2.fillConvexPoly(tmp, hull.astype(np.int32), float(strength), cv2.LINE_AA)
        np.maximum(layer, tmp, out=layer)
    return cv2.GaussianBlur(layer, (0, 0), 4.5)


def table_pixels(cam, z):
    """Mask of the pixels of this camera that see the table."""
    d = cam.rays
    with np.errstate(divide='ignore', invalid='ignore'):
        t = (z - cam.pos[2]) / d[..., 2]
    t = np.where(t > 0, t, np.inf)
    x = cam.pos[0] + t * d[..., 0]
    y = cam.pos[1] + t * d[..., 1]
    return ((x < WALL_X) & (x > -0.75) & (y > -1.25) & (y < 0.45)).astype(np.float32)


def background_for(cam, plate, hole, z):
    """View of the static table and wall from another camera, textured from the plate by reprojection."""
    ref = rc.Camera.recorded()
    d = cam.rays
    H, W = cam.H, cam.W
    with np.errstate(divide='ignore', invalid='ignore'):
        tz = (z - cam.pos[2]) / d[..., 2]
        tx = (WALL_X - cam.pos[0]) / d[..., 0]
    tz = np.where(tz > 0, tz, np.inf)
    tx = np.where(tx > 0, tx, np.inf)
    Pz = cam.pos + d * np.where(np.isfinite(tz), tz, 0)[..., None]
    on_table = np.isfinite(tz) & (tz < tx) & (Pz[..., 0] > -0.75) & (Pz[..., 1] > -1.25) & (Pz[..., 1] < 2.5)
    Px = cam.pos + d * np.where(np.isfinite(tx), tx, 0)[..., None]
    on_wall = np.isfinite(tx) & ~on_table & (Px[..., 2] > z - 0.02) & (Px[..., 1] > -2.5) & (Px[..., 1] < 2.5)
    img = np.zeros((H, W, 3), np.float32)
    img[:] = (52, 54, 58)
    u, v = np.meshgrid(np.arange(ref.W), np.arange(ref.H))
    line = np.interp(u, EDGE[:, 0], EDGE[:, 1])

    def smooth(region, sigma):
        """Blur the plate within one surface only, so wall and table colours do not mix."""
        m = (region & (u > 14) & (u < ref.W - 4)).astype(np.float32)
        num = cv2.GaussianBlur(plate.astype(np.float32) * m[..., None], (0, 0), sigma)
        return num / np.maximum(cv2.GaussianBlur(m, (0, 0), sigma), 1e-6)[..., None]

    def sample(tex, uv):
        out = np.zeros((len(uv), 3), np.float32)
        m1, m2 = uv[:, 0].astype(np.float32).reshape(1, -1), uv[:, 1].astype(np.float32).reshape(1, -1)
        for i0 in range(0, len(uv), 30000):
            out[i0:i0 + 30000] = cv2.remap(tex, m1[:, i0:i0 + 30000], m2[:, i0:i0 + 30000], cv2.INTER_LINEAR,
                                           borderMode=cv2.BORDER_REPLICATE)[0]
        return out

    table, wall = v > line + 8, v < line - 8
    surfaces = ((on_table, Pz, plate.astype(np.float32), smooth(table, 30), (312, 479), (320, 470)),
                (on_wall, Px, smooth(wall, 5), smooth(wall, 40), (4, 290), (20, 270)))
    for mask, P, sharp, soft, rows, safe in surfaces:
        pts = P[mask]
        if not len(pts):
            continue
        uv = ref.project(pts)
        depth = (pts - ref.pos) @ ref.Rwc[2]
        behind = depth <= 0.1
        uv[behind] = (ref.W / 2, rows[1])
        # beyond what the recorded camera saw, continue with the smoothed colour of the nearest seen point
        fill = sample(soft, np.stack([np.clip(uv[:, 0], 30, ref.W - 20), np.clip(uv[:, 1], *safe)], 1))
        inside = np.minimum(np.minimum(uv[:, 0] - 14, ref.W - 4 - uv[:, 0]) / 60,
                            np.minimum(uv[:, 1] - rows[0], rows[1] - uv[:, 1]) / 30)
        w = np.clip(np.where(behind, 0, inside), 0, 1)[:, None]
        img[mask] = sample(sharp, uv) * w + fill * (1 - w)
    edge = on_wall & (Px[..., 2] < z + 0.004)
    img[edge] *= 0.85
    return img


class Writer:
    def __init__(self, path):
        self.gen = imageio_ffmpeg.write_frames(path, (S.W, S.H), fps=30, codec='libx264', macro_block_size=8,
                                               quality=None, output_params=['-crf', '18', '-preset', 'veryfast',
                                                                            '-threads', '1'])
        self.gen.send(None)

    def write(self, img):
        self.gen.send(np.ascontiguousarray(np.clip(img, 0, 255).astype(np.uint8)))

    def close(self):
        self.gen.close()


CABLE = np.array([[0.020, -0.0610, -0.0020], [0.020, -0.0778, -0.0025], [0.020, -0.0883, 0.0066],
                  [0.020, -0.0967, 0.0227], [0.020, -0.1066, 0.0275], [0.020, -0.1150, 0.0235]])


def spline(pts):
    """Catmull-Rom curve through the points."""
    ext = np.vstack([2 * pts[0] - pts[1], pts, 2 * pts[-1] - pts[-2]])
    s = np.linspace(0, 1, 8, endpoint=False)[:, None]
    curve = []
    for i in range(1, len(ext) - 2):
        a, b, c, d = ext[i - 1:i + 3]
        curve.append(0.5 * (2 * b + (c - a) * s + (2 * a - 5 * b + 4 * c - d) * s ** 2 + (3 * b - 3 * c + d - a) * s ** 3))
    return np.vstack(curve + [pts[-1:]])


def cable(img, cam, q, P):
    """The arm's loose wires (cosmetic, not simulated): a loop from the jaw motor up to the wrist and one hanging
    from the forearm next to the elbow."""
    frames, hand = S.chain(q, S.ROLL0 + P['roll'])
    Rw, pw = frames[3][0][0], frames[3][1][0]
    Rg = frames[4][0][0]
    jaw_loop = np.vstack([hand[0] + CABLE @ Rg.T, pw + Rw @ np.array([-0.020, 0.030, -0.008])])
    elbow = frames[2][1][0]
    along = (pw - elbow) / np.linalg.norm(pw - elbow)
    top = elbow + 0.008 * along + np.array([0, 0, -0.010])
    hanging = top + np.array([(0, 0, 0), (0, -0.006, -0.045), (0, -0.004, -0.095), (0, 0.012, -0.135)])
    for pts in (jaw_loop, hanging):
        draw_wire(img, cam, spline(pts))


def draw_wire(img, cam, curve):
    if ((curve - cam.pos) @ cam.Rwc[2]).min() < 0.05:
        return
    uv = cam.project(curve)
    u8 = np.clip(img, 0, 255).astype(np.uint8)
    cv2.polylines(u8, [(uv * 4).astype(np.int32)], False, (70, 24, 30), 3, cv2.LINE_AA, shift=2)
    cv2.polylines(u8, [((uv + [0.8, 0.5]) * 4).astype(np.int32)], False, (150, 120, 128), 1, cv2.LINE_AA, shift=2)
    img[:] = u8


def videos(outdir, sim, img, red, black, cam=None, arm=None):
    cam = cam or rc.Camera.recorded()
    arm = arm or Arm()
    P, path = sim['P'], sim['path']
    z = P['zt']
    nsub = path['nsub']
    n = len(sim['red'][0])
    offset = (P['gx'], P['gy'], P['gz'])
    plate, hole = clean_plate(img, red, black, cam, arm, path['q'][0], sim['jaw'][0])
    half = P['cube'] / 2
    red_solid = rc.box((0, 0, 0), (half,) * 3, RED_CUBE)
    black_solid = rc.box((0, 0, 0), (P['black'] / 2,) * 3, BLACK_CUBE)

    novel = rc.Camera.look_at(np.array([-0.43, -0.89, 0.40]), np.array([0.0, -0.29, 0.045]), 720.0)
    novel_bg = background_for(novel, plate, hole, z)
    views = []
    for name, camera, bg in (('camera', cam, plate.astype(np.float32)), ('novel', novel, novel_bg)):
        views.append((Writer(os.path.join(outdir, name + '.mp4')), camera, bg, Painter(camera),
                      table_pixels(camera, z), name))
    for k in range(n):
        robot = arm.posed(path['q'][k * nsub], sim['jaw'][k], offset=offset, roll=P['roll'])
        cubes = [(red_solid, sim['red'][1][k], sim['red'][0][k])]
        if sim['black'] is not None:
            cubes.append((black_solid, sim['black'][1][k], sim['black'][0][k]))
        for writer, camera, bg, painter, table, name in views:
            frame = bg.copy()
            sh = shadow_layer(camera, robot + cubes, z)
            frame *= (1 - sh * table)[..., None]
            mirrored = frame.copy()
            for cube in cubes:
                height = max(cube[2][2] - z, 0.0)
                painter.draw(mirrored, mirror([cube], z), alpha=0.11 * np.exp(-height / 0.05), where=table)
            frame += cv2.GaussianBlur(mirrored - frame, (0, 0), 2.0)
            painter.draw(frame, robot + cubes)
            cable(frame, camera, path['q'][k * nsub], P)
            writer.write(frame)
    for v in views:
        v[0].close()
