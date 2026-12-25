import cv2
import numpy as np
from scene import DEPTH, DOOR, FLOOR, H, HIGH, LOW, P, PIVOT, RIM, THICK, W, IMPRINT, front, opened, table_back_edges
from geometry import image_rays, project
from physics import loop_origin
from mesh import Mesh, Camera, draw, shadow_depth
from robotmesh import make_robot, frames
WHITE = (255, 255, 255)


def sample_quad(im, uv, w, h):
    dest = np.array([[0, h - 1], [w - 1, h - 1], [w - 1, 0], [0, 0]], np.float32)
    Hm = cv2.getPerspectiveTransform(np.float32(uv), dest)
    return cv2.warpPerspective(im, Hm, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)


class Atlas:

    def __init__(self):
        self.im = np.zeros((2048, 2048, 3), 'uint8')
        self.x = self.y = self.line = 0

    def add(self, im):
        h, w = im.shape[:2]
        if self.x + w + 4 > 2048:
            self.y += self.line + 4
            self.x = 0
            self.line = 0
        x, y = (self.x, self.y)
        self.im[y:y + h, x:x + w] = im
        self.x += w + 3
        self.line = max(self.line, h)
        return np.array([[x, y + h - 1], [x + w - 1, y + h - 1], [x + w - 1, y], [x, y]])


def fabric(line, width_axis, half_width, half_thickness, group, tone):
    # Interpolate the simulated centerline. The broad face and selvedges have distinct normals.
    line = np.asarray(line)
    extended = np.concatenate([line[:1], line, line[-1:]])
    a, b, c, d = [extended[j:j + len(line) - 1] for j in range(4)]
    u = np.arange(4)[None, :, None] / 4
    pts = 0.5 * (2 * b[:, None] + (c - a)[:, None] * u + (2 * a - 5 * b + 4 * c - d)[:, None] * u ** 2 + (-a + 3 * b - 3 * c + d)[:, None] * u ** 3)
    pts = np.concatenate([pts.reshape(-1, 3), line[-1:]])
    tangent = np.gradient(pts, axis=0)
    tangent /= np.maximum(1e-10, np.linalg.norm(tangent, axis=1, keepdims=True))
    normal = np.cross(tangent, width_axis)
    normal /= np.maximum(1e-10, np.linalg.norm(normal, axis=1, keepdims=True))
    wide = np.cross(normal, tangent)
    theta = np.arange(8) * np.pi / 4
    rings = pts[:, None] + half_width * wide[:, None] * np.cos(theta)[None, :, None] + half_thickness * normal[:, None] * np.sin(theta)[None, :, None]
    nxt = np.roll(rings, -1, axis=1)
    verts = np.stack([rings[:-1], nxt[:-1], nxt[1:], rings[1:]], 2)[:, :, [0, 1, 2, 0, 2, 3]].reshape(-1, 3, 3)
    n = np.cross(verts[:, 1] - verts[:, 0], verts[:, 2] - verts[:, 0])
    n /= np.maximum(1e-12, np.linalg.norm(n, axis=1, keepdims=True))
    incidence = n @ np.array([0.66, -0.39, 0.64])
    brightness = tone * (0.44 + 0.20 * np.abs(incidence) + 0.29 * np.maximum(incidence, 0.) + 0.12 * (0.5 + 0.5*n[:, 2]))
    mat = np.zeros((len(n), 6), 'int32')
    mat[:, :3] = brightness[:, None] * [0.96, 0.995, 1.0]
    mat[:, 3] = group
    return (verts, np.zeros((len(n), 3, 2)), mat)


def cabinet(im, mask, O, M, atlas, initial_angle=0.0, robot_mask=None):
    m = Mesh()
    dep = DEPTH
    ww = W / 2
    scene_uv = lambda pts: project(pts @ M.T + O, P)

    def face(pts, col=WHITE, g=0, photo=False, t=None):
        pts = np.asarray(pts)
        m.face(pts, col, g, scene_uv(pts) if photo else t)
    wood = [83, 103, 123]
    edge = [66, 82, 99]
    inner = [55, 69, 80]
    dark = [24, 29, 33]
    # The two side boards and projecting rim occlude the tray as it turns.
    for side in [-1, 1]:
        y = side * ww
        y2 = y - side * RIM
        p = np.array([[-dep, y, 0], [0, y, 0], [0, y, H], [-dep, y, H]])
        uv = scene_uv(p if side == -1 else p - np.array([0, W, 0]))
        texture = sample_quad(im, uv, 192, 420)
        # Repeat the observed grain where the rear of the board extends beyond the image.
        corners = uv[[0, 3], 0]
        front_edges = uv[[1, 2], 0]
        safe = int(np.clip(192 * np.max((3 - corners) / np.maximum(1.0, front_edges - corners)), 0, 170)) + 2
        xx = np.arange(192)
        width = max(5, 183 - safe)
        fold = np.mod(xx - safe, 2 * width)
        xx = np.where(xx < safe, safe + np.minimum(fold, 2 * width - fold), xx)
        texture = texture[np.clip(np.arange(420), 7, 413)[:, None], xx.clip(0, 188)]
        tex = atlas.add(texture)
        face(p, WHITE, 1, t=tex)
        face(p + np.array([0, y2 - y, 0]), inner, 1)
        for j in range(4):
            q = np.array([p[j], p[j - 1], p[j - 1] + [0, y2 - y, 0], p[j] + [0, y2 - y, 0]])
            face(q, WHITE if j == 2 else wood, 1, photo=j == 2)
    top = np.array([[0, -ww, H], [0, ww, H], [-dep, ww, H], [-dep, -ww, H]])
    toptex = atlas.add(cv2.resize(texture[:80], (320, 182)))
    face(top, WHITE, 1, t=toptex)
    face(top - [0, 0, 0.005], inner, 1)
    face([top[0], top[1], top[1] - [0, 0, 0.005], top[0] - [0, 0, 0.005]], wood, 1)
    face(front(-dep + 0.003, LOW, H - 0.005, 0), dark, 1)
    # Lower bin and surrounding wood are one body. Use the observed face texture.
    q = front(-0.0008, 0, LOW, RIM * 0.85)
    bin_img = sample_quad(im, scene_uv(q), 400, 244)
    # Remove the photo of the fixed pull where it projects across the rim and face.
    vy, vx = np.indices(bin_img.shape[:2])
    cover = np.clip((vx - 161) / 14, 0, 1) * np.clip((42 - vy) / 11, 0, 1)
    continuation = bin_img[:, np.clip(153 - (vx[0] - 157) % 111, 1, 398)]
    bin_img = np.uint8(bin_img * (1 - cover[:, :, None]) + continuation * cover[:, :, None])
    lap = bin_img.astype(float) - cv2.GaussianBlur(bin_img.astype(float), (0, 0), 3.0)
    detail = np.exp(-((vx - 218) / 94) ** 4 - ((vy - 128) / 47) ** 4)
    bin_img = np.uint8(np.clip(bin_img + 1.45 * detail[:, :, None] * lap, 0, 255))
    atlas.blue_uv = atlas.add(bin_img)
    face(q, WHITE, 1, t=atlas.blue_uv)
    base = np.array([[0.0001, -ww, LOW], [0.0001, ww, LOW], [-dep, ww, LOW], [-dep, -ww, LOW]])
    face(base, inner, 1)
    # Door texture is rectified with a narrow continuation at its edges. Inpaint the fabric and its shadow.
    reference_uv = scene_uv(opened(DOOR, initial_angle))
    tex = sample_quad(im, reference_uv, 400, 212)
    tm = sample_quad(mask.astype('uint8') * 255, reference_uv, 400, 212)
    ity, itx = np.indices(tm.shape)
    bad = (tm < 100) & (ity < 62) & (itx > 120) & (itx < 330) | (ity < 88) & (itx > 157) & (itx < 238)
    if robot_mask is not None:
        blocked = sample_quad(robot_mask.astype('uint8'), reference_uv, 400, 212) > 0
        tm[blocked] = 255
        bad |= blocked
    # The initial handle can cut a notch across an otherwise continuous front. Restore the wood behind it.
    outline = cv2.findContours((tm > 127).astype('uint8'), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    if outline:
        hull = np.zeros_like(tm)
        cv2.fillConvexPoly(hull, cv2.convexHull(max(outline, key=cv2.contourArea)), 255)
        tm[bad] = np.maximum(tm[bad], hull[bad])
    if not mask.any():
        tm.fill(255)
    tex = cv2.inpaint(tex, bad.astype('uint8'), 7, cv2.INPAINT_TELEA)
    tex = tex[np.clip(np.arange(212), 4, 207)[:, None], np.clip(np.arange(400), 5, 394)]
    woodtex = atlas.add(tex)
    masktex = atlas.add(cv2.cvtColor(tm, cv2.COLOR_GRAY2BGR))
    offset = masktex[0] - woodtex[0]
    face(DOOR, WHITE, 2, t=woodtex)
    m.m[-1][:, 5] = offset[0] + offset[1] * atlas.im.shape[1]
    back = DOOR - np.array([THICK, 0, 0])
    face(back, [68, 85, 103], 2)
    for i in range(4):
        face([DOOR[i], DOOR[i - 1], back[i - 1], back[i]], [50, 63, 79], 2)
    grain = cv2.resize(texture[:, :], (256, 256)).astype(float)
    tone = np.uint8(np.clip((grain - grain.mean((0, 1))) * 0.37 + [46, 58, 77], 0, 255))
    patch = atlas.add(tone)
    p0 = patch[3]
    sz = patch[1] - p0
    # Cheeks and partitions form circular sectors around the axle.
    for y in [-ww + RIM + 0.002, 0.0, ww - RIM - 0.002]:
        ang = np.linspace(0, 1.24, 17)
        rad = HIGH - PIVOT[2] - 0.003
        arc = np.c_[PIVOT[0] + 0.002 - rad * np.sin(ang), np.zeros(len(ang)) + y, PIVOT[2] + rad * np.cos(ang)]
        side = np.vstack([[PIVOT[0], y, LOW], arc, [arc[-1, 0], y, LOW]])
        uv = p0 + sz * np.c_[(side[:, 0] - PIVOT[0]) / -rad, 1 - (side[:, 2] - PIVOT[2]) / rad].clip(0, 1)
        face(side, WHITE, 3, t=uv)
        ex = np.array([0, 0.0022, 0])
        face(side + ex, WHITE, 3, t=uv)
        for a, b in zip(side, np.roll(side, -1, axis=0)):
            face([a, b, b + ex, a + ex], [38, 50, 66], 3)
    face(np.array([[-0.006, -ww + RIM, LOW], [-0.006, ww - RIM, LOW], [-0.08, ww - RIM, LOW], [-0.08, -ww + RIM, LOW]]), edge, 3)
    return m.arrays()


def backdrop(im, O, M, robot_ids, initial_angle):
    h, w = im.shape[:2]
    y, x = np.indices((h, w))
    rim = tabletop_edge()
    tab = y >= rim
    pts = np.array([[a, b, c] for a in [0.003, -DEPTH] for b in [-W / 2, W / 2] for c in [0, H]])
    pts = np.vstack([pts, opened(DOOR, initial_angle)])
    hull = cv2.convexHull(np.int32(np.rint(project(pts @ M.T + O, P))))
    blocked = np.zeros((h, w), 'uint8')
    cv2.fillConvexPoly(blocked, hull, 255)
    blocked = cv2.dilate(blocked, np.ones((13, 13), 'uint8'))
    robot = (robot_ids > 0).astype('uint8') * 255
    roi = cv2.dilate(robot, np.ones((35, 35), 'uint8')) > 0
    seg = roi & ((im.min(2) < 78) | (im[:, :, 2].astype(float) > 1.55 * im[:, :, 0]))
    cs = cv2.findContours(seg.astype('uint8'), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    for c in cs:
        if cv2.contourArea(c) > 48:
            cv2.drawContours(robot, [cv2.convexHull(c)], -1, 255, -1)
    blocked |= cv2.dilate(robot, np.ones((9, 9), 'uint8'))
    rng = np.random.default_rng(32)
    out = im.copy()

    def polynomial(sample, region, hidden):
        yy, xx = np.nonzero(sample[::5, ::5])
        xx *= 5
        yy *= 5
        if not len(xx):
            return

        def design(a, b):
            a = a / 320.0 - 1
            b = b / 240.0 - 1
            return np.stack([a * 0 + 1, a, b, a * b, b * b, a * a], -1)
        A = design(xx, yy)
        col = im[yy, xx].astype(float)
        weights = np.ones(len(xx))
        for _ in range(5):
            fit = np.linalg.lstsq(A * weights[:, None], col * weights[:, None], rcond=None)[0]
            weights = np.minimum(1, 6 / (1 + np.abs(A @ fit - col).mean(1)))
        yy, xx = np.where(region & hidden)
        est = design(xx.clip(np.percentile(np.nonzero(sample)[1], 0.7) - 12, np.percentile(np.nonzero(sample)[1], 99.3) + 12), yy) @ fit
        out[yy, xx] = np.clip(est + rng.normal(0, 0.9, (len(yy), 1)), 0, 255)
    for low, hi in [(0, 411), (411, 547), (547, 640)]:
        region = (x >= low) & (x < hi) & ~tab
        good = (blocked == 0) & region & ~((x < 278) & (y > 51) & (y < 181)) & (im.min(2) > 93)
        polynomial(good, region, blocked > 0)
    # Replace the old object shadows and reflections in the region of the table used by the scene.
    hidden = (blocked > 0) | (x < 202) & tab | (x > 392) & (x < 568) & tab
    tablegood = tab & ~hidden
    polynomial(tablegood, tab, hidden)

    def extend(sample, initial):
        value = initial.copy().astype('float32')
        # Harmonic continuation keeps the gradients at the photographed boundary smooth.
        for spacing in [32, 16, 8, 4, 2]:
            size = (w // spacing, h // spacing)
            den = cv2.resize(sample.astype('float32'), size, interpolation=cv2.INTER_AREA)
            col = cv2.resize(im.astype('float32') * sample[:, :, None], size, interpolation=cv2.INTER_AREA) / np.maximum(0.0001, den[:, :, None])
            weight = np.minimum(1.0, den * 2.0)[:, :, None]
            est = cv2.resize(value, size)
            for _ in range(70):
                est = weight * col + (1 - weight) * cv2.blur(est, (3, 3))
            value = cv2.resize(est, (w, h), interpolation=cv2.INTER_CUBIC)
        return value
    wallgood = (blocked == 0) & ~tab
    wallgood &= ~((x < 277) & (y > 49) & (y < 182))
    wall = extend(wallgood, out)
    ix = (blocked > 0) & ~tab
    out[ix] = np.clip(wall[ix] + rng.normal(0, 0.8, (ix.sum(), 1)), 0, 255)
    tfill = extend(tablegood, out)
    out[tab] = im[tab]
    edge = np.maximum(np.clip((243 - x) / 45, 0.0, 1.0), np.clip((x - 368) / 34, 0.0, 1.0) * np.clip((609 - x) / 44, 0.0, 1.0))
    alpha = np.maximum(edge, blocked / 255.0) * tab
    out = np.uint8(np.clip(out * (1 - alpha[:, :, None]) + (tfill + rng.normal(0, 0.75, (h, w, 1))) * alpha[:, :, None], 0, 255))
    # Continue the shelf profile seen immediately below the pot into the area hidden by the box.
    # The wall and the shelf are fixed in this camera. Tracking the top lip avoids copying the pot.
    ref = 207
    top = 135
    profile = im[top:181, ref - 2:ref + 3].mean(1)
    for xx in range(143, 219):
        ty = int(round(top + 0.135 * (xx - ref)))
        ys = np.arange(ty, ty + len(profile))
        weight = blocked[ys, xx].astype(float) / 255
        weight *= np.clip((xx - 143) / 2, 0, 1) * np.clip((ys - ty + 1) / 2, 0, 1) * np.clip((ty + len(profile) - ys) / 9, 0, 1)
        out[ys, xx] = np.rint(out[ys, xx] * (1 - weight[:, None]) + profile * weight[:, None]).astype('uint8')
    yy, xx = np.where((blocked > 0) & (x >= 173) & (x < 209) & (y >= 53) & (y < 135))
    src = 418 - xx
    ok = (im[yy, src].mean(1) < wall[yy, xx].mean(1) - 27) & (blocked[yy, src] == 0)
    out[yy[ok], xx[ok]] = im[yy[ok], src[ok]]
    return (out, rim)


def tabletop_edge():
    return np.interp(np.arange(640), [0, 175, 285, 325, 639], [338, 324, 319, 322, 380])


def wrist_cable(fr):
    # A flexible servo lead runs from the yoke to the wrist. Its endpoints and exit tangents follow the two housings.
    points = np.array([[.0108, -.0329, -.0052], [.0307, -.0100, .1121],
                       [-.0376, .0162, .0885], [-.0070, .0082, .0478]])
    stations = np.array([fr[g][0] + pt @ fr[g][1] for pt, g in zip(points, [15, 14, 14, 14])])
    u = np.linspace(0., 1., 18)
    weights = np.stack([(1-u)**3, 3*u*(1-u)**2, 3*u*u*(1-u), u**3], 1)
    plug = fr[15][0] + np.array([.0108, -.013, -.0052]) @ fr[15][1]
    path = np.vstack([plug, weights @ stations])
    tangent = np.gradient(path, axis=0)
    tangent /= np.maximum(1e-12, np.linalg.norm(tangent, axis=1, keepdims=True))
    across = np.cross(tangent, fr[14][1][0])
    across /= np.maximum(1e-12, np.linalg.norm(across, axis=1, keepdims=True))
    up = np.cross(tangent, across)
    angle = np.arange(8)*np.pi/4
    rings = path[:, None] + .00079*across[:, None]*np.cos(angle)[None, :, None] + .00049*up[:, None]*np.sin(angle)[None, :, None]
    side = np.roll(rings, -1, axis=1)
    triangles = np.stack([rings[:-1], side[:-1], side[1:], rings[1:]], axis=2)[:, :, [0,1,2,0,2,3]].reshape(-1, 3, 3)
    mat = np.zeros((len(triangles), 6), 'int32')
    mat[:, 3] = 18
    mat[:, :3] = np.tile(np.repeat([[48, 43, 49], [71, 71, 77], [36, 37, 63], [33, 35, 63],
                                    [43, 39, 49], [50, 45, 47], [57, 56, 57], [49, 48, 50]], 2, axis=0), (len(path)-1, 1))
    return triangles, np.zeros((len(triangles), 3, 2)), mat


def table_reflectance(ray):
    cosine = np.abs(ray[..., 2]) / np.maximum(1e-8, np.linalg.norm(ray, axis=-1))
    return np.minimum(.75, .06 + .26 * ((1 - cosine) / .73) ** 4)


def next_view(bg, rim, cam):
    y, x = np.indices((480, 640))
    ray = np.stack([(x - 320) / cam.f, (y - 240) / cam.f, np.ones_like(x)], axis=-1) @ cam.axes

    def read(point, plate):
        uv = project(point, P).astype('float32')
        return cv2.remap(plate, uv, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    extrap = bg[np.minimum(y, np.maximum(0, rim[None, :] - 4).astype(int)), x]
    wall = read(cam.eye + ray * ((1.05 - cam.eye[1]) / ray[:, :, 1])[:, :, None], extrap)
    d = (FLOOR - cam.eye[2]) / np.minimum(ray[..., 2], -0.0001)
    ground = cam.eye + ray * d[:, :, None]
    bd = table_back_edges()

    def half(a, b):
        return (b[0] - a[0]) * (ground[..., 1] - a[1]) - (b[1] - a[1]) * (ground[..., 0] - a[0]) < 0
    ix = (ray[..., 2] < -0.001) & half(bd[0], bd[1]) & half(bd[1], bd[2])
    plate = bg[np.maximum(y, np.minimum(479, rim[None, :] + 4).astype(int)), x]
    table = read(ground, plate)
    diffuse = np.array([19., 17., 15.])
    ratio = np.clip(table_reflectance(ray) / table_reflectance(ground), .34, 1.35)
    table = np.uint8(np.clip(diffuse + (table - diffuse) * ratio[..., None], 0, 255))
    wall[ix] = table[ix]
    # Vertical apron immediately below the two back edges, visible near grazing angles.
    for a, b in zip(bd[:-1], bd[1:]):
        tangent = b - a
        normal = np.array([-tangent[1], tangent[0], 0.0])
        den = ray @ normal
        ds = (a - cam.eye) @ normal / np.where(abs(den) > 1e-06, den, 1e-06)
        hit = cam.eye + ray * ds[..., None]
        u = (hit - a) @ tangent / (tangent @ tangent)
        ok = ~ix & (ds > 0) & (hit[..., 2] < FLOOR) & (hit[..., 2] > FLOOR - 0.025) & (u <= 1 if a[0] == bd[0, 0] else u >= 0)
        wall[ok] = [27, 25, 23]
    return (wall, ix)


class Renderer:

    def __init__(self, im, mask, O, M, q, c, render, initial_angle=0.0):
        self.c = c
        self.cams = [Camera(), Camera(True)]
        self.atlas = Atlas()
        self.atlas.add(im)
        self.rp, self.rt, self.rm, fr = make_robot(q, c)
        self.groups = {i: self.rm[:, 3] == i for i in fr}
        p = self.robot_world(fr)
        initial_arm = tuple(np.concatenate(pair) for pair in zip((p, self.rt, self.rm), wrist_cable(fr)))
        _, ids, depth = draw(initial_arm, self.cams[0], self.atlas.im, im, False)
        # Recover front material hidden by the arm in the initial photograph.
        arm_mask = cv2.dilate((ids >= 11).astype('uint8'), np.ones((5, 5), 'uint8'))
        self.cab, self.cabuv, self.cabmat = cabinet(im, mask, O, M, self.atlas, initial_angle, arm_mask)
        self.background = [im, im]
        yy, xx = np.indices(im.shape[:2])
        uvscreen = np.stack([xx, yy], -1)
        ray0 = image_rays(uvscreen.reshape(-1, 2), P).reshape(480, 640, 3)
        original_table = yy >= tabletop_edge()[None, :]
        self.original_depth = np.float32(original_table * np.maximum(0., ray0[:, :, 2] / FLOOR))
        if render:
            x0, y0 = self.atlas.blue_uv[3]
            x1, y1 = self.atlas.blue_uv[1]
            self.blue = self.atlas.im[y0:y1+1, x0:x1+1]
            self.blue_base = self.blue.astype('float32')
            # Separate the printed lettering from the low-frequency lacquer finish.
            ry, rx = np.indices(self.blue.shape[:2])
            lettering = np.exp(-((rx-214)/108.)**12-((ry-125)/30.)**10)
            smooth = cv2.GaussianBlur(self.blue_base, (0, 0), 11.)
            self.blue_base += ((smooth-self.blue_base) * lettering[:, :, None]).astype('float32')
            self.blue_region = np.clip((self.blue_base[:, :, 0]-self.blue_base[:, :, 2]-18.)/43., 0., 1.)[:, :, None]
            self.blue_center = np.array([-.0008, 0., .5*LOW])
            start = self.blue_center @ M.T + O
            self.blue_initial_cos = -start @ M[:, 0] / np.linalg.norm(start)
            self.imprint = IMPRINT.astype('float32')[:, :, None] / 255.
            self.start_photo = cv2.GaussianBlur(im.astype('float32'), (0, 0), 3.2)
            base_mirror = p.copy()
            base_mirror[:, :, 2] = 2*FLOOR - base_mirror[:, :, 2]
            reflected_labels = draw((base_mirror, self.rt, self.rm), self.cams[0], self.atlas.im, im, False)[1]
            self.static_reflection = original_table * (ids == 0) * cv2.GaussianBlur((reflected_labels == 10).astype('float32'), (0, 0), 3.)
            uv = project(p, P)
            cent = np.int32(np.rint(uv.mean(1)))
            cx, cy = cent.T
            bg, rim = backdrop(im, O, M, ids, initial_angle)
            nov, table = next_view(bg, rim, self.cams[1])
            self.table = [np.indices((480, 640))[0] >= rim[None, :], table]
            self.background = [bg, nov]
            # The fixed pedestal can keep its photographic finish when the arm uncovers it.
            self.base_roi = np.zeros(im.shape[:2], 'uint8')
            outline = np.array([[405, 343], [405, 311], [408, 307], [412, 309], [413, 297], [417, 294], [432, 294], [493, 297], [496, 299], [496, 335], [509, 323], [515, 321], [521, 326], [525, 321], [531, 321], [534, 326], [533, 357], [528, 360]], 'int32')
            cv2.fillPoly(self.base_roi, [outline], 1)
            self.base_roi = self.base_roi.astype(bool)
            exposed = self.base_roi & (ids < 11)
            self.base_paint = im.copy()
            hidden = self.base_roi & ~exposed
            if exposed.any() and hidden.any():
                from scipy.ndimage import distance_transform_edt
                idx = distance_transform_edt(~exposed, return_distances=False, return_indices=True)
                self.base_paint[hidden] = im[tuple(idx[:, hidden])]
            cam = self.cams[1]
            ray1 = np.stack([(xx - 320) / cam.f, (yy - 240) / cam.f, np.ones_like(xx)], -1) @ cam.axes
            self.rays = [ray0.astype('float32'), ray1.astype('float32')]
            # The broad light on the right illuminates both castings and the cabinet. Each sample covers part of its span.
            self.light_axes = []
            for direction in [[.86, .20, .35], [.91, .35, .31], [.96, .23, .23]]:
                light = np.array(direction)
                light /= np.linalg.norm(light)
                side = np.cross(light, [0., 0., 1.])
                side /= np.linalg.norm(side)
                self.light_axes.append(np.stack([side, np.cross(light, side), light]).astype('float32'))
            self.light_center = np.array([-.01, .43, .025], 'float32')
            # The dark laminate reflects more light at grazing angles.
            self.reflection_gain = [table_reflectance(ray)[..., None] * [1.24, 1.05, .82] for ray in (ray0, ray1)]
            self.table_depth = [np.float32(t * np.maximum(0.0, r[:, :, 2] / (FLOOR - cam.eye[2]))) for r, cam, t in zip((ray0, ray1), self.cams, self.table)]
            # Apply first-view photographic appearance to visible faces, with procedural materials on unseen sides.
            ab = p[:, 1] - p[:, 0]
            ac = p[:, 2] - p[:, 0]
            normal = np.cross(ab, ac)
            view = -p.mean(1)
            cos = np.abs((normal * view).sum(1)) / (1e-09 + np.linalg.norm(normal, axis=1) * np.linalg.norm(view, axis=1))
            keep = (cx >= 0) & (cx < 640) & (cy >= 0) & (cy < 480) & (cos > 0.28)
            keep &= ids[cy.clip(0, 479), cx.clip(0, 639)] == self.rm[:, 3]
            self.initial_axes = {g: ax for g, (o, ax) in fr.items()}
            idtex = self.atlas.add(cv2.cvtColor(ids.astype('uint8'), cv2.COLOR_GRAY2BGR))
            off = idtex[3]
            offset = off[0] + off[1] * self.atlas.im.shape[1]
            keep &= (self.rm[:, :3].max(1) < 148) & (np.abs(1 / np.maximum(depth[cy.clip(0, 479), cx.clip(0, 639)], 1e-06) - 1 / self.cams[0].screen(p.mean(1))[:, 2]) < 0.004)
            self.rt[keep] = uv[keep]
            self.rm[keep, 4] = 508
            self.rm[keep, 5] = offset
        self.atlas.im = np.ascontiguousarray(self.atlas.im)

    def robot_world(self, fr):
        pts = np.empty_like(self.rp)
        for g, ix in self.groups.items():
            o, ax = fr[g]
            pts[ix] = self.rp[ix] @ ax + o
        return pts

    def mesh(self, st):
        pos, rot, q, _, nodes, pads = st
        cab = np.empty_like(self.cab)
        sl = self.cabmat[:, 3] == 1
        cab[sl] = self.cab[sl] @ rot[0].T + pos[0]
        cab[~sl] = (self.cab[~sl] - PIVOT) @ rot[1].T + pos[1]
        fr = frames(q, pads, self.c)
        rob = self.robot_world(fr)
        wire = wrist_cable(fr)
        # The strip has finite width. Its two sewn ends follow the tray, and the folds follow the material nodes.
        root = (loop_origin(self.c) - PIVOT) @ rot[1].T + pos[1]
        line = np.vstack([root, nodes, root - rot[1, :, 2] * 0.001])
        upper = fabric(line, rot[1, :, 1], 0.0041, 0.0013, 4, 197)
        angle = np.linspace(-np.pi, np.pi, 12)
        loop = np.c_[0.013 + 0.013 * np.cos(angle), 0.0013 * np.sin(angle), LOW - 0.007 + 0.0039 * np.sin(angle)]
        lower = fabric(loop @ rot[0].T + pos[0], rot[0, :, 1], 0.00425, 0.00152, 1, 197)
        return tuple((np.concatenate(x) for x in zip((cab, self.cabuv, self.cabmat), (rob, self.rt, self.rm), upper, lower, wire)))

    def blue_finish(self, state, cam):
        # The pale ink and satin blue paint have different grazing-angle reflectances.
        rot = state.rotations[0]
        direction = cam.eye - (rot @ self.blue_center + state.positions[0])
        cosine = np.clip(direction @ rot[:, 0] / np.linalg.norm(direction), .13, .79)
        ref = np.clip(self.blue_initial_cos, .13, .79)
        change = cosine - ref
        tint = np.array([-25.*change, -20.*change, 115.*(np.exp(-4.3*cosine)-np.exp(-4.3*ref))], 'float32')
        color = self.blue_base + self.blue_region*tint
        ink = np.clip((cosine-.14)*2.35, .12, 1.22)
        color[90:160, 100:332] += self.imprint * np.array([9., 8., 25.], 'float32') * ink
        self.blue[:] = np.clip(color, 0, 255).astype('uint8')

    def shadows(self, points):
        # Orthographic shadow maps cover the work area. Depth grows toward the source.
        local = (points - self.light_center).astype('float32')
        maps = []
        for axes in self.light_axes:
            v = local @ axes.T
            v[..., :2] = 512 + v[..., :2] * 1320
            v[..., 2] += 1.
            maps.append(shadow_depth(v, 1024))
        return maps

    def lighting(self, im, labels, depth, k, maps, faces, incidence):
        # The wall and photographed robot already contain illumination. Resolve contact shadows on the wood and table.
        table = self.table[k] & (labels == 0)
        receivers = (labels > 0) & (labels < 4)
        valid = (receivers | table) & (depth > .2)
        y, x = np.nonzero(valid)
        pts = self.cams[k].eye.astype('float32') + self.rays[k][y, x] / depth[y, x, None] - self.light_center
        occ = np.zeros(len(y), 'float32')
        for axes, buf in zip(self.light_axes, maps):
            v = pts @ axes.T
            px, py = np.rint(512 + v[:, :2] * 1320).astype('int32').T
            in_map = (px >= 0) & (px < 1024) & (py >= 0) & (py < 1024)
            gap = buf[py.clip(0, 1023), px.clip(0, 1023)] - (1. + v[:, 2])
            occ += in_map * np.clip((gap - .0018) * 520, 0., 1.) * np.maximum(.38, 1. - np.maximum(gap, 0.)*2.1)
        mask = np.zeros(depth.shape, 'float32')
        mask[y, x] = occ / len(maps)
        soft = .59 * cv2.GaussianBlur(mask, (0, 0), 1.6) + .41 * cv2.GaussianBlur(mask, (0, 0), 5.0)
        # The rectified wood already records its ambient illumination. Shadowing removes the
        # directional component only on a surface turned toward the light.
        cosine = incidence[faces[y, x].clip(0)]
        strength = np.where(labels[y, x] == 2, .14 + .52*np.sqrt(cosine), .36*np.sqrt(cosine))
        strength[table[y, x]] = .125
        im[y, x] = (im[y, x] * (1. - soft[y, x] * strength)[:, None]).astype('uint8')
        return im

    def frame(self, state, render):
        p, t, m = self.mesh(state)
        if not render:
            labels = draw((p, t, m), self.cams[0], self.atlas.im, self.background[0], False, self.original_depth)[1]
            return (labels == 2, None, None)
        shadow_maps = self.shadows(p)
        # Ambient and directional lighting vary with the surface normal.
        m = m.copy()
        fr = frames(state[2], state[-1], self.c)
        for g, (_, ax) in fr.items():
            sel = (m[:, 3] == g) & (m[:, 4] > 255)
            alignment = max(0.0, self.initial_axes[g][0] @ ax[0])
            m[sel, 4] = 256 + int(255 * (0.19 + 0.69 * alignment ** 3))
        door = m[:, 3] == 2
        tray = m[:, 3] == 3
        factor = np.clip(1 + 0.46 * state[1][1, 2, 0], 0.48, 1.08)
        m[door, :3] = (m[door, :3] * factor).astype(int)
        tp = p[tray]
        norm = np.cross(tp[:, 1] - tp[:, 0], tp[:, 2] - tp[:, 0])
        norm /= np.maximum(1e-10, np.linalg.norm(norm, axis=1, keepdims=True))
        light = np.abs(norm @ np.array([0.15, 0.9, 0.41]))
        m[tray, :3] = (m[tray, :3] * (0.78 + 0.28 * light[:, None])).astype(int)
        # Use the rough tabletop as a dark reflector. The reflected geometry shares the current pose.
        reflect = p.copy()
        reflect[..., 2] = 2 * FLOOR - p[..., 2]
        normals = np.cross(p[:, 1]-p[:, 0], p[:, 2]-p[:, 0])
        normals /= np.maximum(1e-14, np.linalg.norm(normals, axis=1, keepdims=True))
        direct = normals @ self.light_axes[1][2]
        outputs = []
        for k, (cam, bg, table) in enumerate(zip(self.cams, self.background, self.table)):
            self.blue_finish(state, cam)
            reflection, lab, _ = draw((reflect, t, m), cam, self.atlas.im, bg, True)
            weight = cv2.GaussianBlur((lab > 0).astype('float32'), (0, 0), 5.0)
            weight = weight * table * 0.94
            mirror = cv2.GaussianBlur(reflection, (0, 0), 7.1)
            reflected = 3.5 + mirror * self.reflection_gain[k]
            plate = np.uint8(np.clip(bg * (1 - weight[..., None]) + reflected * weight[..., None], 0, 255))
            if k == 0:
                static = self.static_reflection * cv2.GaussianBlur((lab == 10).astype('float32'), (0, 0), 3.)
                static *= .56 * (~self.base_roi)
                plate = (plate + static[:, :, None] * (self.start_photo-plate)).astype('uint8')
            # Soft contact shadow from the cabinet footprint.
            sh = np.zeros((480, 640), 'uint8')
            foot = np.array([[0, -W / 2, 0], [0, W / 2, 0], [-DEPTH, W / 2, 0], [-DEPTH, -W / 2, 0]]) @ state[1][0].T + state[0][0]
            foot[:, :2] += (foot[:, 2:] - FLOOR) * np.array([-0.21, 0.16])
            foot[:, 2] = FLOOR
            cv2.fillConvexPoly(sh, np.rint(cam.screen(foot)[:, :2]).astype('int32'), 185)
            factor = 1 - 0.65 * cv2.GaussianBlur(sh, (0, 0), 4.2) / 255
            plate = (plate * factor[..., None]).astype('uint8')
            if k == 0:
                plate[self.base_roi] = self.base_paint[self.base_roi]
            im, labels, surface_depth, faces = draw((p, t, m), cam, self.atlas.im, plate, True,
                                                    self.table_depth[k], with_faces=True)
            facing = np.sign(np.sum((cam.eye-p[:, 0])*normals, axis=1))
            incidence = np.maximum(0., direct*facing)
            im = self.lighting(im, labels, surface_depth, k, shadow_maps, faces, incidence)
            if k == 0:
                fixed = labels == 10
                im[fixed] = plate[fixed]
            outputs.append(cv2.GaussianBlur(im, (3, 3), 0.57))
            if k == 0:
                mask = labels == 2
        return (mask, outputs[0], outputs[1])
