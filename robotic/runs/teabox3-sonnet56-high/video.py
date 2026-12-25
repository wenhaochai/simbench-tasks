"""Drawing: the camera view (first.png gives the background and the wood textures) and a novel view."""
import time
import numpy as np, cv2, imageio_ffmpeg
from render import Cam, raycast
from world import (DOOR, ROBOT, BOXF, CORD, PLATE, ARM, box_frame, door_frame, door_shapes, handle_shapes,
                   arm_shapes, cylinder, block, frame_mat)

TEXTURED = {'door', 'side0', 'side1', 'bottom', 'shelf', 'top', 'drawer'}
# outline of the far edge of the table in the camera image (the camera does not move)
TABLE_EDGE = [(-10, 335), (175, 324), (225, 320), (280, 319), (320, 324), (350, 330), (405, 345), (535, 362), (650, 381)]
LIGHT = np.array([0.55, 0.35, 0.75]) / np.linalg.norm([0.55, 0.35, 0.75])
# the lettering on the lower drawer, (y from, y to, z from, z to) on its front face in the box frame
LABEL_AT = (0.059, 0.158, 0.045, 0.064)


def label_image():
    a = np.zeros((72, 400), np.uint8)
    cv2.putText(a, 'Tea box', (8, 58), cv2.FONT_HERSHEY_COMPLEX, 2.25, 255, 3, cv2.LINE_AA)
    return cv2.GaussianBlur(a, (5, 5), 1.2).astype(np.float32) / 255.0


def add_label(col, local):
    """paint the lettering onto pixels (colours col) of the drawer front at box coordinates local"""
    y0, y1, z0, z1 = LABEL_AT
    img = label_image()
    h, w = img.shape
    u = np.round((local[:, 1] - y0) / (y1 - y0) * (w - 1)).astype(int)
    v = np.round((z1 - local[:, 2]) / (z1 - z0) * (h - 1)).astype(int)
    inside = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    alpha = np.zeros(len(col), np.float32)
    alpha[inside] = 0.5 * img[v[inside], u[inside]]
    return col * (1 - alpha[:, None]) + np.array((215, 200, 185), np.float32) * alpha[:, None]


def frame_prims(M, o, k, base):
    """all shapes of the object and the robot in video frame k of the rollout o"""
    geo, P, calib = M['geo'], M['params'], M['calib']
    p, R, th, cR = o['box_p'][k], o['box_R'][k], o['theta'][k], o['cord_R'][k]
    prims = box_frame(geo, p, R) + door_shapes(geo, p, R, th) + handle_shapes(P, geo, p, R, th, cR)
    prims += arm_shapes(calib, o['K'], k, o['hand_p'][k], o['hand_R'][k], o['jaw'][k], M['grip'])
    return prims + base


def door_mask(cam, M, o, k, base):
    """visible part of the upper door"""
    prims = frame_prims(M, o, k, base)
    door = [p for p in prims if p.pid == DOOR]
    q = cam.project(door[0].V)
    lo = np.floor(q.min(0)).astype(int) - 2
    hi = np.ceil(q.max(0)).astype(int) + 3
    roi = (max(lo[0], 0), max(lo[1], 0), min(hi[0], cam.W), min(hi[1], cam.H))
    if roi[0] >= roi[2] or roi[1] >= roi[3]:
        return np.zeros((cam.H, cam.W), bool)
    _, ids = raycast(cam, prims, roi=roi)
    return ids == DOOR


def draw(cam, prims):
    H, W = cam.H, cam.W
    depth = np.full((H, W), np.inf, np.float32)
    ids = np.zeros((H, W), np.int16)
    normals = np.zeros((H, W, 3), np.float32)
    index = np.full((H, W), -1, np.int32)
    raycast(cam, prims, depth, ids, normals=normals, index=index)
    return depth, ids, normals, index


def below_edge(W, H, scale=1.0):
    pts = np.array(TABLE_EDGE, float)
    y = np.interp(np.arange(W) / scale, pts[:, 0], pts[:, 1]) * scale
    return np.arange(H)[:, None] >= y[None, :]


def clean_plate(first, hide, box_hide):
    """the first frame without the box and the robot: wall and table continued into the holes"""
    H, W = first.shape[:2]
    img = first.astype(np.float32)
    out = img.copy()
    table = below_edge(W, H)
    wall = ~table
    hole = hide | box_hide
    # wall = vertical profile of a clean strip + an offset for every column (keeps the corners of the room)
    ref = np.median(img[:, 325:395], axis=1)
    ref[305:] = ref[304]
    ref = cv2.GaussianBlur(ref.reshape(H, 1, 3), (1, 9), 2).reshape(H, 3)
    offs = np.full((W, 3), np.nan, np.float32)
    for x in range(W):
        free = np.nonzero(~hole[:80, x] & wall[:80, x])[0]
        if len(free) > 8:
            offs[x] = np.median(img[free, x] - ref[free], axis=0)
    good = np.nonzero(~np.isnan(offs[:, 0]) & (np.arange(W) > 325))[0]
    for c in range(3):
        offs[:, c] = np.interp(np.arange(W), good, offs[good, c])
    offs[:325] = 0
    shade = np.ones(W)
    shade[:200] = 0.80 + 0.20 * np.arange(200) / 200.0
    model = np.clip((ref[:, None, :] + offs[None, :, :]) * shade[None, :, None], 0, 255)
    m = hole & wall
    out[m] = model[m]
    # behind the robot the light is not the same at all heights: continue what is left over around it
    res = np.clip(img - model + 128, 0, 255).astype(np.uint8)
    dark = cv2.cvtColor(first, cv2.COLOR_BGR2GRAY) < 70
    unknown = (hole | table | cv2.dilate(dark.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)).astype(np.uint8)
    unknown[:, :360] = 1
    filled = cv2.inpaint(res, unknown, 6, cv2.INPAINT_NS).astype(np.float32) - 128
    filled = cv2.GaussianBlur(filled, (21, 21), 7)
    r = hide & wall & ~box_hide & (np.arange(W)[None] >= 360)
    out[r] = np.clip(model + filled, 0, 255)[r]
    # table: under the box the colour of the free part of the same row, under the robot from both sides
    for y in range(H):
        xs = np.nonzero(hole[y] & table[y])[0]
        if not len(xs):
            continue
        free = np.nonzero(~hole[y] & table[y])[0]
        if not len(free):
            continue
        right = xs[xs >= 220]
        if len(right):
            out[y, right] = np.stack([np.interp(right, free, img[y, free, c]) for c in range(3)], 1)
    # under the box: carry the dark table and its reflections up from just below the box, column by column
    under = np.zeros((220, 3), np.float32)
    last = np.median(img[H - 40:, :220].reshape(-1, 3), axis=0)
    for x in range(219, -1, -1):
        ys = np.nonzero(hole[:, x] & table[:, x])[0]
        if len(ys) and ys.max() + 4 < H:
            last = np.median(img[ys.max() + 4:ys.max() + 14, x], axis=0)
        under[x] = last
    under = cv2.GaussianBlur(under.reshape(1, 220, 3), (31, 1), 6).reshape(220, 3)
    m = hole & table
    m[:, 220:] = False
    ys, xs = np.nonzero(m)
    out[ys, xs] = under[xs]
    blur = cv2.GaussianBlur(out, (5, 5), 1.2)
    soft = cv2.GaussianBlur(hole.astype(np.float32), (7, 7), 2.0)[..., None]
    soft = np.maximum(soft, hole[..., None].astype(np.float32) * 0.6)
    return np.clip(out * (1 - soft) + blur * soft, 0, 255).astype(np.uint8)


class Renderer:
    def __init__(self, M, o, first, base, ss=2):
        c = M['calib']
        self.M, self.o, self.base = M, o, base
        self.first = first
        self.cam0 = Cam(c['f'], c['rv'], c['tv'], c['k1'])
        self.ss = ss
        self.cam = Cam(c['f'] * ss, c['rv'], c['tv'], c['k1'], 640 * ss, 480 * ss, 320 * ss, 240 * ss)
        prims0 = frame_prims(M, o, 0, base)
        _, ids0, _, index0 = draw(self.cam0, prims0)
        tags = sorted(TEXTURED)
        self.code = {t: i + 1 for i, t in enumerate(tags)}
        tagmap = np.zeros(ids0.shape, np.uint8)
        for i, p in enumerate(prims0):
            if p.tag in self.code:
                tagmap[index0 == i] = self.code[p.tag]
        self.tagmap = tagmap
        self.grown = {}
        self.mean_colour = {}
        # texture: the first frame with the white cords painted out
        hsv = cv2.cvtColor(first, cv2.COLOR_BGR2HSV)
        white = (hsv[..., 1] < 45) & (hsv[..., 2] > 140)
        near = cv2.dilate((index0 >= 0).astype(np.uint8) & (ids0 == CORD).astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
        cordpix = near & (white | (ids0 == CORD))
        cordpix = cv2.dilate(cordpix.astype(np.uint8), np.ones((3, 3), np.uint8))
        self.tex = cv2.inpaint(first, cordpix, 4, cv2.INPAINT_TELEA)
        # the lettering is painted on separately (seen from the first camera it is only a smudge)
        if 'drawer' in self.code:
            d = cv2.erode((tagmap == self.code['drawer']).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            self.tex[d] = cv2.medianBlur(self.tex, 11)[d]
        # the cord pixels belong to whatever is behind them
        for code in self.code.values():
            grown = cv2.dilate((tagmap == code).astype(np.uint8), np.ones((13, 13), np.uint8)) > 0
            tagmap[grown & (cordpix > 0) & (ids0 == CORD)] = code
        hide = (ids0 == ROBOT) | (ids0 == ARM)
        hide = cv2.dilate(hide.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        grown = cv2.dilate(hide.astype(np.uint8), np.ones((41, 41), np.uint8)) > 0
        grown[:, :360] = False
        hsv_dark = (hsv[..., 2] < 70) | (((hsv[..., 0] < 22) | (hsv[..., 0] > 170)) & (hsv[..., 1] > 130))
        grey = cv2.cvtColor(first, cv2.COLOR_BGR2GRAY)
        thin = cv2.morphologyEx(grey, cv2.MORPH_BLACKHAT, np.ones((9, 9), np.uint8)) > 14   # cables
        robot_px = grown & (hsv_dark | thin) & ~below_edge(640, 480)
        hide |= cv2.dilate(robot_px.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        boxhide = (ids0 == BOXF) | (ids0 == DOOR) | (ids0 == PLATE) | (ids0 == CORD)
        # hardly grown: a real edge left outside the drawn box looks better than a strip of filled background
        boxhide = cv2.dilate(boxhide.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        # the box runs out of the picture on the left
        boxhide[:400, :8] |= boxhide[:400, 8:9]
        self.plate = clean_plate(first, hide & ~boxhide, boxhide)
        self.plate_big = cv2.resize(self.plate, (640 * ss, 480 * ss), interpolation=cv2.INTER_LINEAR)

    def set_supersampling(self, ss):
        c = self.M['calib']
        self.ss = ss
        self.cam = Cam(c['f'] * ss, c['rv'], c['tv'], c['k1'], 640 * ss, 480 * ss, 320 * ss, 240 * ss)
        self.plate_big = cv2.resize(self.plate, (640 * ss, 480 * ss), interpolation=cv2.INTER_LINEAR)

    def plain(self, tag, local):
        """colour of a front face seen from elsewhere: its mean colour in the first frame, with some grain
        (the camera sees these faces at such a slant that their pixels would only smear)"""
        if tag not in self.mean_colour:
            px = self.tex[self.tagmap == self.code[tag]]
            self.mean_colour[tag] = np.median(px, axis=0) if len(px) else np.array((110, 135, 165))
        y, z = local[:, 1], local[:, 2]
        grain = 1.0
        if tag != 'drawer':
            grain = (1 + 0.022 * np.sin(z * 690 + 2.0 * np.sin(y * 31)) + 0.012 * np.sin(z * 1730 + 1.7 * np.sin(y * 17))
                     + 0.015 * np.sin(z * 260 + y * 40))[:, None]
        return self.mean_colour[tag] * grain * (1.12 if tag == 'drawer' else 1.05)

    def colour(self, cam, k, img, novel=False):
        """draw frame k of the rollout over img (the background for camera cam)"""
        M, o = self.M, self.o
        geo = M['geo']
        prims = frame_prims(M, o, k, self.base)
        depth, ids, normals, index = draw(cam, prims)
        hit = index >= 0
        if not hit.any():
            return img
        ys, xs = np.nonzero(hit)
        idx = index[ys, xs]
        nrm = normals[ys, xs]
        col = np.array([p.color for p in prims], np.float32)[idx]
        lam = np.clip(nrm @ LIGHT, 0, 1)
        col = col * (0.62 + 0.55 * lam)[:, None]
        X = cam.C + depth[ys, xs][:, None] * cam.rays[ys, xs]
        tags = np.array([self.code.get(p.tag, 0) for p in prims])[idx]
        now = {'box': (o['box_p'][k], o['box_R'][k]), 'door': door_frame(geo, o['box_p'][k], o['box_R'][k], o['theta'][k])}
        start = {'box': (o['box_p'][0], o['box_R'][0]), 'door': door_frame(geo, o['box_p'][0], o['box_R'][0], o['theta'][0])}
        for tag, code in self.code.items():
            m = np.nonzero(tags == code)[0]
            if not len(m):
                continue
            key = 'door' if tag == 'door' else 'box'
            T, R = now[key]
            T0, R0 = start[key]
            local = (X[m] - T) @ R
            nl = nrm[m] @ R
            front = nl[:, 0] > 0.9
            face = front | (nl[:, 1] < -0.9)
            if novel and front.any():
                f = front
                col[m[f]] = self.plain(tag, local[f]) * (0.72 + 0.4 * lam[m[f]])[:, None]
                face = face & ~front
            else:
                front = np.zeros(len(m), bool)
            X0 = local @ R0.T + T0
            uv = self.cam0.project(X0).astype(np.float32)
            u = np.clip(np.round(uv[:, 0]).astype(int), 0, 639)
            v = np.clip(np.round(uv[:, 1]).astype(int), 0, 479)
            seen = face & (self.tagmap[v, u] == code)
            # pixels just off the edge of the texture still take its colour
            if code not in self.grown:
                self.grown[code] = cv2.dilate((self.tagmap == code).astype(np.uint8), np.ones((5, 5), np.uint8))
            seen |= face & (self.grown[code][v, u] > 0)
            if seen.any():
                n = int(seen.sum())
                w = 1 + (n - 1) // 1024
                mx = np.zeros((w, 1024), np.float32)
                my = np.zeros((w, 1024), np.float32)
                mx.ravel()[:n] = uv[seen, 0]
                my.ravel()[:n] = uv[seen, 1]
                c = cv2.remap(self.tex, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).reshape(-1, 3)[:n]
                # keep the light of the first frame, change it as the face turns
                n0 = nl[seen] @ R0.T
                ratio = (0.62 + 0.55 * np.clip(nrm[m[seen]] @ LIGHT, 0, 1)) / (0.62 + 0.55 * np.clip(n0 @ LIGHT, 0, 1))
                col[m[seen]] = c * np.clip(ratio, 0.75, 1.2)[:, None]
            unseen = face & ~seen
            if unseen.any():
                base_c = np.array((150, 170, 196) if tag != 'door' else (120, 138, 155), np.float32)
                col[m[unseen]] = base_c * (0.7 + 0.35 * lam[m[unseen]])[:, None]
            if tag == 'drawer':
                f = nl[:, 0] > 0.9
                if f.any():
                    col[m[f]] = add_label(col[m[f]], local[f])
            rest = ~face & ~front
            if rest.any() and tag != 'door':
                col[m[rest]] = np.array((96, 128, 162), np.float32) * (0.55 + 0.5 * lam[m[rest]])[:, None]
            elif rest.any():
                col[m[rest]] = np.array((66, 82, 112), np.float32) * (0.75 + 0.45 * lam[m[rest]])[:, None]
        img = img.copy()
        img[ys, xs] = np.clip(col, 0, 255).astype(np.uint8)
        return img

    def seconds_per_frame(self):
        t = time.time()
        self.camera_frame(0)
        return time.time() - t

    def camera_frame(self, k):
        img = self.colour(self.cam, k, self.plate_big)
        return cv2.resize(img, (640, 480), interpolation=cv2.INTER_AREA)


# ---------------------------------------------------------------- novel view
def look_at(pos, target):
    f = target - pos
    f = f / np.linalg.norm(f)
    r = np.cross(f, np.array([0, 0, 1.0]))
    r /= np.linalg.norm(r)
    d = np.cross(f, r)
    R = np.stack([r, d, f])
    return cv2.Rodrigues(R)[0].ravel(), -R @ pos


# the recorded room is dim; lift the dark tones of the novel view so that the black arm can be made out
BRIGHTEN = np.round(255 * (np.arange(256) / 255.0) ** 0.78).astype(np.uint8)


class Novel:
    def __init__(self, renderer):
        self.r = renderer
        M, o = renderer.M, renderer.o
        cam0 = renderer.cam0
        R0, p0 = o['box_R'][0], o['box_p'][0]
        front = R0[:, 0]
        az_front = np.arctan2(front[1], front[0])
        centre = np.array([0.5 * p0[0] - 0.02, 0.5 * p0[1] - 0.02, 0.14])
        d0 = cam0.C - centre
        az0 = np.arctan2(d0[1], d0[0])
        diff = (az0 - az_front + np.pi) % (2 * np.pi) - np.pi
        az = az0 - np.sign(diff) * np.radians(36)
        el, dist = np.radians(35), 0.69
        pos = centre + dist * np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
        rv, tv = look_at(pos, centre)
        ss = renderer.ss
        self.cam = Cam(560 * ss, rv, tv, 0.0, 640 * ss, 480 * ss, 320 * ss, 240 * ss)
        self.back = self.background()

    def background(self):
        """table, wall, shelf with plant: the static room seen from the new place"""
        cam, cam0, first = self.cam, self.r.cam0, self.r.first
        W, H = cam.W, cam.H
        rays = cam.rays
        C = cam.C
        # table outline on the plane z = 0, from the camera image
        pts = []
        for u, v in TABLE_EDGE[1:-1] + [(639, 379)]:
            d = cam0.rays[min(v, 479), min(max(u, 0), 639)]
            pts.append((cam0.C - cam0.C[2] / d[2] * d)[:2])
        axis = -cam0.R[2, :2]                      # from the scene towards the first camera
        axis = axis / np.linalg.norm(axis)
        side = np.array([-axis[1], axis[0]])
        pts = np.array(pts)
        near = [pts[-1] + axis * 0.55, pts[0] + axis * 0.75 - side * 0.25, pts[0] - side * 0.35]
        poly = np.array(list(pts) + near)
        img = np.zeros((H, W, 3), np.float32)
        img[:] = (132, 122, 112)
        # floor / room behind: a soft gradient
        img *= np.linspace(1.08, 0.82, H)[:, None, None]
        # wall plane behind the table
        wall_d = 0.86                              # distance from the first camera along the ground
        n = np.r_[axis, 0]
        origin = np.r_[cam0.C[:2] - axis * wall_d, 0]
        with np.errstate(divide='ignore', invalid='ignore'):
            tw = ((origin - C) @ n) / (rays @ n)
        Xw = C + tw[..., None] * rays
        onwall = (tw > 0) & (rays @ n < 0) & (Xw[..., 2] > -0.02) & (Xw[..., 2] < 0.62)
        s = (Xw[..., :2] - origin[:2]) @ side
        onwall &= np.abs(s) < 0.75
        shade = np.clip(1.0 - 0.22 * np.abs(s) - 0.15 * np.clip(Xw[..., 2], 0, 1), 0.6, 1.05)
        wallc = np.median(first[180:260, 270:380].reshape(-1, 3), axis=0)
        img[onwall] = (wallc[None, None] * shade[..., None])[onwall]
        with np.errstate(divide='ignore', invalid='ignore'):
            tt = -C[2] / rays[..., 2]
        Xt = C + np.where(np.isfinite(tt), tt, 0)[..., None] * rays
        inside = np.zeros((H, W), bool)
        x, y = Xt[..., 0], Xt[..., 1]
        for i in range(len(poly)):
            (x1, y1), (x2, y2) = poly[i], poly[(i + 1) % len(poly)]
            cross = ((y1 > y) != (y2 > y)) & (x < (x2 - x1) * (y - y1) / (y2 - y1 + 1e-12) + x1)
            inside ^= cross
        inside &= (tt > 0) & (~onwall | (tt < tw))
        tabc = np.median(first[420:470, 200:450].reshape(-1, 3), axis=0)
        sheen = 1.0 + 0.3 * np.exp(-((x + 0.05)**2 + (y + 0.25)**2) / 0.15)
        img[inside] = (tabc[None, None] * sheen[..., None])[inside]
        # shelf and plant on the wall
        def on_wall(u, v, out=0.0):
            d = cam0.rays[v, u]
            t = ((origin + n * out - cam0.C) @ n) / (d @ n)
            return cam0.C + t * d
        Rw = frame_mat(np.r_[side, 0], n)          # x along the wall, y out of the wall
        a, b = on_wall(180, 143, 0.04), on_wall(262, 143, 0.04)
        mid = (a + b) / 2
        half = np.linalg.norm(b - a) / 2
        prims = [block((-half, -0.05, -0.007), (half, 0.05, 0.007), mid, Rw, (120, 135, 160), 1)]
        pot_c = on_wall(208, 130, 0.05)
        top = on_wall(208, 85, 0.05)
        prims.append(cylinder(np.r_[pot_c[:2], mid[2] + 0.012], np.r_[pot_c[:2], top[2]], 0.020, (25, 22, 20), 1, 12))
        rng = np.random.default_rng(1)
        for i in range(26):
            a0 = np.r_[pot_c[:2], top[2]]
            tip = a0 + np.array([rng.uniform(-0.028, 0.028), rng.uniform(-0.028, 0.028), rng.uniform(0.004, 0.03)])
            prims.append(cylinder(a0 * 0.4 + tip * 0.6, tip, 0.006, (40, int(rng.uniform(70, 110)), 45), 1, 5))
        for s_ in (-1, 1):
            e = mid + Rw[:, 0] * half * s_
            prims.append(cylinder(e - Rw[:, 1] * 0.05 + [0, 0, 0.09], e + Rw[:, 1] * 0.05, 0.003, (30, 28, 26), 1, 5))
        depth, ids, normals, index = draw(cam, prims)
        hit = index >= 0
        col = np.array([p.color for p in prims], np.float32)[index[hit]]
        lam = np.clip(normals[hit] @ LIGHT, 0, 1)
        img[hit] = col * (0.65 + 0.55 * lam)[:, None]
        # soft shadow on the table under box and robot
        o = self.r.o
        W_, D_ = self.r.M['geo']['W'], self.r.M['geo']['Dp']
        local = (np.stack([x, y, np.zeros_like(x)], -1) - o['box_p'][0]) @ o['box_R'][0]
        dx = np.maximum(np.maximum(-D_ - local[..., 0], local[..., 0]), 0)
        dy = np.maximum(np.maximum(-local[..., 1], local[..., 1] - W_), 0)
        shadow = 1 - 0.45 * np.exp(-(dx**2 + dy**2) / 0.0006) - 0.4 * np.exp(-(x**2 + y**2) / 0.003)
        img[inside] *= np.clip(shadow, 0.4, 1)[inside][:, None]
        return np.clip(img, 0, 255).astype(np.uint8)

    def frame(self, k):
        img = self.r.colour(self.cam, k, self.back, novel=True)
        img = cv2.resize(img, (640, 480), interpolation=cv2.INTER_AREA)
        return cv2.LUT(img, BRIGHTEN)


def write_video(path, frames):
    w = imageio_ffmpeg.write_frames(path, (640, 480), fps=10, pix_fmt_in='bgr24', pix_fmt_out='yuv420p',
                                    codec='libx264', macro_block_size=16, output_params=['-crf', '18', '-threads', '1'])
    w.send(None)
    for f in frames:
        w.send(np.ascontiguousarray(f))
    w.close()
