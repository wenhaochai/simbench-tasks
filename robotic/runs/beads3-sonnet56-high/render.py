"""camera.mp4 (the recorded viewpoint) and novel.mp4 (a viewpoint from the side), drawn from the simulated state."""
import os
import numpy as np, cv2
import imageio_ffmpeg
from scene import C, HERE, Camera, recorded_camera, prism, box, prim_vertices, brush_axes, WOOD, FERRULE, THICK

LIGHT = np.array([0.25, -0.35, 0.9]) / np.linalg.norm([0.25, -0.35, 0.9])
TEX_RES, TEX_U0 = 0.001, -0.07

BOX_FACES = [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]]


def prism_faces(k):
    f = [[i, (i + 1) % k, k + (i + 1) % k, k + i] for i in range(k)]
    f.append(list(range(k))[::-1])
    f.append(list(range(k, 2 * k)))
    return f


# ---- appearance of the gripper (drawn only; occlusion in the masks uses the fitted silhouette parts).
# Hand frame: z points to the gripper tip, y along the jaws, x away from the top (wrist camera) side.
BLACK, DARK, YELLOW, WHITE = [25, 22, 20], [46, 42, 40], [38, 205, 240], [228, 230, 230]


def plate_part(yz, x0, x1):
    """a polygon in the hand's y-z plane, extruded along x"""
    yz = np.array(yz, float)
    k = len(yz)
    return np.vstack([np.c_[np.full(k, x0), yz], np.c_[np.full(k, x1), yz]])


def cone(p0, p1, r0, r1, k=14):
    V = prism(p0, p1, 1.0, k)
    V[:k] = np.asarray(p0) + (V[:k] - p0) * r0
    V[k:] = np.asarray(p1) + (V[k:] - p1) * r1
    return V


# wrist camera, fitted to its white outline in the recordings: centre, rotation vector, half sizes
WCAM = (-.07264, -.00716, .06594, -.29251, .14216, -.06749, .02622, .01812, .00908)


def wcam_frame():
    """centre, axis away from the wrist, across, normal of the back face, half sizes"""
    p = np.array(WCAM)
    Rb = cv2.Rodrigues(p[3:6])[0]
    e1, e3 = -Rb[:, 0], -Rb[:, 2]
    return p[:3], e1, np.cross(e3, e1), e3, np.abs(p[6:9])


def wcam_parts():
    c, e1, e2, e3, (L, W, T) = wcam_frame()

    def slab(outline, t0, t1):
        q = np.array([c + u * e1 + v * e2 for u, v in outline])
        return np.vstack([q + t0 * e3, q + t1 * e3])
    k = .4 * W
    body = [(-L, -W + k), (-L + k, -W), (L - k, -W), (L, -W + k), (L, W - k), (L - k, W), (-L + k, W), (-L, W - k)]
    u0, u1 = .38 * L, .54 * L
    band = [(u0, -W * 1.07), (u1, -W * 1.07), (u1, 0), (u1, W * 1.07), (u0, W * 1.07)]
    return [('wcam', WHITE, slab(body, -T, T)), ('strap', BLACK, slab(band, -T * 1.15, T * 1.15)),
            ('post', BLACK, box([-.036, -.008, .062], [.012, .012, .007]))]


def wcam_details():
    c, e1, e2, e3, (L, W, T) = wcam_frame()
    back, front = c + e3 * (T + .0015), c - e3 * (T + .0015)
    cable = np.array([back + e1 * .05 * L, back + e1 * .7 * L + e3 * .003, c + e1 * 1.45 * L + e3 * .010,
                      (-.108, -.012, .040), (-.102, -.028, .010), (-.082, -.048, -.026),
                      (-.062, -.052, -.062), (-.048, -.046, -.096), (-.040, -.038, -.132)])
    out = [('line', cable, (34, 31, 30))]
    for point, col, face in ((back + e1 * .02 * L, (120, 114, 108), e3),
                             (back - e1 * .72 * L + e2 * .42 * W, (80, 74, 70), e3),
                             (back - e1 * .72 * L - e2 * .42 * W, (80, 74, 70), e3),
                             (front + e1 * .2 * L, (60, 45, 40), -e3)):
        out.append(('dot', np.array([point, point + .01 * face]), col))   # second point: outward normal
    return out


def gripper_parts(a):
    yc = -0.010
    parts = [('carriage', BLACK, box([-.005, yc, .068], [.024, .034, .030]))]
    for side in (1, -1):
        parts.append(('flange', BLACK, plate_part([(yc + side * y, z) for y, z in
                      ((.016, .046), (.098, .058), (.101, .090), (.074, .093), (.022, .114))], -.009, .002)))
    parts.append(('tape', YELLOW, cone(np.array([-.001, -.010, .098]), np.array([.007, -.006, .164]), .023, .010)))
    return parts + wcam_parts()


def arm_parts(robot, a):
    """(name, colour, world vertices) of everything drawn for one arm"""
    links, hand = robot.links(a), robot.hand(a)
    local = []
    for name, link, kind, col, p in C['prims']:
        if name in ('tape', 'jaw', 'jawL', 'jawR', 'wcam'):
            continue
        V = prism(p[0:3], p[3:6], p[6], 18) if kind == 'cyl' else prim_vertices(kind, p)
        local.append((name, link, col, V))
        if name in ('grip', 'fore', 'upper'):   # seams of the housings
            p0, p1 = np.array(p[0:3]), np.array(p[3:6])
            for s in (.3, .72):
                c, d = p0 + (p1 - p0) * s, (p1 - p0) / np.linalg.norm(p1 - p0) * .0035
                local.append((name + '_seam', link, DARK, prism(c - d, c + d, p[6] * 1.025, 18)))
    local += [(name, 6, col, V) for name, col, V in gripper_parts(a)]
    out = []
    for name, link, col, V in local:
        R, t = hand if link == 6 else links[link]
        out.append((name, col, np.einsum('nij,kj->nki', R, V) + t[:, None]))
    return out


# lines and dots on the gripper, in the hand frame: (kind, points, colour)
DETAILS = [('rib', np.array([(-.0105, .022, .056), (-.0105, .078, .070)]), (78, 72, 68)),
           ('rib', np.array([(-.0105, .026, .100), (-.0105, .074, .086)]), (70, 64, 60)),
           ('rib', np.array([(-.0105, -.042, .056), (-.0105, -.098, .070)]), (78, 72, 68)),
           ('rib', np.array([(-.0105, -.046, .100), (-.0105, -.094, .086)]), (70, 64, 60)),
           ('dot', np.array([(-.032, -.010, .012), (-.042, -.010, .012)]), (120, 116, 112))]


def look_at(pos, target, fpx, w, h):
    z = target - pos
    z = z / np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z])
    return Camera(R, -R @ pos, [fpx, fpx], [w / 2, h / 2], 0.0)


NEAR = 0.05


def clip_near(cam, P):
    """cut a polygon at the near plane of the camera"""
    d = cam.depth(P) - NEAR
    out = []
    for i in range(len(P)):
        j = (i + 1) % len(P)
        if d[i] >= 0:
            out.append(P[i])
        if (d[i] >= 0) != (d[j] >= 0):
            out.append(P[i] + (P[j] - P[i]) * (d[i] / (d[i] - d[j])))
    return np.array(out).reshape(-1, 3)


def shade(col, normal, view):
    d = max(0.0, float(normal @ LIGHT))
    h = LIGHT + view
    h = h / (np.linalg.norm(h) + 1e-9)
    s = max(0.0, float(normal @ h))
    c = np.asarray(col, float)
    if c.max() < 90:  # black plastic: dim, with a broad bluish sheen so that the round parts read as round
        rim = (1 - max(0.0, float(normal @ view))) ** 2
        c = c * (0.55 + 0.6 * d) + np.array([22., 15., 11.]) * s ** 8 + 55 * s ** 40 + 34 * rim
    elif c[0] < 80 and c[2] > 200:  # the yellow tape
        c = c * (0.8 + 0.3 * d) + 30 * s ** 30
    else:
        c = c * (0.62 + 0.42 * d) + 30 * s ** 30
    return tuple(float(v) for v in np.clip(c, 0, 255))


class Scene:
    def __init__(self, first, mask0, ztable, strands, robot, pos, prm):
        self.zt, self.strands, self.robot, self.pos, self.prm = ztable, strands, robot, pos, prm
        plate = cv2.imread(os.path.join(HERE, 'plate.png'))
        # match the brightness of this recording using the pixels of its first frame that show the bare table
        diff = np.abs(first.astype(int) - plate.astype(int)).max(2)
        clear = (diff < 30) & ~(cv2.dilate((mask0 > 0).astype(np.uint8), np.ones((5, 5))) > 0)
        if clear.sum() > 2000:
            gain = (first[clear].astype(float).mean(0) + 1) / (plate[clear].astype(float).mean(0) + 1)
            plate = np.clip(plate * gain, 0, 255).astype(np.uint8)
            a = cv2.GaussianBlur(cv2.erode(clear.astype(np.uint8), np.ones((3, 3))).astype(np.float32), (0, 0), 1.0)[..., None]
            plate = (plate * (1 - a) + first * a).astype(np.uint8)
        self.plate = plate
        rng = np.random.default_rng(2)
        red = first[mask0 > 0]
        if len(red) < 10:
            red = np.array([[35, 10, 235]], np.uint8)
        red = red[np.argsort(red.astype(int).sum(1))]
        lo, hi = int(.5 * len(red)), max(int(.98 * len(red)), 1)
        self.bead_col = red[rng.integers(lo, max(hi, lo + 1), len(pos[0]))].astype(float) * rng.uniform(.9, 1.08, (len(pos[0]), 1))
        ang = rng.uniform(0, 2 * np.pi, (len(pos[0]), 2))
        self.grain = np.stack([np.cos(ang), np.sin(ang)], -1) * rng.uniform(.8, 1.25, (len(pos[0]), 2, 1))
        self.tex = {a: cv2.imread(os.path.join(HERE, f'brush_{a}.png')) for a in 'LR'}
        self.parts = {a: arm_parts(robot, a) for a in 'LR'}
        self.hand = {a: robot.hand(a) for a in 'LR'}
        self.links = {a: robot.links(a) for a in 'LR'}

    # ---------------------------------------------------------------- table
    def backdrop(self, cam, w, h, ss):
        rec = recorded_camera()
        W, H = w * ss, h * ss
        u, v = np.meshgrid((np.arange(W) + .5) / ss - .5, (np.arange(H) + .5) / ss - .5)
        d = cam.rays(np.stack([u, v], -1))
        s = (self.zt - cam.pos[2]) / np.minimum(d[..., 2], -1e-3)
        X = cam.pos + d * s[..., None]
        uv = rec.project(X).astype(np.float32)
        img = cv2.remap(self.plate, uv[..., 0], uv[..., 1], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        out = (uv[..., 0] < 0) | (uv[..., 0] > 223) | (uv[..., 1] > 223)
        base = np.median(self.plate[150:200, 30:190].reshape(-1, 3), 0)
        soft = cv2.GaussianBlur(img, (0, 0), 6 * ss)
        img[out] = (0.5 * soft[out] + 0.5 * base).astype(np.uint8)
        # the table ends; the room behind it is grey
        far = rec.on_plane(np.array([[112.0, 2.0]]), self.zt)[0, 1]
        off = (X[..., 1] > far) | (np.abs(X[..., 0]) > 0.62) | (X[..., 1] < -0.50) | (d[..., 2] > -1e-3)
        room = np.linspace(150, 100, H)[:, None, None] * np.array([1.0, 0.98, 0.96])
        img = np.where(off[..., None], room.astype(np.uint8), img)
        edge = (np.abs(X[..., 1] - far - 0.006) < 0.008) & (np.abs(X[..., 0]) <= 0.62) & (d[..., 2] < -1e-3)
        img[edge] = (235, 238, 238)
        return img

    # ---------------------------------------------------------------- drawing
    def shadows(self, img, cam, f, ss):
        H, W = img.shape[:2]
        m = np.zeros((H // 4, W // 4), np.float32)

        def cast(P):
            s = np.maximum(P[:, 2] - self.zt, 0) / LIGHT[2]
            G = P - LIGHT * s[:, None]
            q = cam.project(G) * ss / 4
            height = float(np.mean(np.maximum(P[:, 2] - self.zt, 0)))
            tmp = np.zeros_like(m)
            cv2.fillConvexPoly(tmp, cv2.convexHull(np.round(q).astype(np.int32)), float(np.clip(1.0 - height / 0.22, 0, 1)))
            np.maximum(m, tmp, out=m)
        for a in 'LR':
            for name, col, Wv in self.parts[a]:
                if name not in ('base', 'shoulder', 'upper'):
                    cast(Wv[f])
            r, mid, tip = self.strands[a]
            cast(np.vstack([r[f], mid[f], tip[f]]).astype(float))
        m = cv2.GaussianBlur(m, (0, 0), 1.6 * ss * W / (224 * ss * 4) + 1)
        m = cv2.resize(m, (W, H), interpolation=cv2.INTER_LINEAR)
        cv2.multiply(img, cv2.merge([1 - 0.26 * m] * 3), img, dtype=cv2.CV_8U)

    def beads(self, img, cam, f, ss):
        P = self.pos[f].astype(float)
        if not len(P):
            return
        # drawn at the size at which the camera model sees them (the recorded grains look larger than their contact size)
        r = self.robot.bead_radius * (self.prm['rvis'] / self.prm['radius'])
        # two small grains around each sphere give the heap the ragged, granular look of the recording
        for k in range(2):
            G = P + np.c_[self.grain[:, k], np.zeros(len(P))] * self.robot.bead_radius[:, None]
            G[:, 2] -= 0.3 * self.robot.bead_radius
            q = cam.project(G) * ss + (ss - 1) / 2
            g = 0.55 * r * cam.f[0] / np.maximum(cam.depth(G), .05) * ss
            H, W = img.shape[:2]
            for i in np.nonzero((cam.depth(G) > .05) & (q[:, 0] > -20) & (q[:, 0] < W + 20) & (q[:, 1] > -20) & (q[:, 1] < H + 20))[0]:
                cv2.circle(img, (int(q[i, 0] * 8), int(q[i, 1] * 8)), int(g[i] * 8), tuple(np.clip(self.bead_col[i] * (0.9 + 0.1 * k), 0, 255).tolist()), -1, cv2.LINE_8, 3)
        Z = cam.depth(P)
        uv = cam.project(P) * ss + (ss - 1) / 2
        rx, ry = r * cam.f[0] / Z * ss, r * cam.f[1] / Z * ss
        order = np.argsort(P[:, 2], kind='stable')
        height = np.clip((P[:, 2] - self.zt - self.prm['radius']) / (4 * self.prm['radius']), 0, 1)
        H, W = img.shape[:2]
        vis = (Z > .05) & (uv[:, 0] > -20) & (uv[:, 0] < W + 20) & (uv[:, 1] > -20) & (uv[:, 1] < H + 20)
        for i in order:
            if not vis[i]:
                continue
            c = self.bead_col[i] * (0.97 + 0.08 * height[i])
            center = (int(uv[i, 0] * 8), int(uv[i, 1] * 8))
            ax = (int(rx[i] * 8), int(ry[i] * 8))
            cv2.ellipse(img, center, ax, 0, 0, 360, tuple(np.clip(c * 0.95, 0, 255).tolist()), -1, cv2.LINE_8, 3)
            inner = (int(rx[i] * 6), int(ry[i] * 6))
            cv2.ellipse(img, center, inner, 0, 0, 360, tuple(np.clip(c, 0, 255).tolist()), -1, cv2.LINE_8, 3)
            if i % 9 == 0:
                cv2.circle(img, (center[0] - ax[0] // 3, center[1] - ax[1] // 3), int(rx[i] * 2), tuple(np.clip(c + (25, 22, 20), 0, 255).tolist()), -1, cv2.LINE_8, 3)

    def faces_of_arm(self, cam, f):
        items = []
        for a in 'LR':
            parts = list(self.parts[a])
            for name, col, Wv in parts:
                V = Wv[f]
                faces = BOX_FACES if len(V) == 8 else prism_faces(len(V) // 2)
                centre = V.mean(0)
                for face in faces:
                    P = V[face]
                    nrm = np.cross(P[1] - P[0], P[2] - P[0])
                    ln = np.linalg.norm(nrm)
                    if ln < 1e-12:
                        continue
                    nrm /= ln
                    fc = P.mean(0)
                    if nrm @ (fc - centre) < 0:
                        nrm = -nrm
                    view = cam.pos - fc
                    if nrm @ view <= 0:
                        continue
                    items.append((float(cam.depth(fc)) - (0.012 if name == 'strap' else 0), 'poly', P, shade(col, nrm, view / np.linalg.norm(view))))
            R, t = self.hand[a]
            for kind, pts, col in DETAILS + wcam_details():
                W = pts @ R[f].T + t[f]
                if kind == 'dot':
                    if (W[1] - W[0]) @ (cam.pos - W[0]) <= 0:
                        continue
                    items.append((float(cam.depth(W).mean()) - 0.012, 'dot', W[0], col))
                elif kind == 'line':
                    for k in range(len(W) - 1):   # piecewise, so the arm can hide parts of the cable
                        seg = W[k:k + 2]
                        items.append((float(cam.depth(seg).mean()) - 0.008, 'line', seg, col))
                else:
                    items.append((float(cam.depth(W).mean()) - 0.02, 'rib', W, col))
        return items

    def brush_items(self, cam, f):
        items = []
        for a in 'LR':
            o, u, v, n = brush_axes(a)
            R, t = self.hand[a]
            R, t = R[f], t[f]
            side = np.sign(((cam.pos - t) @ R - o) @ n) or 1.0
            for poly, th, v0 in ((WOOD, THICK['wood'] * .5, None), (FERRULE, THICK['ferrule'] * .5, None)):
                X = o + poly[:, :1] * u + poly[:, 1:] * v
                front = (X + side * n * th / 2) @ R.T + t
                back = (X - side * n * th / 2) @ R.T + t
                col = (215, 232, 240) if poly is WOOD else (198, 196, 192)
                depth = float(cam.depth(front).mean())
                for j in range(len(X)):
                    k = (j + 1) % len(X)
                    Q = np.array([front[j], front[k], back[k], back[j]])
                    items.append((depth + 0.012, 'poly', Q, col))
                items.append((depth - 0.0001 * (poly is FERRULE), 'tex', (front, a, side, R, t, o, u, v, n, th), None))
            # bristles, as simulated
            root, mid, tip = [x[f].astype(float) for x in self.strands[a]]
            depth = float(cam.depth(np.vstack([root, mid, tip])).mean())
            items.append((depth, 'bristles', (a, root, mid, tip), None))
        return items

    def draw_bristles(self, img, cam, data, ss):
        """the simulated strands as a soft, slightly translucent tuft: colour layer + blurred coverage"""
        a, root, mid, tip = data
        ns = len(root)
        jit = ((np.arange(ns) * 7919) % 11) / 11.0
        end = tip + (tip - mid) * (0.08 + 0.24 * jit)[:, None]
        outer = mid + (tip - mid) * 0.55
        pts = np.stack([root, mid, outer, tip, end])
        if cam.depth(pts.reshape(-1, 3)).min() < NEAR:
            return
        q = cam.project(pts) * ss + (ss - 1) / 2
        H, W = img.shape[:2]
        m = 6 * ss
        x0, y0 = np.maximum(np.floor(q.reshape(-1, 2).min(0)).astype(int) - m, 0)
        x1, y1 = np.minimum(np.ceil(q.reshape(-1, 2).max(0)).astype(int) + m, (W, H))
        if x1 - x0 < 2 or y1 - y0 < 2:
            return
        q = np.round((q - (x0, y0)) * 8).astype(np.int32)
        colour = img[y0:y1, x0:x1].copy()
        alpha = np.zeros(colour.shape[:2], np.uint8)
        # colour of the three stretches from the ferrule to the tip (bgr), and their opacity
        if a == 'L':
            bands, op = ((178, 216, 238), (190, 228, 244), (202, 233, 242)), (245, 240, 205)
        else:
            bands, op = ((214, 212, 216), (228, 226, 230), (232, 230, 232)), (240, 232, 190)
        for k in range(3):
            for j in range(ns - 1):
                quad = np.array([q[k, j], q[k, j + 1], q[k + 1, j + 1], q[k + 1, j]])
                c = np.array(bands[k], float)
                cv2.fillConvexPoly(colour, quad, tuple(np.clip(c, 0, 255).tolist()), cv2.LINE_8, 3)
                cv2.fillConvexPoly(alpha, quad, int(op[k]), cv2.LINE_8, 3)
        thin = max(1, ss // 2)
        for j in range(ns):   # streaks along the hairs and loose ends
            c = np.array(bands[1], float) * (0.955 if (j * 7) % 3 == 0 else 1.025)
            cv2.polylines(colour, [np.ascontiguousarray(q[:4, j])], False, tuple(np.clip(c, 0, 255).tolist()), thin, cv2.LINE_8, 3)
            cv2.polylines(colour, [np.ascontiguousarray(q[3:, j])], False, bands[2], thin, cv2.LINE_8, 3)
            cv2.polylines(alpha, [np.ascontiguousarray(q[3:, j])], False, 170, thin, cv2.LINE_8, 3)
        colour = cv2.GaussianBlur(colour, (0, 0), 0.55 * ss)
        al = cv2.GaussianBlur(alpha, (0, 0), 0.85 * ss).astype(np.float32)[..., None] / 255.0
        roi = img[y0:y1, x0:x1]
        roi[:] = (roi * (1 - al) + colour * al + 0.5).astype(np.uint8)

    def draw_tex(self, img, cam, data, ss):
        front, a, side, R, t, o, u, v, n, th = data
        tex = self.tex[a]
        poly = front
        if cam.depth(front).min() < 0.08:
            return
        q = cam.project(poly) * ss + (ss - 1) / 2
        H, W = img.shape[:2]
        x0, y0 = np.floor(q.min(0)).astype(int) - 2
        x1, y1 = np.ceil(q.max(0)).astype(int) + 2
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
        if x1 - x0 < 2 or y1 - y0 < 2:
            return
        # homography texture -> image from the plane of this face
        corners = np.array([(-.07, 0), (.07, 0), (.07, .17), (-.07, .17)])
        X = o + corners[:, :1] * u + corners[:, 1:] * v + side * n * th / 2
        P = X @ R.T + t
        Pc = P @ cam.R.T + cam.t
        if Pc[:, 2].min() < 0.05:
            return
        dst = (cam.f * Pc[:, :2] / Pc[:, 2:] + cam.c) * ss + (ss - 1) / 2
        src = (corners - (TEX_U0, 0)) / TEX_RES
        M = cv2.getPerspectiveTransform(src.astype(np.float32), (dst - (x0, y0)).astype(np.float32))
        warped = cv2.warpPerspective(tex, M, (int(x1 - x0), int(y1 - y0)), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        mask = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.fillPoly(mask, [np.round((q - (x0, y0)) * 8).astype(np.int32)], 255, cv2.LINE_8, 3)
        roi = img[y0:y1, x0:x1]
        roi[mask > 0] = warped[mask > 0]

    def frame(self, cam, background, f, ss):
        img = background.copy()
        self.shadows(img, cam, f, ss)
        self.beads(img, cam, f, ss)
        items = self.faces_of_arm(cam, f) + self.brush_items(cam, f)
        items.sort(key=lambda it: -it[0])
        for depth, kind, data, col in items:
            if kind == 'bristles':
                self.draw_bristles(img, cam, data, ss)
                continue
            if kind == 'tex':
                self.draw_tex(img, cam, data, ss)
                continue
            P = np.atleast_2d(data)
            if cam.depth(P).min() < NEAR:
                if kind != 'poly':
                    continue
                P = clip_near(cam, P)
                if len(P) < 3:
                    continue
            q = cam.project(P) * ss + (ss - 1) / 2
            if np.abs(q).max() > 20000:
                continue
            q = np.round(q * 8).astype(np.int32)
            if kind == 'poly':
                cv2.fillConvexPoly(img, q, col, cv2.LINE_8, 3)
            elif kind == 'rib':
                cv2.polylines(img, [q], False, col, max(1, int(ss * cam.f[0] / 260)), cv2.LINE_8, 3)
            elif kind == 'line':
                cv2.polylines(img, [q], False, col, max(1, int(ss * cam.f[0] / 150)), cv2.LINE_8, 3)
            else:
                cv2.circle(img, tuple(q[0].tolist()), int(8 * ss * cam.f[0] * 0.0045 / depth), col, -1, cv2.LINE_8, 3)
        return img


def bases(scene, cam, img, ss):
    """the clamps that hold the two arms on the table"""
    for a in 'LR':
        t = np.array(C['base'][a]['t'])
        c = np.array([t[0], t[1], (t[2] + scene.zt) / 2])
        h = np.array([0.065, 0.08, max(t[2] - scene.zt, 0.01) / 2])
        V = np.array([c + h * np.array((i, j, k)) for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)])
        for face in sorted(BOX_FACES, key=lambda fc: -float(cam.depth(V[fc].mean(0)))):
            P = V[face]
            nrm = P.mean(0) - c
            nrm /= np.linalg.norm(nrm)
            if nrm @ (cam.pos - P.mean(0)) <= 0:
                continue
            q = np.round((cam.project(P) * ss + (ss - 1) / 2) * 8).astype(np.int32)
            cv2.fillConvexPoly(img, q, shade((45, 40, 38), nrm, LIGHT), cv2.LINE_8, 3)


def writer(path, w, h):
    g = imageio_ffmpeg.write_frames(path, (w, h), fps=10, codec='libx264', pix_fmt_in='bgr24', pix_fmt_out='yuv420p',
                                    macro_block_size=1, output_params=['-crf', '18', '-preset', 'veryfast', '-threads', '1'])
    g.send(None)
    return g


def render(out, first, mask0, ztable, strands, robot, pos, prm):
    scene = Scene(first, mask0, ztable, strands, robot, pos, prm)
    rec = recorded_camera()
    # the recorded view, at twice the resolution of the recording
    size, ss = 448, 2
    cam = Camera(rec.R, rec.t, rec.f * 2, rec.c * 2 + 0.5, rec.k1)
    up = cv2.resize(scene.plate, (size * ss, size * ss), interpolation=cv2.INTER_CUBIC)
    g = writer(os.path.join(out, 'camera.mp4'), size, size)
    for f in range(robot.n):
        img = scene.frame(cam, up, f, ss)
        g.send(np.ascontiguousarray(cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)))
    g.close()
    # a clearly different view: from the right of the table, lower
    w, h, ss = 640, 480, 2
    target = np.array([0.0, -0.05, 0.07])
    az, el, dist = np.radians(145), np.radians(36), 1.02
    eye = target + dist * np.array([np.cos(el) * np.sin(az), -np.cos(el) * np.cos(az), np.sin(el)])
    cam = look_at(eye, target, 640.0, w, h)
    bg = scene.backdrop(cam, w, h, ss)
    bases(scene, cam, bg, ss)
    g = writer(os.path.join(out, 'novel.mp4'), w, h)
    for f in range(robot.n):
        img = scene.frame(cam, bg, f, ss)
        g.send(np.ascontiguousarray(cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)))
    g.close()
