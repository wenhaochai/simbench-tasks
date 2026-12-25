"""Towel-fold simulator.

python sim.py IN OUT [--render]

IN  : first.png, mask_towel.png, robot.npz
OUT : masks.npz (towel, bool (T,480,640)); with --render also camera.mp4 and novel.mp4

The towel is a particle sheet (position-based dynamics) lying on the table. Gravity, contact with the
table, Coulomb friction, stretch/bend resistance of the cloth, and contact with two gripper jaws per arm
are the only forces on it. The robot file moves the jaws and nothing else; the towel is never attached
to a gripper. The camera and arm-base poses are constants fitted once on the scene (see NOTES.md).
"""
import os
import sys

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

import numpy as np
import cv2

H_IMG, W_IMG = 480, 640
G = 9.81

# Fitted scene constants (camera f, camera centre, camera rotation vector, right-arm base x, y, yaw).
# The left arm base is the world origin. Units: pixels and metres.
CAL = [322.91983, -0.21227, -0.38801, 0.68074, -0.3822, 0.00074, 0.01367, -0.24342, -0.78275, -0.00281]

# Grip / cloth parameters
CLOTH = dict(nx=40, ny=26, rp=0.00115, mu_table=0.3, mu_pad=1.5, hx=0.025, hy=0.012,
             zoff=-0.0003, alpha_s=1e-3, alpha_b=2e-4, iters=8, damp=0.999, dt=1.0 / 300,
             body_min=0.0018, tongue_min=0.0005)
# Arms occlude the towel. Each arm is approximated by a thick segment from its base (at this height)
# to its hand, plus a disc at the hand (pixels).
OCCLUDER = dict(base_height=0.2, radius=15, head=20)


# ----------------------------------------------------------------------------- camera
R0 = np.array([[0, -1, 0], [-1, 0, 0], [0, 0, -1.0]])


def rodrigues(r):
    th = np.linalg.norm(r)
    if th < 1e-12:
        return np.eye(3)
    k = r / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


class Camera:
    def __init__(self, p, cx=W_IMG / 2, cy=H_IMG / 2):
        p = np.asarray(p, float)
        self.f = p[0]
        self.C = p[1:4]
        self.R = rodrigues(p[4:7]) @ R0
        self.cx, self.cy = cx, cy
        self.base_R = np.array([p[7], p[8], 0.0])
        self.yawR = p[9]

    def project(self, X):
        Xc = (np.asarray(X, float) - self.C) @ self.R.T
        z = np.maximum(Xc[:, 2], 1e-6)
        return np.stack([self.f * Xc[:, 0] / z + self.cx, self.f * Xc[:, 1] / z + self.cy], 1)

    def backproject_table(self, uv):
        uv = np.asarray(uv, float)
        d = np.stack([(uv[:, 0] - self.cx) / self.f, (uv[:, 1] - self.cy) / self.f,
                      np.ones(len(uv))], 1) @ self.R
        s = -self.C[2] / d[:, 2]
        return self.C + s[:, None] * d

    def hands_world(self, hand_L, hand_R):
        WL = np.asarray(hand_L, float)
        WR = np.asarray(hand_R, float) @ rot_z(self.yawR).T + self.base_R
        return WL, WR


def default_camera():
    return Camera(CAL)


# ----------------------------------------------------------------------------- cloth
def make_grid(nx, ny, a, b, center, yaw, z):
    u = (np.arange(nx) / (nx - 1) - 0.5) * a
    v = (np.arange(ny) / (ny - 1) - 0.5) * b
    U, V = np.meshgrid(u, v, indexing='xy')
    c, s = np.cos(yaw), np.sin(yaw)
    X = center[0] + c * U - s * V
    Y = center[1] + s * U + c * V
    P = np.stack([X.ravel(), Y.ravel(), np.full(X.size, z)], 1)
    idx = np.arange(nx * ny).reshape(ny, nx)
    es = [np.stack([idx[:, :-1].ravel(), idx[:, 1:].ravel()], 1),
          np.stack([idx[:-1, :].ravel(), idx[1:, :].ravel()], 1),
          np.stack([idx[:-1, :-1].ravel(), idx[1:, 1:].ravel()], 1),
          np.stack([idx[:-1, 1:].ravel(), idx[1:, :-1].ravel()], 1)]
    E_s = np.concatenate(es, 0)
    eb = [np.stack([idx[:, :-2].ravel(), idx[:, 2:].ravel()], 1),
          np.stack([idx[:-2, :].ravel(), idx[2:, :].ravel()], 1)]
    E_b = np.concatenate(eb, 0)
    tris = []
    for j in range(ny - 1):
        for i in range(nx - 1):
            p00 = idx[j, i]; p10 = idx[j, i + 1]; p01 = idx[j + 1, i]; p11 = idx[j + 1, i + 1]
            tris.append((p00, p10, p11)); tris.append((p00, p11, p01))
    return P, E_s, E_b, np.array(tris, int), idx


def color_edges(E, n):
    """Greedy edge colouring: edges of one colour share no particle, so one colour can be
    projected in a single vectorised step (Gauss-Seidel over colours)."""
    col = np.zeros(len(E), int)
    used = [set() for _ in range(n)]
    for k, (i, j) in enumerate(E):
        c = 0
        while c in used[i] or c in used[j]:
            c += 1
        col[k] = c
        used[i].add(c); used[j].add(c)
    return [(E[col == c, 0], E[col == c, 1], np.where(col == c)[0]) for c in range(col.max() + 1)]


class Box:
    """Axis-aligned kinematic box; particles inside it grown by the particle radius are pushed to the
    nearest face."""

    def __init__(self, half):
        self.h = np.asarray(half, float)
        self.c = np.zeros(3)
        self.dc = np.zeros(3)

    def project(self, X, rad):
        lo = self.c - self.h - rad
        hi = self.c + self.h + rad
        inside = np.all((X > lo) & (X < hi), axis=1)
        corr = np.zeros_like(X)
        if not inside.any():
            return corr
        Xi = X[inside]
        best_d = np.full(len(Xi), np.inf)
        best_p = Xi.copy()
        for k in range(3):
            for sgn in (-1.0, 1.0):
                face = self.c[k] + sgn * (self.h[k] + rad)
                d = np.abs(Xi[:, k] - face)
                better = d < best_d
                if better.any():
                    newp = Xi.copy()
                    newp[:, k] = face
                    best_p[better] = newp[better]
                    best_d[better] = d[better]
        corr[inside] = best_p - Xi
        return corr


class Towel:
    def __init__(self, P0, E_s, E_b, cfg):
        self.cfg = cfg
        self.n = len(P0)
        self.x = P0.copy()
        self.xp = P0.copy()
        self.v = np.zeros_like(P0)
        self.L_s = np.linalg.norm(P0[E_s[:, 0]] - P0[E_s[:, 1]], axis=1)
        self.L_b = np.linalg.norm(P0[E_b[:, 0]] - P0[E_b[:, 1]], axis=1)
        self.g_s = color_edges(E_s, self.n)
        self.g_b = color_edges(E_b, self.n)
        self.rp = cfg['rp']
        self.mu_t = cfg['mu_table']
        self.mu_p = cfg['mu_pad']
        self.boxes = {}
        for side in ('L', 'R'):
            self.boxes['body' + side] = Box([cfg['hx'], cfg['hy'], 0.01])
            self.boxes['tongue' + side] = Box([cfg['hx'], cfg['hy'], 0.0005])

    def _distance_pass(self, groups, L0, alpha_t):
        x = self.x
        for (i, j, g) in groups:
            d = x[i] - x[j]
            l = np.linalg.norm(d, axis=1) + 1e-12
            C = l - L0[g]
            s = -C / (2.0 + alpha_t)
            corr = (s / l)[:, None] * d
            x[i] += corr
            x[j] -= corr

    def step(self, dt, box_targets):
        cfg = self.cfg
        for name, b in self.boxes.items():
            new_c = box_targets[name]
            b.dc = new_c - b.c
            b.c = new_c
        self.v[:, 2] -= G * dt
        self.v *= cfg['damp']
        self.xp = self.x.copy()
        self.x += dt * self.v
        at_s = cfg['alpha_s'] / dt ** 2
        at_b = cfg['alpha_b'] / dt ** 2
        table_N = np.zeros(self.n)
        pad_N = {k: np.zeros(self.n) for k in self.boxes}
        pad_dir = {k: np.zeros_like(self.x) for k in self.boxes}
        for _ in range(cfg['iters']):
            self._distance_pass(self.g_s, self.L_s, at_s)
            self._distance_pass(self.g_b, self.L_b, at_b)
            low = self.x[:, 2] < self.rp
            if low.any():
                c = np.zeros_like(self.x)
                c[low, 2] = self.rp - self.x[low, 2]
                self.x += c
                table_N += np.abs(c[:, 2])
            for name, b in self.boxes.items():
                corr = b.project(self.x, self.rp)
                mag = np.linalg.norm(corr, axis=1)
                if mag.any():
                    self.x += corr
                    pad_N[name] += mag
                    m = mag > 0
                    pad_dir[name][m] = corr[m] / mag[m, None]
        # Coulomb friction, per contact source, clamped to mu * accumulated normal correction
        cm = table_N > 0
        if cm.any() and self.mu_t > 0:
            rel = (self.x[cm] - self.xp[cm])[:, :2]
            tm = np.linalg.norm(rel, axis=1) + 1e-12
            scale = np.minimum(1.0, self.mu_t * table_N[cm] / tm)
            self.x[cm, :2] -= rel * scale[:, None]
        for name, b in self.boxes.items():
            cm = (pad_N[name] > 0) & (np.linalg.norm(pad_dir[name], axis=1) > 0)
            if not cm.any():
                continue
            nrm = pad_dir[name][cm]
            rel = (self.x[cm] - self.xp[cm]) - b.dc[None, :]
            tang = rel - (rel * nrm).sum(1)[:, None] * nrm
            tm = np.linalg.norm(tang, axis=1) + 1e-12
            scale = np.minimum(1.0, self.mu_p * pad_N[name][cm] / tm)
            self.x[cm] -= tang * scale[:, None]
        self.v = (self.x - self.xp) / dt
        self.x[:, 2] = np.maximum(self.x[:, 2], self.rp * 0.999)


def jaw_targets(hL, hR, gL, gR, cfg):
    """Jaw boxes for both arms. The body sits at the hand height (never below the table); the tongue
    rises from under the table to the hand when the gripper closes."""
    out = {}
    for side, h, g in (('L', hL, gL), ('R', hR, gR)):
        x, y, z = h
        bottom = max(z + cfg['zoff'], cfg['body_min'])
        out['body' + side] = np.array([x, y, bottom + 0.01])
        w = float(np.clip((g - 0.2) / 0.6, 0, 1))
        top = w * max(z - 0.0015, cfg['tongue_min']) + (1 - w) * (-0.02)
        out['tongue' + side] = np.array([x, y, top - 0.0005])
    return out


def initial_towel(mask, cam):
    """Rectangle on the table fitted to the first-frame towel mask (back-projected to the table)."""
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    c = max(cnts, key=cv2.contourArea)
    hull = cv2.convexHull(c)
    per = cv2.arcLength(hull, True)
    ap = None
    for eps in np.linspace(0.005, 0.1, 60) * per:
        ap = cv2.approxPolyDP(hull, eps, True)[:, 0, :].astype(float)
        if len(ap) <= 4:
            break
    if ap is None or len(ap) != 4:
        ap = cv2.boxPoints(cv2.minAreaRect(c)).astype(float)
    cen = ap.mean(0)
    ang = np.arctan2(ap[:, 1] - cen[1], ap[:, 0] - cen[0])
    ap = ap[np.argsort(ang)]
    ap = np.roll(ap, -np.argmin(ap.sum(1)), axis=0)  # top-left first
    W = cam.backproject_table(ap)[:, :2]
    a = (np.linalg.norm(W[1] - W[0]) + np.linalg.norm(W[2] - W[3])) / 2
    b = (np.linalg.norm(W[3] - W[0]) + np.linalg.norm(W[2] - W[1])) / 2
    e1 = (W[1] - W[0]) / np.linalg.norm(W[1] - W[0])
    yaw = np.arctan2(e1[1], e1[0])
    return W.mean(0), yaw, a, b


def simulate(first_mask, robot, cam=None, cfg=CLOTH):
    cam = cam or default_camera()
    cen, yaw, a, b = initial_towel(first_mask, cam)
    P0, Es, Eb, tris, idx = make_grid(cfg['nx'], cfg['ny'], a, b, cen, yaw, cfg['rp'])
    tw = Towel(P0, Es, Eb, cfg)
    WL, WR = cam.hands_world(robot['hand_left'], robot['hand_right'])
    gL, gR = robot['gripper_left'], robot['gripper_right']
    t = robot['t']
    dt = cfg['dt']
    per = (t[1] - t[0]) if len(t) > 1 else 0.1
    S = max(1, int(round(per / dt)))
    T = len(t)
    out = np.zeros((T, len(P0), 3))
    tg0 = jaw_targets(WL[0], WR[0], gL[0], gR[0], cfg)
    for _ in range(int(round(0.5 / dt))):
        tw.step(dt, tg0)
    out[0] = tw.x
    for k in range(1, T):
        for s in range(S):
            a_ = (s + 1) / S
            hL = (1 - a_) * WL[k - 1] + a_ * WL[k]
            hR = (1 - a_) * WR[k - 1] + a_ * WR[k]
            g1 = (1 - a_) * gL[k - 1] + a_ * gL[k]
            g2 = (1 - a_) * gR[k - 1] + a_ * gR[k]
            tw.step(dt, jaw_targets(hL, hR, g1, g2, cfg))
        out[k] = tw.x
    return out, tris


def rasterize(verts, tris, cam, occ=None):
    img = cam.project(verts)
    canvas = np.zeros((H_IMG, W_IMG), np.uint8)
    cv2.fillPoly(canvas, [np.round(img[t]).astype(np.int32) for t in tris], 1)
    mask = canvas.astype(bool)
    if occ is not None:
        mask &= ~occ
    return mask


def arm_occluder(cam, WL_k, WR_k, base_R, occ=OCCLUDER):
    """Pixels covered by the two arms (approximate, from the hand positions and the base poses)."""
    canvas = np.zeros((H_IMG, W_IMG), np.uint8)
    bl = cam.project(np.array([[0.0, 0.0, occ['base_height']]]))[0]
    br = cam.project(np.array([[base_R[0], base_R[1], occ['base_height']]]))[0]
    for b, h in ((bl, WL_k), (br, WR_k)):
        p = cam.project(np.asarray(h, float)[None])[0]
        cv2.line(canvas, tuple(np.round(b).astype(int)), tuple(np.round(p).astype(int)), 1,
                 thickness=2 * occ['radius'])
        cv2.circle(canvas, tuple(np.round(p).astype(int)), occ['head'], 1, -1)
    return canvas.astype(bool)


# ----------------------------------------------------------------------------- rendering
def _writer(path):
    import imageio.v2 as iio
    return iio.get_writer(path, fps=10, codec='libx264', quality=7, macro_block_size=1,
                          pixelformat='yuv420p')


def _background(first_bgr, towel_mask):
    """First frame with the towel removed (inpainted at half resolution)."""
    m = cv2.dilate(towel_mask.astype(np.uint8), np.ones((5, 5), np.uint8))
    small = cv2.resize(first_bgr, (W_IMG // 2, H_IMG // 2), interpolation=cv2.INTER_AREA)
    ms = cv2.resize(m, (W_IMG // 2, H_IMG // 2), interpolation=cv2.INTER_NEAREST)
    inp = cv2.inpaint(small, ms, 5, cv2.INPAINT_TELEA)
    return cv2.resize(inp, (W_IMG, H_IMG), interpolation=cv2.INTER_LINEAR)


def _draw_towel(canvas, verts, tris, cam, src_img, src_pts):
    """Textured towel: each triangle is warped from the first frame (src_pts = its initial image
    coordinates) to its current image position."""
    dst_pts = cam.project(verts)
    out = canvas.copy()
    for t in range(len(tris)):
        s = src_pts[tris[t]].astype(np.float32)
        d = dst_pts[tris[t]].astype(np.float32)
        x0, y0, w, h = cv2.boundingRect(np.round(d).astype(np.int32))
        if w <= 0 or h <= 0 or x0 >= W_IMG or y0 >= H_IMG or x0 + w < 0 or y0 + h < 0:
            continue
        x0c, y0c = max(x0, 0), max(y0, 0)
        x1c, y1c = min(x0 + w, W_IMG), min(y0 + h, H_IMG)
        if x1c <= x0c or y1c <= y0c:
            continue
        sx0, sy0, sw, sh = cv2.boundingRect(np.round(s).astype(np.int32))
        sx0 = max(sx0, 0); sy0 = max(sy0, 0)
        sx1 = min(sx0 + max(sw, 1), W_IMG); sy1 = min(sy0 + max(sh, 1), H_IMG)
        if sx1 <= sx0 or sy1 <= sy0:
            continue
        patch = src_img[sy0:sy1, sx0:sx1]
        # map source coordinates (relative to patch) into the destination patch
        M2 = cv2.getAffineTransform(s - np.array([sx0, sy0], np.float32),
                                    d - np.array([x0c, y0c], np.float32))
        warped = cv2.warpAffine(patch, M2, (x1c - x0c, y1c - y0c), flags=cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_REPLICATE)
        tm = np.zeros((y1c - y0c, x1c - x0c), np.uint8)
        cv2.fillConvexPoly(tm, np.round(d - np.array([x0c, y0c], np.float32)).astype(np.int32), 1)
        region = out[y0c:y1c, x0c:x1c]
        region[tm > 0] = warped[tm > 0]
    return out


def write_videos(outp, first_bgr, verts, tris, cam, robot, towel0_mask):
    """camera.mp4: the recorded viewpoint with the first frame as background. novel.mp4: a clearly
    different viewpoint (tilted from the side) with a plain table and the towel in flat colour."""
    bg = _background(first_bgr, towel0_mask)
    src_pts = cam.project(verts[0])
    WL, WR = cam.hands_world(robot['hand_left'], robot['hand_right'])
    wc = _writer(os.path.join(outp, 'camera.mp4'))
    for k in range(len(verts)):
        frame = _draw_towel(bg, verts[k], tris, cam, first_bgr, src_pts)
        for W in (WL[k], WR[k]):
            p = cam.project(W[None])[0]
            cv2.circle(frame, (int(round(p[0])), int(round(p[1]))), 7, (30, 30, 30), -1)
        wc.append_data(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    wc.close()
    # novel view: rotate the camera about the table centre
    table_col = np.median(first_bgr.reshape(-1, 3), axis=0).astype(np.uint8)
    cn = _novel_camera(cam)
    plain = np.full((H_IMG, W_IMG, 3), table_col, np.uint8)
    towel_col = np.median(first_bgr[towel0_mask], axis=0).astype(np.uint8)
    wn = _writer(os.path.join(outp, 'novel.mp4'))
    for k in range(len(verts)):
        frame = plain.copy()
        img = cn.project(verts[k])
        polys = [np.round(img[t]).astype(np.int32) for t in tris]
        cv2.fillPoly(frame, polys, tuple(int(c) for c in towel_col))
        for W in (WL[k], WR[k]):
            p = cn.project(W[None])[0]
            cv2.circle(frame, (int(round(p[0])), int(round(p[1]))), 7, (30, 30, 30), -1)
        wn.append_data(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    wn.close()


def _novel_camera(cam):
    """A clearly different viewpoint: from the side, looking at the middle of the table."""
    target = np.array([0.3, -0.4, 0.0])
    eye = target + np.array([-0.35, 1.05, 0.85])
    fwd = target - eye
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, np.array([0.0, 0.0, 1.0]))
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    cn = Camera.__new__(Camera)
    cn.f = 500.0
    cn.C = eye
    cn.R = np.stack([right, down, fwd])
    cn.cx, cn.cy = cam.cx, cam.cy
    cn.base_R = cam.base_R
    cn.yawR = cam.yawR
    return cn


def main(argv):
    if len(argv) < 3:
        print(__doc__)
        return 1
    inp, outp = argv[1], argv[2]
    render = '--render' in argv
    os.makedirs(outp, exist_ok=True)
    first = cv2.imread(os.path.join(inp, 'first.png'))
    mask = cv2.imread(os.path.join(inp, 'mask_towel.png'), 0) > 127
    robot = dict(np.load(os.path.join(inp, 'robot.npz')))
    verts, tris = simulate(mask, robot)
    cam = default_camera()
    WL, WR = cam.hands_world(robot['hand_left'], robot['hand_right'])
    masks = np.stack([rasterize(verts[k], tris, cam, arm_occluder(cam, WL[k], WR[k], cam.base_R))
                      for k in range(len(verts))])
    np.savez_compressed(os.path.join(outp, 'masks.npz'), towel=masks)
    if render:
        write_videos(outp, first, verts, tris, cam, robot, mask)
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
