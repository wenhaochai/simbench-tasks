"""A small ray caster in numpy (capsules, spheres, boxes, a see-through net), so that nothing depends on OpenGL."""
import numpy as np
import arm
import hands
import params as P
import physics

LIGHT = np.array([-0.35, 0.15, 0.92])
LIGHT = LIGHT / np.linalg.norm(LIGHT)

# colours (BGR)
WHITE = (212, 212, 208)
DARK = (48, 46, 46)
GREY = (120, 118, 116)


# ---------------------------------------------------------------- primitives
# each: dict(kind, id, colour, ...)
def capsule(a, b, r, colour, pid=0):
    return dict(kind='cap', a=np.asarray(a, float), b=np.asarray(b, float), r=float(r), colour=colour, id=pid)


def sphere(c, r, colour, pid=0, gloss=60):
    c = np.asarray(c, float)
    return dict(kind='sph', a=c, b=c, r=float(r), colour=colour, id=pid, gloss=gloss)


def box(c, R, half, colour, pid=0):
    return dict(kind='box', c=np.asarray(c, float), R=np.asarray(R, float), half=np.asarray(half, float),
                colour=colour, id=pid)


def _bbox(cam, pr):
    if pr['kind'] == 'box':
        s = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)]) * pr['half']
        pts = pr['c'] + s @ pr['R'].T
        rad = 0.0
    else:
        pts = np.stack([pr['a'], pr['b']])
        rad = pr['r']
    z = cam.depth(pts)
    if z.max() < 0.03:
        return None
    if z.min() < 0.03 + rad:
        return 0, cam.w, 0, cam.h
    uv = cam.project(pts)
    m = (rad * cam.f / (z - rad))[:, None] * 1.3 + 2
    x0, y0 = np.floor((uv - m).min(0)).astype(int)
    x1, y1 = np.ceil((uv + m).max(0)).astype(int) + 1
    x0, x1 = max(x0, 0), min(x1, cam.w)
    y0, y1 = max(y0, 0), min(y1, cam.h)
    return (x0, x1, y0, y1) if x1 > x0 and y1 > y0 else None


def _hit_sphere(o, d, c, r):
    oc = o - c
    b = d @ oc
    h = b * b - (oc @ oc - r * r)
    return np.where(h > 0, -b - np.sqrt(np.maximum(h, 0)), np.inf)


def _hit_capsule(o, d, a, b_, r):
    ba = b_ - a
    baba = ba @ ba
    if baba < 1e-10:
        return _hit_sphere(o, d, a, r)
    oa = o - a
    bard = d @ ba
    baoa = ba @ oa
    rdoa = d @ oa
    A = baba - bard * bard
    B = baba * rdoa - baoa * bard
    C = baba * (oa @ oa) - baoa * baoa - r * r * baba
    h = B * B - A * C
    t = (-B - np.sqrt(np.maximum(h, 0))) / np.where(np.abs(A) < 1e-12, 1e-12, A)
    y = baoa + t * bard
    body = (h >= 0) & (y > 0) & (y < baba)
    ends = np.minimum(_hit_sphere(o, d, a, r), _hit_sphere(o, d, b_, r))
    return np.where(body, t, ends)


def _hit_box(o, d, c, R, half):
    ol = (o - c) @ R
    dl = d @ R
    dl = np.where(np.abs(dl) < 1e-12, 1e-12, dl)
    t1 = (-half - ol) / dl
    t2 = (half - ol) / dl
    tn = np.minimum(t1, t2).max(-1)
    tf = np.maximum(t1, t2).min(-1)
    return np.where((tn <= tf) & (tn > 0), tn, np.inf)


class Buffers:
    def __init__(self, cam):
        self.t = np.full((cam.h, cam.w), np.inf)
        self.idx = np.full((cam.h, cam.w), -1, int)      # index into the primitive list


def cast(cam, prims, buf=None, window=None):
    """depth-tests all primitives; window = (x0, x1, y0, y1) restricts the work"""
    buf = buf or Buffers(cam)
    o = cam.pos
    for k, pr in enumerate(prims):
        bb = _bbox(cam, pr)
        if bb is None:
            continue
        x0, x1, y0, y1 = bb
        if window is not None:
            x0, x1 = max(x0, window[0]), min(x1, window[1])
            y0, y1 = max(y0, window[2]), min(y1, window[3])
            if x1 <= x0 or y1 <= y0:
                continue
        d = cam.rays[y0:y1, x0:x1].reshape(-1, 3)
        if pr['kind'] == 'box':
            t = _hit_box(o, d, pr['c'], pr['R'], pr['half'])
        else:
            t = _hit_capsule(o, d, pr['a'], pr['b'], pr['r'])
        t = t.reshape(y1 - y0, x1 - x0)
        sub = buf.t[y0:y1, x0:x1]
        win = (t < sub) & (t > 0)
        sub[win] = t[win]
        buf.idx[y0:y1, x0:x1][win] = k
    return buf


def shade(cam, prims, buf, img):
    """paints the pixels that hit a primitive onto img (float BGR, modified in place)"""
    ys, xs = np.nonzero(buf.idx >= 0)
    if not len(ys):
        return img
    ids = buf.idx[ys, xs]
    order = np.argsort(ids, kind='stable')
    ys, xs, ids = ys[order], xs[order], ids[order]
    cuts = np.r_[0, np.nonzero(np.diff(ids))[0] + 1, len(ids)]
    for i0, i1 in zip(cuts[:-1], cuts[1:]):
        pr = prims[ids[i0]]
        y, x = ys[i0:i1], xs[i0:i1]
        d = cam.rays[y, x]
        X = cam.pos + d * buf.t[y, x][:, None]
        if pr['kind'] == 'box':
            q = (X - pr['c']) @ pr['R'] / pr['half']
            ax = np.abs(q).argmax(1)
            n = pr['R'].T[ax] * np.sign(q[np.arange(len(q)), ax])[:, None]
        else:
            ba = pr['b'] - pr['a']
            s = np.clip((X - pr['a']) @ ba / max(ba @ ba, 1e-10), 0, 1)
            n = X - pr['a'] - s[:, None] * ba
            n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
        diff = np.clip(n @ LIGHT, 0, 1)
        amb = 0.42 + 0.10 * n[:, 2]
        h = LIGHT - d
        h /= np.linalg.norm(h, axis=1, keepdims=True)
        spec = np.clip((n * h).sum(1), 0, 1) ** 30
        img[y, x] = np.minimum(np.asarray(pr['colour'], float) * (amb + 0.62 * diff)[:, None] + pr.get('gloss', 60) * spec[:, None], 255)
    return img


def draw_net(cam, buf, img, pos, R, colour):
    """the net: an elliptic, mostly transparent sheet of threads in the racket plane"""
    a, b = P.NET_AX + 0.004, P.NET_AY + 0.004
    th = np.linspace(0, 2 * np.pi, 24)
    rim = pos + np.c_[a * np.cos(th), b * np.sin(th), 0 * th] @ R.T
    if cam.depth(rim).min() < 0.05:
        return
    uv = cam.project(rim)
    x0, y0 = np.maximum(np.floor(uv.min(0)).astype(int) - 1, 0)
    x1, y1 = np.minimum(np.ceil(uv.max(0)).astype(int) + 2, [cam.w, cam.h])
    if x1 <= x0 or y1 <= y0:
        return
    d = cam.rays[y0:y1, x0:x1]
    nrm = R[:, 2]
    den = d @ nrm
    den = np.where(np.abs(den) < 1e-6, 1e-6, den)
    t = ((pos - cam.pos) @ nrm) / den
    loc = (cam.pos + d * t[..., None] - pos) @ R
    inside = ((loc[..., 0] / a) ** 2 + (loc[..., 1] / b) ** 2 < 1) & (t > 0) & (t < buf.t[y0:y1, x0:x1])
    pitch = 0.0068

    def thread(u):
        f = np.abs((u / pitch) % 1.0 - 0.5) * pitch
        px = 1.1 * t / cam.f
        return np.clip((f - (0.5 * pitch - 0.0007) + 0.5 * px) / px, 0, 1)

    cover = np.clip(thread(loc[..., 0]) + thread(loc[..., 1]), 0, 1)
    alpha = np.where(inside, 0.13 + 0.62 * cover, 0.0)[..., None]
    sub = img[y0:y1, x0:x1]
    sub += alpha * (np.asarray(colour, float) - sub)


# ---------------------------------------------------------------- the things of the scene
def robot_prims(sim, rec, k, arm_pts):
    """hands as simulated (their fingers yield to contact) and arms from the recorded joints"""
    out = []
    for side in ('left', 'right'):
        pos, mat = sim['hands'][side][k]
        for a, b, r, col in hands.palm(side):
            out.append(capsule(pos[0] + mat[0] @ a, pos[0] + mat[0] @ b, r, WHITE if col == 'white' else DARK, 2))
        for j, link in enumerate(hands.links(side)):
            for a, b, r, col in link['caps']:
                out.append(capsule(pos[j + 1] + mat[j + 1] @ a, pos[j + 1] + mat[j + 1] @ b, r,
                                   WHITE if col == 'white' else DARK, 2))
            if not link['name'].startswith('th') or link['name'] != 'th0':
                out.append(sphere(pos[j + 1], 0.0085, DARK, 2))
        pts = arm_pts[side][k]
        radii = [0.046, 0.042, 0.036, 0.033, 0.030, 0.027]
        for i in range(6):
            a, b = pts[i], pts[i + 1]
            L = np.linalg.norm(b - a)
            if i == 5:            # stop the last tube short of the hand
                b = a + (b - a) * max(0.0, 1 - 0.035 / max(L, 1e-6))
            out.append(capsule(a, b, radii[i], WHITE, 3))
        for i in (1, 2, 3, 4):
            out.append(sphere(pts[i], radii[i] * 1.08, GREY, 3))
    return out


def racket_prims(pos, R, colours):
    out = []
    blue = colours['racket']
    tape = (168.0, 112.0, 36.0)                     # the wrapped grip is a darker blue than the frame
    for kind, a, b, r, _, grp in physics.racket_parts():
        out.append(capsule(pos + R @ a, pos + R @ b, r, tape if grp in ('grip', 'cap') else blue, 4))
    for x, y in P.SCREWS:
        out.append(sphere(pos + R @ np.array([x, y, P.SCREW_Z]), 0.0030, (90, 60, 40), 4))
    for x in np.arange(-0.196, -0.27, -0.012):      # ridges of the grip tape
        out.append(capsule(pos + R @ np.array([x, 0, 0]), pos + R @ np.array([x - 0.002, 0, 0]),
                           P.HANDLE_R + 0.0008, tuple(0.75 * c for c in tape), 4))
    return out


def ball_prim(pos, colours):
    return sphere(pos, P.BALL_R_DRAW, colours['ball'], 1, gloss=14)


def arm_points(rec):
    return {s: arm.joint_points(s, rec['joints_' + s]) for s in ('left', 'right')}


def ball_mask(cam, sim, rec, k, arm_pts, colours):
    """visible part of the ball in the recorded camera"""
    c = sim['ball'][k]
    ball = ball_prim(c, colours)
    bb = _bbox(cam, ball)
    if bb is None:
        return np.zeros((cam.h, cam.w), bool)
    prims = [ball] + robot_prims(sim, rec, k, arm_pts) + racket_prims(sim['racket_p'][k], sim['racket_R'][k], colours)
    buf = cast(cam, prims, window=bb)
    mask = buf.idx == 0
    # the table top hides a ball that has dropped below its surface
    if c[2] < P.TABLE_Z and mask.any():
        ys, xs = np.nonzero(mask)
        d = cam.rays[ys, xs]
        t = (P.TABLE_Z - cam.pos[2]) / np.minimum(d[:, 2], -1e-6)
        X = cam.pos + d * t[:, None]
        yaw = P.CLOTH_GRID[2]
        u = np.cos(yaw) * X[:, 0] + np.sin(yaw) * X[:, 1]
        v = -np.sin(yaw) * X[:, 0] + np.cos(yaw) * X[:, 1]
        under = ((u > P.CLOTH_U[0]) & (u < P.CLOTH_U[1]) & (v > P.CLOTH_V[0]) & (v < P.CLOTH_V[1]) &
                 (t < buf.t[ys, xs]))
        mask[ys, xs] = ~under
    return mask
