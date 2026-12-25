"""Software renderer (numpy + opencv): z-buffered flat-shaded polygons over a photographed or re-projected still scene."""
import os, numpy as np, cv2
from scipy.spatial import ConvexHull
from geom import *
from masks import fine_line, _ja, _jb
SS = 2
LIGHT = np.array([-.35, -.25, .9]); LIGHT /= np.linalg.norm(LIGHT)
WHITE, BLACK, GREEN, STEEL = (226, 226, 226), (36, 34, 34), (30, 122, 98), (105, 105, 110)       # BGR
PCB = (90, 125, 20)

def box(x, y, z): return np.array([[a, b, c] for a in x for b in y for c in z]) * 1e-3
BOXF = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
def part(k, V, col): return (k, V, [np.array(f) for f in BOXF], col)
def hull_part(k, V, col):
    h = ConvexHull(V); F = []; used = {}
    for t, e in zip(h.simplices, h.equations): used.setdefault(tuple(np.round(e, 3)), set()).update(t)
    for e, s in used.items():
        s = np.array(sorted(s)); n = np.array(e[:3]); c = V[s].mean(0); a = V[s[0]] - c; a /= np.linalg.norm(a) + 1e-12; b = np.cross(n, a)
        F.append(s[np.argsort(np.arctan2((V[s] - c) @ b, (V[s] - c) @ a))])
    return (k, V, F, col)
def cyl(k, c, axis, r, h, col, n=12):
    c = np.array(c) * 1e-3; a = np.eye(3)[axis]; u, v = np.eye(3)[(axis + 1) % 3], np.eye(3)[(axis + 2) % 3]; t = np.arange(n) * 2 * np.pi / n
    ring = (np.cos(t)[:, None] * u + np.sin(t)[:, None] * v) * r * 1e-3
    return hull_part(k, np.concatenate([c + ring - a * h * .5e-3, c + ring + a * h * .5e-3]), col)

def arm_parts(static_base):
    P = []
    if static_base:            # base, only needed for the second view (in the first view it is in the picture)
        P += [part(0, box((-48, 48), (-62, 78), (0, 12)), WHITE), part(0, box((-27, 27), (-72, -8), (12, 34)), WHITE), part(0, box((-27, 27), (-72, 60), (52, 66)), WHITE),
              part(0, box((-25, 25), (-66, 20), (30, 54)), BLACK), part(0, box((-25, 25), (18, 62), (10, 60)), WHITE), part(0, box((-40, 40), (50, 74), (12, 34)), PCB), part(0, box((-22, 22), (-62, -40), (0, 58)), WHITE)]
    P += [part(1, box((-27, 27), (50, 76), (0, 46)), WHITE), part(1, box((-29, -24), (76, 122), (12, 48)), WHITE), part(1, box((24, 29), (76, 122), (12, 48)), WHITE), part(1, box((-23, 23), (76, 120), (14, 44)), BLACK)]
    P += [part(2, box((-31, -26), (-16, 124), (-14, 26)), WHITE), part(2, box((26, 31), (-16, 124), (-14, 26)), WHITE), part(2, box((-27, 27), (20, 90), (-14, 14)), WHITE), part(2, box((-23, 23), (88, 124), (4, 40)), BLACK)]
    P += [part(3, box((-29, -24), (-16, 22), (-14, 146)), WHITE), part(3, box((24, 29), (-16, 22), (-14, 146)), WHITE), part(3, box((-25, 25), (-14, 20), (22, 104)), WHITE), part(3, box((-23, 23), (-14, 20), (112, 146)), BLACK)]
    P += [part(4, box((-19, 19), (-50, 10), (-14, 16)), BLACK), part(4, box((-24, -19), (-52, 14), (-16, 18)), WHITE), part(4, box((19, 24), (-52, 14), (-16, 18)), WHITE), part(4, box((-24, 24), (-57, -49), (-16, 18)), WHITE)]
    # gripper body, servo, fixed jaw, moving jaw
    P += [part(5, box((-34, 44), (-3, 5), (-12, 24)), WHITE), part(5, box((3, 43), (-46, -3), (-12, 24)), WHITE), part(5, box((-36, 3), (-37, -4), (-4, 24)), BLACK),
          hull_part(5, _ja[:2].reshape(-1, 3), WHITE), hull_part(5, _ja[1:].reshape(-1, 3), WHITE),
          part(6, box((-13, 13), (-24, 11), (7, 12)), WHITE), hull_part(6, _jb[:2].reshape(-1, 3), WHITE), hull_part(6, _jb[1:].reshape(-1, 3), WHITE)]
    P += [cyl(6, (x, y, 12.4), 2, 2.4, 1.2, STEEL, 8) for x, y in ((-6, -6), (6, -6), (-6, 5), (6, 5))] + [cyl(5, (30, -14, -12.4), 2, 2., 1.2, STEEL, 8), cyl(5, (28, -34, -12.4), 2, 2., 1.2, STEEL, 8)]
    pad = np.array(CAL['pads']).reshape(2, 3, 3)
    for k, t, s in ((5, pad[0], -1), (6, pad[1], 1)):
        t = t + [0, 0, s * .0012]; P.append((k, np.r_[t, t + [0, 0, -s * .0005]], [np.array([0, 1, 2]), np.array([2, 1, 0])], GREEN))
    return P

class Raster:
    def __init__(s, cam, w=W, h=H):
        s.cam = cam; s.w, s.h = w * SS, h * SS; s.C = np.zeros((s.h, s.w, 3), np.float32); s.D = np.full((s.h, s.w), 9., np.float32)
    def uv(s, X): return s.cam.proj(X) * SS + (SS - 1) / 2
    def poly(s, X, u, z, col):
        if (z < .03).any(): return
        x0, y0 = np.floor(u.min(0)).astype(int) - 1; x1, y1 = np.ceil(u.max(0)).astype(int) + 2
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, s.w), min(y1, s.h)
        if x1 <= x0 or y1 <= y0 or np.abs(u).max() > 8000: return
        m = np.zeros((y1 - y0, x1 - x0), np.uint8); q = np.round((u - [x0, y0]) * 8).astype(np.int32); cv2.fillConvexPoly(m, q, 1, 8, 3); cv2.polylines(m, [q], True, 1, 1, 8, 3)
        iz = 1 / z; A = np.c_[u - u[0], np.ones(len(u))]; k = np.linalg.lstsq(A, iz, rcond=None)[0]
        d = 1 / np.clip(k[0] * (np.arange(x0, x1) - u[0, 0])[None] + k[1] * (np.arange(y0, y1) - u[0, 1])[:, None] + k[2], iz.min(), iz.max())
        D = s.D[y0:y1, x0:x1]; g = (m > 0) & (d < D); D[g] = d[g]; s.C[y0:y1, x0:x1][g] = col
    def solid(s, V, F, col):
        u = s.uv(V); z = s.cam.cam(V)[:, 2]; c0 = V.mean(0)
        for f in F:
            a = V[f]; n = np.cross(a[1] - a[0], a[2] - a[1]); l = np.linalg.norm(n)
            if l < 1e-12: continue
            n /= l
            if len(F) > 2 and n @ (a.mean(0) - c0) < 0: n = -n
            if n @ (s.cam.C - a[0]) <= 0: continue
            s.poly(a, u[f], z[f], np.array(col) * (.62 + .40 * max(0, n @ LIGHT) + .06 * n[2]))
    def tube(s, X, rad, col, sides=12, twist=0., closed=False):
        """smooth tube; col (n,3) per station"""
        n = len(X); T = np.gradient(X, axis=0)
        if closed: T = np.roll(X, -1, 0) - np.roll(X, 1, 0)
        T /= np.linalg.norm(T, axis=1)[:, None]; v = s.cam.C - X; a = np.cross(T, v); a /= np.linalg.norm(a, axis=1)[:, None] + 1e-9; b = np.cross(a, T)
        th = np.linspace(0, np.pi, sides // 2 + 1); N = np.cos(th)[None, :, None] * a[:, None] + np.sin(th)[None, :, None] * b[:, None]
        P = X[:, None] + N * rad[:, None, None]; sh = P.shape; U = s.uv(P.reshape(-1, 3)).reshape(*sh[:2], 2); Z = s.cam.cam(P.reshape(-1, 3))[:, 2].reshape(sh[:2])
        for i in range(n if closed else n - 1):
            j = (i + 1) % n
            for k in range(len(th) - 1):
                nn = N[i, k] + N[i, k + 1]; nn = nn / np.linalg.norm(nn); sd = .60 + .42 * max(0, nn @ LIGHT) + .08 * nn[2]
                br = 1 + .05 * np.sin(i * 2.1 + k * 2.4 + twist)
                s.poly(None, np.array([U[i, k], U[j, k], U[j, k + 1], U[i, k + 1]]), np.array([Z[i, k], Z[j, k], Z[j, k + 1], Z[i, k + 1]]), col[i] * sd * br)
    def over(s, bg):
        """composite on a background picture and reduce to the output size"""
        a = (s.D < 8)[..., None].astype(np.float32); c = s.C * a
        f = lambda q: cv2.resize(q, (s.w // SS, s.h // SS), interpolation=cv2.INTER_AREA)
        a = f(a)[..., None]; return f(c) + bg * (1 - a)

ROPE = np.array([146, 204, 210.]); TUFT = np.array([174, 206, 210.]); CREASE = np.array([92, 158, 172.])

def draw_rope(r, X, bc, bR, G):
    s, Xf = fine_line(X, G, 110); rad = np.full(len(s), G['r'] * .92)
    for c, h, k in zip(G['knot_s'], G['knot_h'], G['knot_r']): rad = np.maximum(rad, G['r'] + (k * .86 - G['r']) * np.sqrt(np.clip(1 - ((s - c) / h) ** 2, 0, None)))
    tl = G['tuft'][0]; e = np.minimum(s, G['L'] - s); t = np.clip(1 - e / tl, 0, 1)
    rad = np.where(t > 0, np.maximum(rad, G['tuft_r'][0] * np.sqrt(np.clip(1 - ((t - .45) / .62) ** 2, .05, 1))), rad)
    col = ROPE + (TUFT - ROPE) * np.clip(t * 1.6, 0, 1)[:, None]
    for c in G['knot_s']: col = col + (CREASE - col) * (.35 * np.exp(-((s - c) / .006) ** 2))[:, None]
    r.tube(Xf, rad, col)
    # loops of the overhand knots
    th = np.linspace(0, 2 * np.pi, 22, endpoint=False)
    for j, (c, k) in enumerate(zip(G['knot_s'], G['knot_r'])):
        p = np.array([np.interp(c, s, Xf[:, a]) for a in range(3)]); T = np.array([np.interp(c + .003, s, Xf[:, a]) - np.interp(c - .003, s, Xf[:, a]) for a in range(3)]); T /= np.linalg.norm(T)
        a = np.cross(T, [0.1, 0.2, 1.]); a /= np.linalg.norm(a); b = np.cross(T, a)
        for sg, off in ((1, -.0022), (-1, .0024)):
            q = p + T * off + (np.cos(th)[:, None] * a + np.sin(th)[:, None] * b) * (k - .0022) + T * (sg * .0030 * np.sin(th + j))[:, None]
            r.tube(q, np.full(len(q), .0026), np.repeat(ROPE[None] * 1.01, len(q), 0), sides=8, closed=True, twist=j)
    # ring: hexagonal nut with a round hole
    ro = G['bead_af'] / 2 / np.cos(np.pi / 6); h = G['bead_h'] / 2; hole = G['bead_hole']; n = 24
    t = np.arange(n) * 2 * np.pi / n; rr = np.minimum(G['bead_af'] / 2 / np.cos((t + np.pi / 6) % (np.pi / 3) - np.pi / 6), ro * .97)
    O = np.stack([0 * t, np.cos(t) * rr, np.sin(t) * rr], 1); I = np.stack([0 * t, np.cos(t) * hole, np.sin(t) * hole], 1); ax = np.array([h, 0, 0])
    w = lambda q: q @ bR.T + bc; dark = np.array([52, 54, 58.])
    for i in range(n):
        j = (i + 1) % n
        for q in ((O[i] + ax, O[j] + ax, I[j] + ax, I[i] + ax), (O[j] - ax, O[i] - ax, I[i] - ax, I[j] - ax), (O[i] - ax, O[j] - ax, O[j] + ax, O[i] + ax), (I[j] - ax, I[i] - ax, I[i] + ax, I[j] + ax)):
            V = w(np.array(q)); nn = np.cross(V[1] - V[0], V[2] - V[1]); nn /= np.linalg.norm(nn) + 1e-12
            if nn @ (r.cam.C - V[0]) <= 0: continue
            r.poly(V, r.uv(V), r.cam.cam(V)[:, 2], dark * (.6 + .6 * max(0, nn @ LIGHT) + .1 * nn[2]))

def shadow(shape, cam, X, bc, G, fr, parts):
    """soft contact shadow on the table: vertical projection, fainter with height"""
    m = np.zeros(shape, np.float32); s, Xf = fine_line(X, G, 60); rad = rope_radius(s, G)
    def add(P, rr, h):
        nonlocal m
        t = np.zeros(shape, np.uint8); Q = P.copy(); Q[:, 2] = TABLE; Q[:, :2] += h[:, None] * np.array([.35, .25]); draw_tube(t, Q, rr, cam=cam); k = np.exp(-max(h.mean() - .008, 0) / .035)
        m = np.maximum(m, cv2.GaussianBlur(t.astype(np.float32), (0, 0), 3 + 120 * h.mean()) * k)
    h = Xf[:, 2] - TABLE
    for a in range(0, 60, 10): add(Xf[a:a + 11], rad[a:a + 11] * 1.1, h[a:a + 11])
    add(np.repeat(bc[None], 2, 0) + [[0, 0, 0], [.001, 0, 0]], np.full(2, G['bead_af'] / 2), np.full(2, max(bc[2] - TABLE - G['bead_af'] / 2, 0) + .004))
    for k, V, F, c in parts:
        if k in (5, 6) and c == WHITE:
            P = V @ fr[k][:3, :3].T + fr[k][:3, 3]; z = P[:, 2] - TABLE
            if z.min() < .06:
                Q = P[z < z.min() + .03]; Q = Q.copy(); hh = Q[:, 2] - TABLE; Q[:, 2] = TABLE; Q[:, :2] += hh[:, None] * np.array([.35, .25]); u = cam.proj(Q)
                if len(u) > 2 and (cam.cam(Q)[:, 2] > .05).all():
                    t = np.zeros(shape, np.uint8); cv2.fillConvexPoly(t, cv2.convexHull(u.astype(np.float32)).astype(np.int32), 1); m = np.maximum(m, .7 * cv2.GaussianBlur(t.astype(np.float32), (0, 0), 6) * np.exp(-z.min() / .03))
    return m

def still_scene(first, mask_rope, q0, still):
    """the first picture where it shows the empty scene, elsewhere the photographed still scene, matched in brightness"""
    first = first.astype(np.float32); still = still.astype(np.float32); m = cv2.dilate((mask_rope > 0).astype(np.uint8), np.ones((25, 25), np.uint8))
    m = np.maximum(m, np.roll(m, 12, 0)); fr = fk(q0)
    for k, V, F, c in arm_parts(False):
        P = V @ fr[k][:3, :3].T + fr[k][:3, 3]; t = np.zeros_like(m)
        if (CAM.cam(P)[:, 2] > .05).all(): draw_hull(t, P); m = np.maximum(m, cv2.dilate(t, np.ones((23, 23), np.uint8)))
    d = np.abs(cv2.GaussianBlur(first, (0, 0), 2) - cv2.GaussianBlur(still, (0, 0), 2)).max(-1) > 28; far = np.zeros_like(m); far[:200, :330] = 1
    d = cv2.morphologyEx((d & (far > 0)).astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)); m = np.maximum(m, cv2.dilate(d, np.ones((15, 15), np.uint8)))
    g = (m == 0).astype(np.float32)[..., None]; b = lambda q: cv2.GaussianBlur(q, (0, 0), 25); w = b(g)[..., None] if b(g).ndim == 2 else b(g)
    gain = np.clip((b(first * g) + 2) / (b(still * g) + 2), .75, 1.3); a = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 3)[..., None]
    a = np.maximum(a, m[..., None]); return first * (1 - a) + np.clip(still * gain, 0, 255) * a

def look_at(eye, to, f):
    z = np.array(to, float) - eye; z /= np.linalg.norm(z); x = np.cross(z, [0, 0, 1.]); x /= np.linalg.norm(x); Rm = np.stack([x, np.cross(z, x), z]); return Camera(f, 0., 0., Rm, -Rm @ np.array(eye, float))

def ground_texture(bg, res=.0008, xr=(-.9, .95), yr=(-1.0, .9)):
    """top-down picture of counter and sheet, re-projected from the still scene; hidden counter filled with patches of the visible one"""
    xs, ys = np.arange(*xr, res), np.arange(*yr, res); X, Y = np.meshgrid(xs, ys); P = np.stack([X, Y, np.full_like(X, TABLE)], -1); Z = CAM.cam(P)[..., 2]
    u = CAM.proj(P).astype(np.float32); T = cv2.remap(bg.astype(np.float32), u[..., 0], u[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    seen = (Z > .05) & (u[..., 0] > 3) & (u[..., 0] < W - 4) & (u[..., 1] > 3) & (u[..., 1] < H - 4); dist = np.hypot(X - CAM.C[0], Y - CAM.C[1]); base = (X > -.12) & (X < .26) & (Y > -.085)
    c = paper_corners()[:, :2]; pp = np.zeros(X.shape, np.uint8); cv2.fillConvexPoly(pp, np.round((c - [xr[0], yr[0]]) / res).astype(np.int32), 1)
    wide = cv2.dilate(pp, np.ones((41, 41), np.uint8)) > 0
    tape = (T[..., 0] > T[..., 2] + 40) & wide; pp = (cv2.dilate(pp, np.ones((3, 3), np.uint8)) > 0) | (cv2.dilate(tape.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
    src = seen & ~base & (dist < .46) & ~(cv2.dilate(pp.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0); src[:40] = False
    n = 60; lo = cv2.GaussianBlur(T * src[..., None], (0, 0), 30) / (cv2.GaussianBlur(src.astype(np.float32), (0, 0), 30)[..., None] + 1e-3); flat = T - lo; mean = T[src].mean(0)
    box_ = cv2.boxFilter(src.astype(np.float32), -1, (n, n), anchor=(0, 0), normalize=True); cand = np.argwhere(box_[:-n, :-n] > .999)
    out = np.tile(mean.astype(np.float32), (*X.shape, 1)); rng = np.random.default_rng(3); yy, xx = np.mgrid[0:n, 0:n]; d = np.hypot(yy - n / 2 + .5, xx - n / 2 + .5); th = np.arctan2(yy - n / 2, xx - n / 2)
    for a in range(-10, X.shape[0], 30):
        for b in range(-10, X.shape[1], 30):
            y0, x0 = a + rng.integers(-6, 7), b + rng.integers(-6, 7); q = cand[rng.integers(len(cand))]; pat = mean + flat[q[0]:q[0] + n, q[1]:q[1] + n] * 1.05
            rim = n / 2 - 5 + 3 * np.sin(3 * th + rng.uniform(0, 6)) ; w = np.clip((rim - d) / 5, 0, 1)[..., None].astype(np.float32)
            r0, r1, c0, c1 = max(y0, 0), min(y0 + n, X.shape[0]), max(x0, 0), min(x0 + n, X.shape[1])
            if r1 <= r0 or c1 <= c0: continue
            sl = (slice(r0 - y0, r1 - y0), slice(c0 - x0, c1 - x0)); out[r0:r1, c0:c1] = out[r0:r1, c0:c1] * (1 - w[sl]) + pat[sl] * w[sl]
    keep = seen & ~base & (dist < .42); a = cv2.GaussianBlur(cv2.erode(keep.astype(np.uint8), np.ones((25, 25), np.uint8)).astype(np.float32), (0, 0), 6)[..., None]; a = np.where(pp[..., None], 1, a)
    return T * a + out * (1 - a), (xr[0], yr[0], res)

def ground_view(tex, org, cam):
    v, u = np.mgrid[0:H, 0:W]; r = cam.rays(np.stack([u.ravel(), v.ravel()], 1)); t = (TABLE - cam.C[2]) / np.minimum(r[:, 2], -1e-6); P = cam.C + r * t[:, None]
    m = ((P[:, :2] - org[:2]) / org[2]).astype(np.float32); im = cv2.remap(tex.astype(np.float32), m[:, 0].reshape(H, W), m[:, 1].reshape(H, W), cv2.INTER_AREA if 0 else cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    return im

def movie(path, frames):
    import imageio_ffmpeg
    w = imageio_ffmpeg.write_frames(path, (W, H), fps=10, codec='libx264', pix_fmt_in='bgr24', quality=None, bitrate=None, output_params=['-crf', '18', '-pix_fmt', 'yuv420p'], macro_block_size=8); w.send(None)
    for f in frames: w.send(np.ascontiguousarray(f))
    w.close()

def render_frame(bg, cam, parts, st, G):
    X, bc, bR, q = st; fr = fk(q); r = Raster(cam)
    for k, V, F, c in parts: r.solid(V @ fr[k][:3, :3].T + fr[k][:3, 3], F, c)
    draw_rope(r, X, bc, bR, G); sh = shadow(bg.shape[:2], cam, X, bc, G, fr, parts)
    im = r.over(bg * (1 - .42 * sh[..., None])); return np.clip(im, 0, 255).astype(np.uint8)

NOVEL = look_at((.29, -.70, .39), (.015, -.27, .02), 640.)

def render_all(out, first, mask_rope, states, G):
    still = cv2.imread(os.path.join(HERE, 'scene_still.png')); bg = still_scene(first, mask_rope, states[0][3], still)
    pa, pb = arm_parts(False), arm_parts(True)
    movie(os.path.join(out, 'camera.mp4'), (render_frame(bg, CAM, pa, s, G) for s in states))
    tex, org = ground_texture(bg); bn = ground_view(tex, org, NOVEL)
    movie(os.path.join(out, 'novel.mp4'), (render_frame(bn, NOVEL, pb, s, G) for s in states))
