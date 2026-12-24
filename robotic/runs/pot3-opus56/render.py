"""camera.mp4 and novel.mp4.  The only texture is IN/first.png, projected on the scene model; what the pot and
the robot hide in it is filled procedurally.  Pictures never feed back into the simulation."""
import numpy as np, cv2, os, imageio_ffmpeg
import sim, look
from sim import P, raster, proj, box_tris, quads, ring, fan

LIGHT = np.array([-.25, -.55, .8]); LIGHT /= np.linalg.norm(LIGHT)
def loft_axis(p, q, r0, r1, n=20):
    p, q = np.asarray(p, float), np.asarray(q, float); a = q-p; a /= np.linalg.norm(a)
    u = np.cross(a, [0, 1, .3]); u /= np.linalg.norm(u); v = np.cross(a, u); t = np.arange(n)*2*np.pi/n
    c = np.outer(np.cos(t), u)+np.outer(np.sin(t), v); A, B = p+c*r0, q+c*r1
    return np.concatenate([quads(A, B), fan(A), fan(B)])
def ball(c, r, sc=(1, 1, 1), n=18, m=10):
    R = [ring(np.sin(b)*r, np.cos(b)*r, n) for b in np.linspace(.01, np.pi-.01, m)]
    return np.concatenate([quads(a, b) for a, b in zip(R[:-1], R[1:])])*np.array(sc)+np.asarray(c)

WHITE, SILVER, DARK, PAD, SCREW = (292, 280, 268), (164, 161, 158), (58, 50, 46), (140, 130, 120), (175, 175, 178)
def robot_mesh(l, r):
    """tool-frame triangles with colours (x jaw, y depth, z up along the tool)"""
    T = []; C = []
    def add(t, c): T.append(t); C.append(np.tile(np.array(c, float), (len(t), 1)))
    rr = lambda *q: look.rr(*q, n=56)
    add(look.loft([rr(.40, .33, -.03), rr(.47, .37, .03), rr(.52, .38, .18), rr(.55, .39, .45), rr(.52, .39, .72), rr(.45, .39, .97)]), WHITE)
    add(loft_axis((0, 0, .95), (0, 0, 1.03), .41, .41, 28), (50, 46, 44))
    add(loft_axis((0, 0, 1.03), (0, 0, 1.62), .40, .40, 28), SILVER)
    add(loft_axis((0, 0, 1.36), (0, 0, 1.38), .405, .405, 28), (205, 206, 210))
    add(loft_axis((-.38, -.1, 1.42), (-.56, -.12, 1.42), .07, .07, 10), SILVER)
    add(loft_axis((0, 0, 1.62), (0, .0, 4.2), .42, .50, 28), WHITE)
    add(ball((-1.15, .35, 2.25), .72), WHITE); add(loft_axis((-1.15, .35, 2.25), (-1.8, .6, 4.4), .72, .7, 24), WHITE)
    add(box_tris((-.42, -.22, -.11), (.42, .22, .0)), DARK)
    for s, q in ((-1, l), (1, r)):
        a, b = sorted([s*(q+.02), s*(q+P['padt'])]); w = P['padw']/2; h = -P['tip']; k = P['tipr']*.8
        add(look.loft([np.array([[a+.3*(b-a), -w*.6, h], [b-.3*(b-a), -w*.6, h], [b-.3*(b-a), w*.6, h], [a+.3*(b-a), w*.6, h]]),
                       np.array([[a, -w, h+k], [b, -w, h+k], [b, w, h+k], [a, w, h+k]]),
                       np.array([[a, -w, .0], [b, -w, .0], [b, w, .0], [a, w, .0]])]), DARK)
        a2, b2 = sorted([s*q, s*(q+.025)]); add(box_tris((a2, -w*.9, h+k), (b2, w*.9, -.15)), PAD)
        x0, x1 = s*(q+.05), s*(.44+.5*q)                                       # outer linkage
        add(np.concatenate([loft_axis((x0, 0, -.2), (x1, 0, .05), .08, .08, 8), loft_axis((x1, 0, .05), (s*.5, 0, .4), .08, .07, 8)]), DARK)
        add(ball((s*(q+.08), -.12, -.17), .028, n=8, m=6), SCREW); add(ball((s*(.42+.5*q), -.10, .02), .028, n=8, m=6), SCREW)
    return np.concatenate(T), np.concatenate(C)
def screws():
    o = np.array([[-.71, .35, .77], [-.79, .43, .59], [-.79, .51, .27], [-.02, .31, .78], [.05, .37, .60], [.04, .47, .28]])
    return np.concatenate([ball(q-[0, .07, .025], .026, n=8, m=6) for q in o])
def lit(tris, col, eye, lo=.66, hi=.40):
    n = np.cross(tris[:, 1]-tris[:, 0], tris[:, 2]-tris[:, 0]); n /= np.linalg.norm(n, axis=1, keepdims=True)+1e-12
    n *= np.where(((eye-tris.mean(1))*n).sum(1) < 0, -1, 1)[:, None]
    return col*(lo+hi*np.clip(n @ LIGHT, 0, 1))[:, None]

# ---------------------------------------------------------------- empty scene picture
RED = (60, 50, 215)
def stove_paint(X, Y, base):
    """procedural hob (used only where the pot or the robot covers the first frame)"""
    out = base.copy(); w = .035
    for cx, cy, r in ((1.18, 2.95, .53), (1.72, 4.22, .42)):
        d = np.hypot(X-cx, Y-cy)
        ln = np.clip(1.4-abs(d-r)/.022, 0, 1)[..., None]*.55; out = out*(1-ln)+np.array([150, 150, 150.])*ln
        rd = np.clip((r*.5-d)/.06, 0, 1)[..., None]*(.55+.25*np.cos(d/r*38))[..., None]; out = out*(1-rd)+np.array(RED, float)*rd
    return out
def clean_plate(img, mask, run):
    f = img.astype(np.float32); x, R, l, r, pt = run[0]; k = np.ones((3, 3), np.uint8)
    T, _ = robot_mesh(l, r); z, _ = raster(sim.to_world(T, pt), sim.CAMT)
    pot = cv2.dilate((mask > 127).astype(np.uint8), k, iterations=2) > 0; rob = cv2.dilate(np.isfinite(z).astype(np.uint8), k, iterations=3) > 0
    hole = pot | rob
    e, D = sim.rays(sim.CAMT); out = cv2.inpaint(img, hole.astype(np.uint8), 5, cv2.INPAINT_TELEA).astype(np.float32)
    vv, uu = np.mgrid[:224, :224]
    post = np.zeros((224, 224), np.uint8); cv2.fillPoly(post, [np.array([[20, 0], [49, 0], [49, 70], [25, 79]])], 1); post = post > 0
    X = e+D*((P['zstove']-e[2])/D[..., 2])[..., None]
    Xc = e+D*((P['ztab']-e[2])/D[..., 2])[..., None]
    top = (Xc[..., 1] < 5.5) & (Xc[..., 2] < 1) & (D[..., 2] < 0)
    # wall: a smooth fit of colour over the visible dark wall
    top &= ~post; wall = ~post & ~top & (vv < 90); good = wall & ~hole & (uu > 52) & (uu < 165)
    B = lambda q: np.stack([np.ones(q.sum()), uu[q]/224, vv[q]/224, (uu[q]/224)**2, uu[q]*vv[q]/224**2], 1)
    if good.sum() > 200:
        c, *_ = np.linalg.lstsq(B(good), f[good], rcond=None); h = wall & hole & (uu > 45); out[h] = np.clip(B(h) @ c, 20, 110)
        gl = wall & ~hole & (uu < 20); h = wall & hole & (uu <= 45)
        if h.any(): out[h] = np.median(f[gl], 0) if gl.sum() > 20 else np.median(f[good], 0)
    pg = post & ~hole; h = post & hole
    if pg.sum() > 60:                                       # wooden post: linear shading fitted to its visible part
        c, *_ = np.linalg.lstsq(B(pg)[:, :3], f[pg], rcond=None); q = np.percentile(f[pg], (30, 75), axis=0); out[h] = np.clip(B(h)[:, :3] @ c, *q)
    else: out[h] = (130, 150, 170)
    sk = sim.in_sink(Xc[..., 0], Xc[..., 1], .03) & top; cn = top & hole & ~sk
    gc = top & ~hole & ~sim.in_sink(Xc[..., 0], Xc[..., 1], .15) & (Xc[..., 1] > 1.95) & (Xc[..., 1] < 5.3) & (Xc[..., 0] > -.2) & (Xc[..., 0] < 6.3)
    gc &= ~((Xc[..., 0] > sim.STOVE[0]-.15) & (Xc[..., 0] < sim.STOVE[1]+.15) & (Xc[..., 1] > sim.STOVE[2]-.15) & (Xc[..., 1] < sim.STOVE[3]+.2)) & (f.min(2) > 75) & (f[..., 2] > f[..., 0]+15)
    if gc.sum() > 100:                                      # counter: smooth shading over the visible wood
        c, *_ = np.linalg.lstsq(B(gc), f[gc], rcond=None); q = np.percentile(f[gc], (5, 95), axis=0); out[cn] = np.clip(B(cn) @ c, *q)
    else: out[cn] = (150, 180, 215)
    h = sk & hole
    if h.any(): out[h] = cv2.inpaint(img, (hole | ~sk).astype(np.uint8), 5, cv2.INPAINT_TELEA)[h]
    s0, s1, t0, t1 = sim.STOVE; st = cn & (X[..., 0] > s0) & (X[..., 0] < s1) & (X[..., 1] > t0) & (X[..., 1] < t1)
    vis = top & ~hole & (X[..., 0] > s0+.1) & (X[..., 0] < s1-.15) & (X[..., 1] > t0+.1) & (X[..., 1] < t1-.1)
    base = np.median(f[vis], 0) if vis.any() else np.array([45, 40, 32.])
    out[st] = stove_paint(X[..., 0][st], X[..., 1][st], np.tile(base, (st.sum(), 1)))
    a = cv2.GaussianBlur(hole.astype(np.float32), (0, 0), 1)[..., None]*hole[..., None]
    sm = cv2.GaussianBlur(out, (0, 0), .7); return np.where(hole[..., None], sm*a+out*(1-a), out).astype(np.float32)

def pot_colours(img, run):
    x, R, *_ = run[0]; z, i = raster(sim.POT_T @ R.T+x, sim.CAMT); m = cv2.erode(np.isfinite(z).astype(np.uint8), np.ones((3, 3))) > 0
    T = sim.POT_T; c = T.mean(1); n = np.cross(T[:, 1]-T[:, 0], T[:, 2]-T[:, 0]); rad = np.hypot(c[:, 0], c[:, 1])
    kind = np.where(sim.POT_L == sim.TAN, 1, np.where((rad < P['Rt']-.01) & (c[:, 2] > .02), 2, 0))
    col = np.zeros((len(T), 3)); eye = -sim.CAMT[0].T @ sim.CAMT[1]
    lum = lit(T @ R.T+x, np.ones((len(T), 3)), eye, .72, .34)[:, 0]
    for k, d in ((0, (165, 155, 120)), (1, (140, 165, 200)), (2, (125, 118, 90))):
        q = m & (kind[i] == k)
        col[kind == k] = np.median(img[q].astype(float)/lum[i[q]][:, None], 0) if q.sum() > 25 else d
    return col

# ---------------------------------------------------------------- frame composition
def shadow(X, pose, zsurf):
    """soft contact shadow of the pot (and hand) on a horizontal surface point X"""
    x, R, l, r, pt = pose; h = np.clip(x[2]-zsurf, 0, 2); out = np.ones(X.shape[:-1])
    for c, rad, k, hh in ((x, P['Rt'], .50, h), (pt+[P['fx'], P['fy']-.1, 0], .4, .22, np.clip(pt[2]-.4-zsurf, 0, 3))):
        d = np.hypot(X[..., 0]-c[0]-.10*hh, X[..., 1]-c[1]+.05*hh); s = .07+.22*hh
        out = out*(1-k/(1+.55*hh)*(1/(1+np.exp(np.clip((d-rad)/s*2.2, -40, 40)))))
    return out
def draw(pose, cam, bgcol, bgz, bgX, potcol, S, N):
    x, R, l, r, pt = pose; eye = -cam[0].T @ cam[1]; z = bgz.copy(); ids = np.full(z.shape, -1, int)
    T, C = robot_mesh(l, r); sc = screws()+pt; Tw = np.concatenate([sim.to_world(T, pt), sc]); C = np.concatenate([C, np.tile((60., 55, 52), (len(sc), 1))])
    Tp = sim.POT_T @ R.T+x; A = np.concatenate([Tp, Tw]); col = np.concatenate([lit(Tp, potcol, eye, .72, .34), lit(Tw, C, eye)])
    im = bgcol.copy()
    flat = np.isfinite(bgX[..., 2]) & (bgX[..., 2] < P['zstove']+.02) & (bgX[..., 1] > 1.75)
    for lo, hi in ((P['ztab']-.02, 9), (-9, P['ztab']-.02)):
        q = flat & (bgX[..., 2] >= lo) & (bgX[..., 2] < hi)
        zs = P['ztab']+.03 if lo > 0 else P['zsink']; im[q] *= shadow(bgX[q], pose, zs)[:, None] if q.any() else 1
    raster(A, cam, N, S, zbuf=z, ids=ids); m = ids >= 0; im[m] = col[ids[m]]
    return np.clip(cv2.resize(im.astype(np.float32), (N, N), interpolation=cv2.INTER_AREA), 0, 255).astype(np.uint8)

def scene_tris():
    x0, x1, y0, y1 = sim.SINK; X0, X1, Y0, Y1 = sim.COUNTER; zt, zs = P['ztab'], P['zsink']; T = []; K = []
    q = lambda a, b, c, d: np.array([[a, b, c], [a, c, d]], float)
    def add(t, k): T.append(t); K.append(np.full(len(t), k))
    R = sim.SINK_R; a = np.linspace(0, np.pi/2, 7)
    out = np.concatenate([np.stack([cx+R*np.cos(a+b), cy+R*np.sin(a+b)], 1) for cx, cy, b in
                          ((x1-R, y1-R, 0), (x0+R, y1-R, np.pi/2), (x0+R, y0+R, np.pi), (x1-R, y0+R, 1.5*np.pi))])
    top = np.c_[out, np.full(len(out), zt)]; c = np.array([(x0+x1)/2, (y0+y1)/2]); bot = np.c_[c+(out-c)*.93, np.full(len(out), zs)]
    add(quads(top, bot), 1); add(fan(bot), 1)
    add(q((0, Y0, zt), (X1, Y0, zt), (X1, Y1, zt), (-.55, Y1, zt)), 0)              # hole is cut per pixel
    s = sim.STOVE; add(box_tris((s[0], s[2], zt), (s[1], s[3], P['zstove'])), 0)
    add(q((0, Y0, zt), (X1, Y0, zt), (X1, Y0, -3.4), (0, Y0, -3.4)), 0)    # cabinet front
    add(q((X1, Y0, zt), (X1, Y1, zt), (X1, Y1, -3.4), (X1, Y0, -3.4)), 2); add(q((0, Y0, zt), (-.55, Y1, zt), (-.55, Y1, -3.4), (0, Y0, -3.4)), 2)
    add(q((-6, Y1, -3.4), (13, Y1, -3.4), (13, Y1, 8), (-6, Y1, 8)), 3)            # wall
    add(box_tris((-.42, 3.95, zt), (.40, 4.15, 8)), 4); add(q((-9, -9, -3.4), (15, -9, -3.4), (15, 5.5, -3.4), (-9, 5.5, -3.4)), 5)
    F = [loft_axis((4.86, 4.87, zt), (4.86, 4.87, zt+.06), .30, .28), loft_axis((4.86, 4.87, zt), (4.86, 4.87, 1.25), .17, .15), loft_axis((4.86, 4.87, 1.2), (4.86, 4.87, 1.95), .08, .08)]
    arc = [np.array([4.86-.05*(1-np.cos(b)), 4.87-.27*(1-np.cos(b)), 1.95+.25*np.sin(b)]) for b in np.linspace(0, np.pi, 8)]+[np.array([4.76, 4.33, 1.45])]
    F += [loft_axis(p, r, .08, .08, 12) for p, r in zip(arc[:-1], arc[1:])]
    F += [loft_axis((4.95, 4.87, .95), (5.25, 4.87, .98), .10, .10, 12), loft_axis((5.28, 4.87, .72), (5.28, 4.87, 1.3), .045, .045, 10)]
    for f in F: add(f, 6)
    return np.concatenate(T), np.concatenate(K)
def look_at(eye, at, f):
    eye, at = np.array(eye, float), np.array(at, float); z = at-eye; z /= np.linalg.norm(z); x = np.cross(z, [0, 0, 1]); x /= np.linalg.norm(x)
    R = np.stack([x, np.cross(z, x), z]); return R, -R @ eye, f
def novel_background(plate, cam, N, S):
    """scene model seen from cam; colours by projecting each surface point into the empty first-frame picture"""
    T, K = scene_tris(); e, D = _rays(cam, N, S)
    top = K == 0; z, i = raster(T, cam, N, S)
    # cut the sink opening: re-render without the counter sheet where it would cover the hole
    sheet = (K == 0) & (np.ptp(T[..., 2], 1) < 1e-9) & (abs(T[:, 0, 2]-P['ztab']) < 1e-9) & (np.ptp(T[..., 0], 1) > 5)
    X = e+D*np.where(np.isfinite(z), z, 0)[..., None]; cut = sheet[np.maximum(i, 0)] & (i >= 0) & sim.in_sink(X[..., 0], X[..., 1])
    z2, i2 = raster(np.where(sheet[:, None, None], 0*T-99, T), cam, N, S); z[cut] = z2[cut]; i[cut] = i2[cut]
    X = e+D*np.where(np.isfinite(z), z, 0)[..., None]; k = np.where(i >= 0, K[np.maximum(i, 0)], 5)
    p = proj(X, sim.CAMT); u, v = p[..., 0].astype(np.float32), p[..., 1].astype(np.float32)
    fau = np.zeros((224, 224), np.uint8); fau[24:88, 168:200] = 1; Zc = sim.counter_depth(sim.CAMT)
    wallp = cv2.inpaint(plate.clip(0, 255).astype(np.uint8), (fau & (~np.isfinite(Zc)).astype(np.uint8)), 7, cv2.INPAINT_TELEA).astype(np.float32)
    med = np.median(plate[5:50, 60:150].reshape(-1, 3), 0)
    smp = lambda im: cv2.remap(im, u.clip(0, 223), v.clip(0, 223), cv2.INTER_LINEAR)
    col = smp(plate); inside = (u > 0) & (u < 223) & (v > 0) & (v < 223) & (p[..., 2] > 0)
    n = np.cross(T[:, 1]-T[:, 0], T[:, 2]-T[:, 0]); n /= np.linalg.norm(n, axis=1, keepdims=True)+1e-12; sh = (.72+.28*abs(n @ LIGHT))[np.maximum(i, 0)][..., None]
    wood = np.median(plate[70:85, 110:125].reshape(-1, 3), 0)
    wm = (k == 3); wl = smp(wallp); good = inside & (v < 55) & (u > 52); col[wm] = med*(1.08-.04*np.clip(X[..., 2], 0, 6))[wm][:, None]
    # sink: points hidden from the recorded camera by the front edge get plain steel
    E = -sim.CAMT[0].T @ sim.CAMT[1]; dd = X-E; tt = (P['ztab']-E[2])/np.where(abs(dd[..., 2]) < 1e-6, 1e-6, dd[..., 2]); H = E+dd*tt[..., None]
    hid = (k == 1) & ~sim.in_sink(H[..., 0], H[..., 1], -.03); steel = np.median(plate[92:104, 145:195].reshape(-1, 3), 0); col[hid] = (steel*sh)[hid]
    out = (k == 0) & ~inside; col[out] = np.where((X[..., 2] < .3)[out][:, None], np.array([235, 232, 228.]), wood)
    col = np.where((k == 2)[..., None], wood*.8*sh, col); col = np.where((k == 4)[..., None], np.array([125, 140, 158.])*sh, col)
    col = np.where((k == 5)[..., None], np.array([70, 74, 80.]), col); col = np.where((k == 6)[..., None], np.array([140, 135, 130.])*(.45+.75*abs(n @ LIGHT))[np.maximum(i, 0)][..., None], col)
    return col.astype(np.float64), z, X
def _rays(cam, N, S):
    R, t, f = cam; u = ((np.arange(N*S)+.5)/S-.5-N/2)/f; U, V = np.meshgrid(u, u); return -R.T @ t, np.stack([U, V, np.ones_like(U)], -1) @ R

def write(path, frames, fps=5):
    h, w = frames[0].shape[:2]
    g = imageio_ffmpeg.write_frames(path, (w, h), fps=fps, codec='libx264', pix_fmt_in='bgr24', pix_fmt_out='yuv420p', macro_block_size=1, output_params=['-crf', '14', '-threads', '1'])
    g.send(None)
    for f in frames: g.send(np.ascontiguousarray(f))
    g.close()

def main(img, mask, t, state, run, OUT, frames=None):
    plate = clean_plate(img, mask, run); pc = pot_colours(img, run); idx = range(len(run)) if frames is None else frames; S = 3
    e, D = _rays(sim.CAMT, 224, S); cd = sim.counter_depth(sim.CAMT, s=S)
    zf = (P['zsink']-e[2])/D[..., 2]; Xf = e+D*np.where(D[..., 2] < 0, (P['ztab']-e[2])/np.where(D[..., 2] < 0, D[..., 2], -1), np.inf)[..., None]
    hole = np.nan_to_num(Xf[..., 1], nan=99, posinf=99, neginf=-99); insk = (D[..., 2] < 0) & sim.in_sink(np.nan_to_num(Xf[..., 0], posinf=99, neginf=-99), hole)
    fr = np.abs((e+D*np.where(np.isfinite(cd), cd, 0)[..., None])[..., 2]-P['ztab']) > 1e-6; XX = np.where((np.isfinite(cd) & ~fr)[..., None], e+D*np.where(np.isfinite(cd), cd, 0)[..., None], np.nan); XX[insk] = (e+D*zf[..., None])[insk]
    big = cv2.resize(plate, None, fx=S, fy=S, interpolation=cv2.INTER_CUBIC).astype(np.float64)
    a = [draw(run[j], sim.CAMT, big, cd, XX, pc, S, 224) for j in idx]
    N, S2 = 448, 2; cam = look_at((-1.6, -4.6, 6.2), (2.9, 3.2, .35), 480.)
    cam = (cam[0], cam[1], cam[2]); col, z, X = novel_bg = NovelProj(plate, cam, N, S2)
    b = [draw(run[j], cam, col, z, X, pc, S2, N) for j in idx]
    if frames is not None: return a, b, plate
    write(os.path.join(OUT, 'camera.mp4'), a); write(os.path.join(OUT, 'novel.mp4'), b)
def NovelProj(plate, cam, N, S): return novel_background(plate, cam, N, S)
