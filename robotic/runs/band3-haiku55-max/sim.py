"""Rubber-band simulator: position-based dynamics with contact and friction (own engine).

Scene model, base frame of the arm (metres, z up):
  * the band is a closed chain of particles joined by stretch constraints (XPBD);
  * it lies on the board plane z = ZB and is moved only by contact, friction, gravity and its own
    tension;
  * three pillars are vertical cylinders standing on the board;
  * the gripper is two kinematic jaw plates at the recorded hand point; the recorded gripper value
    only sets how far the jaws are open (it moves the robot's own bodies);
  * the image is a fixed calibrated pinhole camera P (base frame -> pixels).
Usage: python sim.py IN OUT [--render]
"""
import sys, os
import numpy as np
import cv2

# ---- fixed scene calibration (fitted to the dev videos; see NOTES.md) ----
P = np.array([[-114.04609300704605, 739.9245973727787, -280.9548589690239, 167.76156701043865], [703.2694023325661, 94.7950234280157, -289.0461468255551, -49.90013834152253], [-0.09716906336330214, 0.03893678151246607, -0.9945059578356226, 0.518557686249865]])
# pillars: base centre (x, y) and radius, metres
PILLARS = [(0.3753, -0.0506, 0.0215), (0.3954, 0.0001, 0.0256), (0.3732, 0.1379, 0.0248)]

# ---- parameters (fitted or tuned on the dev videos; see NOTES.md) ----
ZB = -0.058      # board surface height in base frame
HP = -0.035         # pillar top height in base frame
K_TOT = 40.0      # band stretch stiffness (N/m, whole loop)
MU_BOARD = 0.5
MU_PILLAR = 0.4
MU_PAD = 1.0
GAP_MAX = 0.06  # jaw opening at full gripper opening
GAP_MIN = 0.004  # jaw opening when closed on the band (about two band half-widths)
T_PLATE = 0.004
LX_PLATE = 0.03
HZ_PLATE = 0.03
R_PAD = 0.006
PAD_SHAPE = 'plate'
N_SUB = 25       # substeps per frame (0.1 s)
ITERS = 10
STRETCH = 1.0  # band may stretch to this factor of its loop length (one-sided)
GRAV = 9.81
_AX = 'x'                 # jaw closing direction (base frame)
PAD_AXIS = {'y': np.array([0.0, 1.0, 0.0]), 'x': np.array([1.0, 0.0, 0.0])}[_AX]
LAT_AXIS = np.array([1.0, 0.0, 0.0])   # direction along which the jaws extend (base x)


def camera_centre():
    M = P[:, :3]
    return -np.linalg.solve(M, P[:, 3])


def pix_to_plane(uv, z0):
    """Back-project pixels onto the plane z = z0 (base frame)."""
    Minv = np.linalg.inv(P[:, :3])
    Cc = camera_centre()
    uv = np.atleast_2d(uv).astype(float)
    h = np.c_[uv, np.ones(len(uv))]
    d = h @ Minv.T
    lam = (z0 - Cc[2]) / d[:, 2]
    return Cc[None] + lam[:, None] * d


def project(X):
    Xh = np.c_[X, np.ones(len(X))]
    x = Xh @ P.T
    return x[:, :2] / x[:, 2:3]


def band_loop_px(mask):
    """Centreline of a ring-shaped band as an ordered loop of pixel points (ray midpoints)."""
    ys, xs = np.nonzero(mask)
    c = np.array([xs.mean(), ys.mean()])
    pts = []
    s = np.arange(0, 400, 0.5)
    if len(xs) < 20:
        return np.c_[xs, ys].astype(float), c
    for th in np.linspace(0, 2 * np.pi, 360, endpoint=False):
        d = np.array([np.cos(th), np.sin(th)])
        q = c[None] + s[:, None] * d[None]
        ui = np.round(q[:, 0]).astype(int); vi = np.round(q[:, 1]).astype(int)
        ok = (ui >= 0) & (ui < mask.shape[1]) & (vi >= 0) & (vi < mask.shape[0])
        on = np.zeros(len(s), bool)
        on[ok] = mask[vi[ok], ui[ok]]
        idx = np.nonzero(on)[0]
        if len(idx) == 0:
            continue
        i0 = idx[0]; i1 = i0
        while i1 + 1 < len(s) and on[i1 + 1]:
            i1 += 1
        sm = 0.5 * (s[i0] + s[i1])
        pts.append(c + sm * d)
    if len(pts) < 8:
        cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        big = max(cnts, key=cv2.contourArea)[:, 0, :].astype(float)
        return big[::max(1, len(big) // 240)], c
    return np.array(pts), c


def resample_closed(Pts, n, attr=None):
    Q = np.vstack([Pts, Pts[:1]])
    seg = np.linalg.norm(np.diff(Q, axis=0), axis=1)
    cum = np.r_[0, np.cumsum(seg)]
    L = cum[-1]
    s = np.linspace(0, L, n, endpoint=False)
    out = np.c_[np.interp(s, cum, Q[:, 0]), np.interp(s, cum, Q[:, 1])]
    if attr is None:
        return out, L
    a = np.r_[attr, attr[:1]]
    return out, L, np.interp(s, cum, a)


def gap_from_gripper(g):
    g = np.asarray(g, float)
    frac = np.clip((g - 1.3) / (28.8 - 1.3), 0, 1)
    return GAP_MIN + (GAP_MAX - GAP_MIN) * frac


def plate_contacts(Xs, Xold, hp0, hp1, gp0, gp1, ncorr, mu, cd, rb, pmag, plate_flag):
    """Two jaw plates (walls normal to PAD_AXIS) around the hand point. Particles inside a jaw's
    x-z extent stay on the side of the wall they were on at the start of the substep."""
    ax = PAD_AXIS / np.linalg.norm(PAD_AXIS)
    half = 0.5 * gp1
    ext = (np.abs((Xs - hp1[None]) @ LAT_AXIS) < LX_PLATE) & (Xs[:, 2] > hp1[2] - 0.012) & (Xs[:, 2] < hp1[2] + HZ_PLATE)
    if not ext.any():
        return
    s_now = (Xs - hp1[None]) @ ax
    s_old = (Xold - hp0[None]) @ ax
    for sigma in (-1.0, 1.0):
        sel = ext & (sigma * s_now >= half - rb) & (sigma * s_now <= half + T_PLATE + rb)
        if not sel.any():
            continue
        inside_before = sigma * s_old[sel] < half
        target = np.where(inside_before, half - rb, half + T_PLATE + rb)
        newS = sigma * target
        push = newS - s_now[sel]
        Xs[sel] += push[:, None] * ax[None]
        ncorr[sel] += push[:, None] * ax[None]
        pmag[sel] += np.abs(push)
        plate_flag[sel] = True
        mu[sel] = np.maximum(mu[sel], MU_PAD)
        wall_move = (hp1 - hp0) + sigma * 0.5 * (gp1 - gp0) * ax
        cd[sel] = wall_move[None]


def pad_centres(hp, gp):
    half = 0.5 * (2 * R_PAD + gp)
    ax = PAD_AXIS / np.linalg.norm(PAD_AXIS)
    return [hp + half * ax, hp - half * ax]


def simulate(X0, rest, hand, gap, rb):
    """X0: (N,3) initial particles; hand: (T,3) hand points per frame; gap: (T,). Returns (T,N,3)."""
    N = len(X0)
    T = len(hand)
    m_p = 3e-3 / N                      # total band mass 3 g
    invm = np.full(N, 1.0 / m_p)
    ei = np.arange(N); ej = (np.arange(N) + 1) % N
    alpha = 1.0 / (K_TOT * N)           # compliance per edge (edges in series)
    X = X0.copy()
    V = np.zeros_like(X)
    out = np.zeros((T, N, 3))
    out[0] = X
    h = 0.1 / N_SUB
    zmin = ZB + rb
    grav = np.array([0.0, 0.0, -GRAV])
    at = alpha / (h * h)
    wsum = invm[ei] + invm[ej]
    ax = PAD_AXIS / np.linalg.norm(PAD_AXIS)
    for k in range(T - 1):
        for s in range(N_SUB):
            a0 = s / N_SUB
            a1 = (s + 1) / N_SUB
            hp0 = hand[k] * (1 - a0) + hand[k + 1] * a0
            gp0 = gap[k] * (1 - a0) + gap[k + 1] * a0
            hp1 = hand[k] * (1 - a1) + hand[k + 1] * a1
            gp1 = gap[k] * (1 - a1) + gap[k + 1] * a1
            pads0 = pad_centres(hp0, gp0)
            pads1 = pad_centres(hp1, gp1)
            Xold = X.copy()
            V += grav * h
            Xs = X + h * V
            lam = np.zeros(N)
            ncorr_acc = np.zeros((N, 3))
            pmag_acc = np.zeros(N)
            flag_acc = np.zeros(N, bool)
            mu_acc = np.zeros(N)
            cd = np.zeros((N, 3))
            for it in range(ITERS):
                # stretch constraints (XPBD)
                d = Xs[ei] - Xs[ej]
                L = np.linalg.norm(d, axis=1) + 1e-12
                C = L - rest
                nvec = d / L[:, None]
                dlam = (-C - at * lam) / (wsum + at)
                dlam = np.where(C > 0, dlam, 0.0)   # one-sided: resist stretch only
                lam += dlam
                corr = dlam[:, None] * nvec
                np.add.at(Xs, ei, invm[ei][:, None] * corr)
                np.add.at(Xs, ej, -invm[ej][:, None] * corr)
                # contacts
                ncorr = np.zeros((N, 3))
                mu = np.zeros(N)
                pmag = np.zeros(N)
                plate_flag = np.zeros(N, bool)
                low = Xs[:, 2] < zmin
                if low.any():
                    push = zmin - Xs[low, 2]
                    Xs[low, 2] = zmin
                    ncorr[low, 2] += push
                    pmag[low] += push
                    mu[low] = np.maximum(mu[low], MU_BOARD)
                for (cx, cy, R) in PILLARS:
                    Rp = R + rb
                    dxy = Xs[:, :2] - np.array([cx, cy])
                    dd = np.linalg.norm(dxy, axis=1) + 1e-12
                    inside = (dd < Rp) & (Xs[:, 2] < HP + rb) & (Xs[:, 2] > ZB - 0.01)
                    if inside.any():
                        side = Rp - dd
                        top = HP + rb - Xs[:, 2]
                        use_top = inside & (top < side)
                        use_side = inside & ~use_top
                        if use_top.any():
                            Xs[use_top, 2] = HP + rb
                            ncorr[use_top, 2] += top[use_top]
                            pmag[use_top] += top[use_top]
                            mu[use_top] = np.maximum(mu[use_top], MU_PILLAR)
                        if use_side.any():
                            nrm = dxy[use_side] / dd[use_side, None]
                            Xs[use_side, :2] = np.array([cx, cy]) + nrm * Rp
                            ncorr[use_side, :2] += nrm * side[use_side, None]
                            pmag[use_side] += side[use_side]
                            mu[use_side] = np.maximum(mu[use_side], MU_PILLAR)
                if PAD_SHAPE == 'plate':
                    plate_contacts(Xs, Xold, hp0, hp1, gp0, gp1, ncorr, mu, cd, rb, pmag, plate_flag)
                else:
                    rr = R_PAD + rb
                    for i in range(2):
                        pc = pads1[i]
                        diff = Xs - pc[None]
                        dist = np.linalg.norm(diff, axis=1) + 1e-12
                        hit = dist < rr
                        if hit.any():
                            nrm = diff[hit] / dist[hit, None]
                            Xs[hit] = pc[None] + nrm * rr
                            ncorr[hit] += nrm * (rr - dist[hit])[:, None]
                            pmag[hit] += (rr - dist[hit])
                            mu[hit] = np.maximum(mu[hit], MU_PAD)
                            cd[hit] = (pads1[i] - pads0[i])[None]
                ncorr_acc += ncorr
                pmag_acc += pmag
                flag_acc |= plate_flag
                mu_acc = np.maximum(mu_acc, mu)
            # friction: tangential motion relative to the colliders, limited by the accumulated contact force
            # (magnitude of all pushes; plate contacts use the jaw normal, so opposing jaws still grip)
            nrm_vec = ncorr_acc.copy()
            nl = np.linalg.norm(nrm_vec, axis=1) + 1e-12
            nrm_dir = nrm_vec / nl[:, None]
            nrm_dir[flag_acc] = ax[None]
            touch = pmag_acc > 1e-12
            if touch.any():
                nh = nrm_dir[touch]
                dx = (Xs - Xold - cd)[touch]
                tang = dx - (dx * nh).sum(1)[:, None] * nh
                tl = np.linalg.norm(tang, axis=1) + 1e-12
                lim = mu_acc[touch] * pmag_acc[touch]
                Xs[touch] -= tang * np.where(tl <= lim, 1.0, lim / tl)[:, None]
            V = (Xs - Xold) / h
            X = Xs
        out[k + 1] = X
    return out


def load_inputs(inp):
    img = cv2.imread(os.path.join(inp, 'first.png'))
    mask = cv2.imread(os.path.join(inp, 'mask_band.png'), cv2.IMREAD_GRAYSCALE) > 127
    rob = np.load(os.path.join(inp, 'robot.npz'))
    return img, mask, rob['t'], rob['hand'], rob['gripper']


def build_band(mask):
    loop_px, c = band_loop_px(mask)
    area_px = mask.sum()
    W = pix_to_plane(loop_px, ZB)
    Lw = np.sum(np.linalg.norm(np.diff(np.vstack([W, W[:1]]), axis=0), axis=1))
    a = pix_to_plane(c, ZB)[0]; b = pix_to_plane(c + [1, 0], ZB)[0]; e = pix_to_plane(c + [0, 1], ZB)[0]
    det = abs((b - a)[0] * (e - a)[1] - (b - a)[1] * (e - a)[0])
    width = area_px * det / Lw
    return loop_px, W, Lw, width


def render_masks(Xs, half_px, proj_fn=None, shape=(480, 640)):
    """Band silhouette: union of thick segments between projected particles, with local half-width."""
    T = len(Xs)
    out = np.zeros((T, shape[0], shape[1]), bool)
    N = Xs.shape[1]
    for k in range(T):
        pts = (project(Xs[k]) if proj_fn is None else proj_fn(Xs[k])) * 16.0  # sub-pixel for cv2 (shift=4)
        pts = np.clip(np.nan_to_num(pts, nan=0.0, posinf=2e4, neginf=-2e4), -2e4, 2e4)
        canvas = np.zeros(shape, np.uint8)
        for i in range(N):
            j = (i + 1) % N
            th = int(np.clip(round(half_px[i] + half_px[j]), 1, 60))
            p1 = tuple(np.round(pts[i]).astype(int)); p2 = tuple(np.round(pts[j]).astype(int))
            cv2.line(canvas, p1, p2, 255, thickness=th, lineType=cv2.LINE_8, shift=4)
            cv2.circle(canvas, p1, max(1, int(round(half_px[i]))), 255, thickness=-1, lineType=cv2.LINE_8, shift=4)
        out[k] = canvas > 0
    return out


def look_at_projection(C, target, f=700.0, cx=320.0, cy=240.0):
    """Pinhole projection for a novel camera at C looking at target (base frame)."""
    fwd = target - C; fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0.0, 0.0, 1.0]); right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    def proj_fn(X):
        d = X - C[None]
        xc = d @ right; yc = -(d @ up); zc = d @ fwd
        zc = np.maximum(zc, 1e-3)
        return np.c_[f * xc / zc + cx, f * yc / zc + cy]
    return proj_fn


def draw_gripper(img, hp, gp, proj_fn, ax):
    """Purple jaw marks at the hand point (the arm itself is not rendered)."""
    half = 0.5 * gp
    c = proj_fn(np.array([hp]))[0]
    a = proj_fn(np.array([hp + half * ax]))[0]
    b = proj_fn(np.array([hp - half * ax]))[0]
    col = (200, 70, 150)
    cv2.circle(img, (int(c[0]), int(c[1])), 9, col, -1)
    cv2.circle(img, (int(a[0]), int(a[1])), 5, col, -1)
    cv2.circle(img, (int(b[0]), int(b[1])), 5, col, -1)


def write_video(path, frames, fps=10):
    import imageio_ffmpeg
    w = imageio_ffmpeg.write_frames(path, (frames[0].shape[1], frames[0].shape[0]), fps=fps,
                                    codec='libx264', pix_fmt_in='rgb24', pix_fmt_out='yuv420p',
                                    macro_block_size=1)
    w.send(None)
    for f in frames:
        w.send(np.ascontiguousarray(f).tobytes())
    w.close()


def render_videos(outdir, img, band, Xs, hand, gap, mask):
    ax = PAD_AXIS / np.linalg.norm(PAD_AXIS)
    # camera view: first frame with the band removed as background
    grow = cv2.dilate(mask.astype(np.uint8), np.ones((5, 5), np.uint8))
    bg = cv2.inpaint(img, grow * 255, 5, cv2.INPAINT_TELEA)
    cam_frames = []
    for k in range(len(Xs)):
        f = bg.copy()
        f[band[k]] = (235, 235, 235)
        draw_gripper(f, hand[k], gap[k], project, ax)
        cam_frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    write_video(os.path.join(outdir, 'camera.mp4'), cam_frames)
    # novel view: from the side and above, synthetic board and pillars
    C = np.array([0.02, -0.55, 0.42])
    tgt = np.array([0.30, 0.0, -0.02])
    pn = look_at_projection(C, tgt)
    nov_bg = np.zeros((480, 640, 3), np.uint8); nov_bg[:] = (150, 175, 185)
    board = np.array([[0.05, -0.28, ZB], [0.52, -0.28, ZB], [0.52, 0.26, ZB], [0.05, 0.26, ZB]])
    cv2.fillConvexPoly(nov_bg, np.round(pn(board)).astype(np.int32), (35, 35, 35))
    for (cx, cy, R) in PILLARS:
        base = pn(np.array([[cx, cy, ZB]]))[0]; top = pn(np.array([[cx, cy, HP]]))[0]
        rad = int(max(3, np.linalg.norm(pn(np.array([[cx + R, cy, ZB]]))[0] - base)))
        cv2.circle(nov_bg, (int(base[0]), int(base[1])), rad, (60, 170, 60), -1)
        cv2.circle(nov_bg, (int(top[0]), int(top[1])), rad, (80, 200, 80), -1)
    nov_frames = []
    for k in range(len(Xs)):
        f = nov_bg.copy()
        bn = render_masks(Xs[k:k + 1], half_px_global, proj_fn=pn)[0]
        f[bn] = (240, 240, 240)
        draw_gripper(f, hand[k], gap[k], pn, ax)
        nov_frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    write_video(os.path.join(outdir, 'novel.mp4'), nov_frames)


half_px_global = None


def main():
    global half_px_global
    inp, outdir = sys.argv[1], sys.argv[2]
    render = '--render' in sys.argv
    os.makedirs(outdir, exist_ok=True)
    img, mask, t, hand, grip = load_inputs(inp)
    if not mask.any():
        # no band visible: nothing to simulate
        np.savez_compressed(os.path.join(outdir, 'masks.npz'), band=np.zeros((len(t), 480, 640), bool))
        return
    loop_px, W, Lw, width = build_band(mask)
    dt = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    half_loop = np.array([dt[int(round(v)), int(round(u))] for u, v in loop_px], float)
    half_loop = np.maximum(half_loop, 1.0)
    rb = max(width / 2, 0.003)
    n_part = int(np.clip(Lw / 0.004, 40, 260))
    Xc, _, half_part = resample_closed(W, n_part, attr=half_loop)
    Xc = np.c_[Xc, np.full(n_part, ZB + rb)]
    rest = STRETCH * np.linalg.norm(Xc - np.roll(Xc, -1, axis=0), axis=1)
    gap = gap_from_gripper(grip)
    Xs = simulate(Xc, rest, hand, gap, rb)
    band = render_masks(Xs, half_part)
    np.savez_compressed(os.path.join(outdir, 'masks.npz'), band=band)
    if render:
        half_px_global = half_part
        render_videos(outdir, img, band, Xs, hand, gap, mask)


if __name__ == '__main__':
    main()
