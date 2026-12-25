"""Software renderer (ray casting of convex parts) for camera.mp4 and novel.mp4.
Only used with --render. The scene state comes from the simulation (block pose, finger gap)
and the recorded robot motion (gripper pose)."""
import numpy as np, cv2
import sim

WHITE = np.array([235, 235, 232.]); SILVER = np.array([175, 178, 182.]); BLACK = np.array([28, 28, 30.])
RED = np.array([245, 60, 35.]); TOPCOL = np.array([250, 135, 85.]); DARK = np.array([40, 40, 42.])
LIGHT = np.array([0.25, -0.55, 0.8]); LIGHT /= np.linalg.norm(LIGHT)


def ray_convex_face(C, D, N, c):
    nd = D @ N.T
    num = c - N @ C
    with np.errstate(divide='ignore', invalid='ignore'):
        s = num / nd
    sin = np.where(nd < 0, s, -np.inf)
    face = sin.argmax(-1)
    enter = np.take_along_axis(sin, face[..., None], -1)[..., 0]
    exit_ = np.where(nd > 0, s, np.inf).min(-1)
    hit = (enter <= exit_) & (exit_ > 0) & np.isfinite(enter)
    return np.where(hit, enter, np.inf), face


def cyl_planes(a, b, r, n=14):
    a = np.asarray(a, float); b = np.asarray(b, float)
    u = b - a; L = np.linalg.norm(u); u = u / max(L, 1e-9)
    e1 = np.cross(u, [0, 0, 1.]) if abs(u[2]) < 0.9 else np.cross(u, [1., 0, 0])
    e1 /= np.linalg.norm(e1); e2 = np.cross(u, e1)
    th = 2 * np.pi * np.arange(n) / n
    Ns = np.cos(th)[:, None] * e1 + np.sin(th)[:, None] * e2
    N = np.r_[Ns, [u, -u]]
    c = np.r_[Ns @ a + r, u @ b, -u @ a]
    return N, c


def scene_parts(pose, rob):
    """convex parts (N, c, colour) of block, gripper and a schematic arm"""
    (pos, Rb), (p, g, R, gap) = pose, rob
    parts = []
    Nb, cb = sim.prism_planes()
    N, c = sim.transform_planes(Nb, cb, Rb, pos); parts.append((N, c, RED))
    oh, Rh = sim.hand_pose(p, R)
    for name, lo, hi in sim.gripper_parts(gap):
        N, c = sim.box_planes(lo, hi)
        if name == 'body':
            ch = 0.16; r2 = np.sqrt(0.5)
            extra = []
            for sx in (-1, 1):
                for sz in (-1, 1):
                    x = hi[0] if sx > 0 else lo[0]; z = hi[2] if sz > 0 else lo[2]
                    nn = np.array([sx * r2, 0, sz * r2]); extra.append((nn, nn @ np.array([x - sx * ch, 0, z])))
                for sy in (-1, 1):
                    x = hi[0] if sx > 0 else lo[0]; y = hi[1] if sy > 0 else lo[1]
                    nn = np.array([sx * r2, sy * r2, 0]); extra.append((nn, nn @ np.array([x - sx * ch, y, 0])))
            N = np.r_[N, [e[0] for e in extra]]; c = np.r_[c, [e[1] for e in extra]]
        N, c = sim.transform_planes(N, c, Rh, oh)
        parts.append((N, c, WHITE if name == 'body' else BLACK))
    ax = np.array([sim.FING_X, 0.25, 0.0])
    w0 = oh + Rh @ (ax + [0, 0, sim.BODY['z'][1]]); w1 = oh + Rh @ (ax + [0, 0, sim.BODY['z'][1] + 0.6])
    parts.append((*cyl_planes(w0, w1, 0.39), SILVER))
    # schematic arm: base column, shoulder, upper arm, forearm (2-link IK in the vertical plane)
    base = np.array([-0.065, 0.2, sim.TABLE_Z]); sh = base + [0, 0, 2.67]
    W = w1 + [0, 0, 0.35]
    L1, L2 = 2.9, 3.6
    v = W - sh; dist = np.linalg.norm(v)
    dist_c = np.clip(dist, abs(L1 - L2) + 1e-3, L1 + L2 - 1e-3)
    hor = np.array([v[0], v[1], 0.]); hn = np.linalg.norm(hor)
    hor = hor / hn if hn > 1e-6 else np.array([1., 0, 0])
    vd = v / max(dist, 1e-9)
    perp = np.cross(np.cross(hor, [0, 0, 1.]), vd); perp /= max(np.linalg.norm(perp), 1e-9)
    if perp[2] < 0: perp = -perp
    a = (L1 ** 2 - L2 ** 2 + dist_c ** 2) / (2 * dist_c); hgt = np.sqrt(max(L1 ** 2 - a ** 2, 0))
    elbow = sh + vd * a + perp * hgt
    parts.append((*cyl_planes(base, sh + [0, 0, 0.3], 0.55), WHITE))
    parts.append((*cyl_planes(sh, elbow, 0.42), WHITE))
    parts.append((*cyl_planes(elbow, W, 0.38), WHITE))
    parts.append((*cyl_planes(W, w1 - [0, 0, 0.05], 0.37), WHITE))
    side = np.cross(hor, [0, 0, 1.])
    for j in (sh, elbow):
        parts.append((*cyl_planes(j - side * 0.5, j + side * 0.5, 0.47), SILVER))
    return parts


def render_parts(cam, parts, bg, ss=2, table_shadow=None):
    H, W = bg.shape[:2]
    o = (np.arange(ss) + 0.5) / ss - 0.5
    px = (np.arange(W)[:, None] + o[None]).ravel(); py = (np.arange(H)[:, None] + o[None]).ravel()
    PX, PY = np.meshgrid(px, py)
    D = cam.rays(PX, PY)
    best = np.full(PX.shape, np.inf); col = np.zeros(PX.shape + (3,))
    for N, c, colour in parts:
        s, f = ray_convex_face(cam.C, D, N, c)
        m = s < best
        if not m.any():
            continue
        n = N[f[m]]
        lam = 0.55 + 0.3 * np.clip(n @ LIGHT, 0, 1) + 0.2 * np.clip(-(n * D[m]).sum(-1) / np.linalg.norm(D[m], axis=-1), 0, 1)
        cc = np.where((n[:, 2] > 0.9)[:, None], TOPCOL[None], colour[None]) if colour is RED else colour[None]
        col[m] = np.clip(cc * lam[:, None], 0, 255)
        best[m] = s[m]
    hit = np.isfinite(best)
    big = cv2.resize(bg.astype(np.float32), (W * ss, H * ss), interpolation=cv2.INTER_LINEAR)
    if table_shadow is not None:
        big *= cv2.resize(table_shadow.astype(np.float32), (W * ss, H * ss))[..., None]
    out = np.where(hit[..., None], col, big)
    return out.reshape(H, ss, W, ss, 3).mean((1, 3)).clip(0, 255).astype(np.uint8)


def shadow_map(cam, parts, H, W):
    """soft dark blob on the table under each part (vertical projection), as a multiplier"""
    o = np.ones((H, W), np.float32)
    PX, PY = np.meshgrid(np.arange(W) + 0.0, np.arange(H) + 0.0)
    D = cam.rays(PX, PY)
    with np.errstate(divide='ignore', invalid='ignore'):
        s = (sim.TABLE_Z - cam.C[2]) / D[..., 2]
    P = cam.C + s[..., None] * D
    ok = (s > 0)
    for N, c, colour in parts[:6]:
        # point on table is shadowed if the vertical line above it hits the part
        Nz = N[:, 2]; base = P @ N[:, :2].T if False else (P[..., :2] @ N[:, :2].T)
        # constraint: Nxy.xy + Nz z <= c for some z >= table
        lo = np.full(P.shape[:2], sim.TABLE_Z); hi = np.full(P.shape[:2], sim.TABLE_Z + 30)
        for k in range(len(N)):
            r = c[k] - base[..., k]
            if Nz[k] > 1e-9: hi = np.minimum(hi, r / Nz[k])
            elif Nz[k] < -1e-9: lo = np.maximum(lo, r / Nz[k])
            else: hi = np.where(r < 0, -np.inf, hi)
        sh = ok & (hi >= lo)
        hgt = np.clip(lo - sim.TABLE_Z, 0, None)
        strength = 0.55 * np.exp(-hgt / 1.5)
        o = np.minimum(o, np.where(sh, 1 - strength, 1))
    return cv2.GaussianBlur(o, (0, 0), 2.0)


def remove_robot(first, mask, cam, pose0, rob0):
    """inpaint the robot and the block out of the first frame"""
    H, W = first.shape[:2]
    parts = scene_parts(pose0, rob0)
    PX, PY = np.meshgrid(np.arange(W) + 0.0, np.arange(H) + 0.0)
    D = cam.rays(PX, PY)
    rob = np.zeros((H, W), bool)
    for N, c, colour in parts[1:]:
        s, _ = ray_convex_face(cam.C, D, N, c); rob |= np.isfinite(s)
    hsv = cv2.cvtColor(first, cv2.COLOR_RGB2HSV)
    bright = (hsv[..., 2] > 120) & (hsv[..., 1] < 60)
    grow = cv2.dilate(rob.astype(np.uint8), np.ones((61, 61), np.uint8)) > 0
    n, lab = cv2.connectedComponents((bright & grow).astype(np.uint8))
    rm = rob.copy()
    for k in range(1, n):
        comp = lab == k
        if (comp & cv2.dilate(rob.astype(np.uint8), np.ones((45, 45), np.uint8)).astype(bool)).any():
            rm |= comp
    rm = cv2.dilate(rm.astype(np.uint8), np.ones((13, 13), np.uint8))
    # the block and its red reflection on the glossy table
    bm = (mask > 0).astype(np.uint8)
    if mask.any():
        ys, xs = np.nonzero(mask)
        h = hsv[..., 0].astype(int); red = ((h < 22) | (h > 160)) & (hsv[..., 1] > 50) & (hsv[..., 2] > 30)
        win = np.zeros((H, W), bool)
        win[max(ys.min() - 3, 0):min(ys.max() + 3 + 2 * (ys.max() - ys.min()), H), max(xs.min() - 8, 0):xs.max() + 9] = True
        bm |= (red & win).astype(np.uint8)
    bm = cv2.dilate(bm, np.ones((5, 5), np.uint8))
    allm = ((rm > 0) | (bm > 0)).astype(np.uint8)
    return cv2.inpaint(first, allm, 5, cv2.INPAINT_TELEA)


def novel_camera(cam):
    # look at the work area from the right side, lower and closer
    tgt = np.array([3.8, -1.5, 0.3]); eye = np.array([0.5, -6.5, 2.2])
    f = tgt - eye; f /= np.linalg.norm(f); r = np.cross(f, [0, 0, 1.]); r /= np.linalg.norm(r); d = np.cross(f, r)
    Rm = np.stack([r, d, f]); t = -Rm @ eye
    p = np.r_[cv2.Rodrigues(Rm)[0].ravel(), t, 260.0, 112.0, 112.0, 0.0]
    return sim.Camera(p, cam.W, cam.H)


TABLE_BACK_Y = 0.9   # table edge / curtain plane (where the table meets the curtain in the image)


def table_texture_view(cam_src, img_src, cam_dst):
    """background for the novel view: table plane and back curtain textured from the cleaned first frame"""
    H, W = cam_dst.H, cam_dst.W
    PX, PY = np.meshgrid(np.arange(W) + 0.0, np.arange(H) + 0.0)
    D = cam_dst.rays(PX, PY)
    C = cam_dst.C
    with np.errstate(divide='ignore', invalid='ignore'):
        st = (sim.TABLE_Z - C[2]) / D[..., 2]
        sw = (TABLE_BACK_Y - C[1]) / D[..., 1]
    Pt = C + st[..., None] * D; Pw = C + sw[..., None] * D
    vt = (st > 0) & (Pt[..., 1] <= TABLE_BACK_Y)
    vw = (sw > 0) & (Pw[..., 2] >= sim.TABLE_Z)
    use_w = vw & (~vt | (sw < st))
    P = np.where(use_w[..., None], Pw, Pt)
    q, z = cam_src.proj(P.reshape(-1, 3))
    q = q.reshape(H, W, 2).astype(np.float32)
    samp = cv2.remap(img_src, q[..., 0], q[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    inside = (q[..., 0] >= 0) & (q[..., 0] < cam_src.W - 1) & (q[..., 1] >= 0) & (q[..., 1] < cam_src.H - 1) & (z.reshape(H, W) > 0)
    tablecol = np.median(img_src[int(cam_src.H * 0.8):], axis=(0, 1)).astype(np.float32)
    wallcol = np.median(img_src[:int(cam_src.H * 0.3)], axis=(0, 1)).astype(np.float32)
    fb = np.where(use_w[..., None], wallcol, tablecol)
    out = np.where(inside[..., None], samp, fb)
    # soften the border of the observed region
    k = cv2.GaussianBlur(inside.astype(np.float32), (0, 0), 3)[..., None]
    out = k * out + (1 - k) * fb
    out = np.where((vt | vw)[..., None], out, np.array([22, 22, 24.]))
    return out.clip(0, 255).astype(np.uint8)


def write_mp4(path, frames, fps=5):
    import imageio_ffmpeg
    H, W = frames[0].shape[:2]
    w = imageio_ffmpeg.write_frames(path, (W, H), fps=fps, codec='libx264', pix_fmt_out='yuv420p',
                                    macro_block_size=1, quality=8, ffmpeg_log_level='error')
    w.send(None)
    for f in frames:
        w.send(np.ascontiguousarray(f))
    w.close()


def render_all(OUT, first, mask, cam, poses, robot, t):
    bg = remove_robot(first, mask, cam, poses[0], robot[0])
    ncam = novel_camera(cam)
    nbg = table_texture_view(cam, bg, ncam)
    fr_c, fr_n = [], []
    for pose, rob in zip(poses, robot):
        parts = scene_parts(pose, rob)
        fr_c.append(render_parts(cam, parts, bg, table_shadow=shadow_map(cam, parts, cam.H, cam.W)))
        fr_n.append(render_parts(ncam, parts, nbg, table_shadow=shadow_map(ncam, parts, ncam.H, ncam.W)))
    import os
    write_mp4(os.path.join(OUT, 'camera.mp4'), fr_c)
    write_mp4(os.path.join(OUT, 'novel.mp4'), fr_n)
