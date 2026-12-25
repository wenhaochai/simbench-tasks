"""Rendering of the simulated scene: camera.mp4 (recorded viewpoint, composited on the first frame)
and novel.mp4 (a different viewpoint, fully synthetic)."""
import os
import numpy as np
import cv2

PEA_COL = np.array([95, 175, 225], float)  # BGR, replaced by the mean pea colour of the first frame


def _write_video(path, frames, fps=10):
    try:
        import imageio_ffmpeg
        h, w = frames[0].shape[:2]
        gen = imageio_ffmpeg.write_frames(path, (w, h), fps=fps, codec='libx264', pix_fmt_out='yuv420p', quality=7, macro_block_size=8)
        gen.send(None)
        for f in frames:
            gen.send(np.ascontiguousarray(f[:, :, ::-1]))
        gen.close()
    except Exception as e:  # fallback
        print('imageio-ffmpeg failed (%s), using OpenCV' % e)
        h, w = frames[0].shape[:2]
        vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
        for f in frames:
            vw.write(f)
        vw.release()


def _box_tris(a, b, c, R=None, p=None):
    """cuboid from centre a? -> here: oriented box: centre c, half sizes h, rotation R"""
    raise NotImplementedError


def cuboid(center, half, R):
    s = np.array([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1], [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]], float)
    V = center + (s * half) @ R.T
    F = [(0, 1, 2), (0, 2, 3), (4, 6, 5), (4, 7, 6), (0, 4, 5), (0, 5, 1), (1, 5, 6), (1, 6, 2), (2, 6, 7), (2, 7, 3), (3, 7, 4), (3, 4, 0)]
    return np.array([[V[i], V[j], V[k]] for i, j, k in F])


def cylinder(a, b, rad, n=10):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    d = b - a
    L = np.linalg.norm(d)
    if L < 1e-6:
        return np.zeros((0, 3, 3))
    d /= L
    u = np.cross(d, [0, 0, 1.0])
    if np.linalg.norm(u) < 1e-3:
        u = np.cross(d, [0, 1.0, 0])
    u /= np.linalg.norm(u)
    v = np.cross(d, u)
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ring = np.cos(ang)[:, None] * u + np.sin(ang)[:, None] * v
    T = []
    for i in range(n):
        j = (i + 1) % n
        p0, p1 = a + rad * ring[i], a + rad * ring[j]
        q0, q1 = b + rad * ring[i], b + rad * ring[j]
        T += [[p0, p1, q1], [p0, q1, q0], [a, p1, p0], [b, q0, q1]]
    return np.array(T)


def robot_tris(Rh, ph, jp, SC):
    """simple robot model: links as cylinders between joint points, gripper block, scoop handle"""
    T = []
    pts = [np.array([0, 0, -0.03])] + [jp[i] for i in range(6)] + [ph]
    radii = [0.035, 0.03, 0.026, 0.022, 0.02, 0.018, 0.016]
    for i in range(len(pts) - 1):
        T.append(cylinder(pts[i], pts[i + 1], radii[min(i, len(radii) - 1)]))
    # gripper body around the hand / G point
    G = ph + Rh @ SC['G']
    T.append(cuboid((ph + G) / 2, np.array([0.022, 0.028, 0.022]), Rh))
    # handle from G to the scoop edge between B and L
    B = ph + Rh @ SC['B']
    T.append(cylinder(G, B, 0.008, 6))
    return np.concatenate([t for t in T if len(t)])


def shade_tris(tris, base, light):
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    lam = np.abs(n @ light)
    return np.clip(base[None] * (0.35 + 0.75 * lam[:, None]), 0, 255)


def render_scene(cam, H, W, static, static_col, robot, robot_col, X, rad, pea_col, bg=None, occl_only=None, raster_tris=None, raster_discs=None, light=None):
    if light is None:
        light = np.array([0.3, 0.2, 0.93])
        light /= np.linalg.norm(light)
    zbuf = np.full((H, W), np.inf, np.float32)
    idb = np.full((H, W), -1, np.int32)
    allt = []
    cols = []
    if occl_only is not None and len(occl_only):
        allt.append(occl_only)
        cols.append(np.full((len(occl_only), 3), -1.0))
    if static is not None and len(static):
        allt.append(static)
        cols.append(static_col)
    if robot is not None and len(robot):
        allt.append(robot)
        cols.append(robot_col)
    tris = np.concatenate(allt) if allt else np.zeros((0, 3, 3))
    colt = np.concatenate(cols) if cols else np.zeros((0, 3))
    raster_tris(cam, tris, zbuf, idb, 0)
    nt = len(tris)
    uv, pr = raster_discs(cam, X, rad, zbuf, idb, id0=nt, grow=1.1)
    img = bg.copy().astype(float) if bg is not None else np.zeros((H, W, 3))
    m = (idb >= 0) & (idb < nt)
    if m.any():
        c = colt[idb[m]]
        keep = c[:, 0] >= 0
        mm = np.zeros_like(m)
        mm[m] = keep
        img[mm] = c[keep]
    mp = idb >= nt
    if mp.any():
        ys, xs = np.nonzero(mp)
        pid = idb[mp] - nt
        dx = (xs + 0.5 - uv[pid, 0]) / np.maximum(pr[pid], 1e-6)
        dy = (ys + 0.5 - uv[pid, 1]) / np.maximum(pr[pid], 1e-6)
        nz = np.sqrt(np.clip(1 - dx * dx - dy * dy, 0, 1))
        lam = np.clip(0.72 + 0.35 * (nz * 0.8 - dx * 0.25 - dy * 0.35), 0.45, 1.15)
        var = 0.9 + 0.2 * (((pid.astype(np.int64) * 2654435761) % 1000) / 1000.0)
        img[ys, xs] = np.clip(pea_col[pid] * (lam * var)[:, None], 0, 255)
    return np.clip(img, 0, 255).astype(np.uint8)


def render_all(OUT, ctx, P, CAM, fk_all, SC, build_static, raster_tris, raster_discs):
    first = ctx['first']
    region = ctx['region']
    mpeas = ctx['mpeas']
    J = ctx['J']
    states = ctx['states']
    rad = ctx['rad']
    tray_pose = ctx['tray_pose']
    H, W = first.shape[:2]
    Rh, ph, jp = fk_all(J)
    # pea colour from the first frame (lit peas: upper part of the brightness distribution)
    pc = first[mpeas].reshape(-1, 3).astype(float)
    if len(pc) > 50:
        br = pc.mean(1)
        col = np.median(pc[br >= np.percentile(br, 75)], 0)
    else:
        col = PEA_COL
    rng = np.random.default_rng(0)
    pea_col = np.clip(col[None] * rng.uniform(0.85, 1.1, (len(rad), 1)), 0, 255)
    stris, sth, smu, skind = build_static(tray_pose)
    # ---------- background for the recorded view: first frame with the robot and the peas removed
    scoopL = np.array([SC['L'], SC['B'], SC['C'], SC['D']])
    rob0 = robot_tris(Rh[0], ph[0], jp[0], SC)
    sc0 = ph[0] + scoopL @ Rh[0].T
    sc0t = np.array([[sc0[0], sc0[1], sc0[2]], [sc0[0], sc0[2], sc0[3]], [sc0[0], sc0[3], sc0[1]], [sc0[1], sc0[2], sc0[3]]])
    zb = np.full((H, W), np.inf, np.float32)
    raster_tris(CAM, np.concatenate([rob0, sc0t]), zb)
    rm = np.isfinite(zb)
    rm = cv2.dilate(rm.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    # dark scoop pixels near the projected robot (calibration is not perfect)
    f = first.astype(int)
    dark = (f.max(-1) - f.min(-1) < 30) & (f.mean(-1) < 110)
    near = cv2.dilate(rm.astype(np.uint8), np.ones((31, 31), np.uint8)).astype(bool)
    rm |= dark & near & (np.arange(H)[:, None] < 200)
    # box interior = region component containing the projected box centre
    ncomp, lab = cv2.connectedComponents(region.astype(np.uint8))
    bc = np.r_[np.mean(P['box_rim'], 0), P['box_zfloor']]
    buv, _ = CAM.project(bc[None])
    bu, bv = int(np.clip(buv[0, 0], 0, W - 1)), int(np.clip(buv[0, 1], 0, H - 1))
    boxreg = (lab == lab[bv, bu]) & region if lab[bv, bu] > 0 else np.zeros_like(region)
    peam = cv2.dilate((mpeas & ~boxreg).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    bg = cv2.inpaint(first.copy(), (rm | peam).astype(np.uint8), 7, cv2.INPAINT_TELEA)
    # box interior: deep pea bed in shadow (gaps between rendered peas show darker peas below)
    tex = cv2.GaussianBlur(rng.uniform(0.6, 1.0, (H, W)).astype(np.float32), (0, 0), 1.2)
    bg[boxreg] = np.clip(col[None] * 0.5 * tex[boxreg][:, None], 0, 255).astype(np.uint8)
    # ---------- recorded view
    occl = stris[skind > 0]
    frames = []
    scoop_col = np.array([70, 75, 70.])
    for k, X in enumerate(states):
        sc = ph[k] + scoopL @ Rh[k].T
        sct = np.array([[sc[0], sc[1], sc[2]], [sc[0], sc[2], sc[3]], [sc[0], sc[3], sc[1]]])
        rob = robot_tris(Rh[k], ph[k], jp[k], SC)
        robot = np.concatenate([sct, rob])
        rcol = np.concatenate([shade_tris(sct, scoop_col, np.array([0.3, 0.2, 0.93])), shade_tris(rob, np.array([45, 45, 48.]), np.array([0.3, 0.2, 0.93]))])
        img = render_scene(CAM, H, W, None, None, robot, rcol, X.astype(float), rad, pea_col, bg=bg, occl_only=occl,
                           raster_tris=raster_tris, raster_discs=raster_discs)
        frames.append(img)
    _write_video(os.path.join(OUT, 'camera.mp4'), frames)
    dbg = os.environ.get('SIM_DUMP')
    if dbg:
        for k in range(0, len(frames), int(os.environ.get('SIM_DUMP_STEP', '10'))):
            cv2.imwrite(os.path.join(dbg, 'cam_%03d.png' % k), frames[k])
    # ---------- novel view: from the side of the tray, looking across the scene
    cx = [0.50, 0.50, 0.30, 0.31, 0.05, 0.0, 0.0, 470.0, 0.0, 0.0]
    cam2 = CAM.__class__(cx)
    table = []
    zt = P['z_table']
    for x0 in np.arange(-0.1, 0.9, 0.1):
        for y0 in np.arange(-0.4, 0.8, 0.1):
            table += [[(x0, y0, zt), (x0 + 0.1, y0, zt), (x0 + 0.1, y0 + 0.1, zt)], [(x0, y0, zt), (x0 + 0.1, y0 + 0.1, zt), (x0, y0 + 0.1, zt)]]
    table = np.array(table)
    box_t = stris[skind == 1]
    # outer shell of the box (walls have a thickness; keeps peas touching a wall from showing through it)
    rim = np.array(P['box_rim'], float)
    cen = rim.mean(0)
    out = cen + (rim - cen) * (1 + 0.012 / np.linalg.norm(rim - cen, axis=1, keepdims=True))
    zr, zb = P['box_zrim'], P['z_table']
    shell = []
    for i in range(4):
        j = (i + 1) % 4
        a, b = np.r_[out[i], zb], np.r_[out[j], zb]
        c, d = np.r_[out[j], zr], np.r_[out[i], zr]
        shell += [[a, b, c], [a, c, d]]
        ia, ib = np.r_[rim[i], zr], np.r_[rim[j], zr]
        shell += [[d, c, ib], [d, ib, ia]]
    box_t = np.concatenate([box_t, np.array(shell)])
    tray_t = stris[skind == 2]
    # outer box faces (slightly larger) for a solid look
    static = np.concatenate([table, box_t, tray_t])
    light = np.array([0.4, 0.5, 0.75])
    light /= np.linalg.norm(light)
    scol = np.concatenate([shade_tris(table, np.array([150, 185, 215.]), light),
                           shade_tris(box_t, np.array([225, 228, 228.]), light),
                           shade_tris(tray_t, np.array([40, 40, 200.]), light)])
    frames = []
    for k, X in enumerate(states):
        sc = ph[k] + scoopL @ Rh[k].T
        sct = np.array([[sc[0], sc[1], sc[2]], [sc[0], sc[2], sc[3]], [sc[0], sc[3], sc[1]]])
        rob = robot_tris(Rh[k], ph[k], jp[k], SC)
        robot = np.concatenate([sct, rob])
        rcol = np.concatenate([shade_tris(sct, scoop_col, light), shade_tris(rob, np.array([90, 90, 90.]), light)])
        img = render_scene(cam2, H, W, static, scol, robot, rcol, X.astype(float), rad, pea_col, bg=np.full((H, W, 3), 40, np.uint8),
                           raster_tris=raster_tris, raster_discs=raster_discs, light=light)
        cv2.putText(img, 't = %.1f s' % ctx['T'][k], (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        frames.append(img)
    _write_video(os.path.join(OUT, 'novel.mp4'), frames)
    if dbg:
        for k in range(0, len(frames), int(os.environ.get('SIM_DUMP_STEP', '10'))):
            cv2.imwrite(os.path.join(dbg, 'nov_%03d.png' % k), frames[k])
