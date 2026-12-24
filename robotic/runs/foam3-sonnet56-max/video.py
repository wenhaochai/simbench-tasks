"""camera.mp4 (the recorded viewpoint) and novel.mp4 (a low viewpoint from the
front), drawn from the simulated state.

For the camera view the static background is made from first.png alone: the
arms, the piece and their shadows are cut out of it and filled in from the rest
of the same image.  Nothing from any video is stored or used."""
import numpy as np
import cv2
import imageio_ffmpeg
from model import (CAM, LEDS, HAND0, project, backproject, box_verts, hull_faces, base_matrix, link_poses,
                   foam_cuboids)
from render import Buf, prepare, draw
from observe import robot_world, Foam

SS = 2                                    # supersampling
LIGHT = np.array([0.65, 0.05, 1.0]) / np.linalg.norm([0.65, 0.05, 1.0])
# colours are BGR
FOAM_COL, FOAM_AMB, FOAM_DIF = (255, 253, 247), (0.68, 0.62, 0.52), (0.42, 0.47, 0.55)
ROBOT_AMB, ROBOT_DIF = 0.55, 0.9
CURTAIN = (17, 12, 2)
FLOOR = (246, 238, 140)


def scale_factor(z_table):
    """rail and table positions were measured for a table at -3 cm"""
    return (CAM['C'][2] - z_table) / (CAM['C'][2] + 0.03)


def table_rect(z_table):
    s = scale_factor(z_table)
    return -0.582 * s, 0.600 * s, -0.028 * s, 0.718 * s       # x0 x1 y0 y1


def table_mask(z_table, cam=CAM, shape=(480, 640)):
    x0, x1, y0, y1 = table_rect(z_table)
    edge = [np.linspace(a, b, 20) for a, b in (((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)),
                                                ((x1, y1), (x0, y1)), ((x0, y1), (x0, y0)))]
    P = np.concatenate(edge)
    uv, _ = project(np.c_[P, np.full(len(P), z_table)], cam)
    m = np.zeros(shape, np.uint8)
    cv2.fillPoly(m, [np.round(uv * 16).astype(np.int32)], 1, 8, 4)
    return m > 0


def shadow_mask(parts, z_table, cam=CAM, shape=(480, 640)):
    """parts: list of world vertex arrays -> soft-shadow coverage"""
    m = np.zeros(shape, np.uint8)
    for V in parts:
        h = np.maximum(V[:, 2] - z_table, 0)
        S = V - (h / LIGHT[2])[:, None] * LIGHT
        S[:, 2] = z_table
        uv, z = project(S, cam)
        if z.min() < 0.05:
            continue
        hull = cv2.convexHull(np.round(uv * 16).astype(np.int32))
        cv2.fillConvexPoly(m, hull, 255, 8, 4)
    return m


PPM = 800                                 # texture pixels per metre on the table


def table_grid(z_table):
    x0, x1, y0, y1 = table_rect(z_table)
    nx, ny = int((x1 - x0) * PPM), int((y1 - y0) * PPM)
    X, Y = np.meshgrid(x0 + (np.arange(nx) + 0.5) / PPM, y1 - (np.arange(ny) + 0.5) / PPM)
    uv, _ = project(np.stack([X, Y, np.full_like(X, z_table)], -1))
    return X, Y, uv.astype(np.float32)


def rail_region(x, y, margin=0.0):
    """is this table point under the frame? (table at -3 cm coordinates)"""
    return (((x > -0.515 - margin) & (x < -0.392 + margin)) | ((x > 0.382 - margin) & (x < 0.512 + margin))
            | (y > 0.650 - margin) | (y < -0.012 + margin))


def wood_texture(first, holes, z_table):
    """top view of the bare table made from the first frame.  Covered wood is
    filled with patches of visible wood shifted across and along the planks
    (which run along x), lit like the surroundings; where no patch reaches, it
    gets the colour of its own plank row."""
    X, Y, uv = table_grid(z_table)
    tex = cv2.remap(first, uv[..., 0], uv[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    hole = cv2.remap(holes.astype(np.uint8) * 255, uv[..., 0], uv[..., 1], cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=255) > 20
    s = scale_factor(z_table)
    x, y = X / s, Y / s
    rails = rail_region(x, y)
    loose = (tex.max(2) < 85) & ~rails                  # cables and other dark left-overs
    hole = hole | (cv2.dilate(loose.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0)
    covered = cv2.dilate((hole | rails).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    b, r = tex[..., 0].astype(int), tex[..., 2].astype(int)
    clean = ~covered & (r - b > 12) & (r > 110) & (tex.min(2) < 205)
    t = tex.astype(np.float32)

    ny = tex.shape[0]
    row = np.full((ny, 3), np.nan, np.float32)
    for i in range(ny):
        if clean[i].sum() > 40:
            row[i] = np.median(t[i][clean[i]], 0)
    good = np.isfinite(row[:, 0])
    if not good.any():
        return cv2.inpaint(tex, hole.astype(np.uint8) * 255, 5, cv2.INPAINT_TELEA)
    for c in range(3):
        row[:, c] = np.interp(np.arange(ny), np.nonzero(good)[0], row[good, c])
    base = np.repeat(row[:, None], tex.shape[1], 1)

    # smooth lighting field, carried across the covered parts
    lit = ~covered & (r > 90)
    ratio = (t.mean(2) / np.maximum(base.mean(2), 1)) * lit
    small = (tex.shape[1] // 4, ny // 4)
    a = cv2.resize(ratio.astype(np.float32), small, interpolation=cv2.INTER_AREA)
    b = cv2.resize(lit.astype(np.float32), small, interpolation=cv2.INTER_AREA)
    num, den = cv2.GaussianBlur(a, (0, 0), 9), cv2.GaussianBlur(b, (0, 0), 9)
    # far from any visible wood the estimate comes from a much wider window
    wide = cv2.GaussianBlur(a, (0, 0), 45) / np.maximum(cv2.GaussianBlur(b, (0, 0), 45), 1e-6)
    light = cv2.resize((num + 0.04 * wide) / (den + 0.04), (tex.shape[1], ny), interpolation=cv2.INTER_LINEAR)
    light = np.clip(light, 0.85, 1.35)[..., None]

    # whole pieces of visible wood, moved across (and along) the planks and relit
    albedo = np.clip(t / light, base * 0.8, base * 1.15).astype(np.float32)
    core = cv2.erode(clean.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(np.float32)
    soft = cv2.GaussianBlur(core, (0, 0), 6) * clean          # weight of a source pixel
    acc = np.zeros(covered.shape, np.float32)
    mix = np.zeros_like(t)
    for dx, dy in [(dx, dy) for dy in (0, -130, 80, -210, 160, 230, -290, 300, 370) for dx in (90, -90, 0, 240, -240)]:
        M = np.float32([[1, 0, -dx], [0, 1, -dy]])            # destination (u, v) <- (u + dx, v + dy)
        size = (tex.shape[1], ny)
        a = cv2.warpAffine(soft, M, size, flags=cv2.INTER_NEAREST) * (1 - acc) * covered
        if a.max() <= 0:
            continue
        mix += cv2.warpAffine(albedo, M, size, flags=cv2.INTER_NEAREST) * a[..., None]
        acc += a
    fill = (mix + base * (1 - acc)[..., None]) * light
    # bring the colour to that of the real wood along the edge of each hole
    ok = (~covered & (r > 90)).astype(np.float32)[..., None]
    ratio = np.clip(t / np.maximum(fill, 1), 0.7, 1.4).astype(np.float32) * ok
    corr = np.ones_like(ratio)
    for sigma in (48, 18, 7, 3):                              # far to near
        num, den = cv2.GaussianBlur(ratio, (0, 0), sigma), cv2.GaussianBlur(ok, (0, 0), sigma)[..., None]
        conf = np.clip(den / 0.2, 0, 1)
        corr = corr * (1 - conf) + num / np.maximum(den, 1e-6) * conf
    fill = np.clip(fill * corr, 0, 255)
    # feathered seam
    w = cv2.GaussianBlur(covered.astype(np.float32), (0, 0), 3)
    w = np.maximum(w, hole.astype(np.float32) * 1.0)
    w = np.where(covered, np.maximum(w, 0.999), w)[..., None]
    return np.clip(t * (1 - w) + fill * w, 0, 255).astype(np.uint8)


def clean_plate(first, mask, robot, foam, start_R, start_p, z_table):
    """the first frame without the arms, the piece and their shadows"""
    arms = robot_world(robot, 0)
    rparts = [a[0] for a in arms]
    rm = np.zeros((480, 640), np.uint8)
    for V, _g, _c, _s, link in arms:
        uv, _ = project(V)
        m = np.zeros_like(rm)
        cv2.fillConvexPoly(m, cv2.convexHull(np.round(uv * 16).astype(np.int32)), 1, 8, 4)
        r = 17 if link >= 5 else 9               # cables hang around the wrists
        rm |= cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (r, r)))
    fm = cv2.dilate(((mask > 0) | foam.silhouette(start_R, start_p)).astype(np.uint8),
                    cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))
    sh = shadow_mask([V @ start_R.T + start_p for V, _ in foam.parts] + rparts, z_table)
    sh = cv2.dilate((sh > 0).astype(np.uint8), np.ones((9, 9), np.uint8))
    tm = table_mask(z_table)
    # cables and other dark parts near the arms that the simple shapes miss
    near = cv2.dilate(rm, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (65, 65))) > 0
    vs, us = np.nonzero(near & tm & (first.max(2) < 90))
    Q = backproject(np.c_[us, vs], z_table) / scale_factor(z_table)
    off = ~rail_region(Q[:, 0], Q[:, 1], 0.006)
    cables = np.zeros((480, 640), np.uint8)
    cables[vs[off], us[off]] = 1
    cables = cv2.dilate(cables, np.ones((5, 5), np.uint8)) > 0
    holes = (rm > 0) | (fm > 0) | ((sh > 0) & tm) | cables

    tex = wood_texture(first, holes, z_table)
    out = first.copy()
    # off the table (curtain, floor) a plain fill is enough
    rest = (holes & ~tm).astype(np.uint8) * 255
    out = cv2.inpaint(out, rest, 4, cv2.INPAINT_TELEA)
    # on the table: wood from the texture, then the frame where it was covered
    vs, us = np.nonzero(holes & tm)
    P = backproject(np.c_[us, vs], z_table)
    x0, _x1, _y0, y1 = table_rect(z_table)
    mu = ((P[:, 0] - x0) * PPM - 0.5).astype(np.float32)
    mv = ((y1 - P[:, 1]) * PPM - 0.5).astype(np.float32)
    n = len(vs)
    pad = (-n) % 1000
    mu2 = np.pad(mu, (0, pad)).reshape(-1, 1000)
    mv2 = np.pad(mv, (0, pad)).reshape(-1, 1000)
    pix = cv2.remap(tex, mu2, mv2, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).reshape(-1, 3)[:n]
    out[vs, us] = pix
    rails = Buf().enable_color(out)
    for V, col in static_parts(z_table):
        draw(rails, V, prepare(V, hull_faces(V)), CAM, col, LIGHT, ROBOT_AMB, ROBOT_DIF)
    use = holes & (rails.inv > 0)
    out[use] = rails.col[use]
    return out, tex


def scaled_cam(cam, k):
    c = dict(cam)
    c['f'] = cam['f'] * k
    c['cx'] = cam['cx'] * k + (k - 1) / 2
    c['cy'] = cam['cy'] * k + (k - 1) / 2
    return c


def look_at(eye, target, f):
    eye, target = np.array(eye, float), np.array(target, float)
    fw = target - eye
    fw /= np.linalg.norm(fw)
    right = np.cross(fw, [0, 0, 1])
    right /= np.linalg.norm(right)
    down = np.cross(fw, right)
    return dict(f=f, cx=319.5, cy=239.5, k1=0.0, R=np.array([right, down, fw]), C=eye)


def static_parts(z_table, contact=None):
    """frame, posts and base plates for the free viewpoint"""
    s = scale_factor(z_table)
    out = []
    black, alu = (34, 30, 12), (62, 58, 40)

    def box(x0, x1, y0, y1, z0, z1, col):
        out.append((box_verts((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2,
                              (x1 - x0) / 2, (y1 - y0) / 2, (z1 - z0) / 2), col))

    z0 = z_table
    for a, b in ((-0.488, -0.466), (-0.432, -0.410), (0.398, 0.420), (0.458, 0.480)):
        box(a * s, b * s, -0.03 * s, 0.69 * s, z0, z0 + 0.022, black)
    for yr in (0.684, -0.045):
        box(-0.49 * s, 0.49 * s, (yr - 0.012) * s, (yr + 0.012) * s, z0, z0 + 0.024, black)
    for px in (-0.43, -0.20, 0.17, 0.41):
        box((px - 0.008) * s, (px + 0.008) * s, 0.674 * s, 0.694 * s, z0, z0 + 0.075, black)
    for side in ('left', 'right'):
        R, pos = base_matrix(side, contact)
        V = box_verts(0, 0, z_table / 2 - 0.002, 0.06, 0.06, -z_table / 2) @ R.T + pos
        out.append((V, alu))
    return out


def novel_background(tex, z_table, cam, size, contact=None):
    """floor, table top (texture from the first frame) and the fixed hardware"""
    H, W = size
    bg = np.zeros((H, W, 3), np.uint8)
    bg[:] = CURTAIN
    buf = Buf(H, W).enable_color(bg)
    x0, x1, y0, y1 = table_rect(z_table)
    floor = box_verts(0.0, (y0 + y1) / 2 + 0.05, z_table - 0.62, 0.95, 0.62, 0.005)
    draw(buf, floor, prepare(floor, hull_faces(floor)), cam, FLOOR, LIGHT, 0.75)
    for lx in (x0 + 0.04, x1 - 0.04):
        for ly in (y0 + 0.04, y1 - 0.04):
            leg = box_verts(lx, ly, z_table - 0.33, 0.02, 0.02, 0.29)
            draw(buf, leg, prepare(leg, hull_faces(leg)), cam, (40, 36, 30), LIGHT)
    slab = box_verts((x0 + x1) / 2, (y0 + y1) / 2, z_table - 0.0215, (x1 - x0) / 2, (y1 - y0) / 2, 0.0205)
    draw(buf, slab, prepare(slab, hull_faces(slab)), cam, (110, 140, 175), LIGHT)
    # homography texture pixel -> picture
    corners = np.float32([[0, 0], [tex.shape[1], 0], [tex.shape[1], tex.shape[0]], [0, tex.shape[0]]])
    world = np.c_[x0 + corners[:, 0] / PPM, y1 - corners[:, 1] / PPM, np.full(4, z_table)]
    uv, _ = project(world, cam)
    Hm = cv2.getPerspectiveTransform(corners, uv.astype(np.float32))
    warped = cv2.warpPerspective(tex, Hm, (W, H), flags=cv2.INTER_LINEAR)
    m = cv2.warpPerspective(np.full(tex.shape[:2], 255, np.uint8), Hm, (W, H), flags=cv2.INTER_NEAREST) > 0
    buf.col[m] = warped[m]
    fixed = Buf(H, W).enable_color(buf.col)
    for V, col in static_parts(z_table, contact):
        draw(fixed, V, prepare(V, hull_faces(V)), cam, col, LIGHT, ROBOT_AMB, ROBOT_DIF)
    return fixed, m


def led_points(robot, k):
    Rl, tl = link_poses(robot['joints_right'][k])[6]
    Ry, pos = base_matrix('right')
    return ((HAND0 + LEDS) @ Rl.T + tl) @ Ry.T + pos


def frame(cam, size, background, depth0, floor_mask, robot_parts, quads, R, p, z_table, leds=None):
    foam_world = [Q @ R.T + p for Q in quads] if np.isfinite(R).all() and np.isfinite(p).all() else []
    sh = shadow_mask(foam_world + [r[0] for r in robot_parts], z_table, cam, size)
    sh = cv2.GaussianBlur(sh, (0, 0), 2.5 * SS)
    img = background.copy()
    k = (sh.astype(np.float32) / 255.0 * floor_mask)[..., None]
    img = (img * (1 - k * np.array([0.42, 0.38, 0.36], np.float32))).astype(np.uint8)
    buf = Buf(*size)
    buf.col = img
    if depth0 is not None:
        buf.inv = depth0.copy()
    for V, groups, col, _side, _link in robot_parts:
        draw(buf, V, groups, cam, col, LIGHT, ROBOT_AMB, ROBOT_DIF)
    face = [np.array([[0, 1, 2, 3]])]
    for Q in foam_world:
        draw(buf, Q, face, cam, FOAM_COL, LIGHT, FOAM_AMB, FOAM_DIF)
    if leds is not None:
        uv, z = project(leds, cam)
        for (u, v), depth, r in zip(uv, z, (1.9, 1.1, 1.1)):
            ui, vi = int(round(u)), int(round(v))
            # lit only where nothing clearly nearer is in front of the light
            if 0 <= ui < size[1] and 0 <= vi < size[0] and buf.inv[vi, ui] * (depth - 0.05) <= 1.0:
                cv2.circle(buf.col, (ui, vi), int(round(r * SS)), (190, 255, 90), -1, cv2.LINE_AA)
    return cv2.resize(buf.col, (640, 480), interpolation=cv2.INTER_AREA)


def drawn_cuboids(size, inner=(1.0, 1.0, 1.0)):
    """the collision shape, plus a sliver that closes a 7 mm groove in it between
    the left wall and the base plate (visible as a pin hole when drawn)"""
    W, _L, T = size
    x0, x1 = (np.array([118, 130]) - 45) / 1500 * (W / 0.329) - W / 2
    z0, z1 = np.array([0.045 * inner[2], 0.052 * inner[0]]) * T / 0.12 - T / 2
    cub = foam_cuboids(*size, inner=inner)
    if z1 > z0:
        cub.append(((x0 + x1) / 2, 0, (z0 + z1) / 2, (x1 - x0) / 2, _L / 2, (z1 - z0) / 2))
    return cub


def surface_quads(cuboids):
    """outer surface of the union of the cuboids as grid-cell quads in the piece
    frame (no hidden inner faces and shared corners only, so no seams show)"""
    cub = np.round(np.array(cuboids), 6)
    lo, hi = cub[:, :3] - cub[:, 3:], cub[:, :3] + cub[:, 3:]
    edges = []
    for a in range(3):
        v = np.sort(np.concatenate([lo[:, a], hi[:, a]]))
        edges.append(v[np.r_[True, np.diff(v) > 1e-5]])
    mid = [(e[1:] + e[:-1]) / 2 for e in edges]
    cells = np.stack(np.meshgrid(*mid, indexing='ij'), -1)
    full = np.zeros(cells.shape[:3], bool)
    for l, h in zip(lo, hi):
        full |= ((cells > l) & (cells < h)).all(-1)
    pad = np.pad(full, 1)
    quads = []
    for a in range(3):
        u, v = [i for i in range(3) if i != a]
        for side in (0, 1):
            nb = np.roll(pad, -1 if side else 1, axis=a)[1:-1, 1:-1, 1:-1]
            face = np.moveaxis(full & ~nb, (a, u, v), (0, 1, 2))
            for i, j, k in zip(*np.nonzero(face)):
                Q = np.zeros((4, 3))
                Q[:, a] = edges[a][i + side]
                Q[:, u] = edges[u][[j, j + 1, j + 1, j]]
                Q[:, v] = edges[v][[k, k, k + 1, k + 1]]
                if (np.cross(Q[1] - Q[0], Q[2] - Q[0])[a] > 0) != bool(side):
                    Q = Q[::-1].copy()
                quads.append(Q)
    return quads


class Writer:
    def __init__(self, path):
        self.gen = imageio_ffmpeg.write_frames(str(path), (640, 480), fps=10, codec='libx264', quality=8,
                                               macro_block_size=8, ffmpeg_log_level='error',
                                               output_params=['-threads', '1'])
        self.gen.send(None)

    def write(self, bgr):
        self.gen.send(np.ascontiguousarray(bgr[..., ::-1]))

    def close(self):
        self.gen.close()


def render_videos(out_dir, first, mask, robot, Rs, ps, size, z_table, inner=(1.0, 1.0, 1.0), contact=None):
    foam = Foam(size, inner)
    plate, tex = clean_plate(first, mask, robot, foam, Rs[0], ps[0], z_table)
    big = (480 * SS, 640 * SS)
    cam_hi = scaled_cam(CAM, SS)
    back_hi = cv2.resize(plate, (big[1], big[0]), interpolation=cv2.INTER_CUBIC)
    tm_hi = table_mask(z_table, cam_hi, big).astype(np.float32)

    s = scale_factor(z_table)
    target = np.array([0.0, 0.33 * s, 0.07])
    nov = look_at(target + [0.40, -1.10, 0.52], target, 610.0)       # from the front, low
    quads = surface_quads(drawn_cuboids(size, inner))
    nov_hi = scaled_cam(nov, SS)
    fixed, tm_nov = novel_background(tex, z_table, nov_hi, big, contact)

    w1, w2 = Writer(out_dir / 'camera.mp4'), Writer(out_dir / 'novel.mp4')
    for k in range(len(Rs)):
        parts = robot_world(robot, k)
        w1.write(frame(cam_hi, big, back_hi, None, tm_hi, parts, quads, Rs[k], ps[k], z_table,
                       led_points(robot, k)))
        # nothing to match here: the arms are shown where the contact model has them
        w2.write(frame(nov_hi, big, fixed.col, fixed.inv, tm_nov.astype(np.float32),
                       robot_world(robot, k, contact), quads, Rs[k], ps[k], z_table))
    w1.close()
    w2.close()
