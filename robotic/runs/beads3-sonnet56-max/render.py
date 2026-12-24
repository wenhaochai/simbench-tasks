"""camera.mp4 (the recorded camera's view) and novel.mp4 (another viewpoint) of the simulated run.

Everything is drawn from the 3D state: table (texture taken from the input first frame with robot and beads
painted out), simulated beads, brushes with their simulated bent bristles, arms and the carved gripper model.
Painter's algorithm, 2x supersampled.
"""
import os
import numpy as np
import cv2
import imageio_ffmpeg
import scene

SS = 2        # supersampling
SIZE = 448    # output size
NOVEL = ([0.40, 0.66, 0.52], [0.0, -0.07, 0.085], 1.08)   # other viewpoint: position, target, focal length / width
LIGHT = np.array([-0.35, -0.45, 0.82]) / np.linalg.norm([-0.35, -0.45, 0.82])


def look_at(pos, target, f, size):
    pos, target = np.asarray(pos, float), np.asarray(target, float)
    z = target - pos; z /= np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1]); x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z])
    return scene.Camera(R, -R @ pos, f, 0.0, (size / 2 - 0.5, size / 2 - 0.5), size)


def scaled(cam, s):
    return scene.Camera(cam.R, cam.t, cam.f * s, cam.k, (cam.c + 0.5) * s - 0.5, int(round(cam.size * s)))


def clean_table(first, mask0, occ0):
    """The first frame without beads and without the robot.

    What they hide is filled with a smooth polynomial colour model fitted to the visible bare table."""
    b, g, r = (first[..., i].astype(int) for i in range(3))
    teal = (g - r > 35) & (b > 60)
    robot = cv2.dilate(occ0.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    bright = (r > 120) & (g > 100)
    keepers = np.zeros((224, 224), np.uint8)
    for x, y in ((50.6, 17.0), (166.6, 13.8), (6.2, 181.2), (202, 178)):
        cv2.circle(keepers, (int(round(x)), int(round(y))), 6, 1, -1)
    hole = (robot | bright) & (keepers == 0)     # robot and its shadow
    hole[:5] = False
    hole[165:] = False
    hole |= cv2.dilate(mask0.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    hole = cv2.dilate(hole.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    hole[:5] = False
    v, u = np.mgrid[0:224, 0:224] / 112.0 - 1
    basis = np.stack([u ** i * v ** j for i in range(5) for j in range(5 - i)], -1)
    fit = teal & ~hole
    fit[:8] = False
    fit[165:] = False
    fit = cv2.erode(fit.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    coef = np.linalg.lstsq(basis[fit], first[fit].astype(float), rcond=None)[0]
    lo, hi = np.percentile(first[fit], 1, axis=0), np.percentile(first[fit], 99, axis=0)
    model = np.clip(basis @ coef, lo, hi)     # no runaway colours where the fit has to extrapolate
    soft = cv2.GaussianBlur(hole.astype(np.float32), (0, 0), 1.5)
    soft = np.maximum(soft, hole.astype(np.float32))[..., None]
    return (first * (1 - soft) + model * soft).astype(np.uint8)


def draw_frame(img, cam, frame):
    """The black frame on the table, from its calibrated position (beads hide part of it in the first frame)."""
    W, H, cx, cy, th = frame
    c, s_ = np.cos(th), np.sin(th)
    fp = np.array([[-W / 2, H / 2, 0], [W / 2, H / 2, 0], [W / 2, -H / 2, 0], [-W / 2, -H / 2, 0]])
    fp = fp @ np.array([[c, -s_, 0], [s_, c, 0], [0, 0, 1]]).T + [cx, cy, 0]
    q, _ = cam.project(fp)
    cv2.polylines(img, [np.round(q * 16).astype(np.int32)], True, (40, 35, 20), max(1, cam.size // 300), cv2.LINE_AA, 4)


def table_view(tex, cam0, cam, frame):
    """The table plane, textured from the recorded camera, as seen by `cam`."""
    n = cam.size
    v, u = np.mgrid[0:n, 0:n].astype(float)
    d = (np.stack([u, v], -1) - cam.c) / cam.f
    ray = np.dstack([d, np.ones((n, n))]) @ cam.R
    o = cam.position
    s = -o[2] / np.minimum(ray[..., 2], -1e-6)
    p = o + ray * s[..., None]
    uv, z = cam0.project(p)
    img = cv2.remap(tex, uv[..., 0].astype(np.float32), uv[..., 1].astype(np.float32), cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REPLICATE)
    # extent of the table: its far edge is the top of the recorded image
    d0 = (np.array([cam0.c[0], 3.5]) - cam0.c) / cam0.f
    r0 = np.r_[d0, 1.0] @ cam0.R
    far = (cam0.position - r0 * cam0.position[2] / r0[2])[1]
    mean = np.median(tex[20:150].reshape(-1, 3), 0)
    inside_tex = (uv[..., 0] > 0) & (uv[..., 0] < 223) & (uv[..., 1] > 4) & (uv[..., 1] < 186) & (z > 0)
    w = cv2.GaussianBlur(inside_tex.astype(np.float32), (0, 0), n / 60)
    w = np.where(inside_tex, w, 0)[..., None]
    img = (img * w + mean * (1 - w)).astype(np.uint8)
    on = (ray[..., 2] < -1e-6) & (np.abs(p[..., 0]) < 0.52) & (p[..., 1] > -0.42) & (p[..., 1] < far)
    wall = (np.linspace(150, 105, n)[:, None, None] * np.array([1.0, 0.99, 0.97])).astype(np.uint8)
    img = np.where(on[..., None], img, np.broadcast_to(wall, img.shape))
    img = np.ascontiguousarray(img, np.uint8)
    draw_frame(img, cam, frame)
    return img


def voxel_normals(pts, vox):
    """Outward normal of each surface voxel from the directions that have no neighbour."""
    keys = {tuple(k) for k in np.round(pts / vox).astype(int)}
    offs = [(i, j, k) for i in (-2, -1, 0, 1, 2) for j in (-2, -1, 0, 1, 2) for k in (-2, -1, 0, 1, 2) if (i, j, k) != (0, 0, 0)]
    out = []
    for k in np.round(pts / vox).astype(int):
        n = np.zeros(3)
        for o in offs:
            if (k[0] + o[0], k[1] + o[1], k[2] + o[2]) in keys:
                n -= np.array(o) / np.linalg.norm(o)
        l = np.linalg.norm(n)
        out.append(n / l if l > 1e-6 else np.array([0, 0, -1.0]))
    return np.array(out)


MATERIAL = np.array([[36, 32, 30], [222, 224, 222], [50, 215, 240]], float)   # black, white, yellow (BGR)


def prism_faces(a, b, r, n=10):
    """Faces of a cylinder between a and b."""
    d = b - a
    L = np.linalg.norm(d)
    d = d / (L + 1e-9)
    e = np.cross(d, [0.3, 0.5, 0.8]); e /= np.linalg.norm(e)
    g = np.cross(d, e)
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
    nrm = np.cos(ang)[:, None] * e + np.sin(ang)[:, None] * g
    faces = []
    segs = max(1, int(L / 0.05))
    for s in range(segs):
        p0, p1 = a + d * L * s / segs, a + d * L * (s + 1) / segs
        for i in range(n):
            j = (i + 1) % n
            nn = nrm[i] + nrm[j]; nn /= np.linalg.norm(nn)
            faces.append((np.array([p0 + r * nrm[i], p0 + r * nrm[j], p1 + r * nrm[j], p1 + r * nrm[i]]), nn))
    faces.append((a + r * nrm, -d))
    faces.append((b + r * nrm, d))
    return faces


def shade(color, normal, view):
    n = normal if normal @ view > 0 else -normal
    k = 0.55 + 0.45 * max(0.0, n @ LIGHT) + 0.06 * max(0.0, n @ view) ** 8
    return tuple(float(min(255, c * k)) for c in color)


def shade_brush(color, normal, view):
    n = normal if normal @ view > 0 else -normal
    k = 0.98 + 0.10 * max(0.0, n @ LIGHT) + 0.04 * max(0.0, n @ view) ** 8
    return tuple(float(min(255, c * k)) for c in color)


def quad_grid(c00, c10, c11, c01, nu, nv):
    """Split a quad into nu x nv small quads (so that depth sorting works)."""
    out = []
    at = lambda a, b: (c00 * (1 - a) + c10 * a) * (1 - b) + (c01 * (1 - a) + c11 * a) * b
    for i in range(nu):
        for j in range(nv):
            out.append((i, j, np.array([at(i / nu, j / nv), at((i + 1) / nu, j / nv), at((i + 1) / nu, (j + 1) / nv), at(i / nu, (j + 1) / nv)])))
    return out


def brush_polys(robot, params, tips):
    """Per arm and frame the coloured quads of the brush: list over frames of (points, BGR colour, is_low)."""
    out = [[] for _ in range(len(robot['t']))]
    for k, arm in enumerate(scene.ARMS):
        br = scene.brush(arm)
        F, u, v, nn = br['F'], br['B'][:, 0], br['B'][:, 1], br['B'][:, 2]
        hw, Lb, Lh = br['w'] / 2, br['Lb'], br['Lh']
        stripe = (60, 55, 185) if arm == 'right' else (178, 160, 140)
        # drawn where the camera calibration puts it (the small dx/dy corrections of the contact blade are removed)
        off = np.array([params['dx_' + arm], params['dy_' + arm], 0.0])
        local, meta = [], []
        # wooden head and handle
        prof = [(0.0, hw), (-0.22 * Lh, hw * 0.84 * br['s1']), (-0.55 * Lh, hw * 0.46 * br['s2']), (-1.0 * Lh, hw * 0.24), (-1.45 * Lh, hw * 0.20)]
        for (v0, a0), (v1, a1) in zip(prof[:-1], prof[1:]):
            local.append([F + u * -a0 + v * v0, F + u * a0 + v * v0, F + u * a1 + v * v1, F + u * -a1 + v * v1])
            meta.append(('wood', 8 if a0 > 0.3 * hw else 3, 2))
        # ferrule
        cuts = [(0.0, 0.30, (212, 214, 216)), (0.30, 0.62, stripe), (0.62, 1.0, (234, 236, 238))]
        for a, b, col in cuts:
            v0, v1 = a * 0.5 * Lb, b * 0.5 * Lb
            local.append([F - u * hw + v * v0, F + u * hw + v * v0, F + u * hw + v * v1, F - u * hw + v * v1])
            meta.append((col, 8, 1))
        nl = len(local)
        pts = np.array(local).reshape(-1, 3)
        thick = 0.016
        front = scene.hand_to_world(robot, arm, pts + nn * thick / 2)
        back = scene.hand_to_world(robot, arm, pts - nn * thick / 2)
        # bristles: from the ferrule to the simulated (bent) tips
        roots = np.array([F - u * hw + v * 0.5 * Lb, F + u * hw + v * 0.5 * Lb])
        rw = scene.hand_to_world(robot, arm, roots)
        for i in range(len(out)):
            f, g_ = front[i].reshape(nl, 4, 3), back[i].reshape(nl, 4, 3)
            ra, rb = rw[i]
            across = rb - ra
            across /= np.linalg.norm(across) + 1e-9
            normal = f[-1, 0] - g_[-1, 0]
            normal /= np.linalg.norm(normal) + 1e-9
            for (kind, nu, nvv), qf, qb in zip(meta, f, g_):
                col = (214, 240, 252) if kind == 'wood' else kind
                for face in (qf, qb):
                    for _, _, g in quad_grid(face[0], face[1], face[2], face[3], nu, nvv):
                        out[i].append((g, col, normal, False))
                for c0, c1 in ((0, 3), (1, 2)):   # the narrow sides
                    for _, _, g in quad_grid(qf[c0], qf[c1], qb[c1], qb[c0], nvv, 1):
                        out[i].append((g, col, across, False))
            ta, tb = tips[i, k, 0].astype(float), tips[i, k, 1].astype(float)
            ta = ta - off + (0, 0, 0.004); tb = tb - off + (0, 0, 0.004)
            bn = np.cross(rb - ra, (ta + tb) / 2 - (ra + rb) / 2)
            bn /= np.linalg.norm(bn) + 1e-9
            base_col = np.array([218, 246, 254]) if arm == 'left' else np.array([246, 249, 250])
            h0, h1 = normal * thick / 2, normal * thick * 0.15   # bristles taper towards the tips
            for side in (1, -1):
                for a, b, g in quad_grid(ra + side * h0, rb + side * h0, tb + side * h1, ta + side * h1, 14, 3):
                    col = tuple(float(c) for c in base_col - ((a * 7) % 3) * 6 + b * 3)
                    out[i].append((g, col, bn, g[:, 2].mean() < params['z_occ']))
            for root, tip in ((ra, ta), (rb, tb)):
                for _, _, g in quad_grid(root + h0, tip + h1, tip - h1, root - h0, 3, 1):
                    out[i].append((g, tuple(float(c) for c in base_col - 14), across, g[:, 2].mean() < params['z_occ']))
    return out


class Scene3D:
    def __init__(s, robot, first, mask0, pos, tips, params, cam0):
        s.robot, s.pos, s.params = robot, pos.astype(float), params
        occ0 = scene.occluders({k: v[:1] for k, v in robot.items()}, cam0, params['z_occ'])[0]
        s.tex = clean_table(first, mask0, occ0)
        red = first[mask0]
        s.red = np.median(red, 0) if len(red) else np.array([30, 10, 235.0])
        s.brushes = brush_polys(robot, params, tips)
        pts, s.mat, s.vox = scene.hull_model()
        s.normals = voxel_normals(pts, s.vox)
        s.arms = []
        for arm in scene.ARMS:
            Rm = scene.interp_pose(robot, arm, scene.CAL['dt'])[1] if len(robot['t']) else None
            Rb, _ = scene.base(arm)
            s.arms.append((scene.hand_to_world(robot, arm, pts), np.einsum('ij,njk->nik', Rb, Rm), scene.chain(robot, arm)))
        rng = np.random.default_rng(1)
        s.tint = rng.uniform(0.82, 1.08, pos.shape[1])
        h = (np.arange(pos.shape[1], dtype=np.uint32) * np.uint32(2654435761))     # same radii as in beads.cpp
        h ^= h >> np.uint32(15); h *= np.uint32(2246822519); h ^= h >> np.uint32(13)
        s.size = 1 + params.get('poly', 0.0) * ((h & np.uint32(0xffff)) / 65535.0 - 0.5)

    def draw(s, i, cam, background, bases=True):
        im = background.copy()
        n = cam.size
        r = s.params['r'] * s.params['vis']
        eye = cam.position
        P = s.pos[i]
        uv, z = cam.project(P)
        radius = cam.f * r * s.size / np.maximum(z, 0.05)
        # soft contact shadows
        sh, zs = cam.project(np.c_[P[:, 0] + 0.003, P[:, 1] + 0.004, np.zeros(len(P))])
        dark = im.copy()
        for q, rr in zip(np.round(sh * 16).astype(int).tolist(), np.round(radius * 17).astype(int).tolist()):
            if -500 < q[0] < 16 * n and -500 < q[1] < 16 * n:
                cv2.circle(dark, (q[0], q[1]), rr, (62, 52, 10), -1, cv2.LINE_8, 4)
        im = cv2.addWeighted(im, 0.55, dark, 0.45, 0)

        def poly(q, col, edge=False):
            uvq, zq = cam.project(q)
            if (zq < 0.05).any():
                return
            cv2.fillConvexPoly(im, np.round(np.clip(uvq, -4000, 4000) * 16).astype(np.int32), col, cv2.LINE_8, 4)

        # bristle parts that are down among the beads go underneath them
        for q, col, nn, low in s.brushes[i]:
            if low:
                poly(q, shade_brush(col, nn, (eye - q[0]) / np.linalg.norm(eye - q[0])))
        items = []
        dist = np.linalg.norm(P - eye, axis=1)
        for k in range(len(P)):
            items.append((dist[k] , 0, k))
        polys = []
        for q, col, nn, low in s.brushes[i]:
            if not low:
                c = q.mean(0)
                polys.append((q, shade_brush(col, nn, (eye - c) / np.linalg.norm(eye - c))))
                items.append((np.linalg.norm(c - eye), 1, len(polys) - 1))
        dots = []
        for world, rot, chain in s.arms:
            vw = world[i]
            nw = s.normals @ rot[i].T
            view = eye - vw
            view /= np.linalg.norm(view, axis=1)[:, None]
            facing = (nw * view).sum(1) > -0.25
            lam = np.clip(nw @ LIGHT, 0, 1)
            # dark parts nearly flat (so that the voxels read as one body), light parts with more relief
            col = np.clip(np.where((s.mat == 0)[:, None], MATERIAL[s.mat] * 0.8 + 16 * lam[:, None], MATERIAL[s.mat] * (0.7 + 0.35 * lam[:, None])), 0, 255)
            uvv, zv = cam.project(vw)
            rv = cam.f * s.vox * 0.92 / np.maximum(zv, 0.05)
            dv = np.linalg.norm(vw - eye, axis=1)
            for k in np.nonzero(facing & (zv > 0.05))[0]:
                dots.append((uvv[k], rv[k], col[k]))
                items.append((dv[k], 2, len(dots) - 1))
            shp, el, wr, hd = (p[i] for p in chain)
            foot = np.array([shp[0], shp[1], 0.0])
            links = [(shp, el, 0.032, (40, 36, 34)), (el, wr, 0.030, (40, 36, 34)), (wr, wr + (hd - wr) * 0.25, 0.031, (48, 44, 42))]
            if bases:
                links.append((foot, shp, 0.040, (45, 42, 40)))
            for a, b, rad, color in links:
                for q, nn in prism_faces(a, b, rad):
                    c = q.mean(0)
                    if nn @ (eye - c) <= 0:
                        continue
                    polys.append((q, shade(color, nn, (eye - c) / np.linalg.norm(eye - c))))
                    items.append((np.linalg.norm(c - eye), 1, len(polys) - 1))
        items.sort(key=lambda t: -t[0])
        uvb = np.round(uv * 16).astype(int).tolist()
        rb = np.round(radius * 16 * 1.05).astype(int).tolist()
        body = [tuple(float(min(255, c * t)) for c in s.red * 0.82) for t in s.tint]
        lit = [tuple(float(min(255, c * t + 18)) for c in s.red) for t in s.tint]
        for _, kind, k in items:
            if kind == 0:
                (x, y), rr = uvb[k], rb[k]
                if -500 < x < 16 * n and -500 < y < 16 * n:
                    cv2.circle(im, (x, y), rr, body[k], -1, cv2.LINE_8, 4)
                    cv2.circle(im, (x - rr // 5, y - rr // 4), (rr * 5) // 8, lit[k], -1, cv2.LINE_8, 4)
            elif kind == 1:
                poly(*polys[k])
            else:
                p, rr, col = dots[k]
                if -50 < p[0] < n + 50 and -50 < p[1] < n + 50:
                    cv2.circle(im, (int(p[0] * 16), int(p[1] * 16)), max(8, int(rr * 16)), (float(col[0]), float(col[1]), float(col[2])), -1, cv2.LINE_8, 4)
        return cv2.resize(im, (n // SS, n // SS), interpolation=cv2.INTER_AREA)


def writer(path, size):
    w = imageio_ffmpeg.write_frames(path, (size, size), fps=10, codec='libx264', pix_fmt_in='bgr24', pix_fmt_out='yuv420p',
                                    quality=8, macro_block_size=16, ffmpeg_log_level='error', output_params=['-threads', '1'])
    w.send(None)
    return w


def videos(out, robot, first, mask0, pos, tips, params, cam0):
    s3 = Scene3D(robot, first, mask0, pos, tips, params, cam0)
    k = SIZE * SS / 224
    cam_a = scaled(cam0, k)
    cam_b = look_at(NOVEL[0], NOVEL[1], SIZE * SS * NOVEL[2], SIZE * SS)
    frame = scene.CAL['frame']
    # the recorded view keeps the static things of the first frame (tapes, base plates) as they are
    bg_a = cv2.resize(s3.tex, (SIZE * SS, SIZE * SS), interpolation=cv2.INTER_CUBIC)
    draw_frame(bg_a, cam_a, frame)
    bg_b = table_view(s3.tex, cam0, cam_b, frame)
    for name, cam, bg, bases in (('camera.mp4', cam_a, bg_a, False), ('novel.mp4', cam_b, bg_b, True)):
        w = writer(os.path.join(out, name), SIZE)
        for i in range(len(pos)):
            w.send(np.ascontiguousarray(s3.draw(i, cam, bg, bases)).tobytes())
        w.close()
