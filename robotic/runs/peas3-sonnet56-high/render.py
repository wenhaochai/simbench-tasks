"""camera.mp4 (the recorded viewpoint) and novel.mp4 (a side viewpoint).

The static scene is a small 3-D model (table, box, tray, scale, rail, cardboard box, disc). Where a
surface is seen by the recorded camera it is textured from the first frame of the test input, with
everything that moves removed. Grains, scoop and arm are rasterised from the simulation state and lit
with the lamp found from the shadows (with shadow maps)."""
import os

import cv2
import imageio_ffmpeg
import numpy as np
from scipy.spatial import cKDTree

import meshes
import native
import scene

LAMP = scene.LIGHT


# ------------------------------------------------------------------ cameras
def look_at(pos, target):
    pos, target = np.asarray(pos, float), np.asarray(target, float)
    f = target - pos
    f /= np.linalg.norm(f)
    r = np.cross(f, [0, 0, 1.0])
    r /= np.linalg.norm(r)
    d = np.cross(f, r)
    R = np.stack([r, d, f])
    return R, -R @ pos


class View:
    def __init__(self, R, t, f, k1, W=scene.W, H=scene.H):
        self.R, self.t, self.f, self.k1, self.W, self.H = R, t, f, k1, W, H
        self.pos = -R.T @ t
        self.ras = native.Raster(R, t, f, k1, W, H)

    def project(self, X):
        Xc = X @ self.R.T + self.t
        z = Xc[..., 2]
        zz = np.where(np.abs(z) < 1e-6, 1e-6, z)
        x, y = Xc[..., 0] / zz, Xc[..., 1] / zz
        d = 1 + self.k1 * np.minimum(x * x + y * y, 2.5)
        return np.stack([self.f * x * d + self.W / 2, self.f * y * d + self.H / 2], -1), z

    def pixel_rays(self):
        u, v = np.meshgrid(np.arange(self.W, dtype=np.float32), np.arange(self.H, dtype=np.float32))
        p = np.stack([(u - self.W / 2) / self.f, (v - self.H / 2) / self.f], -1)
        q = p.copy()
        for _ in range(6):
            q = p / (1 + self.k1 * (q ** 2).sum(-1, keepdims=True))
        return (np.concatenate([q, np.ones((self.H, self.W, 1), np.float32)], -1) @ self.R.astype(np.float32))

    def world(self, depth):
        """World point of every pixel from the z-buffer."""
        if not hasattr(self, "_rays"):
            self._rays = self.pixel_rays()
        return self.pos.astype(np.float32) + self._rays * depth[..., None]


def light_view(res=900):
    R, t = look_at(LAMP, [0.33, 0.07, 0.0])
    return View(R, t, res / 2 * np.linalg.norm(LAMP - [0.33, 0.07, 0.0]) / 0.46, 0.0, res, res)


def shadowed(lv, depth, X, bias=0.006):
    """Fraction of light blocked (soft, 0..1) at world points X given a light-space depth map."""
    uv, z = lv.project(X)
    u = np.clip(uv[..., 0], 0, lv.W - 2)
    v = np.clip(uv[..., 1], 0, lv.H - 2)
    out = 0
    for du, dv in ((0, 0), (1.5, 0.5), (-0.5, 1.5), (-1.5, -0.5), (0.5, -1.5)):
        iu = np.clip((u + du + 0.5).astype(np.int32), 0, lv.W - 1)
        iv = np.clip((v + dv + 0.5).astype(np.int32), 0, lv.H - 1)
        out = out + (depth[iv, iu] < z - bias)
    return out.astype(np.float32) / 5


def lambert(normal, X):
    l = LAMP.astype(np.float32) - X
    l /= np.linalg.norm(l, axis=-1, keepdims=True)
    return 0.42 + 0.66 * np.clip((normal * l).sum(-1), 0, 1)


# ------------------------------------------------------------------ static scene
def _poly_prism(pts, z0, z1):
    """Extrude a horizontal polygon (n,2) from z0 to z1."""
    n = len(pts)
    T = []
    for i in range(n):
        a, b = pts[i], pts[(i + 1) % n]
        T.append([np.r_[a, z0], np.r_[b, z0], np.r_[b, z1]])
        T.append([np.r_[a, z0], np.r_[b, z1], np.r_[a, z1]])
    for i in range(1, n - 1):
        T.append([np.r_[pts[0], z1], np.r_[pts[i], z1], np.r_[pts[i + 1], z1]])
    return np.array(T)


def _shell(rim, rim_z, floor_z, inset, wall, outer_floor):
    """Container with thick walls: inner surface, outer surface and the rim ledge."""
    inner = scene.container_triangles(rim, rim_z, floor_z, inset)
    big = scene.rounded_polygon(scene.inset_polygon(rim, -wall))
    small = scene.rounded_polygon(rim)
    low = scene.rounded_polygon(scene.inset_polygon(rim, inset - wall))
    T = list(inner)
    n = len(big)
    for i in range(n):
        j = (i + 1) % n
        a, b = np.r_[small[i], rim_z], np.r_[small[j], rim_z]
        c, d = np.r_[big[j], rim_z], np.r_[big[i], rim_z]
        T += [[a, b, c], [a, c, d]]
        e, f = np.r_[low[i], outer_floor], np.r_[low[j], outer_floor]
        T += [[d, c, f], [d, f, e]]
    return np.array(T)


def static_scene():
    """List of (name, triangles, BGR colour)."""
    z0 = scene.TABLE_Z
    bp = lambda px, z: scene.back_project(np.array(px, float), z)[..., :2]
    parts = []
    big = np.array([[-0.45, -0.8], [1.0, -0.8], [1.0, 0.95], [-0.45, 0.95]])
    parts.append(("floor", _poly_prism(big, z0 - 0.3, z0 - 0.06), (30, 30, 32)))
    # plywood top, outline taken from the recorded view
    ply = bp([[-60, 41], [600, 41], [640, 406], [-60, 406]], z0)
    parts.append(("table", _poly_prism(ply, z0 - 0.02, z0), (118, 148, 180)))
    parts.append(("box", _shell(scene.BOX_RIM, scene.BOX_RIM_Z, scene.BOX_FLOOR_Z, scene.BOX_INSET, 0.004, z0 + 0.001),
                  (176, 178, 180)))
    parts.append(("tray", _shell(scene.TRAY_RIM, scene.TRAY_RIM_Z, scene.TRAY_FLOOR_Z, scene.TRAY_INSET, 0.010,
                                 scene.TRAY_FLOOR_Z - 0.004), (24, 24, 165)))
    scale_xy = scene.inset_polygon(scene.TRAY_RIM, 0.03)
    parts.append(("scale", _poly_prism(scale_xy, z0, scene.TRAY_FLOOR_Z - 0.004), (60, 60, 62)))
    # cardboard box with the electronics
    top = bp([[462, 102], [557, 90], [610, 199], [513, 208]], z0 + 0.075)
    parts.append(("cardboard", _poly_prism(top, z0, z0 + 0.075), (60, 95, 130)))
    # black disc
    c = bp([[588, 322]], z0 + 0.012)[0]
    r = np.linalg.norm(bp([[497, 322]], z0 + 0.012)[0] - c)
    ang = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    disc = c + r * np.stack([np.cos(ang), np.sin(ang)], 1)
    parts.append(("disc", _poly_prism(disc, z0, z0 + 0.012), (36, 36, 34)))
    # aluminium profile behind the table
    rail = bp([[-30, 17], [392, 17], [392, 34], [-30, 34]], z0 + 0.02)
    parts.append(("rail", _poly_prism(rail, z0, z0 + 0.02), (150, 150, 148)))
    return parts


# ------------------------------------------------------------------ removing what moves from the first frame
def dirty_mask(first, traj, region):
    """Pixels of the first frame that show the robot or peas inside the box, and separately the
    pixels where the scoop may throw a shadow on the table."""
    m = np.zeros((scene.H, scene.W), np.uint8)
    sc = traj.scoop(0.0)
    parts = [sc[scene.SCOOP_TRIS]] + [t for t, _ in meshes.arm_parts(traj.joints(0.0))]
    for tri in parts:
        q, z = scene.project(tri.reshape(-1, 3))
        for t, tz in zip(q.reshape(-1, 3, 2), z.reshape(-1, 3)):
            if tz.min() > 0.05:
                cv2.fillConvexPoly(m, np.clip(t, -2000, 3000).astype(np.int32), 1)
    m = cv2.dilate(m, np.ones((7, 7), np.uint8))
    # the scoop's shadow on the table
    q, _ = scene.project(scene.shadow_on_plane(sc, scene.TABLE_Z))
    sm = np.zeros_like(m)
    cv2.fillConvexPoly(sm, cv2.convexHull(np.clip(q, -2000, 3000).astype(np.int32)), 1)
    sm = cv2.dilate(sm, np.ones((9, 9), np.uint8))
    # everything inside the box rim
    q, _ = scene.project(np.c_[scene.BOX_RIM, np.full(4, scene.BOX_RIM_Z)])
    bm = np.zeros_like(m)
    cv2.fillConvexPoly(bm, cv2.convexHull(q.astype(np.int32)), 1)
    hsv = cv2.cvtColor(first, cv2.COLOR_BGR2HSV)
    peas = ((hsv[..., 0] >= 7) & (hsv[..., 0] <= 30) & (hsv[..., 1] > 85)).astype(np.uint8)
    peas = cv2.dilate(peas & cv2.dilate(bm, np.ones((5, 5), np.uint8)), np.ones((3, 3), np.uint8))
    return (m | peas) > 0, sm > 0


class StaticLayer:
    """Colour, depth and world points of the motionless scene for one view."""

    def __init__(self, view, parts, first, dirty, shadow_px, orig_depth, orig_part, lv, static_shadow_depth):
        tris = np.concatenate([p[1] for p in parts]).astype(np.float32)
        part_of = np.concatenate([np.full(len(p[1]), i) for i, p in enumerate(parts)])
        nrm = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
        nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
        ras = view.ras
        ras.clear()
        bary = np.zeros((view.H, view.W, 3), np.float32)
        ras.tris(tris, np.arange(len(tris)), bary)
        self.depth = ras.depth.copy()
        hit = ras.id >= 0
        tid = np.where(hit, ras.id, 0)
        X = (tris[tid] * bary[..., None]).sum(2)
        N = nrm[tid]
        view_dir = view.pos.astype(np.float32) - X
        N = np.where((N * view_dir).sum(-1, keepdims=True) < 0, -N, N)
        pid = part_of[tid]
        col = np.array([p[2] for p in parts], np.float32)[pid]
        # sample the first frame where the recorded camera sees the same surface
        orig = View(scene.CAM_R, scene.CAM_t, scene.CAM_F, scene.CAM_K1)
        uv, z = orig.project(X)
        iu = np.clip(np.round(uv[..., 0]).astype(int), 0, scene.W - 1)
        iv = np.clip(np.round(uv[..., 1]).astype(int), 0, scene.H - 1)
        inside = (uv[..., 0] > -0.5) & (uv[..., 0] < scene.W - 0.5) & (uv[..., 1] > -0.5) & (uv[..., 1] < scene.H - 0.5) \
            & (z > 0)
        to_cam = orig.pos.astype(np.float32) - X
        facing = (N * to_cam).sum(-1) > 0.08 * np.linalg.norm(to_cam, axis=-1)  # same side of the surface
        seen = inside & (z < orig_depth[iv, iu] * 1.012 + 0.006) & hit & facing
        # colour of each part where it is clean in the first frame (replaces the guessed one)
        for i, p in enumerate(parts):
            s = seen & (pid == i) & ~dirty[iv, iu]
            if s.sum() > 150:
                sample = first[iv[s], iu[s]].astype(np.float32)
                col[pid == i] = np.median(sample, 0)
        names = [p[0] for p in parts]
        shade = lambert(N, X) / 1.02
        shade = shade * (1 - 0.38 * shadowed(lv, static_shadow_depth, X))
        # inner walls of the box: colour of the walls the first frame shows inside the rim
        is_box = pid == names.index("box")
        q, _ = orig.project(np.c_[scene.BOX_RIM, np.full(4, scene.BOX_RIM_Z)])
        rim = np.zeros((scene.H, scene.W), np.uint8)
        cv2.fillConvexPoly(rim, cv2.convexHull(q.astype(np.int32)), 1)
        s = (rim > 0) & ~dirty
        if s.sum() > 200:
            wall = np.percentile(first[s].astype(np.float32), 82, axis=0)
            inner = is_box & (np.abs(X[..., 0] - scene.BOX_RIM[:, 0].mean()) < np.ptp(scene.BOX_RIM[:, 0]) / 2) \
                & (np.abs(X[..., 1] - scene.BOX_RIM[:, 1].mean()) < np.ptp(scene.BOX_RIM[:, 1]) / 2 - 0.001)
            col[inner] = wall
            shade = np.where(inner, 0.62 + 0.42 * lambert(N, X), shade)
        img = col * shade[..., None]
        # table: inpainted texture, so nothing of the initial robot pose stays behind
        table_tex = cv2.inpaint(first, (dirty | shadow_px).astype(np.uint8), 5, cv2.INPAINT_TELEA)
        tex = cv2.remap(first, uv[..., 0].astype(np.float32), uv[..., 1].astype(np.float32), cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
        fill = cv2.remap(table_tex, uv[..., 0].astype(np.float32), uv[..., 1].astype(np.float32), cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
        d = dirty[iv, iu]
        is_table = pid == names.index("table")
        flat_part = is_table | (pid == names.index("rail"))
        d = d | (flat_part & shadow_px[iv, iu])
        textured = seen & (pid != names.index("floor"))
        # a sample that is nothing like the tray's own colour is the table seen past its edge
        stray = (pid == names.index("tray")) & (np.abs(tex - col).sum(-1) > 150)
        textured &= ~stray
        img = np.where((textured & ~d)[..., None], tex, img)
        img = np.where((textured & d & flat_part)[..., None], fill, img)
        # table hidden from the recorded camera behind containers: continue the wood around it
        hidden = is_table & ~seen & inside & hit
        if hidden.any():
            wood = (orig_part == names.index("table")).astype(np.uint8)
            hsv = cv2.cvtColor(first, cv2.COLOR_BGR2HSV)
            red = ((hsv[..., 0] < 7) | (hsv[..., 0] > 170)) & (hsv[..., 1] > 130)
            wood = (cv2.erode(wood, np.ones((9, 9), np.uint8)) > 0) \
                & (cv2.dilate(red.astype(np.uint8), np.ones((11, 11), np.uint8)) == 0)
            tex2 = cv2.inpaint(first, (~wood | dirty | shadow_px).astype(np.uint8), 4, cv2.INPAINT_TELEA)
            under = cv2.remap(tex2, uv[..., 0].astype(np.float32), uv[..., 1].astype(np.float32), cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
            under *= (1 - 0.3 * shadowed(lv, static_shadow_depth, X))[..., None]
            img = np.where(hidden[..., None], under, img)
        img[~hit] = (45, 42, 40)
        if np.allclose(view.pos, scene.CAM_POS):
            # recorded viewpoint: the first frame itself wherever nothing moved
            repaint = dirty | (shadow_px & is_table)
            img = np.where(repaint[..., None], img, first.astype(np.float32))
        self.img = img.astype(np.float32)
        self.X, self.hit = X.astype(np.float32), hit
        # where the lamp reaches a surface at all: moving things add shadow only there
        self.lit = hit * (1 - shadowed(lv, static_shadow_depth, self.X))


def pea_palette(first, mask_peas, n, rng):
    px = first[mask_peas > 0].astype(np.float32)
    if len(px) < 100:
        px = np.tile([95, 155, 205], (100, 1)).astype(np.float32)
    lum = px @ [0.11, 0.59, 0.3]
    lo, hi = np.percentile(lum, [50, 97])
    px = px[(lum >= lo) & (lum <= hi)]
    col = px[rng.integers(0, len(px), n)]
    med = np.median(px, 0)
    return (0.8 * col + 0.2 * med) * rng.uniform(0.88, 1.12, (n, 1))


def buried(P, rad):
    """Darkening of grains that have others close above them (they see less of the sky)."""
    tree = cKDTree(P)
    pairs = tree.query_pairs(2.8 * float(rad.mean()), output_type="ndarray")
    if len(pairs) == 0:
        return np.ones(len(P), np.float32)
    dz = P[pairs[:, 1], 2] - P[pairs[:, 0], 2]
    h = 0.6 * float(rad.mean())
    above = np.bincount(pairs[dz > h, 0], minlength=len(P)) + np.bincount(pairs[dz < -h, 1], minlength=len(P))
    return (1.0 - 0.045 * np.minimum(above, 4)).astype(np.float32)


# ------------------------------------------------------------------ frames
def render_videos(res, inp, outdir):
    first = cv2.imread(os.path.join(inp, "first.png"))
    mask_peas = cv2.imread(os.path.join(inp, "mask_peas.png"), 0)
    region = cv2.imread(os.path.join(inp, "region.png"), 0)
    traj, frames, rad = res["traj"], res["frames"], res["radius"]
    n = len(rad)
    rng = np.random.default_rng(3)
    colours = pea_palette(first, mask_peas, n, rng).astype(np.float32)
    tilt = rng.normal(0, 0.42, (n, 2))
    axes = np.c_[tilt, np.ones(n)]
    axes /= np.linalg.norm(axes, axis=1, keepdims=True)
    size = rad * 1.32

    parts = static_scene()
    st_tris = np.concatenate([p[1] for p in parts])
    orig = View(scene.CAM_R, scene.CAM_t, scene.CAM_F, scene.CAM_K1)
    part_of = np.concatenate([np.full(len(p[1]), i) for i, p in enumerate(parts)])
    orig.ras.tris(st_tris, part_of)
    orig_depth, orig_part = orig.ras.depth.copy(), orig.ras.id.copy()
    dirty, shadow_px = dirty_mask(first, traj, region)
    lv = light_view()
    cont = np.concatenate([p[1] for p in parts if p[0] in ("box", "tray", "cardboard", "scale")])
    lv.ras.clear()
    lv.ras.tris(cont, 0)
    static_sd = lv.ras.depth.copy()

    nR, nt = look_at([0.50, 0.71, 0.43], [0.31, 0.05, 0.02])
    views = dict(camera=orig, novel=View(nR, nt, 530.0, 0.0))
    layers = {k: StaticLayer(v, parts, first, dirty, shadow_px, orig_depth, orig_part, lv, static_sd)
              for k, v in views.items()}
    writers = {}
    for k in views:
        w = imageio_ffmpeg.write_frames(os.path.join(outdir, k + ".mp4"), (scene.W, scene.H), fps=10,
                                        quality=7, pix_fmt_in="bgr24", macro_block_size=16)
        w.send(None)
        writers[k] = w

    gain = None  # colour correction of the grains, measured on the first frame
    for i in range(res["nframes"]):
        tv = i * res["frame_dt"]
        sc = traj.scoop(tv)
        robot = meshes.arm_parts(traj.joints(tv))
        robot.append((sc[scene.SCOOP_TRIS], np.array((60, 62, 50))))
        rtris = np.concatenate([t for t, _ in robot]).astype(np.float32)
        rcol = np.concatenate([np.tile(c, (len(t), 1)) for t, c in robot]).astype(np.float32)
        rn = np.cross(rtris[:, 1] - rtris[:, 0], rtris[:, 2] - rtris[:, 0])
        rn /= np.maximum(np.linalg.norm(rn, axis=1, keepdims=True), 1e-12)
        P = frames[i]
        ao = buried(P, rad)
        # peas in the shallow tray get more skylight and bounce light than those down in the box
        in_tray = P[:, 1] > 0.5 * (scene.BOX_RIM[:, 1].max() + scene.TRAY_RIM[:, 1].min())
        ao = ao[:, None] * np.where(in_tray[:, None], np.array([1.06, 1.14, 1.21], np.float32), 1.0)
        # shadow map of everything that moves (and the containers, for the peas)
        lv.ras.clear()
        lv.ras.tris(rtris, 0)
        lv.ras.grains(P, rad * 1.0, 1)
        dyn_sd = lv.ras.depth.copy()
        for k, view in views.items():
            L = layers[k]
            ras = view.ras
            ras.clear()
            ras.depth[:] = L.depth
            normal = np.zeros((view.H, view.W, 3), np.float32)
            ras.tris(rtris, np.arange(len(rtris)))
            ras.grains(P, size, len(rtris), axis=axes, flat=0.55, normal=normal)
            img = L.img.copy()
            # moving shadows on the static surfaces
            sh = shadowed(lv, dyn_sd, L.X, bias=0.008) * L.lit
            img *= (1 - 0.42 * sh)[..., None]
            fg = ras.id >= 0
            yy, xx = np.nonzero(fg)
            ids = ras.id[yy, xx]
            X = view.world(ras.depth)[yy, xx]
            is_tri = ids < len(rtris)
            col = np.empty((len(ids), 3), np.float32)
            shade = np.empty(len(ids), np.float32)
            # robot
            ti = ids[is_tri]
            nn = rn[ti]
            vd = view.pos.astype(np.float32) - X[is_tri]
            nn = np.where((nn * vd).sum(-1, keepdims=True) < 0, -nn, nn)
            col[is_tri] = rcol[ti]
            shade[is_tri] = lambert(nn, X[is_tri]) * (1 - 0.25 * shadowed(lv, dyn_sd, X[is_tri], bias=0.012))
            # grains
            g = ~is_tri
            gi = ids[g] - len(rtris)
            col[g] = colours[gi]
            Xg = X[g]
            sdw = np.maximum(shadowed(lv, dyn_sd, Xg, bias=0.011), shadowed(lv, static_sd, Xg, bias=0.008))
            shade[g] = (0.32 + 0.76 * lambert(normal[yy[g], xx[g]], Xg)) * (1 - 0.34 * sdw)
            if gain is None:  # first frame of the recorded view: match the colour of its peas
                seen = (mask_peas[yy[g], xx[g]] > 0)
                gain = np.ones(3, np.float32)
                if seen.sum() > 500:
                    real = first[yy[g][seen], xx[g][seen]].astype(np.float32).mean(0)
                    mine = (col[g][seen] * ao[gi][seen] * shade[g][seen, None]).mean(0)
                    gain = np.clip(real / np.maximum(mine, 1), 0.7, 1.35).astype(np.float32)
            col[g] *= gain * ao[gi]
            img[yy, xx] = col * shade[:, None]
            writers[k].send(np.ascontiguousarray(np.clip(img, 0, 255).astype(np.uint8)).tobytes())
    for w in writers.values():
        w.close()
