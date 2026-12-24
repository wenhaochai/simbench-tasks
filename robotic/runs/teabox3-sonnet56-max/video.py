"""camera.mp4 and novel.mp4: the simulated scene drawn with the numpy rasteriser of render.py.

Everything that looks like a photograph is taken from IN/first.png at run time: the background (robot and
box painted out) and the textures of the box faces that were visible at the start.
"""
import numpy as np
import cv2
import imageio_ffmpeg
import scene
import render

# far edge of the table in the recorded view: image columns, rows
TABLE_EDGE = ([0, 130, 200, 300, 415, 545, 640], [328, 327, 322, 320, 340, 366, 384])
LIGHT = np.array([0.35, -0.55, 0.76]) / np.linalg.norm([0.35, -0.55, 0.76])


class Camera:
    def __init__(self, pos, right, up, fwd, f, cx=320.0, cy=240.0, scale=2):
        self.pos, self.R = np.array(pos, float), np.array([right, up, fwd], float)
        self.f, self.cx, self.cy, self.s = f * scale, (cx + 0.5) * scale - 0.5, (cy + 0.5) * scale - 0.5, scale
        self.w, self.h = 640 * scale, 480 * scale

    def project(self, P):
        Q = (P - self.pos) @ self.R.T
        z = Q[:, 2]
        zs = np.where(np.abs(z) < 1e-6, 1e-6, z)
        return np.stack([self.cx + self.f * Q[:, 0] / zs, self.cy - self.f * Q[:, 1] / zs], 1), z

    @staticmethod
    def recorded(scale=2):
        r, u, f = scene.camera_axes()
        return Camera((0, 0, scene.CAM['hc']), r, u, f, scene.CAM['f'], scale=scale)

    @staticmethod
    def look_at(pos, target, f, scale=2):
        fwd = np.array(target, float) - pos
        fwd /= np.linalg.norm(fwd)
        right = np.cross(fwd, [0, 0, 1.0])
        right /= np.linalg.norm(right)
        return Camera(pos, right, np.cross(right, fwd), fwd, f, scale=scale)


class Drawing:
    """A list of parts that can be drawn with per-pixel texture lookup and simple shading."""

    def __init__(self, parts, textures=None, ref=None, textured=None):
        self.parts = parts
        self.mesh = render.merge(parts)
        V, T, pid, _ = self.mesh
        self.color = np.array([p.color for p in parts])
        self.textures, self.ref = textures, ref
        self.textured = np.zeros(len(T), bool) if textured is None else textured

    def draw(self, cam, canvas, xpos, xmat, mirror=False, lit=True):
        """Returns (image, mask of drawn pixels)."""
        V, T, pid, vbody = self.mesh
        W = render.world_vertices(self.mesh, xpos, xmat)
        if mirror:
            W = W * np.array([1, 1, -1])
        uv, z = cam.project(W)
        xy, zz = uv[T], z[T]
        lo, hi = xy.min(1), xy.max(1)
        ok = (zz > 0.04).all(1) & (hi[:, 0] >= 0) & (lo[:, 0] < cam.w) & (hi[:, 1] >= 0) & (lo[:, 1] < cam.h)
        side = render.facing(xy)
        sel = np.nonzero(ok & ((side < 0) if mirror else (side > 0)))[0]  # a mirror image turns the winding
        out = canvas.copy()
        hit = np.zeros((cam.h, cam.w), bool)
        if not len(sel):
            return out, hit
        tri = render.raster(xy[sel], 1.0 / zz[sel], (0, 0, cam.w, cam.h))
        hit = tri >= 0
        t = sel[tri[hit]]
        py, px = np.nonzero(hit)
        # flat (Lambert) colour per triangle; meshes are convex, so orient the normal toward the viewer
        P = W[T]
        n = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
        view = cam.pos - P.mean(1)
        n *= np.sign(np.einsum('ij,ij->i', n, view) + 1e-12)[:, None]
        diffuse = np.clip(n @ LIGHT, 0, 1)
        shade = (0.62 + 0.55 * diffuse) if lit else np.ones(len(T))
        col = self.color[pid] * shade[:, None]
        dark = (self.color[pid].max(1) < 60)[:, None]  # black parts are told apart by their sheen
        col = np.clip(col + dark * (18 * diffuse ** 2 + 4 * np.clip(n[:, 0] + 0.3, 0, 1))[:, None], 0, 255)
        pix = col[t]
        tex = self.textured[t]
        if tex.any() and self.textures is not None:
            tt = t[tex]
            a = xy[tt, 0]
            e1, e2 = xy[tt, 1] - a, xy[tt, 2] - a
            dx, dy = px[tex] - a[:, 0], py[tex] - a[:, 1]
            det = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
            l1 = (dx * e2[:, 1] - dy * e2[:, 0]) / det
            l2 = (dy * e1[:, 0] - dx * e1[:, 1]) / det
            iz = 1.0 / zz[tt]
            w = np.stack([(1 - l1 - l2) * iz[:, 0], l1 * iz[:, 1], l2 * iz[:, 2]], 1)
            w /= w.sum(1, keepdims=True)
            X = np.einsum('ij,ijk->ik', w, V[T[tt]])  # body coordinates of the pixel
            names = np.array([p.tex or '' for p in self.parts])[pid[tt]]
            vals = pix[tex]
            for name, (b, img) in self.textures.items():
                m = names == name
                if not m.any():
                    continue
                Xr = X[m] @ self.ref[1][b].T + self.ref[0][b]  # where that point was in the first frame
                q = scene.project(Xr)[0].astype(np.float32)
                k = (len(q) + 4095) // 4096
                mx = np.zeros((k, 4096), np.float32)
                my = np.zeros((k, 4096), np.float32)
                mx.flat[:len(q)], my.flat[:len(q)] = q[:, 0], q[:, 1]
                s = cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
                vals[m] = s.reshape(-1, 3)[:len(q)]
            pix[tex] = vals
        out[hit] = pix.astype(np.uint8)
        return out, hit


def environment():
    """Table, wall, shelf and plant, used for the second viewpoint (the recorded view uses the photograph)."""
    parts = []

    def box(lo, hi, color):
        parts.append(render.Part(None, render.box_mesh(lo, hi), color, group='env'))

    xs, ys = np.linspace(-0.50, 0.52, 13), np.linspace(0.06, 0.71, 9)
    for i in range(len(xs) - 1):
        for j in range(len(ys) - 1):
            box((xs[i], ys[j], -0.022), (xs[i + 1], ys[j + 1], -0.0008), (44, 35, 30))
    for i in range(8):
        x0 = -0.75 + i * 0.1875
        for j in range(5):
            z0 = -0.3 + j * 0.2
            box((x0, 0.742, z0), (x0 + 0.1875, 0.752, z0 + 0.2), (190, 170, 158))
    box((0.105, 0.738, -0.3), (0.25, 0.742, 0.55), (178, 160, 149))          # door frame seen on the wall
    box((0.103, 0.737, -0.3), (0.106, 0.742, 0.55), (140, 126, 118))
    box((-0.165, 0.650, 0.166), (-0.052, 0.742, 0.180), (112, 134, 165))     # shelf board
    for a, b in (((-0.054, 0.652, 0.173), (-0.085, 0.74, 0.255)), ((-0.165, 0.652, 0.168), (-0.054, 0.652, 0.168))):
        parts.append(render.Part(None, render.tube(a, b, 0.0028), (20, 20, 20), group='env'))
    ang = np.linspace(0, 2 * np.pi, 13)[:-1]
    parts.append(render.Part(None, render.prism([(-0.108 + 0.023 * np.cos(a), 0.695 + 0.023 * np.sin(a)) for a in ang],
                                                0.195, 0.243, 2), (24, 22, 22), group='env'))
    for i in range(4):
        parts.append(render.Part(None, render.tube((-0.122 + 0.009 * i, 0.690, 0.180), (-0.122 + 0.009 * i, 0.690, 0.196),
                                                   0.002), (25, 25, 25), group='env'))
    rng = np.random.default_rng(3)
    for _ in range(26):
        c = np.array([-0.108, 0.695, 0.258]) + rng.normal(0, [0.016, 0.012, 0.009])
        d = rng.normal(0, 1, 3)
        d /= np.linalg.norm(d)
        parts.append(render.Part(None, render.tube(c - 0.007 * d, c + 0.007 * d, 0.0042, 5),
                                 (40, 78 + int(rng.integers(0, 40)), 48), group='env'))
    return parts


def clean_background(first, hole_robot, hole_box):
    """The first frame without robot and box: the holes are filled with smooth fits to the wall and the table."""
    edge = np.interp(np.arange(640), *TABLE_EDGE)
    yy, xx = np.mgrid[0:480, 0:640]
    table = yy > edge[None, :]
    hole = hole_robot | hole_box
    bg = first.astype(np.float32)
    gray = cv2.cvtColor(first, cv2.COLOR_BGR2GRAY)
    orange_ok = cv2.cvtColor(first, cv2.COLOR_BGR2HSV)[..., 1] < 150
    shelf = (xx > 165) & (xx < 285) & (yy > 55) & (yy < 180)

    def basis(x, y, order):
        x, y = x / 320.0 - 1, y / 240.0 - 1
        terms = [np.ones_like(x), x, y] + ([x * x, x * y, y * y, y * y * y, x * x * x] if order > 1 else [])
        return np.stack(terms, 1)

    # the wall has a door frame at x = 415 and x = 545, so it is fitted in three panels; the two narrow ones
    # are almost wholly behind the arm and only get a plane, which cannot run away when extrapolated
    wall = ~table & (yy < edge[None, :] - 3) & ~hole & ~shelf & (gray > 90) & orange_ok
    for x0, x1, order in ((0, 415, 2), (415, 545, 1), (545, 640, 1)):
        col = (xx >= x0) & (xx < x1)
        todo, src = hole & ~table & col, wall & col
        if not todo.any() or src.sum() < 50:
            continue
        sel = np.flatnonzero(src)[::7]
        seen = bg.reshape(-1, 3)[sel]
        coef = np.linalg.lstsq(basis(xx.flat[sel].astype(float), yy.flat[sel].astype(float), order), seen, rcond=None)[0]
        t = np.flatnonzero(col & ~table)
        fit = np.zeros((480, 640, 3), np.float32)
        fit.reshape(-1, 3)[t] = np.clip(basis(xx.flat[t].astype(float), yy.flat[t].astype(float), order) @ coef,
                                        np.percentile(seen, 1, axis=0), np.percentile(seen, 99, axis=0))
        # carry what the fit misses across the hole, so that no outline of it remains
        rest = np.where(src[..., None], first - fit, 0) + 128
        rest = cv2.inpaint(np.clip(rest, 0, 255).astype(np.uint8), (col & ~src).astype(np.uint8), 9, cv2.INPAINT_TELEA)
        rest = cv2.GaussianBlur(rest.astype(np.float32) - 128, (0, 0), 6)
        bg[todo] = (fit + rest)[todo]
    # table: interpolate along lines parallel to its far edge
    columns = np.arange(640)
    for d in range(1, 160):
        y = np.round(edge + d).astype(int)
        inside = y < 480
        clean = inside & ~hole[np.minimum(y, 479), columns]
        todo = inside & hole[np.minimum(y, 479), columns]
        if not todo.any() or clean.sum() < 20:
            continue
        for c in range(3):
            line = np.interp(columns[todo], columns[clean], first[y[clean], columns[clean], c].astype(np.float32))
            bg[y[todo], columns[todo], c] = line
    low = hole & table
    bg = np.where(low[..., None], cv2.blur(bg, (7, 3)), bg)
    bg = np.clip(bg, 0, 255).astype(np.uint8)
    soft = cv2.GaussianBlur(bg, (5, 5), 0)
    seam = hole & ~(cv2.erode(hole.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
    bg[seam] = soft[seam]
    grain = np.random.default_rng(0).normal(0, 0.8, bg.shape)
    bg[hole] = np.clip(bg[hole] + grain[hole], 0, 255).astype(np.uint8)
    return bg


def write_video(path, frames):
    w = imageio_ffmpeg.write_frames(path, (640, 480), fps=10, codec='libx264', pix_fmt_in='bgr24',
                                    output_params=['-crf', '18', '-preset', 'veryfast', '-threads', '1'],
                                    macro_block_size=16)
    w.send(None)
    for f in frames:
        w.send(np.ascontiguousarray(f))
    w.close()


class VideoRenderer:
    def __init__(self, P, first, states, supersample=2):
        self.P, self.states, self.ss = P, states, supersample
        xpos0, xmat0 = states['xpos'][0], states['xmat'][0]
        obj = render.object_parts(P, full=True)
        rob = render.robot_parts(full=True)
        rec = Camera.recorded(scale=1)

        # which pixels of the first frame belong to what
        all0 = render.merge(obj + rob)
        W = render.world_vertices(all0, xpos0, xmat0)
        uv, z = rec.project(W)
        T, pid = all0[1], all0[2]
        tri = render.raster(uv[T], 1.0 / z[T], (0, 0, 640, 480))
        part_of = np.where(tri >= 0, pid[np.clip(tri, 0, None)], -1)
        is_robot = np.isin(part_of, np.arange(len(obj), len(obj) + len(rob)))
        is_cord = np.isin(part_of, [i for i, p in enumerate(obj) if p.group == 'cord'])
        is_box = (part_of >= 0) & ~is_robot
        k = np.ones((3, 3), np.uint8)
        # the model silhouette, grown, plus anything orange or black next to it (cables, screw heads)
        hsv = cv2.cvtColor(first, cv2.COLOR_BGR2HSV)
        stray = (hsv[..., 2] < 70) | (((hsv[..., 0] < 15) | (hsv[..., 0] > 170)) & (hsv[..., 1] > 120))
        near = cv2.dilate(is_robot.astype(np.uint8), k, iterations=14) > 0
        hole_robot = cv2.dilate((is_robot | (stray & near)).astype(np.uint8), k, iterations=6) > 0
        hole_box = cv2.dilate(is_box.astype(np.uint8), k, iterations=5) > 0
        self.background = clean_background(first, hole_robot, hole_box)
        cord_hole = cv2.dilate(is_cord.astype(np.uint8), k, iterations=3)
        nocord = cv2.inpaint(first, cord_hole * 255, 4, cv2.INPAINT_TELEA)

        # textured triangles: those that show a fair part of themselves in the first frame
        textures = {'box': (scene.BODIES.index('box'), nocord), 'door': (scene.BODIES.index('door'), nocord)}
        nobj = sum(len(p.T) for p in obj)
        seen = np.bincount(tri[tri >= 0], minlength=len(T))[:nobj]
        a, b = uv[T[:nobj, 1]] - uv[T[:nobj, 0]], uv[T[:nobj, 2]] - uv[T[:nobj, 0]]
        area = 0.5 * np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])
        cen = uv[T[:nobj]].mean(1)
        inside = (cen[:, 0] > -200) & (cen[:, 0] < 840)
        has_tex = np.array([p.tex is not None for p in obj])[pid[:nobj]]
        visible_part = np.zeros(nobj)
        for i in np.nonzero(has_tex & (area > 30) & inside)[0]:
            # fraction of the on-screen part of the triangle that is not hidden by something else
            own = render.raster(uv[T[i:i + 1]], 1.0 / z[T[i:i + 1]], (0, 0, 640, 480))
            visible_part[i] = seen[i] / max((own >= 0).sum(), 1)
        textured = visible_part > 0.45
        ref = (xpos0, xmat0)
        self.objects = Drawing(obj, textures, ref, textured)
        rtex = np.zeros(len(render.merge(rob)[1]), bool)
        self.robot = Drawing(rob, None, None, rtex)
        self.both = Drawing(obj + rob, textures, ref, np.r_[textured, rtex])
        self.env = Drawing(environment())

    def recorded_view(self, k):
        s = self.ss
        cam = Camera.recorded(scale=s)
        canvas = cv2.resize(self.background, (640 * s, 480 * s), interpolation=cv2.INTER_LINEAR)
        # the glossy table mirrors the arm; the reflection of the box is already in the photograph
        mirrored, mh = self.robot.draw(cam, canvas, self.states['xpos'][k], self.states['xmat'][k], mirror=True)
        yy, xx = np.mgrid[0:cam.h, 0:cam.w]
        m = mh & (yy / s > np.interp(xx / s, *TABLE_EDGE))
        canvas[m] = (0.7 * canvas[m] + 0.3 * mirrored[m]).astype(np.uint8)
        img, hit = self.both.draw(cam, canvas, self.states['xpos'][k], self.states['xmat'][k])
        return cv2.resize(img, (640, 480), interpolation=cv2.INTER_AREA)

    def novel_view(self, k):
        s = self.ss
        if not hasattr(self, '_novel'):
            cam = Camera.look_at(np.array([0.40, -0.02, 0.36]), np.array([-0.005, 0.445, 0.095]), 680, scale=s)
            sky = np.full((cam.h, cam.w, 3), (150, 135, 126), np.uint8)
            base, hit = self.env.draw(cam, sky, self.states['xpos'][0], self.states['xmat'][0])
            zero = self.states['xpos'][0]
            top, table = self._table_pixels(cam)
            self._novel = (cam, base, table)
        cam, base, table = self._novel
        x, R = self.states['xpos'][k], self.states['xmat'][k]
        # faint mirror image in the glossy table top
        mirrored, mh = self.both.draw(cam, base, x, R, mirror=True)
        canvas = base.copy()
        m = mh & table
        canvas[m] = (0.80 * base[m] + 0.20 * mirrored[m]).astype(np.uint8)
        img, _ = self.both.draw(cam, canvas, x, R)
        return cv2.resize(img, (640, 480), interpolation=cv2.INTER_AREA)

    def _table_pixels(self, cam):
        n = sum(1 for p in self.env.parts if np.allclose(p.color, (44, 35, 30)))
        mesh = render.merge(self.env.parts)
        W = mesh[0]
        uv, z = cam.project(W)
        T, pid = mesh[1], mesh[2]
        ok = (z[T] > 0.04).all(1)
        tri = render.raster(uv[T[ok]], 1.0 / z[T[ok]], (0, 0, cam.w, cam.h))
        part = np.where(tri >= 0, pid[ok][np.clip(tri, 0, None)], -1)
        return part, (part >= 0) & (part < n)


def render_videos(P, first, states, out_dir):
    n = len(states['theta'])
    # very long recordings are drawn without supersampling, to stay inside the time limit
    V = VideoRenderer(P, first, states, supersample=2 if n <= 600 else 1)
    write_video(f'{out_dir}/camera.mp4', (V.recorded_view(k) for k in range(n)))
    write_video(f'{out_dir}/novel.mp4', (V.novel_view(k) for k in range(n)))
