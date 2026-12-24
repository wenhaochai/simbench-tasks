"""Software renderer (no OpenGL): table, towel textured from first.png, both arms, shadows.
Draws the recorded camera view and a second view from across the table."""
import numpy as np
import cv2
from scipy import sparse
from scipy.sparse.linalg import spsolve
import imageio_ffmpeg
import engine as E
from robotmodel import RobotModel

W, H = 640, 480
# direction towards the light (world frame), estimated from the gripper shadows in the videos
LIGHT = np.array([0.45, -0.05, 0.9])
LIGHT = LIGHT / np.linalg.norm(LIGHT)

def novel_camera():
    pos = np.array([1.13, -0.50, 0.66])
    target = np.array([0.36, 0.0, 0.03])
    fw = target - pos
    return E.Camera(pos, fw, (0, 0, -1), 640, 320, 240, 0.0)


# ---------------------------------------------------------------- background plate from frame 0
def harmonic_fill(img, hole):
    """fill `hole` with the smooth (Laplace) continuation of its surroundings"""
    out = img.astype(float).copy()
    ys, xs = np.nonzero(hole)
    n = len(ys)
    if n == 0:
        return img
    index = -np.ones(hole.shape, int)
    index[ys, xs] = np.arange(n)
    rows, cols, vals = [np.arange(n)], [np.arange(n)], []
    diag = np.zeros(n)
    rhs = np.zeros((n, img.shape[2]))
    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        yy, xx = ys + dy, xs + dx
        ok = (yy >= 0) & (yy < hole.shape[0]) & (xx >= 0) & (xx < hole.shape[1])
        diag[ok] += 1
        nb = np.full(n, -1)
        nb[ok] = index[yy[ok], xx[ok]]
        inside = nb >= 0
        rows.append(np.nonzero(inside)[0])
        cols.append(nb[inside])
        edge = ok & ~inside
        rhs[edge] += out[yy[edge], xx[edge]]
    vals = [np.maximum(diag, 1)] + [-np.ones(len(r)) for r in rows[1:]]
    A = sparse.csc_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))
    sol = spsolve(A, rhs)
    out[ys, xs] = sol.reshape(n, -1)
    return np.clip(out, 0, 255).astype(np.uint8)


def table_plate(first, mask, robot_mask):
    k = np.ones((3, 3), np.uint8)
    hole = cv2.dilate(mask, k, iterations=5) > 0
    hsv = cv2.cvtColor(first, cv2.COLOR_BGR2HSV)
    dark = (hsv[..., 2] < 75).astype(np.uint8)
    rob = cv2.dilate(robot_mask.astype(np.uint8), k, iterations=6) > 0
    above_rail = np.zeros((H, W), bool)
    above_rail[:H - 26] = True                # the static bar at the bottom stays in the plate
    hole |= rob & above_rail
    # cables hang from the arms: dark blobs that reach into the robot silhouette move with them
    _, lab = cv2.connectedComponents((dark * above_rail).astype(np.uint8), connectivity=8)
    touching = np.unique(lab[rob & (lab > 0)])
    hole |= cv2.dilate(np.isin(lab, touching[touching > 0]).astype(np.uint8), k, iterations=3) > 0
    plate = harmonic_fill(first, hole)
    # carry the seam between the two table boards through the filled region
    gray = cv2.cvtColor(first, cv2.COLOR_BGR2GRAY).astype(float)
    ys, xs = [], []
    for y in range(280, 440, 3):
        seg = gray[y, 300:370]
        base = cv2.blur(seg.reshape(1, -1), (15, 1)).ravel()
        d = base - seg
        i = int(np.argmax(d[6:-6])) + 6
        if d[i] > 6 and not hole[y, 300 + i]:
            ys.append(y)
            xs.append(300 + i)
    if len(ys) > 10:
        coef = np.polyfit(ys, xs, 1)
        for _ in range(2):
            keep = np.abs(np.polyval(coef, ys) - xs) < 4
            coef = np.polyfit(np.array(ys)[keep], np.array(xs)[keep], 1)
        line = np.zeros((H, W), np.float32)
        cv2.line(line, (int(np.polyval(coef, 0) * 16), 0), (int(np.polyval(coef, H) * 16), H * 16), 1.0, 1, cv2.LINE_AA, 4)
        line *= hole
        plate = np.clip(plate * (1 - 0.22 * line[..., None]), 0, 255).astype(np.uint8)
    rng = np.random.default_rng(0)
    noise = rng.normal(0, 1.2, (H, W, 1)) * hole[..., None]
    return np.clip(plate + noise, 0, 255).astype(np.uint8)


def table_layer(plate, cam, recorded):
    """the table as seen from `cam`; returns image and camera depth of the plane z=0"""
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    uv = np.stack([u, v], -1).astype(float)
    d = cam.rays(uv)
    with np.errstate(divide='ignore', invalid='ignore'):
        t = -cam.pos[2] / d[..., 2]
    hit = (t > 0) & np.isfinite(t)
    X = cam.pos + np.where(hit, t, 1.0)[..., None] * d
    onboard = hit & (X[..., 0] > -0.16) & (X[..., 0] < 1.05) & (np.abs(X[..., 1]) < 0.78)
    P = recorded.project(X)
    mean = plate[60:420, 120:520].reshape(-1, 3).mean(0)
    img = cv2.remap(plate, P[..., 0].astype(np.float32), P[..., 1].astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(float)
    # fade to the mean table colour outside what the recorded camera saw
    m = np.minimum.reduce([P[..., 0] - 2, W - 3 - P[..., 0], P[..., 1] - 2, 455 - P[..., 1]])
    a = np.clip(m / 40.0, 0, 1)[..., None]
    img = a * img + (1 - a) * mean
    bg = np.zeros((H, W, 3))
    bg[:] = (62, 58, 55)
    out = np.where(onboard[..., None], img, bg)
    depth = np.where(onboard, t, np.inf).astype(np.float32)
    return out, depth


# ---------------------------------------------------------------- geometry helpers
def vertex_normals(V, F):
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    out = np.zeros_like(V)
    for k in range(3):
        for j in range(3):
            out[:, j] += np.bincount(F[:, k], weights=n[:, j], minlength=len(V))
    return out / np.maximum(np.linalg.norm(out, axis=1), 1e-12)[:, None]


class Scene:
    def __init__(self, robot, mask, first, p, X):
        self.robot, self.p, self.X = robot, p, X
        self.model = RobotModel(p)
        rec = E.recorded_camera()
        self.rec = rec
        nf, nu, nv, _ = X.shape
        self.tri = E.grid_triangles(nu, nv)
        # texture coordinates of the towel: where each particle is seen in the first frame
        uv = rec.project(X[0].reshape(-1, 3))[:, :2]
        c = uv.mean(0)
        d = uv - c
        g = uv.reshape(nu, nv, 2)
        edge = np.zeros((nu, nv), bool)
        edge[0] = edge[-1] = edge[:, 0] = edge[:, -1] = True
        g[edge] -= 1.8 * (d / np.maximum(np.linalg.norm(d, axis=1), 1)[:, None]).reshape(nu, nv, 2)[edge]
        self.tex_uv = g.reshape(-1, 2)
        self.first = first
        self.nu, self.nv = nu, nv
        # arm pixels of the first frame (drawn shape or carved hull) are removed from the table picture
        d0 = E.RobotHull().depth(robot, 0, rec, p['a_open'])
        V, F, _ = self.model.mesh(robot, 0)
        E.raster(rec.project(V), F, d0)
        self.plate = table_plate(first, mask, np.isfinite(d0))
        self.cams = {'camera': rec, 'novel': novel_camera()}
        self.tables = {k: table_layer(self.plate, c, rec) for k, c in self.cams.items()}
        # light-space basis for the shadow map
        a = np.cross(LIGHT, (1, 0, 0))
        a /= np.linalg.norm(a)
        self.Lb = np.stack([a, np.cross(LIGHT, a), -LIGHT])

    def light_project(self, V):
        q = V @ self.Lb.T
        return np.stack([(q[:, 0] + 0.9) * 420, (q[:, 1] + 0.9) * 420, q[:, 2] + 20.0], 1)

    def frame_geometry(self, k):
        RV, RF, RC = self.model.mesh(self.robot, k)
        TV = self.X[k].reshape(-1, 3)
        V = np.concatenate([TV, RV])
        F = np.concatenate([self.tri, RF + len(TV)]).astype(np.int32)
        N = vertex_normals(V, F)
        smap = np.full((760, 760), np.inf, np.float32)
        E.raster(self.light_project(V), F, smap)
        return V, F, N, RC, len(TV), smap

    def draw(self, view, geom):
        V, F, N, RC, ncloth, smap = geom
        ncloth_tri = len(self.tri)
        cam = self.cams[view]
        table, tdepth = self.tables[view]
        P = cam.project(V)
        depth = tdepth.copy()
        # the towel lies on the table: give it priority over the plane
        depth[np.isfinite(depth)] += 0.004
        ids = -np.ones((H, W), np.int32)
        E.raster(P, F, depth, ids)
        img = table.copy()
        ys, xs = np.nonzero(ids >= 0)
        tid = ids[ys, xs]
        tri = F[tid]
        a, b, c = P[tri[:, 0]], P[tri[:, 1]], P[tri[:, 2]]
        den = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
        den = np.where(np.abs(den) < 1e-12, 1e-12, den)
        w1 = ((xs - a[:, 0]) * (c[:, 1] - a[:, 1]) - (ys - a[:, 1]) * (c[:, 0] - a[:, 0])) / den
        w2 = ((b[:, 0] - a[:, 0]) * (ys - a[:, 1]) - (b[:, 1] - a[:, 1]) * (xs - a[:, 0])) / den
        bw = np.clip(np.stack([1 - w1 - w2, w1, w2], 1), 0, 1) / np.stack([a[:, 2], b[:, 2], c[:, 2]], 1)
        bw /= bw.sum(1, keepdims=True)
        normal = np.einsum('ni,nij->nj', bw, N[tri])
        normal /= np.maximum(np.linalg.norm(normal, axis=1), 1e-9)[:, None]
        world = np.einsum('ni,nij->nj', bw, V[tri])
        viewdir = cam.pos - world
        viewdir /= np.linalg.norm(viewdir, axis=1)[:, None]
        flip = np.sign((normal * viewdir).sum(1))
        flip[flip == 0] = 1
        normal *= flip[:, None]

        # world position of every pixel (surfaces and bare table) for the shadow test
        full = np.zeros((H, W, 3))
        u, v = np.meshgrid(np.arange(W), np.arange(H))
        d = cam.rays(np.stack([u, v], -1).astype(float))
        tz = np.where(np.isfinite(tdepth), tdepth, 50.0)
        full[:] = cam.pos + tz[..., None] * d
        full[ys, xs] = world
        q = full.reshape(-1, 3) @ self.Lb.T
        su = np.clip(((q[:, 0] + 0.9) * 420).astype(int), 0, 759)
        sv = np.clip(((q[:, 1] + 0.9) * 420).astype(int), 0, 759)
        shadow = ((q[:, 2] + 20.0) > smap[sv, su] + 0.022).reshape(H, W).astype(np.float32)
        shadow = cv2.GaussianBlur(shadow, (0, 0), 2.6 if view == 'camera' else 1.8)

        col = np.zeros((len(ys), 3))
        towel = tid < ncloth_tri
        if towel.any():
            uvt = np.einsum('ni,nij->nj', bw[towel], self.tex_uv[tri[towel]])
            mx = uvt[:, 0].astype(np.float32)
            my = uvt[:, 1].astype(np.float32)
            n = len(mx)
            pad = (-n) % 1024
            mxx = np.pad(mx, (0, pad)).reshape(-1, 1024)
            myy = np.pad(my, (0, pad)).reshape(-1, 1024)
            tex = cv2.remap(self.first, mxx, myy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).reshape(-1, 3)[:n]
            lam = np.abs(normal[towel] @ LIGHT)
            shade = (0.50 + 0.50 * lam) / (0.50 + 0.50 * LIGHT[2])
            col[towel] = tex * np.clip(shade, 0.55, 1.08)[:, None]
        rob = ~towel
        if rob.any():
            base = np.einsum('ni,nij->nj', bw[rob], RC[tri[rob] - ncloth])
            nr = normal[rob]
            lam = np.clip(nr @ LIGHT, 0, 1)
            half = LIGHT + viewdir[rob]
            half /= np.linalg.norm(half, axis=1)[:, None]
            spec = np.clip((nr * half).sum(1), 0, 1) ** 24
            col[rob] = base * (0.66 + 0.46 * lam)[:, None] + (spec * 55)[:, None]
        img[ys, xs] = col
        # darken what the light cannot see
        soft = shadow[..., None]
        strength = np.full((H, W, 1), 0.36)
        rm = np.zeros((H, W), bool)
        rm[ys[rob], xs[rob]] = True
        strength[rm] = 0.0
        img = img * (1 - strength * soft)
        # thin dark rim where one surface passes in front of another, so that folds read clearly
        dz = depth.copy()
        dz[~np.isfinite(dz)] = 10.0
        step = cv2.dilate(dz, np.ones((3, 3), np.uint8)) - dz
        rim = (step > 0.0045) & (ids >= 0) & (ids < ncloth_tri)
        img[rim] *= 0.80
        return np.clip(img, 0, 255).astype(np.uint8)


class Video:
    def __init__(self, path, fps):
        self.w = imageio_ffmpeg.write_frames(path, (W, H), fps=fps, codec='libx264', pix_fmt_in='bgr24',
                                             pix_fmt_out='yuv420p', macro_block_size=8, quality=8,
                                             output_params=['-threads', '1'])
        self.w.send(None)

    def add(self, img):
        self.w.send(np.ascontiguousarray(img).tobytes())

    def close(self):
        self.w.close()


def render(robot, mask, first, p, X, outdir, fps=10, frames=None):
    scene = Scene(robot, mask, first, p, X)
    vids = {k: Video(f'{outdir}/{k}.mp4', fps) for k in ('camera', 'novel')}
    for k in (range(len(X)) if frames is None else frames):
        geom = scene.frame_geometry(k)
        for view, vid in vids.items():
            vid.add(scene.draw(view, geom))
    for v in vids.values():
        v.close()
