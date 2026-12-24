"""camera.mp4 (the recorded viewpoint) and novel.mp4 (another one).

Static surfaces take their look from first.png, the only picture the simulator is given: it is projected back
onto the kitchen model, after the pot and the robot have been painted out with the model's colours.
Moving things (hand, arm, pot) are drawn from their meshes at the simulated poses.
"""
import os

import cv2
import imageio_ffmpeg
import numpy as np
from scipy import ndimage, sparse
from scipy.sparse.linalg import spsolve

import scene as sc
from raster import Camera, rasterise

SS = 3
LIGHT = np.array([-0.25, -0.55, 0.80]) / np.linalg.norm([-0.25, -0.55, 0.80])


# ---------------------------------------------------------------- shading
def vertex_normals(V, F):
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    fn = np.cross(b - a, c - a)
    area = np.linalg.norm(fn, axis=1)
    fn = fn / np.maximum(area, 1e-12)[:, None]
    # merge coincident vertices so that lofted rings shade smoothly
    _, idx = np.unique(np.round(V, 4), axis=0, return_inverse=True)
    idx = idx.ravel()
    acc = np.zeros((idx.max() + 1, 3))
    for k in range(3):
        np.add.at(acc, idx[F[:, k]], fn * area[:, None])          # winding is consistent within each part
    vn = acc[idx]
    vn /= np.maximum(np.linalg.norm(vn, axis=1), 1e-12)[:, None]
    corner = vn[F]                                             # (M,3,3)
    dot = np.sum(corner * fn[:, None, :], 2)
    corner = corner * np.sign(dot + 1e-12)[..., None]
    hard = np.abs(dot) < 0.75                                  # keep real edges sharp
    corner[hard] = np.repeat(fn[:, None, :], 3, 1)[hard]
    return corner, fn


def shade_pixels(cam, V, F, colours, face_ids, pix_y, pix_x, gloss=0.0):
    """colour of the pixels (pix_y, pix_x) that show faces face_ids of the mesh"""
    corner, fn = vertex_normals(V, F)
    uv, z = cam.project(V)
    t = uv[F[face_ids]]
    px, py = pix_x.astype(float), pix_y.astype(float)
    area = (t[:, 1, 0] - t[:, 0, 0]) * (t[:, 2, 1] - t[:, 0, 1]) - (t[:, 1, 1] - t[:, 0, 1]) * (t[:, 2, 0] - t[:, 0, 0])
    area = np.where(np.abs(area) < 1e-12, 1e-12, area)
    b1 = ((px - t[:, 0, 0]) * (t[:, 2, 1] - t[:, 0, 1]) - (py - t[:, 0, 1]) * (t[:, 2, 0] - t[:, 0, 0])) / area
    b2 = ((t[:, 1, 0] - t[:, 0, 0]) * (py - t[:, 0, 1]) - (t[:, 1, 1] - t[:, 0, 1]) * (px - t[:, 0, 0])) / area
    b1, b2 = np.clip(b1, 0, 1), np.clip(b2, 0, 1)
    bary = np.stack([np.clip(1 - b1 - b2, 0, 1), b1, b2], 1)
    n = np.einsum('ij,ijk->ik', bary, corner[face_ids])
    n /= np.maximum(np.linalg.norm(n, axis=1), 1e-12)[:, None]
    view = cam.centre - V[F[face_ids]].mean(1)
    view /= np.linalg.norm(view, axis=1)[:, None]
    n = n * np.where(np.sum(n * view, 1) < 0, -1.0, 1.0)[:, None]
    diffuse = np.clip(n @ LIGHT, 0, 1)
    k = 0.64 + 0.42 * diffuse + 0.08 * n[:, 2]
    half = LIGHT + view
    half /= np.linalg.norm(half, axis=1)[:, None]
    spec = gloss * np.clip(np.sum(n * half, 1), 0, 1) ** 30
    return np.clip(colours[face_ids] * k[:, None] + 255 * spec[:, None], 0, 255)


# ---------------------------------------------------------------- painting out what moves
def _local_median(values, known, key, r=3):
    """known pixels become the median of the known pixels of their surface around them (thin highlights and
    slightly misplaced lines would otherwise be smeared over the whole hole)"""
    y, x = np.nonzero(known)
    dy, dx = [d.ravel() for d in np.mgrid[-r:r + 1, -r:r + 1]]
    yy = np.clip(y[:, None] + dy, 0, key.shape[0] - 1)
    xx = np.clip(x[:, None] + dx, 0, key.shape[1] - 1)
    use = known[yy, xx] & (key[yy, xx] == key[y, x][:, None])
    out = values.copy()
    for start in range(0, len(y), 4000):
        sl = slice(start, start + 4000)
        near = np.where(use[sl][..., None], values[yy[sl], xx[sl]], np.nan)
        out[y[sl], x[sl]] = np.nanmedian(near, 1)
    return out


def _smooth_fill(values, known, key, prior):
    """every unknown pixel becomes the mean of its neighbours on the same surface (Laplace's equation), with
    the known pixels as boundary values.  Surfaces without any known pixel get their prior."""
    H, W = key.shape
    uy, ux = np.nonzero(~known)
    index = np.full((H, W), -1)
    index[uy, ux] = np.arange(len(uy))
    diag = np.full(len(uy), 1e-4)
    rhs = 1e-4 * prior[key[uy, ux]]
    rows, cols = [], []
    for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        y, x = uy + dy, ux + dx
        i = np.flatnonzero((y >= 0) & (y < H) & (x >= 0) & (x < W))
        i = i[key[y[i], x[i]] == key[uy[i], ux[i]]]
        diag[i] += 1
        boundary = known[y[i], x[i]]
        rhs[i[boundary]] += values[y[i[boundary]], x[i[boundary]]]
        rows.append(i[~boundary])
        cols.append(index[y[i[~boundary]], x[i[~boundary]]])
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    A = sparse.csc_matrix((-np.ones(len(rows)), (rows, cols)), shape=(len(uy), len(uy))) + sparse.diags(diag)
    out = values.copy()
    out[uy, ux] = spsolve(A.tocsc(), rhs)
    return out


def clean_plate(img, hole, V, F, C, G, buf, fine):
    """the photo without robot and pot, at SS times its size.  The kitchen model supplies the structure (edges,
    burners); the difference between photo and model is continued smoothly into the hole, surface by surface"""
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    surface = G * 3 + np.argmax(np.abs(np.cross(b - a, c - a)), 1)      # kitchen part and the way it faces
    none = surface.max() + 1
    key = np.where(buf.face >= 0, surface[np.maximum(buf.face, 0)], none)
    key_fine = np.where(fine.face >= 0, surface[np.maximum(fine.face, 0)], none)
    background = np.array([50.0, 62.0, 68.0])
    base = np.where((buf.face >= 0)[..., None], C[np.maximum(buf.face, 0)], background)
    base_fine = np.where((fine.face >= 0)[..., None], C[np.maximum(fine.face, 0)], background)
    residual = img - base

    kernel = np.ones((3, 3), np.uint8)
    pad = np.pad(key, 1, mode='edge')
    inner = (pad[:-2, 1:-1] == key) & (pad[2:, 1:-1] == key) & (pad[1:-1, :-2] == key) & (pad[1:-1, 2:] == key)
    known = inner & ~(cv2.dilate(hole.astype(np.uint8), kernel, iterations=2) > 0)  # edges and halos are mixtures
    prior = np.zeros((none + 1, 3))
    for k in np.unique(key):
        own = known & (key == k)
        if own.any():
            prior[k] = np.median(residual[own], 0)
            error = np.abs(residual - prior[k]).mean(2)
            limit = max(3 * np.median(error[own]), 18.0)
            known &= ~((key == k) & (error > limit))                        # reflections, misplaced edges
    filled = _smooth_fill(_local_median(residual, known, key), known, key, prior)

    H, W = fine.face.shape
    shade = np.zeros((H, W, 3))
    for k in np.unique(key_fine):
        sel = key_fine == k
        own = key == k
        if own.any():
            iy, ix = ndimage.distance_transform_edt(~own, return_distances=False, return_indices=True)
            layer = cv2.resize(filled[iy, ix].astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
            shade[sel] = layer[sel]
    soft = cv2.resize(hole.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
    soft = np.clip(cv2.GaussianBlur(soft, (0, 0), 0.8 * W / img.shape[1]) * 1.6, 0, 1)[..., None]
    photo = cv2.resize(img.astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)
    return np.clip(photo * (1 - soft) + (base_fine + shade) * soft, 0, 255)


# ---------------------------------------------------------------- appearance from the first frame
def room_light(pos):
    """fitted on the dev videos: the pot looks darker towards the sink end of the worktop"""
    return 1.0 - 0.15 * np.clip((pos[0] - 3.5) / 1.6, 0.0, 1.0)


class Look:
    def __init__(self, image, mask, robot0, pose0):
        cam1, cam = sc.CAMERA.scaled(1), sc.CAMERA.scaled(SS)
        img = image.astype(float)
        V, F, C, G = sc.static_mesh()
        buf = rasterise(cam1, V, F)
        kernel = np.ones((3, 3), np.uint8)
        # the photo shows the robot where this motion starts; if the motion was changed, it is at its usual
        # waiting place instead.  Paint out both, and take the robot's brightness from the one that looks white
        home = np.array(sc.HOME[0]) + sc.TOOL_OFFSET, sc.HOME[1], None
        robot_px = np.zeros(mask.shape, bool)
        brightest = -1.0
        for pose in (robot0, home):
            hv, hf, hc, _ = sc.robot_mesh(*pose)
            robot = rasterise(cam1, hv, hf)
            seen = (robot.face >= 0) & (robot.invz > buf.invz - 1e-9)
            robot_px |= cv2.dilate(seen.astype(np.uint8), kernel, iterations=2) > 0
            white = seen & (hc[np.maximum(robot.face, 0)].mean(-1) > 200)
            score = float(np.median(img[white])) if white.sum() > 40 else 0.0
            if score > brightest:
                brightest, shown = score, pose
        hole = robot_px | (cv2.dilate(mask.astype(np.uint8), kernel, iterations=2) > 0)
        group = np.where(buf.face >= 0, G[np.maximum(buf.face, 0)], 0)
        # match the model colour of every surface group to what the camera saw
        C = C.copy()
        for g in np.unique(G):
            sel = (group == g) & ~hole
            faces = np.flatnonzero(G == g)
            if sel.sum() < 30:
                continue
            offset = np.median(img[sel], 0) - np.median(C[buf.face[sel]], 0)
            C[faces] = np.clip(C[faces] + np.clip(offset, -60, 60), 0, 255)
        self.V, self.F, self.C, self.G = V, F, C, G
        # for the other viewpoint: how brightness varies across each surface, as a plane fit in 3D
        world = cam1.centre + cam1.rays() / np.maximum(buf.invz, 1e-9)[..., None]
        self.gradient = {}
        for g in np.unique(group[~hole]):
            sel = (group == g) & ~hole
            if g == 0 or sel.sum() < 150:
                continue
            A = np.c_[np.ones(sel.sum()), world[sel]]
            residual = img[sel] - C[buf.face[sel]]
            keep = np.ones(len(A), bool)
            for _ in range(3):
                coef = np.linalg.lstsq(A[keep], residual[keep], rcond=None)[0]
                error = np.abs(residual - A @ coef).mean(1)
                keep = error <= max(np.percentile(error, 70), 4.0)
            lo, hi = np.percentile(residual[keep], [3, 97], axis=0)
            self.gradient[g] = (coef, lo, hi)
        self.plate = clean_plate(img, hole, V, F, C, G, buf, rasterise(cam, V, F))
        self.robot_gain = np.ones(3)
        pv, pf, pc, _ = sc.pot_mesh()
        is_wood = pc[:, 0] - pc[:, 2] > 20
        self.pot = (pv, pf, pc)
        self.pot_light = room_light(pose0[0])
        self._calibrate(img, mask, shown, pose0, is_wood)

    def _calibrate(self, img, mask, robot0, pose0, is_wood):
        """scale the mesh colours so that the robot and pot drawn at the start look like those in the photo"""
        cam = sc.CAMERA.scaled(SS)
        rv, rf, rc, _ = sc.robot_mesh(*robot0)
        pv, pf, pc = self.pot
        pos, R = pose0
        for name, V, F, C, groups in (('robot', rv, rf, rc, (('white', rc.mean(1) > 200),)),
                                      ('pot', pv @ R.T + pos, pf, pc, (('blue', ~is_wood), ('wood', is_wood)))):
            buf = rasterise(cam, V, F)
            ys, xs = np.nonzero(buf.face >= 0)
            if len(ys) == 0:
                continue
            drawn = np.zeros(cam.shape + (3,), np.float32)
            drawn[ys, xs] = shade_pixels(cam, V, F, C, buf.face[ys, xs], ys, xs)
            small = cv2.resize(drawn, (224, 224), interpolation=cv2.INTER_AREA)
            for part, select in groups:
                layer = np.zeros(cam.shape, np.float32)
                layer[ys, xs] = select[buf.face[ys, xs]]
                cover = cv2.resize(layer, (224, 224), interpolation=cv2.INTER_AREA) > 0.9
                if name == 'pot':
                    diff = img[..., 0] - img[..., 2]
                    cover &= mask & ((diff < -12) if part == 'blue' else (diff > 12))
                if cover.sum() < 12:
                    continue
                gain = np.clip(np.median(img[cover], 0) / np.maximum(np.median(small[cover], 0), 1), 0.75, 1.45)
                if name == 'robot':
                    self.robot_gain = gain
                else:
                    pc = pc.copy()
                    pc[select] = np.clip(pc[select] * gain, 0, 255)
                    self.pot = (self.pot[0], pf, pc)


def robot_colours(colours, gain):
    """apply the measured brightness to the white parts only"""
    out = colours.copy()
    white = colours.mean(1) > 200
    out[white] = np.clip(out[white] * gain, 0, 255)
    return out


# ---------------------------------------------------------------- views
class View:
    """one viewpoint: static layer (colour, depth, world position) computed once"""

    def __init__(self, look, cam, original):
        self.look, self.cam, self.original = look, cam, original
        self.static = rasterise(cam, look.V, look.F)
        H, W = cam.shape
        rays = cam.rays()
        z = np.where(self.static.invz > 0, 1 / np.maximum(self.static.invz, 1e-9), np.nan)
        self.world = cam.centre + rays * z[..., None]
        if original:
            colour = look.plate
        else:
            colour = self._modelled()
        self.colour = np.clip(colour, 0, 255)

    def _modelled(self):
        """static layer for a viewpoint the recorded camera did not have"""
        look, cam = self.look, self.cam
        H, W = cam.shape
        colour = np.zeros((H, W, 3))
        colour[:] = (44, 52, 60)
        ys, xs = np.nonzero(self.static.face >= 0)
        faces = self.static.face[ys, xs]
        lit = shade_pixels(cam, look.V, look.F, look.C, faces, ys, xs, gloss=0.06)
        flat = look.C[faces].copy()
        groups = look.G[faces]
        pts = self.world[ys, xs]
        for g, (coef, lo, hi) in look.gradient.items():
            sel = groups == g
            flat[sel] += np.clip(np.c_[np.ones(sel.sum()), pts[sel]] @ coef, lo, hi)
        a, b, c = look.V[look.F[faces, 0]], look.V[look.F[faces, 1]], look.V[look.F[faces, 2]]
        n = np.cross(b - a, c - a)
        n /= np.maximum(np.linalg.norm(n, axis=1), 1e-12)[:, None]
        facing_up = np.abs(n[:, 2])
        flat *= (0.84 + 0.16 * facing_up)[:, None]                 # walls a little darker than tops
        rounded = np.isin(groups, (sc.G_FAUCET, sc.G_HANDLE))
        flat[rounded] = lit[rounded]
        colour[ys, xs] = np.clip(flat, 0, 255)
        return colour

    def _shadow(self, pos):
        """soft shadow of the pot on whatever lies below it"""
        w = self.world
        dz = pos[2] + 0.15 - w[..., 2]
        sel = (dz > 0) & (np.abs(w[..., 0] - pos[0]) < 2.5) & (np.abs(w[..., 1] - pos[1]) < 2.5)
        factor = np.ones(w.shape[:2])
        p = w[sel]
        h = dz[sel]
        q = p[:, :2] + LIGHT[:2] / LIGHT[2] * h[:, None] * 0.5
        d = np.linalg.norm(q - pos[:2], axis=1)
        blur = 0.10 + 0.14 * h
        cover = np.clip((sc.POT['R'] + blur - d) / (2 * blur), 0, 1)
        factor[sel] = 1 - 0.36 * cover / (1 + 0.45 * np.maximum(h - 0.15, 0))
        return factor

    def frame(self, robot, pos, R):
        look, cam = self.look, self.cam
        img = self.colour * self._shadow(pos)[..., None]
        rv, rf, rc, _ = sc.robot_mesh(*robot)
        rc = robot_colours(rc, look.robot_gain)
        pv, pf, pc = look.pot
        pv = pv @ R.T + pos
        pc = np.clip(pc * (room_light(pos) / look.pot_light), 0, 255)
        buf = self.static.copy()
        n_static, n_robot = len(look.F), len(rf)
        rasterise(cam, rv, rf, buf, n_static)
        rasterise(cam, pv, pf, buf, n_static + n_robot)
        for V, F, C, lo, gloss in ((rv, rf, rc, n_static, 0.10), (pv, pf, pc, n_static + n_robot, 0.05)):
            ys, xs = np.nonzero((buf.face >= lo) & (buf.face < lo + len(F)))
            if len(ys):
                img[ys, xs] = shade_pixels(cam, V, F, C, buf.face[ys, xs] - lo, ys, xs, gloss)
        out = cv2.resize(img.astype(np.float32), (cam.width, cam.height), interpolation=cv2.INTER_AREA)
        return np.clip(out + 0.5, 0, 255).astype(np.uint8)


def novel_camera(size=448):
    """from further right and higher than the recorded camera, looking at the worktop"""
    target = np.array([3.1, 2.0, 1.25])
    azimuth, elevation, distance = np.radians(50), np.radians(33), 14.5
    eye = target + distance * np.array([np.sin(azimuth) * np.cos(elevation), -np.cos(azimuth) * np.cos(elevation),
                                        np.sin(elevation)])
    forward = target - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    R = np.stack([right, down, forward])
    f = 1.8 * size
    return Camera(R, -R @ eye, f, f, (size - 1) / 2, (size - 1) / 2, 0.0, size, size, 2)


def _writer(path, size):
    w = imageio_ffmpeg.write_frames(path, size, fps=5, codec='libx264', pix_fmt_in='rgb24', pix_fmt_out='yuv420p',
                                    output_params=['-crf', '16', '-preset', 'medium', '-threads', '1'])
    w.send(None)
    return w


def write_videos(out_dir, t, robot, poses, image, mask):
    """robot: per frame (finger tip position, opening, turn)"""
    look = Look(image, mask, robot[0], poses[0])
    for name, view in (('camera.mp4', View(look, sc.CAMERA.scaled(SS), True)),
                       ('novel.mp4', View(look, novel_camera(), False))):
        size = (view.cam.width, view.cam.height)
        writer = _writer(os.path.join(out_dir, name), size)
        for k, (pos, R) in enumerate(poses):
            writer.send(np.ascontiguousarray(view.frame(robot[k], pos, R)).tobytes())
        writer.close()
