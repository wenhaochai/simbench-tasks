"""camera.mp4 (simulated objects over the first frame) and novel.mp4 (fully rendered from another viewpoint)."""
import os
import numpy as np, cv2, imageio_ffmpeg
from scipy.spatial.transform import Rotation as Rot
import scene as S, raster, models
import sim


def writer(path, w, h):
    g = imageio_ffmpeg.write_frames(path, (w, h), fps=10, quality=8, macro_block_size=2,
                                    output_params=['-threads', '1'])
    g.send(None)
    return g


def clean_table(img, mask, tree_pose):
    """The first frame without the mug, and also without the tree."""
    k = np.ones((9, 9), np.uint8)
    mug = cv2.dilate(mask.astype(np.uint8) * 255, np.ones((27, 27), np.uint8))
    # brightness from the surroundings, fine texture from a patch of mat next to it
    smooth = cv2.inpaint(img, mug, 9, cv2.INPAINT_TELEA)
    other = np.roll(smooth, 75, axis=1)
    patch = other.astype(float) - cv2.GaussianBlur(other, (0, 0), 6) + cv2.GaussianBlur(smooth, (0, 0), 6)
    a = cv2.GaussianBlur(mug, (0, 0), 3)[..., None] / 255.
    a = np.maximum(a, cv2.dilate(mask.astype(np.uint8), k)[..., None])
    nomug = np.clip(img * (1 - a) + patch * a, 0, 255).astype(np.uint8)
    tree = S.silhouette(S.tree_parts(*tree_pose)[0]).astype(np.uint8) * 255
    wood = S.wood_mask(img)
    if wood is not None:
        tree |= wood.astype(np.uint8) * 255
    both = cv2.dilate(tree, k, iterations=2) | mug
    return nomug, cv2.inpaint(nomug, both & ~mug, 7, cv2.INPAINT_TELEA)


def look_at(C, target):
    z = target - C; z /= np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1]); x /= np.linalg.norm(x)
    R = np.stack([x, np.cross(z, x), z])
    return R, -R @ C


def table_background(cam, plate):
    """Ray cast the table plane and take its colour from the recorded view where it was seen."""
    u, v = np.meshgrid(np.arange(cam.w) + .5, np.arange(cam.h) + .5)
    d = np.stack([(u - cam.w / 2) / cam.f, (v - cam.h / 2) / cam.f, np.ones_like(u)], -1) @ cam.R
    with np.errstate(divide='ignore', invalid='ignore'):
        s = (S.ZT - cam.C[2]) / d[..., 2]
    hit = (d[..., 2] < -1e-3) & (s > 0)
    X = cam.C + d * np.where(hit, s, 1)[..., None]
    Xc = X @ S.CAM_R.T + S.CAM_T
    z = np.maximum(Xc[..., 2], .05)
    mx = (S.F * Xc[..., 0] / z + 320 - .5).astype(np.float32)
    my = (S.F * Xc[..., 1] / z + 180 - .5).astype(np.float32)
    off_table = my > 360 - (mx - 362) * .895          # floor and cables beyond the table edge
    seen = ~off_table & hit & (Xc[..., 2] > .05) & (mx >= 0) & (mx < 639) & (my >= 0) & (my < 359)
    tex = cv2.remap(plate, mx, my, cv2.INTER_LINEAR)
    wall = np.array([205, 208, 210], float)
    table = np.array([100, 104, 108], float)
    bg = np.where(hit[..., None] & (np.abs(X[..., :2] - [-.45, -.25]).max(-1) < .9)[..., None], table, wall)
    bg = np.where(seen[..., None], tex, bg)
    return bg.astype(np.uint8), hit, X


def shadow(img, cam, tris, strength=.25):
    """Soft contact shadows: the triangles projected straight down on the table."""
    T = tris.copy(); T[..., 2] = S.ZT
    Xc = T @ cam.R.T + cam.t
    keep = (Xc[..., 2] > .05).all(1)
    uv = cam.f * Xc[keep, :, :2] / Xc[keep, :, 2:] + [cam.w / 2, cam.h / 2]
    m = np.zeros(img.shape[:2], np.uint8)
    for t in (uv * 4).astype(np.int32):
        cv2.fillConvexPoly(m, t, 255, 8, 2)
    m = cv2.GaussianBlur(m, (0, 0), cam.w / 160).astype(np.float32) / 255
    return (img * (1 - strength * m[..., None])).astype(np.uint8)


def render(outdir, img, mask, rob, poses, fingers, mug, tree, tree_pose):
    nomug, plate = clean_table(img, mask, tree_pose)
    # recorded camera at double resolution, then downsampled
    cam = raster.Camera(S.CAM_R, S.CAM_T, S.F * 2, 1280, 720)
    big = cv2.resize(nomug, (1280, 720), interpolation=cv2.INTER_CUBIC)
    zb_tree, _, idb_tree = sim.buffers(cam)
    raster.draw(cam, tree[0], tree[1], np.full(len(tree[0]), 2, np.uint8), zb_tree, None, idb_tree)
    C2 = np.array([-1.55, .40, .78])
    R2, t2 = look_at(C2, np.array([-.50, -.28, .19]))
    cam2 = raster.Camera(R2, t2, 1000., 1280, 720)
    bg2, _, _ = table_background(cam2, plate)
    bg2 = shadow(bg2, cam2, tree[0])
    w1 = writer(os.path.join(outdir, 'camera.mp4'), 640, 360)
    w2 = writer(os.path.join(outdir, 'novel.mp4'), 1280, 720)
    for k in range(rob.n):
        tris, col, ids = sim.scene_tris(rob, k, poses[k], fingers[k], mug, tree)
        move = ids != 2
        # recorded view: the tree keeps its real pixels, it only occludes what moves
        zb, c, idb = zb_tree.copy(), big.copy(), idb_tree.copy()
        raster.draw(cam, tris[move], col[move], ids[move], zb, c, idb)
        frame = shadow(big, cam, tris[move], .18)
        sel = (idb == 1) | (idb == 3)
        frame[sel] = c[sel]
        w1.send(np.ascontiguousarray(cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA)[..., ::-1]))
        zb, c, idb = sim.buffers(cam2, shadow(bg2, cam2, tris[move], .2))
        raster.draw(cam2, tris, col, ids, zb, c, idb)
        w2.send(np.ascontiguousarray(c[..., ::-1]))
    w1.close(); w2.close()
