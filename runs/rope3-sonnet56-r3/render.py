"""camera.mp4 (recorded camera, over a background plate made from first.png) and novel.mp4."""
import numpy as np, cv2, imageio_ffmpeg
from calib import *
import geom, draw

def writer(path):
    w = imageio_ffmpeg.write_frames(path, (640, 480), fps=10, quality=7, macro_block_size=16, output_params=['-threads', '1'], ffmpeg_log_level='error')
    w.send(None)
    return w

def frame_items(cam, p, joints, nodes, rots, jaws, f):
    prims, bead = geom.rope_prims(nodes[f], rots, f, p)
    return (draw.items_solid(cam, geom.arm_parts(joints[f], jaws, f), 0) + draw.items_rope(cam, prims)
            + draw.items_solid(cam, [bead], 1))

def plate(img, p, joints, jaws, seg):
    """first frame without the rope and the moving parts of the arm"""
    cam = draw.Cam()
    m = np.zeros((480, 640), np.uint8)
    draw.paint(m, draw.items_solid(cam, geom.arm_parts(joints[0], jaws, 0), 1), colour=False)
    m = cv2.dilate(m, np.ones((13, 13), np.uint8)) | cv2.dilate(seg, np.ones((21, 21), np.uint8))
    return cv2.inpaint(img, m, 5, cv2.INPAINT_TELEA)

def paper_world(w=0.2159, l=0.2794):
    x, y, th = PAPER
    loc = np.array([[0, 0], [0, w], [l, w], [l, 0]])
    c, s = np.cos(th), np.sin(th)
    return np.c_[loc @ np.array([[c, s], [-s, c]]) + [x, y], np.zeros(4)]

def lookat(pos, target):
    fw = target - pos; fw = fw / np.linalg.norm(fw)
    r = np.cross(fw, [0, 0, 1.0]); r /= np.linalg.norm(r)
    R_ = np.array([r, np.cross(fw, r), fw])
    return draw.Cam(R_, -R_ @ pos, 620.0, 0.0)

def novel_background(cam, img, bg):
    """table, paper and back wall seen from another camera"""
    u, v = np.meshgrid(np.arange(640.0), np.arange(480.0))
    rays = np.stack([(u - 320) / cam.f, (v - 240) / cam.f, np.ones_like(u)], -1) @ cam.R
    # granite tile: a clean patch of the table in the first frame, rectified to the table plane
    c = unproject(np.array([120.0, 432.0]), 0.0)
    gx, gy = np.meshgrid(np.linspace(-0.028, 0.028, 140), np.linspace(-0.028, 0.028, 140))
    uv = project(np.stack([c[0] + gx, c[1] + gy, 0 * gx], -1))[0].astype(np.float32)
    tile = cv2.remap(img, uv[..., 0], uv[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    tile = np.vstack([tile, tile[::-1]]); tile = np.hstack([tile, tile[:, ::-1]])

    def tiled(a, b):
        return cv2.remap(tile, np.mod(a * 2500, 280).astype(np.float32), np.mod(b * 2500, 280).astype(np.float32),
                         cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    out = np.full((480, 640, 3), (190, 188, 185), np.uint8)
    with np.errstate(divide='ignore', invalid='ignore'):
        t = -cam.pos[2] / rays[..., 2]
    hit = (t > 0) & (t < 4)
    X = cam.pos + np.where(hit, t, 0)[..., None] * rays
    # back wall: vertical plane through the foot of the splashback seen in the first frame
    A, B = unproject(np.array([[325.0, 92.0], [635.0, 130.0]]), 0.0)
    along = (B - A) / np.linalg.norm(B - A)
    nrm = np.cross(along, [0, 0, 1.0])
    if np.dot(nrm, cam.pos - A) < 0:
        nrm = -nrm
    front = (X - A) @ nrm > 0
    table = hit & front
    out[table] = tiled(X[..., 0], X[..., 1])[table]
    # paper
    q = paper_world()
    e1, e2 = q[1] - q[0], q[3] - q[0]
    a = (X - q[0]) @ e1 / (e1 @ e1); b = (X - q[0]) @ e2 / (e2 @ e2)
    paper = table & (a > 0) & (a < 1) & (b > 0) & (b < 1)
    uv = project(X)[0].astype(np.float32)
    warped = cv2.remap(bg, uv[..., 0], uv[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    out[paper] = warped[paper]
    with np.errstate(divide='ignore', invalid='ignore'):
        tw = ((A - cam.pos) @ nrm) / (rays @ nrm)
    W = cam.pos + np.nan_to_num(tw)[..., None] * rays
    wall = (tw > 0) & (~hit | (tw < t)) & (W[..., 2] >= 0) & (W[..., 2] < 0.085)
    out[wall] = tiled((W - A) @ along, W[..., 2])[wall]
    return out

def videos(out, img, p, joints, nodes, rots, jaws, seg):
    bg = plate(img, p, joints, jaws, seg)
    cam = draw.Cam()
    target = np.array([0.02, -0.30, 0.02])
    d = cam.pos - target
    az = np.arctan2(d[1], d[0]) + np.radians(65)
    pos = target + 0.55 * np.array([np.cos(az) * np.cos(0.65), np.sin(az) * np.cos(0.65), np.sin(0.65)])
    nc = lookat(pos, target)
    nbg = novel_background(nc, img, bg)
    base = geom.base_parts()
    a, b = writer(out + '/camera.mp4'), writer(out + '/novel.mp4')
    for f in range(len(joints)):
        im = bg.copy()
        draw.paint(im, frame_items(cam, p, joints, nodes, rots, jaws, f))
        a.send(np.ascontiguousarray(im[..., ::-1]))
        im = nbg.copy()
        draw.paint(im, draw.items_solid(nc, base, 0) + frame_items(nc, p, joints, nodes, rots, jaws, f))
        b.send(np.ascontiguousarray(im[..., ::-1]))
    a.close(); b.close()
