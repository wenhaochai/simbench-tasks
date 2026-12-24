"""Visible part of the simulated block, frame by frame, as the recorded segmentation sees it.

The pose of the block comes from the simulation and is not touched here.  Geometry (z-buffer, robot in front of the block) gives the
silhouette.  The recorded masks are a red-colour threshold (hue <= 9, saturation >= 140, value >= 90 reproduces 98.9 % of the dev pixels), so
they (a) miss the bright orange highlight on the lit top face, (b) miss the dark rear of the top face under the gripper, (c) contain the red
reflection right under the block while it stands on the glossy table, (d) are a little wider because of blur.  (a) and (c) are read from
the given first mask and move with the simulated block.  `raw=True` returns the plain geometric silhouette instead."""
import numpy as np, cv2
from camera import RECORDED
from physics import H, hex_vertices
from raster import rasterize, prism, quat_mat

SS = 4
RING = hex_vertices()[:6, :2]; BLOCK = prism(RING, -H/2, H/2)
TOP = np.array([k for k, t in enumerate(BLOCK) if np.allclose(t[:, 2], H/2)])
LIGHT = np.array([-.15, -.60, 1.])/np.linalg.norm([-.15, -.60, 1.])   # towards the lamp (measured from the shadow of the gripper): above, on the side of the camera
# blur (px) and threshold of the segmentation; dark (m): how far behind the middle the shadowed top is too dark; lift (m): height at which the
# reflection separates from the block; margin (m): how far the bright finger plates bleed into the block
P = dict(blur=1.0, thr=0.17, dark=0.015, lift=0.0025, margin=0.0024)

def shadowed(pts, tcp, R=np.eye(3)):
    """is a point in the shadow of the gripper body?  (slab test of the ray to the lamp against the palm box)"""
    pts = (pts-tcp) @ R; L = LIGHT @ R; lo, hi = np.array([-.052, -.030, .066]), np.array([.052, .040, .17]); t0 = np.zeros(len(pts)); t1 = np.full(len(pts), 9.)
    for a in range(3):
        if abs(L[a]) < 1e-9: bad = (pts[:, a] < lo[a]) | (pts[:, a] > hi[a]); t1 = np.where(bad, -1, t1); continue
        u, v = (lo[a]-pts[:, a])/L[a], (hi[a]-pts[:, a])/L[a]; t0 = np.maximum(t0, np.minimum(u, v)); t1 = np.minimum(t1, np.maximum(u, v))
    return t1 > t0

def render(pose, tcp, robot_tris, cam=RECORDED, p=P, Rg=np.eye(3)):
    """-> silhouette after blur and threshold (without the shadowed rear of the top face), plain silhouette, lit top pixels"""
    R = quat_mat(pose[3:7]); T = BLOCK @ R.T+pose[:3]; lab = np.zeros(len(T), int); lab[TOP] = 1
    L, _ = rasterize(cam, np.concatenate([T, robot_tris]), np.r_[lab, np.full(len(robot_tris), 2)], SS)
    block = (L == 0) | (L == 1); down = lambda a: cv2.resize(a.astype(np.float32), cam.size, interpolation=cv2.INTER_AREA)
    ys, xs = np.nonzero(L == 1); lit = np.zeros(L.shape, bool); use = block.copy()
    if len(ys):
        n = R[:, 2]; o = cam.pos; d = np.c_[((np.c_[xs, ys]+0.5)/SS-0.5-cam.c)/cam.f, np.ones(len(ys))] @ cam.R
        c = pose[:3]+n*H/2; X = o+d*(((c-o) @ n)/(d @ n))[:, None]; sh = shadowed(X, tcp, Rg); lit[ys, xs] = ~sh
        use[ys, xs] = ~(sh & (X[:, 1]-c[1] > p['dark']))
    soft = cv2.GaussianBlur(down(use), (0, 0), p['blur']); return soft > p['thr'], down(block) > 0.5, down(lit) > 0.5

def shift(m, d): return cv2.warpAffine(m.astype(np.float32), np.float32([[1, 0, d[0]], [0, 1, d[1]]]), (m.shape[1], m.shape[0]), flags=cv2.INTER_LINEAR) > 0.5

def silhouettes(poses, tcps, robot, first_mask, cam=RECORDED, raw=False, p=P, rots=None):
    """masks of all frames.  poses: simulated block, tcps / rots: gripper, robot(i): triangles that hide the block in frame i"""
    out = []; M0 = first_mask > 127; h, w = M0.shape; yy = np.arange(h)[:, None]
    for i, (pose, tcp) in enumerate(zip(poses, tcps)):
        S, G, lit = render(pose, tcp, robot(i), cam, p, np.eye(3) if rots is None else rots[i])
        if raw: out.append(G); continue
        base = cam.project(pose[:3]-[0, 0, H/2])                       # foot of the simulated block in the picture
        if i == 0:                                                     # what the given first mask has more or less than the silhouette
            b0 = base; lit0 = lit; hole = S & ~M0; extra = M0 & ~S; tail = extra & (yy > base[1]); fringe = extra & ~tail
        d = base-b0; lift = pose[2]-H/2; upright = quat_mat(pose[3:7])[2, 2] > 0.95; near = _near(tcp, pose)
        still = np.linalg.norm(d) < 0.15 and lift < 5e-4; move = (lambda a: a) if still else (lambda a: shift(a, d)); m = S.copy()
        if upright and not near:                                       # orange highlight on the lit top: missing in the recorded masks
            m &= ~(move(hole) & (lit | (still & ~lit0)))
            if still: m |= fringe
        if upright and lift < p['lift']: m |= move(tail) & ~G          # red reflection under the standing block: part of the recorded masks
        out.append(m)
    return np.array(out)

def _near(tcp, pose): return abs(tcp[0]-pose[0]) < 0.05 and abs(tcp[1]-pose[1]) < 0.03 and tcp[2] < pose[2]+0.05
