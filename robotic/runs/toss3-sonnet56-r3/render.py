"""Small ray caster for convex parts (z-buffer), used for the masks and the videos."""
import numpy as np
import scene as S

class Part:
    def __init__(self, v, color, tag=0):
        self.v = v; self.n, self.d = S.planes(v); self.color = np.array(color, float); self.tag = tag

def cast(parts_poses, cam=None, scale=1, window=None):
    """parts_poses: list of (Part, 4x4). Returns depth, tag, shade colour (BGR)."""
    cam = cam or (S.CAM_R, S.CAM_T, S.FOC)
    Rm, t, f = cam; O = -Rm.T @ t
    W, H = S.W * scale, S.H * scale
    zb = np.full((H, W), np.inf); tag = np.zeros((H, W), np.int16); col = np.zeros((H, W, 3))
    light = np.array([-.4, -.25, .88]); light /= np.linalg.norm(light)
    for part, M in parts_poses:
        P = part.v @ M[:3, :3].T + M[:3, 3]
        u, z = S.project(P, cam)
        if (z < .02).any(): continue
        u = u * scale
        x0, y0 = np.maximum(np.floor(u.min(0)).astype(int), 0); x1, y1 = np.minimum(np.ceil(u.max(0)).astype(int) + 1, [W, H])
        if window is not None:
            x0, y0 = max(x0, window[0]), max(y0, window[1]); x1, y1 = min(x1, window[2]), min(y1, window[3])
        if x1 <= x0 or y1 <= y0: continue
        xs, ys = np.meshgrid((np.arange(x0, x1) / scale - S.W / 2) / f, (np.arange(y0, y1) / scale - S.H / 2) / f)
        D = np.stack([xs, ys, np.ones_like(xs)], -1) @ Rm        # ray directions in the world (depth = t)
        D = D @ M[:3, :3]; o = (O - M[:3, 3]) @ M[:3, :3]        # into the part's frame
        den = D @ part.n.T; num = part.d - part.n @ o
        with np.errstate(divide='ignore', invalid='ignore'): q = num / den
        tn = np.where(den < 0, q, -np.inf); near = tn.max(-1); face = tn.argmax(-1)
        far = np.where(den > 0, q, np.inf).min(-1)
        hit = (near <= far) & (near > 0) & ~((den == 0) & (num < 0)).any(-1)
        sub = zb[y0:y1, x0:x1]; win = hit & (near < sub)
        if not win.any(): continue
        sub[win] = near[win]
        tag[y0:y1, x0:x1][win] = part.tag
        nw = part.n @ M[:3, :3].T
        sh = 0.55 + 0.5 * np.clip(nw @ light, 0, 1)
        col[y0:y1, x0:x1][win] = part.color * sh[face[win], None]
    return zb, tag, col

def red_mask(parts_poses):
    """visible pixels of the first part (the red cube, tag 1), casting only inside its bounding box."""
    part, M = parts_poses[0]
    u, z = S.project(part.v @ M[:3, :3].T + M[:3, 3])
    if (z < .02).any(): return np.zeros((S.H, S.W), bool)
    lo = np.maximum(np.floor(u.min(0)).astype(int), 0); hi = np.minimum(np.ceil(u.max(0)).astype(int) + 1, [S.W, S.H])
    if (hi <= lo).any(): return np.zeros((S.H, S.W), bool)
    return cast(parts_poses, window=(lo[0], lo[1], hi[0], hi[1]))[1] == 1
