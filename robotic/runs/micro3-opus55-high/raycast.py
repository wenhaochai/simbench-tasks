"""Small ray caster for convex polytopes (boxes, prisms) and planar masked polygons.
Used for the door masks (with depth test against the robot) and for the videos."""
import numpy as np


class Camera:
    def __init__(self, f, cx, cy, k1, R_cw, pos, W=640, H=480):
        # R_cw: camera->world rotation (columns = camera axes in world); pos: centre in world
        self.f, self.cx, self.cy, self.k1 = f, cx, cy, k1
        self.R_cw = np.asarray(R_cw, float); self.pos = np.asarray(pos, float)
        self.W, self.H = W, H
        u, v = np.meshgrid(np.arange(W) + 0.0, np.arange(H) + 0.0)
        xd = (u - cx) / f; yd = (v - cy) / f
        x, y = xd.copy(), yd.copy()
        for _ in range(8):
            r2 = x * x + y * y
            x = xd / (1 + k1 * r2); y = yd / (1 + k1 * r2)
        d = np.stack([x, y, np.ones_like(x)], -1)
        self.dir_cam = d                      # z-component 1 -> t is camera depth
        self.dir = d @ self.R_cw.T            # world directions (H,W,3)

    def project(self, X):
        Xc = (np.asarray(X) - self.pos) @ self.R_cw
        z = Xc[..., 2]
        x = Xc[..., 0] / z; y = Xc[..., 1] / z
        r2 = x * x + y * y
        s = 1 + self.k1 * r2
        return np.stack([self.f * x * s + self.cx, self.f * y * s + self.cy], -1), z


def box_planes(T, half):
    """T: 4x4 world pose, half: half extents. returns (normals (6,3), offsets (6,), verts (8,3))"""
    R = T[:3, :3]; c = T[:3, 3]; h = np.asarray(half, float)
    n = np.concatenate([R.T, -R.T], 0)  # rows: +x,+y,+z,-x,-y,-z axes in world
    off = np.concatenate([n[:3] @ c + h, n[3:] @ c + h])
    sg = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)], float)
    verts = c + (sg * h) @ R.T
    return n, off, verts


def prism_planes(T, radius, half_len, nside=12):
    """cylinder along local z approximated by an n-gon prism"""
    R = T[:3, :3]; c = T[:3, 3]
    ang = (np.arange(nside) + 0.5) * 2 * np.pi / nside
    loc = np.stack([np.cos(ang), np.sin(ang), np.zeros(nside)], 1)
    rr = radius / np.cos(np.pi / nside) * 0 + radius  # inscribed at radius
    n = np.concatenate([loc, [[0, 0, 1], [0, 0, -1]]], 0) @ R.T
    off = n @ c + np.r_[np.full(nside, rr), half_len, half_len]
    vang = np.arange(nside) * 2 * np.pi / nside
    rv = rr / np.cos(np.pi / nside)
    ring = np.stack([rv * np.cos(vang), rv * np.sin(vang), np.zeros(nside)], 1)
    verts = np.concatenate([ring + [0, 0, half_len], ring - [0, 0, half_len]]) @ R.T + c
    return n, off, verts


class Scene:
    def __init__(self):
        self.polys = []   # (normals, offsets, verts, id, color)
        self.planes = []  # masked planes: (origin, ex, ey, n, mask_fn, id, color)

    def add_poly(self, pl, pid, color=(0.5, 0.5, 0.5)):
        self.polys.append((pl[0], pl[1], pl[2], pid, np.asarray(color, float)))


def cast(cam, scene, ids_only=None, bbox=None, want_normal=False):
    """returns depth (H,W), id (H,W) [-1 none], normal (H,W,3) optionally"""
    H, W = cam.H, cam.W
    depth = np.full((H, W), np.inf); pid = np.full((H, W), -1, np.int32)
    nrm = np.zeros((H, W, 3)) if want_normal else None
    o = cam.pos
    for (n, off, verts, i, col) in scene.polys:
        if ids_only is not None and i not in ids_only: continue
        uv, z = cam.project(verts)
        if np.all(z <= 0.01): continue
        if np.any(z <= 0.01):
            x0, y0, x1, y1 = 0, 0, W, H
        else:
            x0 = int(max(np.floor(uv[:, 0].min()) - 1, 0)); x1 = int(min(np.ceil(uv[:, 0].max()) + 2, W))
            y0 = int(max(np.floor(uv[:, 1].min()) - 1, 0)); y1 = int(min(np.ceil(uv[:, 1].max()) + 2, H))
        if bbox is not None:
            x0 = max(x0, bbox[0]); y0 = max(y0, bbox[1]); x1 = min(x1, bbox[2]); y1 = min(y1, bbox[3])
        if x1 <= x0 or y1 <= y0: continue
        d = cam.dir[y0:y1, x0:x1]                       # (h,w,3)
        den = d @ n.T                                   # (h,w,k)
        num = off - n @ o                               # (k,)
        with np.errstate(divide='ignore', invalid='ignore'):
            t = num / den
        lo = np.where(den < 0, t, -np.inf); hi = np.where(den > 0, t, np.inf)
        par_out = (np.abs(den) < 1e-12) & (num < 0)
        tin = lo.max(-1); tout = hi.min(-1)
        hit = (tin < tout) & (tin > 0.02) & ~par_out.any(-1)
        sub = depth[y0:y1, x0:x1]
        better = hit & (tin < sub)
        sub[better] = tin[better]
        pid[y0:y1, x0:x1][better] = i
        if want_normal:
            k = lo.argmax(-1)
            nn = n[k]
            nrm[y0:y1, x0:x1][better] = nn[better]
    return depth, pid, nrm


def cast_masked_plane(cam, origin, ex, ey, local_mask, res, x0l, z0l, bbox=None):
    """plane through origin spanned by unit ex, ey (world). local_mask: bool image indexed [iz, ix]
    with ix = (x - x0l)/res, iz = (z - z0l)/res. returns depth (H,W) with inf where no hit"""
    H, W = cam.H, cam.W
    depth = np.full((H, W), np.inf)
    if bbox is None: bbox = (0, 0, W, H)
    bx0, by0, bx1, by1 = bbox
    d = cam.dir[by0:by1, bx0:bx1]
    n = np.cross(ex, ey)
    den = d @ n
    with np.errstate(divide='ignore', invalid='ignore'):
        t = ((origin - cam.pos) @ n) / den
    P = cam.pos + d * t[..., None] - origin
    lx = P @ ex; lz = P @ ey
    ix = np.floor((lx - x0l) / res).astype(int); iz = np.floor((lz - z0l) / res).astype(int)
    ok = (t > 0.02) & (ix >= 0) & (iz >= 0) & (ix < local_mask.shape[1]) & (iz < local_mask.shape[0])
    inside = np.zeros_like(ok)
    inside[ok] = local_mask[iz[ok], ix[ok]]
    sub = depth[by0:by1, bx0:bx1]
    sub[inside] = t[inside]
    return depth
