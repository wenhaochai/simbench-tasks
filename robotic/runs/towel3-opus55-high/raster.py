import numpy as np

def project(K, Rc, tc, P):
    """P (...,3) world -> (u,v,z) using camera Xc = Rc P + tc."""
    Xc = P @ Rc.T + tc
    z = Xc[..., 2]
    u = K[0, 0] * Xc[..., 0] / z + K[0, 2]
    v = K[1, 1] * Xc[..., 1] / z + K[1, 2]
    return np.stack([u, v, z], -1)


def zbuffer(tri, ids, H, W, near=0.02):
    """tri: (N,3,3) projected (u,v,z) triangles; ids: (N,) int labels.
    Returns depth (H,W) and id map (H,W) (-1 = none). Depth interpolated linearly in screen space of 1/z."""
    depth = np.full(H * W, np.inf)
    idm = np.full(H * W, -1, np.int64)
    if len(tri) == 0:
        return depth.reshape(H, W), idm.reshape(H, W)
    ok = (tri[:, :, 2] > near).all(1)
    tri = tri[ok]; ids = ids[ok]
    x = tri[:, :, 0]; y = tri[:, :, 1]; iz = 1.0 / tri[:, :, 2]
    x0 = np.floor(x.min(1)).astype(int); x1 = np.ceil(x.max(1)).astype(int)
    y0 = np.floor(y.min(1)).astype(int); y1 = np.ceil(y.max(1)).astype(int)
    vis = (x1 >= 0) & (x0 < W) & (y1 >= 0) & (y0 < H)
    x0 = np.clip(x0, 0, W - 1); x1 = np.clip(x1, 0, W - 1); y0 = np.clip(y0, 0, H - 1); y1 = np.clip(y1, 0, H - 1)
    bw = x1 - x0 + 1; bh = y1 - y0 + 1
    # edge function setup
    ax, ay = x[:, 0], y[:, 0]; bx, by = x[:, 1], y[:, 1]; cx, cy = x[:, 2], y[:, 2]
    area = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
    vis &= np.abs(area) > 1e-9
    allpix = []; alld = []; allid = []
    bws = np.maximum(2, 2 ** np.ceil(np.log2(np.maximum(bw, 1)))).astype(int)
    bhs = np.maximum(2, 2 ** np.ceil(np.log2(np.maximum(bh, 1)))).astype(int)
    key = bws * 4096 + bhs
    vidx = np.nonzero(vis)[0]
    for kv in np.unique(key[vidx]):
        sel = vidx[key[vidx] == kv]
        SW = int(kv // 4096); SH = int(kv % 4096)
        chunk = max(1, int(2e6 // (SW * SH)))
        oy, ox = np.mgrid[0:SH, 0:SW]
        ox = ox.ravel(); oy = oy.ravel()
        for k in range(0, len(sel), chunk):
            s = sel[k:k + chunk]
            px = x0[s, None] + ox[None]; py = y0[s, None] + oy[None]
            m = (px <= x1[s, None]) & (py <= y1[s, None])
            fx = px + 0.5; fy = py + 0.5
            A = area[s, None]
            w0 = ((bx[s, None] - fx) * (cy[s, None] - fy) - (by[s, None] - fy) * (cx[s, None] - fx)) / A
            w1 = ((cx[s, None] - fx) * (ay[s, None] - fy) - (cy[s, None] - fy) * (ax[s, None] - fx)) / A
            w2 = 1 - w0 - w1
            m &= (w0 >= 0) & (w1 >= 0) & (w2 >= 0)
            ii = np.nonzero(m)
            izp = w0[ii] * iz[s, 0][ii[0]] + w1[ii] * iz[s, 1][ii[0]] + w2[ii] * iz[s, 2][ii[0]]
            allpix.append(py[ii] * W + px[ii]); alld.append(1.0 / izp); allid.append(ids[s][ii[0]])
    if allpix:
        pix = np.concatenate(allpix); d = np.concatenate(alld); idv = np.concatenate(allid)
        np.minimum.at(depth, pix, d)
        win = d <= depth[pix]
        idm[pix[win]] = idv[win]
    return depth.reshape(H, W), idm.reshape(H, W)
