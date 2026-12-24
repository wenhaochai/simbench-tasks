"""Start state from the first frame: pose of the mug (from its mask) and of the wooden tree (from its colour, with a small tilt) on the mat."""
import numpy as np, cv2
from scene import CAM, handle_path, mug_radius, pose_rot

RC = cv2.Rodrigues(np.array(CAM['rvec']))[0]; TC = np.array(CAM['t'])


def project(X):
    c = X@RC.T+TC; z = np.maximum(c[..., 2], 1e-3)
    return np.stack([CAM['f']*c[..., 0]/z+CAM['cx'], CAM['f']*c[..., 1]/z+CAM['cy']], -1)


def on_plane(uv, z):
    uv = np.atleast_2d(uv).astype(float); d = np.c_[(uv[:, 0]-CAM['cx'])/CAM['f'], (uv[:, 1]-CAM['cy'])/CAM['f'], np.ones(len(uv))]@RC; o = -RC.T@TC
    return o+d*((z-o[2])/d[:, 2])[:, None]


def mug_hulls(p):
    a = np.linspace(0, 2*np.pi, 48, endpoint=False); cs = np.c_[np.cos(a), np.sin(a)]
    parts = [np.vstack([np.c_[mug_radius(p, z)*cs, np.full(len(a), z)] for z in [p['h']]+[p['rf']*v for v in (1, .6, .35, .15, .05, 0)]])]
    for s, q, w0, w1 in handle_path(p):
        s, q = np.array(s), np.array(q); d = (q-s)/np.linalg.norm(q-s); n = np.array([-d[1], d[0]])*p['hth']/2
        parts.append(np.array([[e[0]+g*n[0], y, e[1]+g*n[1]] for e, w in ((s, w0), (q, w1)) for g in (1, -1) for y in (-w/2, w/2)]))
    return parts


def tree_hulls(p, top=.42):
    ha, hb, tb, ox, oy, pa, pb, rb = p['tree']; rc = .008; c = []
    for sx, sy, a0 in ((1, 1, 0), (-1, 1, 90), (-1, -1, 180), (1, -1, 270)):
        c += [[sx*(ha-rc)+rc*np.cos(t), sy*(hb-rc)+rc*np.sin(t), tb] for t in np.radians(a0+np.linspace(0, 90, 5))]
    out = [np.array(c), np.array([[ox+i*pa, oy+j*pb, z] for i in (-1, 1) for j in (-1, 1) for z in (tb, top)])]
    for h, az, el, L in p['branches']:
        d = np.array([np.cos(az)*np.cos(el), np.sin(az)*np.cos(el), np.sin(el)]); u = np.cross(d, [0, 0, 1]); u /= np.linalg.norm(u); w = np.cross(u, d)
        t = np.linspace(0, 2*np.pi, 12, endpoint=False); ring = rb*(np.cos(t)[:, None]*u+np.sin(t)[:, None]*w); o = np.array([ox, oy, h]); out.append(np.vstack([o+ring, o+d*L+ring]))
    return out


def silhouette(parts, pose, z, roi, ss):
    x0, y0, W, H = roi; im = np.zeros((H*ss, W*ss), np.uint8); R = pose_rot(pose); t = np.array([pose[0], pose[1], z])
    for q in parts:
        uv = (project(q@R.T+t)-[x0, y0]+.5)*ss-.5
        cv2.fillConvexPoly(im, cv2.convexHull(np.round(uv*16).astype(np.int32)), 1, cv2.LINE_8, 4)
    return im


def fit_pose(target, parts, z, starts, sigmas=(4., 1.5), ss=3, weight=None, pad=20, recentre=True):
    """least squares on blurred silhouettes over (x, y, yaw[, tilts]), several starts"""
    y, x = np.nonzero(target); H, W = target.shape
    x0, y0 = max(x.min()-pad, 0), max(y.min()-pad, 0); roi = (x0, y0, min(x.max()+pad, W-1)-x0+1, min(y.max()+pad, H-1)-y0+1)
    T = target[y0:y0+roi[3], x0:x0+roi[2]].astype(np.float32); w = np.ones_like(T) if weight is None else weight[y0:y0+roi[3], x0:x0+roi[2]].astype(np.float32)

    def res(q, s):
        m = cv2.resize(silhouette(parts, q, z, roi, ss).astype(np.float32), (roi[2], roi[3]), interpolation=cv2.INTER_AREA)
        r = ((cv2.GaussianBlur(m, (0, 0), s)-cv2.GaussianBlur(T, (0, 0), s))*w).ravel()
        return r if len(q) == 3 else np.r_[r, np.asarray(q[3:])/.02]              # weak prior: about 1 degree of tilt
    best = None
    ty, tx = np.nonzero(T); tc = np.array([tx.mean()+x0, ty.mean()+y0]); ctr = []
    for q in starts:                                              # centre every start on the target first
        q = np.array(q, float)
        for _ in range(3 if recentre else 0):
            yy, xx = np.nonzero(silhouette(parts, q, z, roi, 1))
            if not len(yy):
                break
            c0 = np.array([xx.mean()+x0, yy.mean()+y0]); a = on_plane([c0, tc], z+.03); q[:2] += (a[1]-a[0])[:2]
        ctr.append(q)
    starts = ctr
    sc = [(float(np.sum(res(q, sigmas[-1])**2)), i) for i, q in enumerate(starts)]
    for _, i in sorted(sc)[:4]:
        q = np.array(starts[i], float)
        for s in sigmas:
            r = res(q, s); c = r@r; lam = 1e-3
            for _ in range(25):
                st = np.array([.0015, .0015, .02, .008, .008])[:len(q)]; J = np.stack([(res(q+e*st, s)-res(q-e*st, s))/(2*st[j]) for j, e in enumerate(np.eye(len(q)))], 1)
                A = J.T@J; g = J.T@r; ok = False
                for _ in range(6):
                    dq = -np.linalg.solve(A+lam*np.diag(np.diag(A)+1e-9), g); r2 = res(q+dq, s); c2 = r2@r2
                    if c2 < c:
                        ok = True; break
                    lam *= 6
                if not ok:
                    break
                done = c-c2 < 1e-4*c; q = q+dq; r, c = r2, c2; lam = max(lam/6, 1e-6)
                if done:
                    break
        if best is None or c < best[0]:
            best = (c, q)
    return best[1], best[0]


def fit_mug(mask, p):
    m = (mask > 127).astype(np.uint8); y, x = np.nonzero(m); c = on_plane([[x.mean(), y.mean()]], p['zt']+.04)[0]
    # the labelled masks close the slit between handle and body
    parts = mug_hulls(p)
    starts = [(c[0]-.012*np.cos(a), c[1]-.012*np.sin(a), a) for a in np.linspace(-np.pi, np.pi, 36, endpoint=False)]
    return fit_pose(m, parts, p['zt'], starts)


def wood_mask(im):
    f = im.astype(int); b, g, r = f[..., 0], f[..., 1], f[..., 2]
    m = ((r > 152) & (r-b > 14) & (r >= g-2)) | ((r > 185) & (g > 170) & (b > 110) & (r-b > 6) & (r >= g))
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2)))
    n, l, s, _ = cv2.connectedComponentsWithStats(m); k = 1+np.argmax(s[1:, 4]); m = (l == k).astype(np.uint8)
    inv = 1-m; n, l, s, _ = cv2.connectedComponentsWithStats(inv)      # close small holes (glare) in the plate
    for i in range(1, n):
        if s[i, 4] < 60:
            m[l == i] = 1
    return m


def tree_weight(m, parts, pose, z, r=3):
    """0 around wood-coloured regions that lie clearly outside the fitted tree (pale things behind it), 1 elsewhere"""
    sil = silhouette(parts, pose, z, (0, 0, m.shape[1], m.shape[0]), 1); k = lambda n: np.ones((2*n+1, 2*n+1), np.uint8)
    far = cv2.morphologyEx(m & (1-cv2.dilate(sil, k(r))), cv2.MORPH_OPEN, k(1)); w = 1-cv2.dilate(far, k(r+3)).astype(np.float32); w[:3] = 0; return w


def fit_tree(im, p):
    m = wood_mask(im); parts = tree_hulls(p); w = np.ones(m.shape, np.float32); w[:3] = 0
    y, x = np.nonzero(m); lo = y > y.max()-45                       # the plate is the lowest part of the tree in the image
    c = on_plane([[.5*(x[lo].min()+x[lo].max()), y.max()-32]], p['zt']+p['tree'][2])[0]
    starts = [(c[0]+dx, c[1]+dy, a) for dx in (-.03, 0, .03) for dy in (-.03, 0, .03) for a in np.radians([-40, -20, 0, 20, 40])]
    pose, _ = fit_pose(m, parts, p['zt'], starts, weight=w); pose = np.r_[pose, 0., 0.]            # then with a small tilt
    for _ in range(3):
        pose, c = fit_pose(m, parts, p['zt'], [pose], sigmas=(1.5,), weight=tree_weight(m, parts, pose, p['zt']), recentre=False)
    return pose, c
