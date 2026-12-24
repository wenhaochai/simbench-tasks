"""Pinhole camera, block silhouette, and block pose from the first frame."""
import numpy as np, cv2
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Ro
from physics import hexpts

class Cam:
    def __init__(s, fx, fy, R, c, cx=112., cy=112.): s.fx, s.fy, s.R, s.c, s.cx, s.cy = fx, fy, np.asarray(R), np.asarray(c), cx, cy
    def view(s, W): return (np.asarray(W)-s.c)@s.R.T
    def proj(s, W):
        q = s.view(W); return np.stack([s.cx+s.fx*q[..., 0]/q[..., 2], s.cy+s.fy*q[..., 1]/q[..., 2]], -1)
    def ray(s, u, v, z):
        d = np.array([(u-s.cx)/s.fx, (v-s.cy)/s.fy, 1])@s.R; return s.c+d*(z-s.c[2])/d[2]

def load_cam(P):
    k = P['cam']; return Cam(k['fx'], k['fy'], Ro.from_rotvec(k['rv']).as_matrix(), k['c'])

def poly(im, uv, s, val=255):
    cv2.fillConvexPoly(im, np.round(((uv+.5)*s-.5)*16).astype(np.int32), val, shift=4)

def hull_cov(cam, W, g=.4, s=4):
    im = np.zeros((224*s, 224*s), np.uint8)
    hl = cv2.convexHull(cam.proj(W).astype(np.float32))[:, 0]; hc = hl.mean(0); d = hl-hc
    poly(im, hc+d*(1+g/np.linalg.norm(d, axis=1, keepdims=True)), s)
    return cv2.resize(im, (224, 224), interpolation=cv2.INTER_AREA)/255.

def body_mask(img, mask):
    """Drop the red mirror image under the block and fill the bright top."""
    M = mask.copy()
    for x in np.nonzero(M.any(0))[0]:
        ys = np.nonzero(mask[:, x])[0]
        for y in ys[::-1]:
            if y < ys[0]+8 or img[y, x, 2] >= 150: break
            M[y, x] = 0
    cs, _ = cv2.findContours(M.astype(np.uint8), 0, 2); k = np.zeros(M.shape, np.uint8); cv2.drawContours(k, cs, -1, 1, -1)
    return cv2.morphologyEx(k, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) > 0

def block_world(pose, P):
    V = hexpts(P['af'], P['h'])
    return V@Ro.from_euler('z', pose[2]).as_matrix().T+[pose[0], pose[1], P['zt']+P['h']/2]

def visible_faces(cam, W):
    """(name, 4 or 6 corner indices) of the faces towards the camera"""
    out = []; ce = W.mean(0)
    F = [('top', [6, 7, 8, 9, 10, 11]), ('bottom', [0, 1, 2, 3, 4, 5])]+[('s%d' % k, [k, (k+1) % 6, (k+1) % 6+6, k+6]) for k in range(6)]
    for n, f in F:
        c = W[f].mean(0); nrm = c-ce
        if nrm@(cam.c-c) > 0: out.append((n, f, nrm/np.linalg.norm(nrm)))
    return out

def photo_cost(cam, img, W, s=3):
    """residual of a flat colour per visible face; only sees the internal edges"""
    lab = np.zeros((224*s, 224*s), np.uint8); fs = visible_faces(cam, W)
    for k, (n, f, _) in enumerate(fs): poly(lab, cam.proj(W[f]).astype(np.float32), s, k+1)
    y, x = np.nonzero(lab); y0, y1, x0, x1 = y.min()//s-1, y.max()//s+2, x.min()//s-1, x.max()//s+2
    A = np.stack([cv2.resize((lab == k).astype(np.float32), (224, 224), interpolation=cv2.INTER_AREA)[y0:y1, x0:x1].ravel() for k in range(1, len(fs)+1)], 1)
    w = (A.sum(1) > .98)&(A.max(1) > 0)
    I = cv2.GaussianBlur(img, (0, 0), .4)[y0:y1, x0:x1].reshape(-1, 3).astype(float)
    c, *_ = np.linalg.lstsq(A[w], I[w], rcond=None)
    return np.sqrt(np.mean((A[w]@c-I[w])**2)), {n: c[k] for k, (n, _, _) in enumerate(fs)}

def first_pose(cam, img, mask, P):
    M = body_mask(img, mask); bl = lambda m: cv2.GaussianBlur(m.astype(np.float32), (0, 0), 1.2)
    y, x = np.nonzero(M); sl = (slice(max(0, y.min()-8), y.max()+9), slice(max(0, x.min()-8), x.max()+9)); bb = bl(M)[sl]
    w = cam.ray(x.mean(), y.mean(), P['zt']+P['h']/2); res = []; p = np.array([w[0], w[1]])
    for yaw in np.arange(-30, 30, 5)*np.pi/180:
        f = lambda a: (bl(hull_cov(cam, block_world([a[0], a[1], yaw], P)))[sl]-bb).ravel()
        r = least_squares(f, p, diff_step=.003, x_scale=.1, max_nfev=8)
        pc, col = photo_cost(cam, img, block_world([*r.x, yaw], P))
        res.append((2*r.cost, pc, *r.x, yaw))
    res = np.array(res)
    J = (res[:, 0]-res[:, 0].min())/2.+(res[:, 1]-res[:, 1].min())/4.
    i = J.argmin(); return res[i, 2:5], np.c_[res, J], M

def predict_masks(cam, sim, P, mask0, M0):
    """silhouette + the bit of mirror image the segmentation counts, minus the glaring lit top"""
    n = len(sim['pos']); V = hexpts(P['af'], P['h']); out = np.zeros((n, 224, 224), bool)
    def base(i): return V@sim['rot'][i].T+sim['pos'][i]
    W0 = base(0); yy, xx = np.mgrid[:224, :224]
    def top_poly(W, sh, s=4):
        im = np.zeros((224*s, 224*s), np.uint8); q = cam.proj(W[6:]); poly(im, (q.mean(0)+[0, .6]+(q-q.mean(0))*sh).astype(np.float32), s)
        return cv2.resize(im, (224, 224), interpolation=cv2.INTER_AREA) > 127
    hole0 = (top_poly(W0, 1.)&~mask0).sum(); shrink = np.sqrt(np.clip(hole0/max(1, top_poly(W0, 1.).sum()), 0, .8))
    b0 = np.nonzero((hull_cov(cam, W0) > .5).any(1))[0].max(); L0 = np.clip(np.nonzero(mask0.any(1))[0].max()-b0, 0, 9)
    G = sim['grip']
    for i in range(n):
        W = base(i); m = hull_cov(cam, W) > .5
        if not m.any(): out[i] = m; continue
        rel = sim['pos'][i]-G[i]; up = sim['rot'][i][2, 2]
        lit = np.clip((.06-rel[1])/.08, 0, 1) if abs(rel[0]) < .5 and G[i, 2]+P['zt']-W[:, 2].max() < 1. else 1.
        lift = W[:, 2].min()-P['zt']
        L = L0*np.clip(1-lift/.04, 0, 1)*(.75+.25*lit)
        if L > .3:
            cols = np.nonzero(m.any(0))[0]; bot = np.array([np.nonzero(m[:, x])[0].max() for x in cols]); mid = cols.mean(); hw = max(1, (cols.max()-cols.min()+1)/2)
            for x, b in zip(cols, bot):
                e = b+(L+(bot.max()-b))*(1-abs((x-mid)/hw)**2.5)
                m[b:int(round(e))+1, x] = 1
        if up > .9 and lit*shrink > .15: m &= ~top_poly(W, shrink*np.sqrt(lit))
        out[i] = m
    return out
