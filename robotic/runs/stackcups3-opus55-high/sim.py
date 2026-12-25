"""Simulator of the Piper cup-stacking scene.
python sim.py IN OUT [--render]
"""
import sys, os, json, time
import numpy as np
import cv2
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import mujoco
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize
from raycast import rays, cast
from model import build_xml, fk
from prims import robot_prims, cup_prims

H, W = 480, 640


def load_params():
    return json.load(open(os.path.join(HERE, 'params.json')))


def make_cam(c):
    R = cv2.Rodrigues(np.asarray(c['rvec'], float))[0]; t = np.asarray(c['tvec'], float)
    return dict(f=c['f'], cx=c['cx'], cy=c['cy'], R=R, C=-R.T @ t, t=t, k1=c.get('k1', 0.0))


def project(cam, X):
    Xc = (np.asarray(X) - cam['C']) @ cam['R'].T
    zz = np.where(Xc[:, 2] > 1e-6, Xc[:, 2], 1e-6)
    x = np.clip(Xc[:, 0] / zz, -3, 3); y = np.clip(Xc[:, 1] / zz, -3, 3)
    k1 = cam.get('k1', 0.0)
    if k1:
        r2 = x * x + y * y
        # invert the ray model x_u = x_d/(1+k1 r_d^2) by fixed point
        xd, yd = x.copy(), y.copy()
        for _ in range(8):
            s = 1 + k1 * (xd * xd + yd * yd); xd = x * s; yd = y * s
        x, y = xd, yd
    return np.c_[cam['f'] * x + cam['cx'], cam['f'] * y + cam['cy']], Xc[:, 2]


# ---------------------------------------------------------------- start state from the first frame
def fit_start(mask, cam, P, ncup=3):
    """Cups stand upright on the table; fit their (x, y) to the cup mask of the first frame."""
    C = P['cup']; tz = P['table_z']
    if (mask > 0).sum() < 30:  # no cups visible: put them somewhere harmless out of view
        return np.array([[1.5 + 0.2 * k, 1.5] for k in range(ncup)])
    S = 2
    m = mask[::S, ::S] > 0
    vs, us = np.nonzero(m)
    o, D = rays(cam, us * S + 0.5 * (S - 1), vs * S + 0.5 * (S - 1))
    # back-project mask pixels to the plane at mid height of a cup
    zc = tz + 0.5 * C['h']
    t = (zc - o[2]) / D[:, 2]
    pts = o[None, :2] + t[:, None] * D[:, :2]
    # k-means init
    from scipy.cluster.vq import kmeans2
    best = None
    for seed in range(5):
        cen, lab = kmeans2(pts, ncup, seed=seed, minit='++')
        sse = sum(((pts[lab == k] - cen[k]) ** 2).sum() for k in range(ncup))
        if best is None or sse < best[0]: best = (sse, cen)
    xy0 = best[1]
    # refine with silhouette IoU inside a padded bbox: half resolution, then full resolution
    ys, xs = np.nonzero(mask > 0)
    x0b, x1b = max(xs.min() - 40, 0), min(xs.max() + 40, W - 1)
    y0b, y1b = max(ys.min() - 40, 0), min(ys.max() + 40, H - 1)
    I = np.eye(3)
    xy = xy0.copy()
    for S, step, nfev in ((2, 0.004, 1500),):
        gv, gu = np.mgrid[y0b:y1b:S, x0b:x1b:S]
        mm = mask[gv, gu] > 0
        o, D = rays(cam, gu.ravel().astype(float), gv.ravel().astype(float))

        def loss(z):
            xy_ = z.reshape(ncup, 2)
            pr = cup_prims([((x, y, tz), I) for x, y in xy_], C)
            _, idx = cast(o, D, pr)
            r = (idx >= 0).reshape(mm.shape)
            l = 1 - (r & mm).sum() / max((r | mm).sum(), 1)
            # forbid interpenetration (rims are circles of radius r0)
            pen = 0
            for i in range(ncup):
                for j in range(i + 1, ncup):
                    dd = np.linalg.norm(xy_[i] - xy_[j]); pen += max(0, 2 * C['r0'] - dd)
            return l + 20 * pen
        z0 = xy.ravel().copy()
        r = minimize(lambda u: loss(z0 + u * step), np.zeros(z0.size), method='Powell',
                     options=dict(maxfev=nfev, xtol=1e-2, ftol=1e-6))
        xy = (z0 + r.x * step).reshape(ncup, 2)
    # make sure no initial overlap (tiny push apart)
    for _ in range(50):
        moved = False
        for i in range(ncup):
            for j in range(i + 1, ncup):
                d = xy[j] - xy[i]; n = np.linalg.norm(d); mn = 2 * C['r0'] + 0.0005
                if n < mn:
                    u = d / max(n, 1e-9); s = (mn - n) / 2; xy[i] -= u * s; xy[j] += u * s; moved = True
        if not moved: break
    return xy


# ---------------------------------------------------------------- physics
def simulate(P, rob, xy):
    ph = P['phys']
    tz = P['table_z']
    cups0 = [(x, y, tz, (1, 0, 0, 0)) for x, y in xy]
    m = mujoco.MjModel.from_xml_string(build_xml(P, cups0))
    m.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_AUTORESET)
    d = mujoco.MjData(m)
    t = np.asarray(rob['t'], float); J = np.asarray(rob['joints'], float); g = np.asarray(rob['gripper'], float)
    n = len(t)
    mono = n > 3 and np.all(np.diff(t) > 0)
    spl = CubicSpline(t, J, axis=0) if mono else None
    dt = m.opt.timestep
    jid = [m.joint(f'j{i+1}').qposadr[0] for i in range(6)]
    vid = [m.joint(f'j{i+1}').dofadr[0] for i in range(6)]
    fid = [m.joint('jf1').qposadr[0], m.joint('jf2').qposadr[0]]
    cupb = [m.body(f'cup{k}').id for k in range(len(xy))]

    def arm_at(tt):
        tt = min(max(tt, t[0]), t[-1])
        if spl is None:
            if n < 2: return J[0], np.zeros(6)
            q = np.array([np.interp(tt, t, J[:, i]) for i in range(6)])
            q2 = np.array([np.interp(tt + 1e-3, t, J[:, i]) for i in range(6)])
            return q, (q2 - q) / 1e-3
        return spl(tt), spl(tt, 1)

    def grip_at(tt):
        return np.interp(tt, t, g)
    q0, _ = arm_at(t[0])
    d.qpos[jid] = q0
    go = grip_at(t[0])
    gs = P['geo'].get('gscale', 1.0)
    tgt = max(gs * go - ph['squeeze'], ph['grip_min']) / 2
    d.qpos[fid] = np.clip(gs * go / 2, 0, 0.06)
    d.ctrl[:] = tgt
    mujoco.mj_forward(m, d)
    out_cups = []; out_f = []; out_q = []
    tt = t[0]
    k = 0
    while k < n:
        # record at frame time
        if tt >= t[k] - 1e-9:
            out_cups.append([(d.xpos[b].copy(), d.xmat[b].reshape(3, 3).copy()) for b in cupb])
            out_f.append(d.qpos[fid].copy()); out_q.append(d.qpos[jid].copy())
            k += 1
            if k >= n: break
        qa, va = arm_at(tt + dt)
        d.qpos[jid] = qa; d.qvel[vid] = va
        gg = grip_at(tt + dt)
        d.ctrl[:] = max(gs * gg - ph['squeeze'], ph['grip_min']) / 2
        q_b, v_b = d.qpos.copy(), d.qvel.copy()
        mujoco.mj_step(m, d)
        if not (np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all()):
            # numerical failure (should not happen): keep the last good state, at rest
            d.qpos[:] = q_b; d.qvel[:] = 0; d.qacc_warmstart[:] = 0
        d.qpos[jid] = qa; d.qvel[vid] = va
        tt += dt
    return out_cups, np.array(out_f), np.array(out_q)


# ---------------------------------------------------------------- masks
def prim_bbox(cam, p):
    """conservative image bbox of a primitive (u0, v0, u1, v1) or None if behind the camera"""
    k = p[0]
    if k == 'cap':
        X = np.array([p[1], p[2]]); r = p[3]
    elif k == 'box':
        c, R, h = p[1], p[2], p[3]
        s = np.array([[i, j, l] for i in (-1, 1) for j in (-1, 1) for l in (-1, 1)], float)
        X = c + (s * h) @ R.T; r = 0.0
    elif k == 'fru':
        c, ax, r0, r1, hg = p[1:6]
        X = np.array([c, c + ax * hg]); r = max(r0, r1)
    elif k == 'poly':
        X = p[3]; r = 0.0
    if not np.all(np.isfinite(X)): return None
    uv, z = project(cam, X)
    if (z <= 0.02).any(): return None
    pad = cam['f'] * r / z.min() + 3
    return uv[:, 0].min() - pad, uv[:, 1].min() - pad, uv[:, 0].max() + pad, uv[:, 1].max() + pad


def render_masks(P, cam, cups, fingers, qs):
    C = P['cup']; G = P['geo']
    n = len(cups)
    masks = np.zeros((n, H, W), bool)
    for k in range(n):
        cp = cup_prims(cups[k], C)
        rp = robot_prims(qs[k], fingers[k], G)
        cb = [prim_bbox(cam, p) for p in cp]
        rb = [prim_bbox(cam, p) for p in rp]
        for j, b in enumerate(cb):
            if b is None or not np.all(np.isfinite(b)): continue
            b = np.clip(b, -10 * W, 10 * W)
            u0, v0 = max(int(np.floor(b[0])), 0), max(int(np.floor(b[1])), 0)
            u1, v1 = min(int(np.ceil(b[2])), W - 1), min(int(np.ceil(b[3])), H - 1)
            if u1 <= u0 or v1 <= v0: continue
            # occluders: other cups and robot parts whose bbox overlaps
            occ = [p for p, bb in zip(cp, cb) if bb is not None and p is not cp[j] and not (bb[0] > u1 or bb[2] < u0 or bb[1] > v1 or bb[3] < v0)]
            occ += [p for p, bb in zip(rp, rb) if bb is None or not (bb[0] > u1 or bb[2] < u0 or bb[1] > v1 or bb[3] < v0)]
            gv, gu = np.mgrid[v0:v1 + 1, u0:u1 + 1]
            o, D = rays(cam, gu.ravel().astype(float), gv.ravel().astype(float))
            _, idx = cast(o, D, [cp[j]] + occ)
            masks[k, v0:v1 + 1, u0:u1 + 1] |= (idx == 0).reshape(gv.shape)
    return masks


def main():
    a = [x for x in sys.argv[1:] if not x.startswith('--')]
    IN, OUT = a[0], a[1]
    render = '--render' in sys.argv
    os.makedirs(OUT, exist_ok=True)
    P = load_params(); cam = make_cam(P['cam'])
    rob = dict(np.load(os.path.join(IN, 'robot.npz')))
    mask0 = cv2.imread(os.path.join(IN, 'mask_cups.png'), 0)
    t0 = time.time()
    xy = fit_start(mask0, cam, P)
    t1 = time.time()
    cups, fingers, qs = simulate(P, rob, xy)
    t2 = time.time()
    masks = render_masks(P, cam, cups, fingers, qs)
    t3 = time.time()
    np.savez_compressed(os.path.join(OUT, 'masks.npz'), cups=masks)
    print(f'start fit {t1-t0:.1f}s  sim {t2-t1:.1f}s  masks {t3-t2:.1f}s', file=sys.stderr)
    if render:
        import render as rd
        first = cv2.imread(os.path.join(IN, 'first.png'))
        rd.render_videos(P, cam, first, mask0, cups, fingers, qs, OUT)


if __name__ == '__main__':
    main()
