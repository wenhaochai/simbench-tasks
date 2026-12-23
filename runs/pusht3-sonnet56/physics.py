"""Planar rigid-body simulation of the T block on the table, pushed by the stick.

The block is a rigid body (x, y, theta) driven only by
  * table friction: Coulomb friction with stick-slip at support points spread over its underside
    (each point is a stiff spring-damper "bristle" whose force saturates at mu * load),
  * contact with the stick (a vertical cylinder that moves exactly as recorded): penalty normal
    force plus Coulomb friction with stick-slip,
and integrated with semi-implicit Euler. Mass is normalised to 1 (only ratios matter).
Everything is batched: B independent worlds are stepped together (used for fitting; sim.py uses B=1).
"""
import numpy as np
from geom import t_polys

G = 9.81
DT = 0.001

def support_points(dim, n=(8, 2, 2, 6)):
    """Cell centres of a grid on bar and stem, with cell areas."""
    bar, stem = t_polys(dim)
    pts, area = [], []
    for rect, nx, ny in ((bar, n[0], n[1]), (stem, n[2], n[3])):
        (x0, y0), (x1, y1) = rect[0], rect[2]
        for i in range(nx):
            for j in range(ny):
                pts.append((x0 + (i+.5)*(x1-x0)/nx, y0 + (j+.5)*(y1-y0)/ny))
                area.append((x1-x0)*(y1-y0)/(nx*ny))
    return np.array(pts), np.array(area), len(range(n[0]*n[1]))

def outline(dim):
    bar, stem = t_polys(dim)
    return np.array([bar[0], stem[3], stem[0], stem[1], stem[2], bar[1], bar[2], bar[3]])

def resample(t, tip):
    """Stick path at the physics step (linear between the recorded samples)."""
    ts = np.arange(int(round((t[-1]-t[0])/DT)) + 1) * DT + t[0]
    return ts, np.stack([np.interp(ts, t, tip[:, k]) for k in range(2)], 1)

def simulate(dim, params, pose0, paths, times):
    """params: list of B dicts; pose0: (B,3); paths: list of B stick paths (n,2) at DT;
    times: list of B arrays of output times. Returns list of B arrays (len(times), 3)."""
    B = len(params)
    get = lambda k: np.array([p[k] for p in params], float)
    pts0, area, nbar = support_points(dim)
    N = len(pts0)
    # load distribution over the underside (where the block actually touches the table)
    X, Y = pts0[:, 0][None], pts0[:, 1][None]
    R2 = (X**2 + Y**2) / np.mean(pts0**2 @ [1, 1])
    w = area[None] * np.clip(1 + get('kx')[:, None]*X/0.05 + get('ky')[:, None]*Y/0.05, 0.05, None)
    w = w * np.exp(get('edge')[:, None] * (R2 - 1))
    w[:, nbar:] *= np.exp(get('stem'))[:, None]
    w /= w.sum(1, keepdims=True)
    # centre of mass: that of the uniform block (origin); moment of inertia of the uniform T
    inertia = float(np.sum(area * (pts0**2).sum(1)) / area.sum())
    spread = get('spread')[:, None]
    bx, by = pts0[:, 0][None]*spread, pts0[:, 1][None]*spread
    mug = get('mu')*G
    mug1 = mug[:, None]
    mu_c, r = get('mu_c'), get('r')
    off = np.stack([get('dx'), get('dy')], 1)
    kf, df = 250.0**2, 2*0.7*250.0
    kc, dc = 40000.0, 250.0
    kt, dtan = 20000.0, 150.0
    O = outline(dim); Ax, Ay = O[:, 0][None], O[:, 1][None]
    Ex, Ey = np.roll(O[:, 0], -1)[None]-Ax, np.roll(O[:, 1], -1)[None]-Ay
    E2 = Ex**2 + Ey**2
    bar, stem = t_polys(dim)
    (ax0, ay0), (ax1, ay1) = bar[0], bar[2]; (cx0, cy0), (cx1, cy1) = stem[0], stem[2]

    nsteps = max(len(p) for p in paths)
    tipx = np.empty((nsteps, B)); tipy = np.empty((nsteps, B))
    for b, p in enumerate(paths):
        tipx[:, b] = np.r_[p[:, 0], np.full(nsteps-len(p), p[-1, 0])] + off[b, 0]
        tipy[:, b] = np.r_[p[:, 1], np.full(nsteps-len(p), p[-1, 1])] + off[b, 1]
    out_steps = [np.clip(np.round((tm - tm[0])/DT).astype(int), 0, len(paths[b])-1) for b, tm in enumerate(times)]
    rec = np.unique(np.concatenate(out_steps)); hist = np.empty((len(rec), B, 3)); ri = 0

    pose0 = np.asarray(pose0, float)
    x, y, th = pose0[:, 0].copy(), pose0[:, 1].copy(), pose0[:, 2].copy()
    vx = np.zeros(B); vy = np.zeros(B); om = np.zeros(B)
    c, s = np.cos(th)[:, None], np.sin(th)[:, None]
    anx = x[:, None] + c*bx - s*by; any_ = y[:, None] + s*bx + c*by
    slip = np.zeros(B)                 # tangential contact deflection
    idx = np.arange(B)
    reach = np.abs(O).max()*1.5
    for n in range(nsteps):
        if ri < len(rec) and rec[ri] == n:
            hist[ri, :, 0] = x; hist[ri, :, 1] = y; hist[ri, :, 2] = th; ri += 1
        qx, qy = tipx[n], tipy[n]
        m = n + 1 if n + 1 < nsteps else n
        near = (qx-x)**2 + (qy-y)**2 < (reach + r)**2
        if not near.any() and np.abs(vx).max() < 1e-5 and np.abs(vy).max() < 1e-5 and np.abs(om).max() < 1e-4:
            slip[:] = 0
            continue
        c, s = np.cos(th), np.sin(th)
        # ---- table friction
        rx = c[:, None]*bx - s[:, None]*by; ry = s[:, None]*bx + c[:, None]*by
        px = x[:, None] + rx; py = y[:, None] + ry
        ex = px - anx; ey = py - any_
        mag = kf*np.sqrt(ex*ex + ey*ey)
        sliding = mag > mug1
        scale = np.where(sliding, mug1/np.maximum(mag, 1e-12), 1.0)
        ex *= scale; ey *= scale
        anx = px - ex; any_ = py - ey
        damp = np.where(sliding, 0.0, df)
        fx = -kf*ex - damp*(vx[:, None] - om[:, None]*ry)
        fy = -kf*ey - damp*(vy[:, None] + om[:, None]*rx)
        fx *= w; fy *= w
        Fx = fx.sum(1); Fy = fy.sum(1); Tq = (rx*fy - ry*fx).sum(1)
        # ---- stick contact
        if near.any():
            dx, dy = qx - x, qy - y
            lx, ly = c*dx + s*dy, -s*dx + c*dy            # stick centre in the block frame
            u = np.clip(((lx[:, None]-Ax)*Ex + (ly[:, None]-Ay)*Ey)/E2, 0, 1)
            gx = lx[:, None] - (Ax + u*Ex); gy = ly[:, None] - (Ay + u*Ey)
            d2 = gx*gx + gy*gy
            j = d2.argmin(1); d = np.sqrt(d2[idx, j]); gx = gx[idx, j]; gy = gy[idx, j]
            inside = ((lx > ax0) & (lx < ax1) & (ly > ay0) & (ly < ay1)) | ((lx > cx0) & (lx < cx1) & (ly > cy0) & (ly <= cy1+1e-9))
            sign = np.where(inside, -1.0, 1.0)
            pen = r - sign*d
            touch = pen > 0
            if touch.any():
                inv = sign/np.maximum(d, 1e-9)
                nlx, nly = gx*inv, gy*inv                 # outward normal (block -> stick)
                nx, ny = c*nlx - s*nly, s*nlx + c*nly
                cpx, cpy = qx - nx*(r - pen), qy - ny*(r - pen)
                ax, ay = cpx - x, cpy - y
                relx = (tipx[m] - qx)/DT - (vx - om*ay)   # stick minus block velocity at the contact
                rely = (tipy[m] - qy)/DT - (vy + om*ax)
                vn = relx*nx + rely*ny
                fn = np.where(touch, np.maximum(0, kc*pen - dc*vn), 0.0)
                tx, ty = -ny, nx
                vt = relx*tx + rely*ty
                slip = np.where(touch, slip + vt*DT, 0.0)
                lim = mu_c*fn
                ft = kt*slip + dtan*vt
                over = np.abs(ft) > lim
                ft = np.clip(ft, -lim, lim)
                slip = np.where(over & touch, ft/kt, slip)
                cfx, cfy = -fn*nx + ft*tx, -fn*ny + ft*ty   # force on the block
                Fx += cfx; Fy += cfy; Tq += ax*cfy - ay*cfx
            else:
                slip[:] = 0
        else:
            slip[:] = 0
        vx += DT*Fx; vy += DT*Fy; om += DT*Tq/inertia
        x += DT*vx; y += DT*vy; th += DT*om
    return [hist[np.searchsorted(rec, st), b] for b, st in enumerate(out_steps)]
