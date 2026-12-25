"""Planar rigid-body dynamics of the T block pushed by a round stick (own engine, numpy only).

State: pose (x, y, angle) and velocity of the block. The ONLY things that change the velocity are
  * Coulomb friction between the table and the block, summed over support points (feet + base),
    whose normal loads carry the weight and shift with the overturning moment of the push;
  * contact with the stick: a stiff, damped, unilateral normal force + Coulomb friction.
The stick is a kinematic body on the recorded path. Each step solves the implicit force balance for
the 3 velocities by a damped Newton iteration (friction laws regularised at ~1 mm/s)."""
import math
import numpy as np


def support(geo, q):
    """Support points (x, y, load share) in the block frame, centre of mass, radius of gyration^2."""
    L, W, S, Ws, H = geo
    n, h = 2, W / 2
    P = []
    nx = int(round(L / h))
    for a in range(nx):
        for b in range(n):
            P.append(((a + .5) / nx * L - L / 2, (b + .5) * h, L / nx * h))
    ny = int(round(S / h))
    for a in range(n):
        for b in range(ny):
            P.append(((a + .5) / n * Ws - Ws / 2, -(b + .5) * S / ny, Ws / n * S / ny))
    P = np.array(P)
    w = P[:, 2] / P[:, 2].sum()
    cy = float((w * P[:, 1]).sum())
    r2 = P[:, 0] ** 2 + (P[:, 1] - cy) ** 2
    I = float((w * r2).sum() + (W / n) ** 2 / 6)
    m = q['mar']
    feet = np.array([[-L / 2 + m, m], [-L / 2 + m, W - m], [L / 2 - m, m], [L / 2 - m, W - m],
                     [-Ws / 2 + m, -S + m], [Ws / 2 - m, -S + m]])
    a, b, c = q['fa'], q['fb'], q['fc']
    fw = np.exp(np.array([a + b, -a - b, a - b, -a + b, c, c]))
    fw /= fw.sum()
    pts = np.vstack([P[:, :2], feet])
    w = np.r_[w * (1 - q['feet']), fw * q['feet']]
    cm = cy + q['com']
    # statics: the centre of pressure at rest lies under the centre of mass
    X = np.c_[pts[:, 0], pts[:, 1] - cm]
    for _ in range(5):
        m1 = w @ X
        if abs(m1).max() < 1e-6:
            break
        w = np.clip(w * (1 - X @ np.linalg.solve((X * w[:, None]).T @ X, m1)), 0, None)
        w /= w.sum()
    return pts, w, cm, I * q['inert']


def _rect(x0, x1, y0, y1, x, y, rs, margin):
    """Contact of a disc (x, y, rs) with a rectangle: normal into the block, contact point, overlap."""
    cx, cy = min(max(x, x0), x1), min(max(y, y0), y1)
    dx, dy = x - cx, y - cy
    d = math.sqrt(dx * dx + dy * dy)
    if d > 1e-9:
        if d > rs + margin:
            return None
        return -dx / d, -dy / d, cx, cy, rs - d
    a = [x - x0, x1 - x, y - y0, y1 - y]
    k = a.index(min(a))
    return (1. if k == 0 else -1. if k == 1 else 0.), (1. if k == 2 else -1. if k == 3 else 0.), x, y, rs + a[k]


def simulate(q, geo, pose0, tip, dt, rec):
    """tip: (n+1, 2) stick positions at every step. rec: step indices at which the pose is recorded."""
    pts, w0, cm, I = support(geo, q)
    L, W, S, Ws = np.asarray(geo[:4]) + q['dW'] * np.array([1, 1, .5, 1])
    mug, muc, rs, K, D, eT, eC, hl, cpw = (q[k] for k in ('mug', 'muc', 'rs', 'k', 'damp', 'epsT', 'epsC', 'hl', 'cpw'))
    lx, ly = pts[:, 0], pts[:, 1] - cm
    th = pose0[2]
    x, y = pose0[0] - math.sin(th) * cm, pose0[1] + math.cos(th) * cm
    vx = vy = om = 0.
    sx = sy = 0.
    out, forces, no = np.zeros((len(rec), 3)), np.zeros((len(rec), 2)), 0
    fcx = fcy = 0.
    eT2, eC2 = eT * eT, eC * eC
    for st in range(rec[-1] + 1):
        c, s = math.cos(th), math.sin(th)
        while no < len(rec) and rec[no] <= st:
            out[no] = x + s * cm, y - c * cm, th
            forces[no] = fcx, fcy
            no += 1
        if st == rec[-1]:
            break
        tx0, ty0 = tip[st]
        ux0, uy0 = (tip[st + 1][0] - tx0) / dt, (tip[st + 1][1] - ty0) / dt
        rx, ry = tx0 - (x + s * cm), ty0 - (y - c * cm)
        bx, by = c * rx + s * ry, -s * rx + c * ry
        cons = []
        for h in (_rect(-L / 2, L / 2, 0., W, bx, by, rs, .004), _rect(-Ws / 2, Ws / 2, -S, W * .4, bx, by, rs, .004)):
            if h:
                n0, n1, cx, cy, pen = h
                cy -= cm
                cons.append((c * cx - s * cy, s * cx + c * cy, c * n0 - s * n1, s * n0 + c * n1, pen))
        if not cons and abs(vx) < 1e-6 and abs(vy) < 1e-6 and abs(om) < 1e-5:
            vx = vy = om = sx = sy = fcx = fcy = 0.
            continue
        px, py = c * lx - s * ly, s * lx + c * ly
        w = np.maximum(w0 * (1 + sx * px + sy * py), 0)
        w = w * (dt * mug / w.sum())

        def balance(v0, v1, v2, jac):
            ux, uy = v0 - v2 * py, v1 + v2 * px
            i2 = 1 / (ux * ux + uy * uy + eT2)
            g = w * np.sqrt(i2)
            gx, gy = g * ux, g * uy
            F0, F1, F2 = v0 - vx + gx.sum(), v1 - vy + gy.sum(), I * (v2 - om) + (px @ gy - py @ gx)
            J = None
            if jac:
                a, b, d = g - gx * ux * i2, -gx * uy * i2, g - gy * uy * i2
                a2, d2 = b * px - a * py, d * px - b * py
                A, B, C, E, G = a.sum(), b.sum(), d.sum(), a2.sum(), d2.sum()
                J = [1 + A, B, E, B, 1 + C, G, E, G, I + (px @ d2 - py @ a2)]
            fx_, fy_ = 0., 0.
            for qx, qy, nx, ny, pen in cons:
                rx, ry = ux0 - (v0 - v2 * qy), uy0 - (v1 + v2 * qx)
                un = rx * nx + ry * ny
                lam = K * (pen + dt * un) + D * un
                if pen + dt * un <= 0 or lam <= 0:
                    continue
                tx, ty = -ny, nx
                ut = rx * tx + ry * ty
                h = 1 / math.sqrt(ut * ut + eC2)
                mu = muc * (lam + .05) ** cpw            # friction coefficient grows slightly with load
                ft = mu * lam * ut * h
                fx, fy = lam * nx + ft * tx, lam * ny + ft * ty
                fx_ += fx
                fy_ += fy
                F0 -= dt * fx
                F1 -= dt * fy
                F2 -= dt * (qx * fy - qy * fx)
                if jac:
                    kn = K * dt + D
                    kt, kx = mu * lam * h * (1 - ut * ut * h * h), mu * kn * ut * h
                    a00 = nx * kn * nx + tx * (kt * tx + kx * nx)
                    a01 = nx * kn * ny + tx * (kt * ty + kx * ny)
                    a10 = ny * kn * nx + ty * (kt * tx + kx * nx)
                    a11 = ny * kn * ny + ty * (kt * ty + kx * ny)
                    b0, b1 = -a00 * qy + a01 * qx, -a10 * qy + a11 * qx
                    J[0] += dt * a00; J[1] += dt * a01; J[2] += dt * b0
                    J[3] += dt * a10; J[4] += dt * a11; J[5] += dt * b1
                    J[6] += dt * (-qy * a00 + qx * a10); J[7] += dt * (-qy * a01 + qx * a11); J[8] += dt * (-qy * b0 + qx * b1)
            return F0, F1, F2, J, fx_, fy_

        v0, v1, v2 = vx, vy, om
        F0, F1, F2, J, fcx, fcy = balance(v0, v1, v2, True)
        for _ in range(25):
            e0 = F0 * F0 + F1 * F1 + F2 * F2 / I
            if e0 < 1e-15:
                break
            a, b, c_, d, e, f, g, h, i = J
            C0, C1, C2 = e * i - f * h, c_ * h - b * i, b * f - c_ * e
            det = a * C0 + d * C1 + g * C2
            d0 = (C0 * F0 + C1 * F1 + C2 * F2) / det
            d1 = ((f * g - d * i) * F0 + (a * i - c_ * g) * F1 + (c_ * d - a * f) * F2) / det
            d2 = ((d * h - e * g) * F0 + (b * g - a * h) * F1 + (a * e - b * d) * F2) / det
            al = 1.
            for ls in range(12):
                n0, n1, n2 = v0 - al * d0, v1 - al * d1, v2 - al * d2
                r = balance(n0, n1, n2, True)
                if r[0] * r[0] + r[1] * r[1] + r[2] * r[2] / I < e0 * (1 - .1 * al):
                    break
                al *= .5
            v0, v1, v2 = n0, n1, n2
            F0, F1, F2, J, fcx, fcy = r
        # push height above the table shifts the load towards the leading side
        sx, sy = .8 * sx + .2 * hl * fcx, .8 * sy + .2 * hl * fcy
        vx, vy, om = v0, v1, v2
        x += dt * vx
        y += dt * vy
        th += dt * om
    return out, forces
