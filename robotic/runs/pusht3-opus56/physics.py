"""Planar rigid-body pusher simulation. The block moves only through stick contact forces and table friction."""
import numpy as np
from math import sin, cos, sqrt, hypot
SUB = 10          # sub-steps per video frame
G = 9.81
H_COM = .016      # height of the centre of mass (m)


def catmull(a, b, c, d, u):
    return .5 * (2 * b + (c - a) * u + (2 * a - 5 * b + 4 * c - d) * u * u + (3 * b - a - 3 * c + d) * u ** 3)


def simulate(params, block, tip, q0):
    """tip: (n,2) recorded stick positions; q0: start pose (x, y, angle) of the bar centre. Returns (n,3) poses."""
    L, W1, SL, W2 = block[:4]
    mug, mu, r, lu, lv, kr, comp, dx, dy, lag, eps, hc, kv, kd = params
    # --- pressure: sample points of the base with a fixed, fitted load distribution
    pts = []
    A = L * W1 + SL * W2
    for a, b, c, d, nu, nv in ((-L / 2, L / 2, -W1 / 2, W1 / 2, 24, 6), (-W2 / 2, W2 / 2, W1 / 2, W1 / 2 + SL, 6, 16)):
        for i in range(nu):
            for j in range(nv):
                pts.append((a + (b - a) * (i + .5) / nu, c + (d - c) * (j + .5) / nv, (b - a) * (d - c) / nu / nv / A))
    pu, pv, area = np.array(pts).T
    gv = SL * W2 * (W1 / 2 + SL / 2) / A       # centre of mass, on the stem axis
    pv = pv - gv
    r2 = pu ** 2 + pv ** 2
    I = float(area @ r2)                       # inertia per unit mass (uniform density)
    w0 = area * np.exp(lu * pu / .05 + lv * pv / .05 + kr * (r2 / I - 1) + kd * (pu ** 2 - pv ** 2) / I)
    w0 /= w0.sum()
    cu, cv = pu - w0 @ pu, pv - w0 @ pv
    Sinv = np.linalg.inv(np.array([[w0 @ (cu * cu), w0 @ (cu * cv)], [w0 @ (cu * cv), w0 @ (cv * cv)]]))
    shift = np.zeros(2)
    # --- outline
    V = [(-L / 2, -W1 / 2), (L / 2, -W1 / 2), (L / 2, W1 / 2), (W2 / 2, W1 / 2), (W2 / 2, W1 / 2 + SL),
         (-W2 / 2, W1 / 2 + SL), (-W2 / 2, W1 / 2), (-L / 2, W1 / 2)]
    V = [(a, b - gv) for a, b in V]
    convex = (1, 1, 1, 0, 1, 1, 0, 1)
    n = len(tip)
    dt = .1 / SUB

    def stick(tt):
        tt = min(max(tt + lag * 10, 0), n - 1)
        k = min(int(tt), max(n - 2, 0))
        a, b, c, d = tip[max(k - 1, 0)], tip[k], tip[min(k + 1, n - 1)], tip[min(k + 2, n - 1)]
        p = catmull(a, b, c, d, tt - k)
        return float(p[0]) + dx, float(p[1]) + dy

    th = float(q0[2])
    x, y = q0[0] - sin(th) * gv, q0[1] + cos(th) * gv
    vx = vy = om = 0.
    out = np.zeros((n, 3))
    px, py = stick(0.)
    for fr in range(n):
        out[fr] = x + sin(th) * gv, y - cos(th) * gv, th
        if fr == n - 1:
            break
        for s in range(1, SUB + 1):
            nx, ny = stick(fr + s / SUB)
            svx, svy = (nx - px) / dt, (ny - py) / dt
            c, sn = cos(th), sin(th)
            # contacts between the round stick and the outline (block frame)
            qx, qy = c * (px - x) + sn * (py - y), -sn * (px - x) + c * (py - y)
            px, py = nx, ny
            con = []
            for e in range(8):
                P, Q, O = V[e], V[(e + 1) % 8], V[e - 1]
                ex, ey = Q[0] - P[0], Q[1] - P[1]
                l = hypot(ex, ey)
                ex /= l
                ey /= l
                ax, ay = qx - P[0], qy - P[1]
                t, h = ax * ex + ay * ey, ax * ey - ay * ex
                if 0 <= t <= l and -.012 < h < r + .02:
                    con.append((ey, -ex, P[0] + t * ex, P[1] + t * ey, h - r))
                if convex[e] and t < 0 and ax * (P[0] - O[0]) + ay * (P[1] - O[1]) > 0:
                    D = hypot(ax, ay)
                    if 1e-9 < D < r + .02:
                        con.append((ax / D, ay / D, P[0], P[1], D - r))
            if not con and vx * vx + vy * vy + I * om * om < 1e-12:
                vx = vy = om = 0.
                shift[:] = 0
                continue
            b0, b1, b2 = c * vx + sn * vy, -sn * vx + c * vy, om       # block velocity, block frame
            pvx, pvy = c * svx + sn * svy, -sn * svx + c * svy         # stick velocity, block frame
            # pressure moves towards the side the block is pushed to (moment balance about the base)
            g = Sinv @ shift
            w = w0 * np.maximum(1 + g[0] * cu + g[1] * cv, 0)
            w *= mug * max(1 + kv * hypot(b0, b1) / .2, .1) / w.sum()
            z = [b0, b1, b2]
            ln, lt = [0.] * len(con), [0.] * len(con)
            for it in range(12):
                # Coulomb friction of every base point, implicit in the velocity
                a1, a2 = z[0] - z[2] * pv, z[1] + z[2] * pu
                f = dt * w / np.sqrt(a1 * a1 + a2 * a2 + eps * eps)
                fu, fv = f * pu, f * pv
                m00, m02, m12 = 1 + float(f.sum()), -float(fv.sum()), float(fu.sum())
                m22 = I + float(fu @ pu + fv @ pv)
                S = m22 - (m02 * m02 + m12 * m12) / m00

                def solve(f0, f1, f2):
                    z2 = (f2 - (m02 * f0 + m12 * f1) / m00) / S
                    return (f0 - m02 * z2) / m00, (f1 - m12 * z2) / m00, z2
                zo = z
                z = list(solve(b0, b1, I * b2))
                rows = []
                for k, (nu, nv, ru, rv, gap) in enumerate(con):
                    an, at = solve(-nu, -nv, -(ru * nv - rv * nu)), solve(nv, -nu, -ru * nu - rv * nv)
                    kn = -(nu * (an[0] - an[2] * rv) + nv * (an[1] + an[2] * ru)) + comp
                    kt = nv * (at[0] - at[2] * rv) - nu * (at[1] + at[2] * ru)
                    rows.append((nu, nv, ru, rv, nu * pvx + nv * pvy + gap / dt, nv * pvx - nu * pvy, an, at, kn, kt))
                    for j in range(3):
                        z[j] += ln[k] * an[j] + lt[k] * at[j]
                for _ in range(20 if len(con) > 1 else 6 if con else 0):
                    for k, (nu, nv, ru, rv, cn, ct, an, at, kn, kt) in enumerate(rows):
                        # no penetration, push only
                        o = ln[k]
                        ln[k] = max(o - (cn - nu * (z[0] - z[2] * rv) - nv * (z[1] + z[2] * ru) + comp * o) / kn, 0.)
                        d = ln[k] - o
                        z = [z[0] + d * an[0], z[1] + d * an[1], z[2] + d * an[2]]
                        # Coulomb friction stick-block
                        o = lt[k]
                        M = mu * ln[k]
                        lt[k] = min(max(o - (nv * (z[0] - z[2] * rv) - nu * (z[1] + z[2] * ru) - ct) / kt, -M), M)
                        d = lt[k] - o
                        z = [z[0] + d * at[0], z[1] + d * at[1], z[2] + d * at[2]]
                if abs(z[0] - zo[0]) + abs(z[1] - zo[1]) + .05 * abs(z[2] - zo[2]) < 1e-6:
                    break
            Fu = sum(-q[0] * a + q[1] * b for q, a, b in zip(con, ln, lt)) / dt
            Fv = sum(-q[1] * a - q[0] * b for q, a, b in zip(con, ln, lt)) / dt
            tu, tv = (Fu * hc - (z[0] - b0) / dt * H_COM) / G, (Fv * hc - (z[1] - b1) / dt * H_COM) / G
            q = hypot(tu, tv)
            if q > .03:
                tu, tv = tu * .03 / q, tv * .03 / q
            shift += .3 * (np.array([tu, tv]) - shift)
            vx, vy, om = c * z[0] - sn * z[1], sn * z[0] + c * z[1], z[2]
            x += dt * vx
            y += dt * vy
            th += dt * om
    return out
