"""Planar rigid-body simulation of the T block pushed by the stick.

State: position of the centre of mass, angle, and their velocities.
Forces, all computed here every step:
  * gravity loads the bottom face. The block is not perfectly flat: most of its weight
    rests on a few support points ("feet") at outer corners, the rest is spread evenly.
    Coulomb friction with the table acts at each support point. The loads are placed so
    that their centre of pressure lies under the centre of mass (statics);
  * a push at height `push_height` above the table tips the load towards the push
    direction (statics: the centre of pressure moves by force * height / weight);
  * the stick is a vertical cylinder, moved exactly as recorded; it pushes through a stiff
    unilateral, critically damped spring along the contact normal, with Coulomb friction along it.
Each step is solved implicitly (backward Euler) with a damped Newton iteration.
"""
import math

G = 9.81
MASS = 0.2            # kg (only the ratio to the contact stiffness and to inertia matters)
V_EPS = 3e-4          # m/s, smoothing of table friction near zero slip
T_EPS = 2e-4          # m/s, the same for the stick contact
MAX_STEP = 0.004      # s
MAX_ADVANCE = 0.002   # m the stick may move per step
NEWTON_MAX = 30
NEWTON_TOL = 2e-5
LINESEARCH_SKIP = 1.5e-4


def support_points(rects, feet, com, uniform):
    """[(x, y, share of the weight)] relative to the centre of mass.

    rects: bar and stem (x0, y0, x1, y1) about the geometric centroid; feet: [(x, y, share)];
    uniform: share of the weight spread evenly over the footprint."""
    cells = []
    for (x0, y0, x1, y1), nx, ny in zip(rects, (8, 2), (2, 6)):
        a = (x1 - x0) * (y1 - y0) / nx / ny
        for i in range(nx):
            for j in range(ny):
                cells.append([x0 + (i + .5) * (x1 - x0) / nx, y0 + (j + .5) * (y1 - y0) / ny, a])
    area = sum(c[2] for c in cells)
    for c in cells:
        c[2] *= uniform / area
    total = sum(f[2] for f in feet)
    cells += [[x, y, w * (1 - uniform) / total] for x, y, w in feet]
    total = sum(c[2] for c in cells)
    for c in cells:
        c[2] /= total
    # statics: redistribute the load linearly so that its centre lies under the COM
    mx = sum(w * x for x, y, w in cells)
    my = sum(w * y for x, y, w in cells)
    sxx = sum(w * (x - mx) ** 2 for x, y, w in cells)
    syy = sum(w * (y - my) ** 2 for x, y, w in cells)
    sxy = sum(w * (x - mx) * (y - my) for x, y, w in cells)
    det = sxx * syy - sxy * sxy
    ex, ey = com[0] - mx, com[1] - my
    gx, gy = (syy * ex - sxy * ey) / det, (sxx * ey - sxy * ex) / det
    for c in cells:
        c[2] *= max(1 + gx * (c[0] - mx) + gy * (c[1] - my), 0.0)
    total = sum(c[2] for c in cells)
    return [(x - com[0], y - com[1], w / total) for x, y, w in cells]


def stick_position(t, tip, tq):
    """Catmull-Rom interpolation of the recorded stick path: position and velocity."""
    n = len(t)
    if tq <= t[0]:
        return tip[0][0], tip[0][1], 0.0, 0.0
    if tq >= t[-1]:
        return tip[-1][0], tip[-1][1], 0.0, 0.0
    lo, hi = 0, n - 1
    while hi - lo > 1:
        md = (lo + hi) // 2
        if t[md] <= tq:
            lo = md
        else:
            hi = md
    i = lo
    h = t[i + 1] - t[i]
    u = (tq - t[i]) / h
    u2, u3 = u * u, u * u * u
    out = [0.0] * 4
    for a in (0, 1):
        p1, p2 = tip[i][a], tip[i + 1][a]
        m1 = (p2 - tip[i - 1][a]) / (t[i + 1] - t[i - 1]) * h if i > 0 else p2 - p1
        m2 = (tip[i + 2][a] - p1) / (t[i + 2] - t[i]) * h if i + 2 < n else p2 - p1
        out[a] = ((2 * u3 - 3 * u2 + 1) * p1 + (u3 - 2 * u2 + u) * m1
                  + (-2 * u3 + 3 * u2) * p2 + (u3 - u2) * m2)
        out[a + 2] = ((6 * u2 - 6 * u) * p1 + (3 * u2 - 4 * u + 1) * m1
                      + (-6 * u2 + 6 * u) * p2 + (3 * u2 - 2 * u) * m2) / h
    return out


def closest_point(rect, px, py):
    """Closest boundary point of a rectangle and signed distance (negative inside)."""
    x0, y0, x1, y1 = rect
    cx = min(max(px, x0), x1)
    cy = min(max(py, y0), y1)
    if cx != px or cy != py:
        return cx, cy, math.hypot(px - cx, py - cy)
    m, side = px - x0, 0
    for k, d in ((1, x1 - px), (2, py - y0), (3, y1 - py)):
        if d < m:
            m, side = d, k
    qx, qy = px, py
    if side == 0:
        qx = x0
    elif side == 1:
        qx = x1
    elif side == 2:
        qy = y0
    else:
        qy = y1
    return qx, qy, -m


def solve3(a00, a01, a02, a11, a12, a22, b0, b1, b2):
    """Solve a symmetric 3x3 system."""
    c00 = a11 * a22 - a12 * a12
    c01 = a12 * a02 - a01 * a22
    c02 = a01 * a12 - a11 * a02
    det = a00 * c00 + a01 * c01 + a02 * c02
    c11 = a00 * a22 - a02 * a02
    c12 = a01 * a02 - a00 * a12
    c22 = a00 * a11 - a01 * a01
    return ((c00 * b0 + c01 * b1 + c02 * b2) / det,
            (c01 * b0 + c11 * b1 + c12 * b2) / det,
            (c02 * b0 + c12 * b1 + c22 * b2) / det)


class PushSim:
    def __init__(self, rects, feet, params):
        """rects, feet: about the geometric centroid of the outline (see support_points)."""
        p = self.p = dict(params)
        self.com = (p['com_x'], p['com_y'])
        self.rects = [(x0 - self.com[0], y0 - self.com[1], x1 - self.com[0], y1 - self.com[1])
                      for x0, y0, x1, y1 in rects]
        pts = support_points(rects, feet, self.com, p['uniform_share'])
        self.px = [a for a, _, _ in pts]
        self.py = [b for _, b, _ in pts]
        self.w = [c for _, _, c in pts]
        # rotational inertia of a homogeneous block with this footprint
        area = moment = 0.0
        for x0, y0, x1, y1 in rects:
            a, b = x1 - x0, y1 - y0
            area += a * b
            moment += a * b * ((a * a + b * b) / 12 + ((x0 + x1) / 2) ** 2 + ((y0 + y1) / 2) ** 2)
        self.inertia = MASS * moment / area

    def run(self, t, tip, pose0):
        """t (n,), tip (n, 2), pose0 = (x, y, angle) of the geometric centroid.

        Returns a list of n poses (x, y, angle), one per time in t."""
        p = self.p
        t = [float(v) for v in t]
        tip = [(float(a), float(b)) for a, b in tip]
        px, py, w0 = self.px, self.py, self.w
        n_pts = len(px)
        idx = range(n_pts)
        cx, cy = self.com
        mu_t, mu_p, kn, radius = p['mu_table'], p['mu_stick'], p['stiffness'], p['stick_radius']
        push_h, tau = p['push_height'], p['time_offset']
        ox, oy = p['stick_dx'], p['stick_dy']
        friction = mu_t * MASS * G
        damping = 2 * math.sqrt(kn * MASS)          # critically damped contact
        veps2 = V_EPS * V_EPS
        teps2 = T_EPS * T_EPS
        sqrt = math.sqrt

        # statistics of the support points, for the load transfer
        mx = sum(w0[i] * px[i] for i in idx)
        my = sum(w0[i] * py[i] for i in idx)
        s11 = sum(w0[i] * (px[i] - mx) ** 2 for i in idx)
        s22 = sum(w0[i] * (py[i] - my) ** 2 for i in idx)
        s12 = sum(w0[i] * (px[i] - mx) * (py[i] - my) for i in idx)
        sdet = s11 * s22 - s12 * s12

        th = float(pose0[2])
        X = float(pose0[0]) + math.cos(th) * cx - math.sin(th) * cy
        Y = float(pose0[1]) + math.sin(th) * cx + math.cos(th) * cy
        vx = vy = om = 0.0
        now = t[0]
        out = []
        for k in range(len(t)):
            while now < t[k] - 1e-9:
                _, _, svx, svy = stick_position(t, tip, now + tau)
                speed = math.hypot(svx, svy)
                h = min(MAX_STEP, MAX_ADVANCE / speed) if speed * MAX_STEP > MAX_ADVANCE \
                    else MAX_STEP
                if now + h > t[k]:
                    h = t[k] - now
                sx, sy, svx, svy = stick_position(t, tip, now + h + tau)
                sx += ox
                sy += oy
                c, s = math.cos(th), math.sin(th)

                # ---- contact detection: stick (circle) against bar and stem ----
                contacts = []
                bx = c * (sx - X) + s * (sy - Y)
                by = -s * (sx - X) + c * (sy - Y)
                for rect in self.rects:
                    qx, qy, d = closest_point(rect, bx, by)
                    pen = radius - d
                    if pen <= 0:
                        continue
                    dx, dy = qx - bx, qy - by
                    length = math.hypot(dx, dy)
                    if length < 1e-12:
                        continue
                    if d >= 0:
                        nx, ny = dx / length, dy / length
                    else:
                        nx, ny = -dx / length, -dy / length
                    wnx, wny = c * nx - s * ny, s * nx + c * ny      # normal, into block
                    rx_, ry_ = c * qx - s * qy, s * qx + c * qy      # lever arm
                    contacts.append((pen, wnx, wny, rx_ * wny - ry_ * wnx,
                                     rx_ * wnx + ry_ * wny,          # tangent lever
                                     wnx * svx + wny * svy,          # stick speed, normal
                                     -wny * svx + wnx * svy))        # and tangential
                if not contacts and vx == 0.0 and vy == 0.0 and om == 0.0:
                    now += h
                    continue

                rx = [c * px[i] - s * py[i] for i in idx]
                ry = [s * px[i] + c * py[i] for i in idx]

                # ---- implicit velocity update ----
                M, I = MASS / h, self.inertia / h
                ck = kn * h + damping
                ux, uy, uw = vx, vy, om
                for it in range(NEWTON_MAX):
                    lag = []
                    for pen, nx, ny, ln, lt, vpn, vpt in contacts:
                        fn = kn * pen - ck * (nx * ux + ny * uy + ln * uw - vpn)
                        lag.append(fn if fn > 0 else 0.0)
                    if it < 4:       # load on the support points: gravity + tipping by the push
                        Fx = sum(f * cn[1] for f, cn in zip(lag, contacts))
                        Fy = sum(f * cn[2] for f, cn in zip(lag, contacts))
                        fbx, fby = c * Fx + s * Fy, -s * Fx + c * Fy
                        ex, ey = push_h * fbx / (MASS * G), push_h * fby / (MASS * G)
                        gx = (s22 * ex - s12 * ey) / sdet
                        gy = (s11 * ey - s12 * ex) / sdet
                        load = [w0[i] * max(1 + gx * (px[i] - mx) + gy * (py[i] - my), 0.0)
                                for i in idx]
                        total = sum(load)
                        load = [friction * v / total for v in load]
                    g0, g1, g2 = M * (ux - vx), M * (uy - vy), I * (uw - om)
                    a00, a11, a22 = M, M, I
                    a01 = a02 = a12 = 0.0
                    E = 0.5 * (M * (ux - vx) ** 2 + M * (uy - vy) ** 2 + I * (uw - om) ** 2)
                    for f, x_, y_ in zip(load, rx, ry):          # table friction
                        sx_ = ux - uw * y_
                        sy_ = uy + uw * x_
                        q = sqrt(sx_ * sx_ + sy_ * sy_ + veps2)
                        ci = f / q
                        E += f * q
                        fx_, fy_ = ci * sx_, ci * sy_
                        g0 += fx_
                        g1 += fy_
                        g2 += x_ * fy_ - y_ * fx_
                        r = 0.9 / (q * q)
                        hxx = ci * (1 - r * sx_ * sx_)
                        hyy = ci * (1 - r * sy_ * sy_)
                        hxy = -ci * r * sx_ * sy_
                        a00 += hxx
                        a11 += hyy
                        a01 += hxy
                        a02 += x_ * hxy - y_ * hxx
                        a12 += x_ * hyy - y_ * hxy
                        a22 += y_ * y_ * hxx - 2 * x_ * y_ * hxy + x_ * x_ * hyy
                    for (pen, nx, ny, ln, lt, vpn, vpt), fl in zip(contacts, lag):
                        un = nx * ux + ny * uy + ln * uw - vpn
                        ut = -ny * ux + nx * uy + lt * uw - vpt
                        fn = kn * pen - ck * un
                        if fn > 0:                               # normal force
                            E += fn * fn / (2 * ck)
                            g0 -= nx * fn
                            g1 -= ny * fn
                            g2 -= ln * fn
                            a00 += ck * nx * nx
                            a01 += ck * nx * ny
                            a02 += ck * nx * ln
                            a11 += ck * ny * ny
                            a12 += ck * ny * ln
                            a22 += ck * ln * ln
                        f = mu_p * fl                            # friction on the stick
                        q = sqrt(ut * ut + teps2)
                        ci = f / q
                        E += f * q
                        ht = ci * (1 - 0.9 * ut * ut / (q * q))
                        g0 += -ny * ci * ut
                        g1 += nx * ci * ut
                        g2 += lt * ci * ut
                        a00 += ht * ny * ny
                        a01 += -ht * ny * nx
                        a02 += -ht * ny * lt
                        a11 += ht * nx * nx
                        a12 += ht * nx * lt
                        a22 += ht * lt * lt
                    d0, d1, d2 = solve3(a00, a01, a02, a11, a12, a22, g0, g1, g2)

                    if abs(d0) + abs(d1) + 0.05 * abs(d2) < LINESEARCH_SKIP:
                        ux, uy, uw = ux - d0, uy - d1, uw - d2      # converged
                        break
                    step = 1.0
                    for _ in range(12):                          # backtracking
                        nx_, ny_, nw_ = ux - step * d0, uy - step * d1, uw - step * d2
                        En = 0.5 * (M * (nx_ - vx) ** 2 + M * (ny_ - vy) ** 2
                                    + I * (nw_ - om) ** 2)
                        for f, x_, y_ in zip(load, rx, ry):
                            sx_ = nx_ - nw_ * y_
                            sy_ = ny_ + nw_ * x_
                            En += f * sqrt(sx_ * sx_ + sy_ * sy_ + veps2)
                        for (pen, nx, ny, ln, lt, vpn, vpt), fl in zip(contacts, lag):
                            fn = kn * pen - ck * (nx * nx_ + ny * ny_ + ln * nw_ - vpn)
                            if fn > 0:
                                En += fn * fn / (2 * ck)
                            ut = -ny * nx_ + nx * ny_ + lt * nw_ - vpt
                            En += mu_p * fl * sqrt(ut * ut + teps2)
                        if En <= E + 1e-15:
                            break
                        step *= 0.5
                    dv = abs(nx_ - ux) + abs(ny_ - uy) + 0.05 * abs(nw_ - uw)
                    ux, uy, uw = nx_, ny_, nw_
                    if it >= 1 and dv < NEWTON_TOL:
                        break
                vx, vy, om = ux, uy, uw
                if not contacts and sqrt(vx * vx + vy * vy) + 0.05 * abs(om) < 2e-3:
                    vx = vy = om = 0.0
                X += h * vx
                Y += h * vy
                th += h * om
                now += h
            c, s = math.cos(th), math.sin(th)
            out.append((X - (c * cx - s * cy), Y - (s * cx + c * cy), th))
        return out
