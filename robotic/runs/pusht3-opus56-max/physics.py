"""Rigid T-block on a table, pushed by a round stick.  Forward dynamics only.

Unknowns per step: the block's planar velocity (vx, vy, w).  Forces on the block (all per unit mass):
  * gravity, carried by a few support points under the block (a slightly warped rigid block touches the table near its
    three ends).  Their loads come from static balance, including the tipping moment of the push, so the load moves
    forward while the block is pushed;
  * dry friction of every support point on the table, against that point's own sliding direction;
  * the small horizontal part of gravity on a table that is not perfectly level;
  * contact with the stick: a stiff one-sided spring along the normal (only pushes, never pulls) and Coulomb friction
    along the surface.  Nothing else couples block and robot.
Each step solves momentum balance implicitly (backward Euler, Newton with line search).
The robot enters only as the position of the stick; the block is never moved, attached or corrected by a rule.
"""
import numpy as np
G = 9.81

class Block:
    """T made of two boxes. Body axes: x along the bar, stem points to -y, origin = centre of the bar."""
    def __init__(self, dims, p):
        L, W, S, V, H = dims
        A1, A2 = L * W, S * V
        yc = -(W + S) / 2 * A2 / (A1 + A2)                         # centroid of the T
        self.com = np.array([p['cx'], yc + p['cy']])
        self.boxes = [(np.array([0., 0.]) - self.com, np.array([L / 2, W / 2])),
                      (np.array([0., -(W + S) / 2]) - self.com, np.array([V / 2, S / 2]))]
        # moment of inertia / mass of the solid T about its centroid
        self.I = p.get('Is', 1.) * (A1 * ((L * L + W * W) / 12 + yc ** 2) + A2 * ((V * V + S * S) / 12 + (yc + (W + S) / 2) ** 2)) / (A1 + A2)
        # support points: near one corner of each bar end and two on the stem end (positions relative to the half sizes)
        side = lambda u: np.clip(u, -1, 1)
        yl, yr, y2 = W / 2 * side(p['py'] + p['pb']), W / 2 * side(p['py'] - p['pb']), -W / 2 - S * p['pz']
        self.pts = np.array([[-L / 2 * min(1, p['px'] + p['pa']), yl], [L / 2 * min(1, p['px'] - p['pa']), yr],
                             [V / 2 * max(-1, p['ps'] - p['pv']), y2], [V / 2 * min(1, p['ps'] + p['pv']), y2]]) - self.com
        self.w = np.array([1., 1., .5, .5]) / 3
        X = np.c_[np.ones(4), self.pts]
        self.S = (X * self.w[:, None]).T @ X

    def loads(self, shift):
        """vertical load of each support point (sum 1) with the centre of pressure at `shift` from the centre of mass"""
        a = np.linalg.solve(self.S, np.r_[1., shift])
        n = np.maximum(self.w * (a[0] + self.pts @ a[1:]), 0)
        return n / n.sum()

    def nearest(self, loc):
        """for both boxes: nearest surface point q to the point loc, outward direction e and signed distance d"""
        for b0, half in self.boxes:
            u = loc - b0; q = np.clip(u, -half, half); e = u - q; d = np.hypot(e[0], e[1])
            if d > 1e-9: e = e / d
            else:
                pen = half - np.abs(u); j = int(np.argmin(pen)); e = np.zeros(2); e[j] = np.sign(u[j]) or 1.; d = -pen[j]; q = u.copy(); q[j] = e[j] * half[j]
            yield b0 + q, e, d

def simulate(block, p, stick, times, q0):
    """stick: (n+1,2) positions of the stick axis at `times` (s); q0: start pose (x,y,angle) of the body axes.
    Returns the pose at every step (n+1,3)."""
    mus, muc, k, heff, rs, beta, e2 = p['mus'], p['muc'], p['k'], p['heff'], p['r'], p['sv'], 4e-8
    I, com, P = block.I, block.com, block.pts; slope = np.array([p['gx'], p['gy'], 0.])
    c, s = np.cos(q0[2]), np.sin(q0[2])
    x = np.array([q0[0] + c * com[0] - s * com[1], q0[1] + s * com[0] + c * com[1]]); th = q0[2]
    v = np.zeros(3); F = np.zeros(2); out = np.zeros((len(stick), 3))
    # a start pose that overlaps the stick is pushed out slowly (0.1 m/s) instead of being shot away; zero in normal runs
    over = max(0., rs - min(d for _, _, d in block.nearest((stick[0] - x) @ np.array([[c, -s], [s, c]]))))
    for i in range(len(stick)):
        c, s = np.cos(th), np.sin(th); R = np.array([[c, -s], [s, c]])
        out[i] = np.r_[x - R @ com, th]
        if i + 1 == len(stick): break
        h = times[i + 1] - times[i]; M = np.array([1., 1., I]) / h; ps = stick[i + 1]; vs = (ps - stick[i]) / h
        # contacts of the stick circle with the two boxes
        con = []; loc = (ps - x) @ R; touch = False
        ease = max(0., over - .1 * (times[i + 1] - times[0])) if over else 0.
        for q, e, d in block.nearest(loc):
            d += ease
            if d - rs < .004:
                n = R @ e; t = np.array([-n[1], n[0]]); r = R @ q
                con.append((d - rs, np.r_[n, r[0] * n[1] - r[1] * n[0]], np.r_[t, r[0] * t[1] - r[1] * t[0]], t @ vs)); touch |= d < rs
        if not touch and abs(v[0]) + abs(v[1]) + .1 * abs(v[2]) < 3e-5:
            v[:] = 0; F[:] = 0; continue                              # at rest and untouched
        a = mus * G * block.loads(-heff * (F @ R) / G)                # friction limit of each support point
        rw = P @ R.T; rx, ry = rw[:, 0], rw[:, 1]
        def balance(w):
            ux, uy = w[0] - w[2] * ry, w[1] + w[2] * rx; s2 = ux * ux + uy * uy + e2
            q = a / np.sqrt(s2)
            if beta: q = q * (s2 * 100.) ** (beta / 2)                # weak dependence of the friction on speed (relative to 0.1 m/s)
            f = np.array([-(q @ ux), -(q @ uy), -(q @ (rx * uy - ry * ux))])
            b1 = (1 - beta) / s2; hxx, hxy, hyy = q * (1 - b1 * ux * ux), -q * b1 * ux * uy, q * (1 - b1 * uy * uy)
            ax, ay = -hxx * ry + hxy * rx, -hxy * ry + hyy * rx
            J = np.array([[hxx.sum(), hxy.sum(), ax.sum()], [hxy.sum(), hyy.sum(), ay.sum()], [ax.sum(), ay.sum(), (rx * ay - ry * ax).sum()]])
            J[[0, 1, 2], [0, 1, 2]] += M; res = M * (w - v) - f - slope
            for g0, jn, jt, vst in con:
                g = g0 - h * (jn @ w)
                if g < 0:
                    N = -k * g; vt = jt @ w - vst; q1 = 1 / np.sqrt(vt * vt + e2); m = muc * vt * q1
                    res = res + jn * N + jt * (N * m)
                    J = J + k * h * np.outer(jn + m * jt, jn) + (N * muc * e2 * q1 ** 3) * np.outer(jt, jt)
            return res, J, f[:2]
        w = v.copy(); wb = w; best = np.inf; step = 1.; dw = None
        for it in range(60):
            res, J, f = balance(w); e = res[0] ** 2 + res[1] ** 2 + res[2] ** 2 / I
            if it and e > best * (1 - 1e-4 * step) and step > 1e-3:
                step *= .4; w = wb + step * dw; continue
            best, wb, step, Fb = e, w, 1., f
            if e < 1e-14: break
            dw = np.linalg.solve(J, -res); w = wb + dw
            if abs(dw[0]) + abs(dw[1]) + .1 * abs(dw[2]) < 1e-10: break
        v = wb.copy(); F = Fb; x = x + h * v[:2]; th = th + h * v[2]
    return out
