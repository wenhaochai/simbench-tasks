"""Small-step XPBD simulator for a flat elastic band (ladder of two particle rails)
interacting with static and kinematic rigid colliders through contact and Coulomb friction.

Everything is expressed in the robot base frame (metres, seconds).  Gravity is a vector
(the robot base is not level, see NOTES.md).
"""
import numpy as np


# ----------------------------------------------------------------------------- colliders
class Collider:
    """Rigid shape with a signed distance function in its local frame.
    pose(t) -> 4x4 world-from-local.  Static colliders have a constant pose."""
    mu = 0.5          # Coulomb friction coefficient against the band
    compliance = 0.0  # contact compliance (m/N), soft pads > 0
    kinematic = False

    def set_pose(self, M_prev, M_now):
        self.Mp = M_prev
        self.Mn = M_now
        self.Mn_inv = np.linalg.inv(M_now)

    def local_sdf(self, p):
        raise NotImplementedError

    def query(self, x):
        """x (n,3) world -> dist (n,), normal (n,3) world, local coords (n,3)"""
        R = self.Mn_inv[:3, :3]
        p = x @ R.T + self.Mn_inv[:3, 3]
        d, g = self.local_sdf(p)
        n = g @ self.Mn[:3, :3].T
        return d, n, p

    def prev_world(self, p_local):
        return p_local @ self.Mp[:3, :3].T + self.Mp[:3, 3]


def _safe_norm(v, axis=-1):
    return np.sqrt(np.maximum((v * v).sum(axis), 1e-30))


class Box(Collider):
    def __init__(self, half, rounding=0.0):
        self.h = np.asarray(half, float) - rounding
        self.rr = rounding

    def local_sdf(self, p):
        q = np.abs(p) - self.h
        qo = np.maximum(q, 0.0)
        lo = _safe_norm(qo)
        inside = np.minimum(q.max(1), 0.0)
        d = lo + inside - self.rr
        # gradient
        g = np.where((q.max(1) > 0)[:, None], qo / lo[:, None], 0.0)
        ax = q.argmax(1)
        gi = np.zeros_like(p)
        gi[np.arange(len(p)), ax] = 1.0
        g = np.where((q.max(1) > 0)[:, None], g, gi)
        g = g * np.where(p >= 0, 1.0, -1.0)
        return d, g


class PadBox(Box):
    """Jaw: a box whose gripping face (local x = face * half_x) pushes penetrating points out
    through that face if they came from the gripping side (previous position, previous pose), so a
    strand squeezed between two closed jaws is pinched instead of being pushed through a thin jaw."""
    def __init__(self, half, face, rounding=0.0):
        super().__init__(half, rounding)
        self.face = float(face)
        self.xp = None

    def query(self, x):
        R = self.Mn_inv[:3, :3]
        p = x @ R.T + self.Mn_inv[:3, 3]
        if self.xp is not None:
            Mpi = np.linalg.inv(self.Mp)
            pp = self.xp @ Mpi[:3, :3].T + Mpi[:3, 3]
        else:
            pp = p
        # came through the gripping face: previously on that side with x the dominant separation axis
        q = np.abs(pp) - (self.h + self.rr)
        if getattr(self, 'legacy', False):
            side = p[:, 0] * self.face > 0
        elif getattr(self, 'face_extent', 0.0):
            # previously on the gripping side and within the face rectangle (plus margin)
            m = self.face_extent
            side = (pp[:, 0] * self.face > 0) & (q[:, 1] < m) & (q[:, 2] < m)
        else:
            side = (pp[:, 0] * self.face > 0) & (q[:, 0] >= np.maximum(q[:, 1], q[:, 2]))
        d, g = Box.local_sdf(self, p)
        h = self.h[0] + self.rr
        inner = (d < 0) & side
        if inner.any():
            d[inner] = -(h - p[inner, 0] * self.face)
            g[inner] = 0.0
            g[inner, 0] = self.face
        if getattr(self, 'outer_too', False) and getattr(self, 'face_extent', 0.0):
            # symmetric rule for the back face: what came in from behind leaves behind (no tunnelling
            # through the thin jaw into the gap)
            m = self.face_extent
            back = (d < 0) & (pp[:, 0] * self.face < 0) & (q[:, 1] < m) & (q[:, 2] < m) & ~side
            if back.any():
                d[back] = -(h + p[back, 0] * self.face)
                g[back] = 0.0
                g[back, 0] = -self.face
        return d, g @ self.Mn[:3, :3].T, p

    def mu_local(self, p):
        """high friction on the gripping side, mu_out elsewhere"""
        return np.where(p[:, 0] * self.face > 0, self.mu, getattr(self, 'mu_out', self.mu))


class Capsule(Collider):
    """segment from (0,0,0) to (0,0,L) local, radius r"""
    def __init__(self, L, r):
        self.L = L
        self.r = r

    def local_sdf(self, p):
        z = np.clip(p[:, 2], 0.0, self.L)
        v = p.copy()
        v[:, 2] -= z
        n = _safe_norm(v)
        return n - self.r, v / n[:, None]


class Cylinder(Collider):
    """capped cylinder along local z from 0 to L, radius r"""
    def __init__(self, L, r, rounding=0.0005):
        self.L = L - 2 * rounding
        self.r = r - rounding
        self.rr = rounding

    def local_sdf(self, p):
        rho = _safe_norm(p[:, :2])
        dr = rho - self.r
        dz = np.maximum(-p[:, 2], p[:, 2] - self.L)
        out = _safe_norm(np.stack([np.maximum(dr, 0), np.maximum(dz, 0)], 1))
        d = np.minimum(np.maximum(dr, dz), 0.0) + out - self.rr
        # gradient in (radial, axial)
        gr = np.where(out > 0, np.maximum(dr, 0) / np.maximum(out, 1e-12), (dr >= dz).astype(float))
        gz = np.where(out > 0, np.maximum(dz, 0) / np.maximum(out, 1e-12), (dz > dr).astype(float))
        sz = np.where(p[:, 2] > self.L / 2, 1.0, -1.0)
        radial = np.zeros_like(p)
        radial[:, :2] = p[:, :2] / rho[:, None]
        g = gr[:, None] * radial
        g[:, 2] += gz * sz
        g /= _safe_norm(g)[:, None]
        return d, g


class HalfSpace(Collider):
    """solid region n.x < c  (normal n points out of the solid)"""
    def __init__(self, n, c):
        self.n = np.asarray(n, float) / np.linalg.norm(n)
        self.c = c
        self.set_pose(np.eye(4), np.eye(4))

    def query(self, x):
        d = x @ self.n - self.c
        return d, np.broadcast_to(self.n, x.shape), x


# ----------------------------------------------------------------------------- band
class Band:
    def __init__(self, A, B, mass, radius, k_stretch, k_width, k_shear, k_bend,
                 rest_scale=1.0, damping=2.0, k_lap=0.0, width_comp=1.0, lap_strides=(1,), natural=False):
        """A, B: (N,3) closed rails (N divisible by 4)."""
        N = len(A)
        assert N % 4 == 0
        self.N = N
        self.x = np.concatenate([A, B]).astype(float)
        self.v = np.zeros_like(self.x)
        self.m = mass / (2 * N)
        self.w = 1.0 / self.m
        self.r = radius
        self.damping = damping
        ia = np.arange(N)
        ib = ia + N
        nxt = lambda i, k=1: (i - (i >= N) * N + k) % N + (i >= N) * N
        groups = []

        def add(i, j, k, scale=1.0, soft_comp=1.0):
            rest = np.linalg.norm(self.x[j] - self.x[i], axis=1) * scale
            groups.append((i, j, rest, 1.0 / k, soft_comp))
        # stretch (rails), two colours, both rails together
        for par in (0, 1):
            sel = ia[ia % 2 == par]
            i = np.concatenate([sel, sel + N])
            add(i, nxt(i), k_stretch, rest_scale)
        # width rungs
        add(ia, ib, k_width, 1.0, width_comp)
        # shear diagonals
        add(ia, nxt(ib), k_shear, rest_scale, width_comp)
        add(ib, nxt(ia), k_shear, rest_scale, width_comp)
        # bending (i, i+2)
        for cls in ((0, 1), (2, 3)):
            sel = ia[np.isin(ia % 4, cls)]
            i = np.concatenate([sel, sel + N])
            add(i, nxt(i, 2), k_bend, rest_scale)
        self.groups = groups
        # linear (Laplacian) bending, straight rest shape: C = x[i-1] - 2 x[i] + x[i+1]
        # Several strides s share EI (energy-consistent: per-constraint stiffness k_lap / s^4) so that
        # loop-scale bending is felt within a few solver iterations.
        self.k_lap = k_lap
        self.lap = []
        # natural shape = circle of the band's length: rest Laplacian m_s along the in-plane
        # material normal (rung direction, sign so that it points to the ring centre at rest)
        cen = 0.5 * (self.x[:N] + self.x[N:])
        Lr = np.linalg.norm(np.roll(cen, -1, 0) - cen, axis=1).sum()
        R0 = Lr / (2 * np.pi)
        lap0 = np.roll(cen, 1, 0) - 2 * cen + np.roll(cen, -1, 0)
        self.nsgn = 1.0 if (lap0 * (self.x[N:] - self.x[:N])).sum() > 0 else -1.0
        self.natural = natural
        for s_ in lap_strides:
            assert N % (4 * s_) == 0
            ks = k_lap / len(lap_strides) / s_ ** 4
            for col in range(4):
                c = ia[(ia // s_) % 4 == col]
                c = np.concatenate([c, c + N])
                ia_ = np.array([nxt(i, -s_) for i in c]); ic_ = np.array([nxt(i, s_) for i in c])
                if natural == 'initial':
                    # rest shape = the observed first-frame shape (component along the rung direction)
                    io = np.where(c >= N, c - N, c)
                    u0 = self.x[io + N] - self.x[io]
                    l0 = self.x[ia_] - 2 * self.x[c] + self.x[ic_]
                    ms = (l0 * u0).sum(1) / _safe_norm(u0)
                elif natural:
                    ms = np.full(len(c), 2 * R0 * (1 - np.cos(2 * np.pi * s_ / N)) * self.nsgn)
                else:
                    ms = None
                self.lap.append((ia_, c, ic_, ks, ms))

    def solve_distance(self, dt):
        x = self.x
        w = self.w
        for i, j, rest, alpha, sc in self.groups:
            d = x[j] - x[i]
            L = _safe_norm(d)
            C = L - rest
            at = alpha / (dt * dt)
            if sc != 1.0:          # ribbon folds across its width easily
                at = np.where(C < 0, at * sc, at)
            dl = -C / (2 * w + at)
            corr = (w * dl / L)[:, None] * d
            x[i] -= corr
            x[j] += corr
        if self.k_lap > 0:
            N = self.N
            for a, i, c, ks, ms in self.lap:
                at = 1.0 / ks / (dt * dt)
                C = x[a] - 2 * x[i] + x[c]
                if ms is not None:
                    io = np.where(i >= N, i - N, i)
                    u = x[io + N] - x[io]
                    C = C - (ms / _safe_norm(u))[:, None] * u
                lam = C / (6 * w + at)
                x[a] -= w * lam
                x[i] += 2 * w * lam
                x[c] -= w * lam

    def tension(self):
        """mean relative stretch of rails"""
        i, j, rest = self.groups[0][:3]
        d = np.linalg.norm(self.x[j] - self.x[i], axis=1)
        return d / rest


class World:
    def __init__(self, band, colliders, gravity, dt):
        self.band = band
        self.colliders = colliders
        self.g = np.asarray(gravity, float)
        self.dt = dt
        self.contact_count = {}

    def step(self, poses):
        """poses: list of (M_prev, M_now) per kinematic collider (None for static)."""
        b = self.band
        dt = self.dt
        for c, P in zip(self.colliders, poses):
            if P is not None:
                c.set_pose(*P)
        xp = b.x.copy()
        b.v += self.g * dt
        b.v *= max(0.0, 1.0 - b.damping * dt)
        b.x += b.v * dt
        for _ in range(getattr(self, 'iters', 1)):
            b.solve_distance(dt)
        self.contacts(xp)
        b.v = (b.x - xp) / dt
        vmax = getattr(self, 'vmax', None)
        if vmax:
            sp = _safe_norm(b.v)
            b.v *= np.minimum(1.0, vmax / sp)[:, None]

    def contacts(self, xp):
        b = self.band
        x = b.x
        dx = np.zeros_like(x)
        df = np.zeros_like(x)
        nf = np.zeros(len(x))
        wn = np.zeros(len(x))
        r = b.r
        N = b.N
        if not hasattr(self, '_seg'):
            i0 = np.arange(2 * N)
            self._seg = (i0, np.where(i0 < N, (i0 + 1) % N, (i0 - N + 1) % N + N))
        si, sj = self._seg
        seg = getattr(self, 'seg_contacts', False)
        recs = []
        padtouch = np.zeros(2 * N, int)
        for c in self.colliders:
            pad = isinstance(c, PadBox)
            if pad and seg:
                # jaws also test segment midpoints, so the pinch does not depend on node spacing
                P = np.concatenate([x, 0.5 * (x[si] + x[sj])])
                PP = np.concatenate([xp, 0.5 * (xp[si] + xp[sj])])
            else:
                P, PP = x, xp
            if pad:
                c.xp = PP
            d, n, pl = c.query(P)
            hit = d < r
            if not hit.any():
                continue
            idx = np.nonzero(hit)[0]
            recs.append((c, pad, P is x, P, PP, d, n, pl, idx))
            if pad:
                t = np.zeros(2 * N, bool)
                t[idx[idx < 2 * N]] = True
                sg = idx[idx >= 2 * N] - 2 * N
                t[si[sg]] = True
                t[sj[sg]] = True
                padtouch += t
        # a node touched by both jaws is squeezed: its friction budget grows with the grip force
        pinched = padtouch >= 2
        self.last_pinched = int(pinched.sum())
        self.last_padtouch = int((padtouch >= 1).sum())
        gain = getattr(self, 'pinch_gain', 1.0)
        for c, pad, plain, P, PP, d, n, pl, idx in recs:
            pen = r - d[idx]
            nn = n[idx]
            at = c.compliance / (self.dt * self.dt)
            dn = pen * (b.w / (b.w + at))
            # friction: displacement relative to the collider surface
            prevc = c.prev_world(pl[idx]) if c.kinematic else P[idx]
            rel = prevc - PP[idx]
            rel_t = rel - (rel * nn).sum(1)[:, None] * nn
            lt = _safe_norm(rel_t)
            mu = c.mu_local(pl[idx]) if hasattr(c, 'mu_local') else c.mu
            if pad and gain != 1.0:
                isn = idx < 2 * N
                own = np.where(isn, idx, 0)
                sg = np.where(isn, 0, idx - 2 * N)
                pin = np.where(isn, pinched[own], pinched[si[sg]] | pinched[sj[sg]])
                mu = mu * np.where(pin, gain, 1.0)
            stat = lt < mu * dn
            f = np.where(stat, 1.0, np.minimum(mu * dn / lt, 1.0))
            cn = dn[:, None] * nn
            cf = f[:, None] * rel_t
            bw = mu * dn if getattr(self, 'fric_weighted', False) else np.ones(len(idx))
            cf = cf * bw[:, None]
            if plain:
                dx[idx] += cn
                df[idx] -= cf
                nf[idx] += bw
                wn[idx] += 1
            else:
                nodes = idx < 2 * N
                a_ = idx[nodes]
                np.add.at(dx, a_, cn[nodes]); np.add.at(df, a_, -cf[nodes]); np.add.at(nf, a_, bw[nodes]); np.add.at(wn, a_, 1)
                sg = idx[~nodes] - 2 * N
                for e in (si[sg], sj[sg]):
                    np.add.at(dx, e, 0.5 * cn[~nodes]); np.add.at(df, e, -cf[~nodes]); np.add.at(nf, e, bw[~nodes])
                    np.add.at(wn, e, 0.5)
            self.contact_count[id(c)] = len(idx)
        if getattr(self, 'avg_normal', False):
            # several simultaneous contacts (e.g. two closed jaws) would overshoot when summed
            k = wn > 1
            dx[k] /= wn[k, None]
        m = nf > 0
        dx[m] += df[m] / nf[m, None]
        x += dx
