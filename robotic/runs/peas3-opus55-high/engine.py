"""ctypes wrapper of dem.c (soft-sphere DEM with sleeping)."""
import ctypes, os, numpy as np, subprocess, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
_lib = None


def load_lib():
    global _lib
    if _lib is not None:
        return _lib
    errs = []
    try:
        _lib = ctypes.CDLL(os.path.join(HERE, 'dem.so'))
        return _lib
    except OSError as e:
        errs.append(str(e))
    try:  # rebuild in a temp dir (submission dir is read-only)
        d = tempfile.mkdtemp()
        so = os.path.join(d, 'dem.so')
        subprocess.check_call(['gcc', '-O3', '-fPIC', '-shared', '-o', so, os.path.join(HERE, 'dem.c'), '-lm'])
        _lib = ctypes.CDLL(so)
        return _lib
    except Exception as e:
        errs.append(str(e))
    raise RuntimeError('cannot load DEM library: ' + ' | '.join(errs))


def _p(a):
    return a.ctypes.data_as(ctypes.c_void_p)


class Engine:
    K = 16

    def __init__(self, x, r, m, stat_tris, stat_th, stat_mu, kin_tris, kin_th, lo, hi):
        lib = load_lib()
        self.lib = lib
        n = len(x)
        self.n = n
        self.x = np.ascontiguousarray(x, np.float64).copy()
        self.v = np.zeros((n, 3))
        self.f = np.zeros((n, 3))
        self.r = np.ascontiguousarray(r, np.float64).copy()
        self.m = np.ascontiguousarray(m, np.float64).copy()
        self.hid = np.full((n, self.K), -1, np.int32)
        self.hs = np.zeros((n, self.K, 3))
        self.hu = np.zeros((n, self.K), np.uint8)
        self.awake = np.ones(n, np.uint8)
        self.slowcnt = np.zeros(n, np.int32)
        rmax = float(self.r.max())
        self.cs = cs = 2 * rmax * 1.0001
        self.lo = np.asarray(lo, np.float64).copy()
        g = np.ceil((np.asarray(hi) - self.lo) / cs).astype(np.int32)
        self.g = g
        ncell = int(np.prod(g))
        self.cell_start = np.full(ncell, -1, np.int32)
        self.cell_next = np.full(n, -1, np.int32)
        self.pcell = np.zeros(n, np.int32)
        self.st = np.ascontiguousarray(np.asarray(stat_tris, np.float64).reshape(-1, 9))
        self.sth = np.ascontiguousarray(stat_th, np.float64)
        self.stmu = np.ascontiguousarray(stat_mu, np.float64)
        self._build_static_cells(rmax)
        self.kt = np.ascontiguousarray(np.asarray(kin_tris, np.float64).reshape(-1, 9))
        self.kth = np.ascontiguousarray(kin_th, np.float64)
        pts = self.kt.reshape(-1, 3)
        self.kc = np.ascontiguousarray((pts.max(0) + pts.min(0)) / 2)
        self.krad = float(np.linalg.norm(pts - self.kc, axis=1).max() + self.kth.max())
        lib.dem_init(ctypes.c_int(n), _p(self.x), _p(self.v), _p(self.f), _p(self.r), _p(self.m), _p(self.hid), _p(self.hs), _p(self.hu),
                     _p(self.awake), _p(self.slowcnt),
                     _p(self.lo), ctypes.c_double(cs), _p(self.g), _p(self.cell_start), _p(self.cell_next), _p(self.pcell),
                     ctypes.c_int(len(self.st)), _p(self.st), _p(self.sth), _p(self.stmu), _p(self.stc_start), _p(self.stc_list),
                     ctypes.c_int(len(self.kt)), _p(self.kt), _p(self.kth), _p(self.kc), ctypes.c_double(self.krad))
        self.set_params()

    def set_params(self, kn=200., e=0.3, mu=0.5, muk=0.4, kt_ratio=2 / 7., grav=9.81,
                   v_sleep=0.01, v_wake=0.03, sleep_time=0.15, wake_margin=0.02, dt=5e-4, e_w=None, coh=0.0):
        mref = float(np.median(self.m))
        ln = np.log(e)
        # damping per unit effective mass for restitution e, pair of equal particles (me = m/2)
        gn = 2 * (-ln) * np.sqrt(kn / (mref / 2)) / np.sqrt(np.pi ** 2 + ln ** 2)
        kt = kn * kt_ratio
        gt = gn * 0.5
        knw = kn
        lnw = np.log(e if e_w is None else e_w)
        gnw = 2 * (-lnw) * np.sqrt(knw / mref) / np.sqrt(np.pi ** 2 + lnw ** 2)
        self.params = np.array([kn, gn, kt, gt, mu, muk, knw, gnw, grav, v_sleep, v_wake, round(sleep_time / dt), wake_margin, coh], np.float64)
        self.lib.dem_params(_p(self.params))

    def _build_static_cells(self, rmax):
        g = self.g
        cs = self.cs
        ncell = int(np.prod(g))
        iz, iy, ix = np.meshgrid(np.arange(g[2]), np.arange(g[1]), np.arange(g[0]), indexing='ij')
        cen = self.lo + (np.stack([ix, iy, iz], -1).reshape(-1, 3) + 0.5) * cs
        half_diag = np.sqrt(3) * cs / 2
        T = self.st.reshape(-1, 3, 3)
        cells = []
        tris = []
        for t in range(len(T)):
            # prefilter by bounding box
            bmin = T[t].min(0) - half_diag - rmax - self.sth[t] - 1e-3
            bmax = T[t].max(0) + half_diag + rmax + self.sth[t] + 1e-3
            sel = np.nonzero(np.all((cen >= bmin) & (cen <= bmax), axis=1))[0]
            if len(sel) == 0:
                continue
            d = pt_tri_dist(cen[sel], T[t])
            ok = sel[d < half_diag + rmax + self.sth[t] + 1e-4]
            cells.append(ok)
            tris.append(np.full(len(ok), t))
        cells = np.concatenate(cells) if cells else np.zeros(0, int)
        tris = np.concatenate(tris) if tris else np.zeros(0, int)
        order = np.lexsort((tris, cells))
        cells, tris = cells[order], tris[order]
        cnt = np.bincount(cells, minlength=ncell)
        start = np.zeros(ncell + 1, np.int32)
        start[1:] = np.cumsum(cnt)
        self.stc_start = start
        self.stc_list = np.ascontiguousarray(np.r_[tris, 0].astype(np.int32))

    def run(self, nsub, dt, poses):
        if poses is None:
            poses = np.zeros((nsub + 1, 12))
            poses[:, [0, 4, 8]] = 1
            poses[:, 9:] = 1e3
            on = 0
        else:
            on = 1
        poses = np.ascontiguousarray(poses, np.float64)
        return self.lib.dem_run(ctypes.c_int(nsub), ctypes.c_double(dt), _p(poses), ctypes.c_int(on))


def pt_tri_dist(P, tri):
    """distance from points P (n,3) to triangle tri (3,3)"""
    a, b, c = tri
    ab, ac = b - a, c - a
    nv = np.cross(ab, ac)
    nn = np.linalg.norm(nv)
    if nn < 1e-15:
        return np.full(len(P), np.inf)
    nv = nv / nn
    ap = P - a
    d00, d01, d11 = ab @ ab, ab @ ac, ac @ ac
    d20, d21 = ap @ ab, ap @ ac
    den = d00 * d11 - d01 * d01
    v = (d11 * d20 - d01 * d21) / den
    w = (d00 * d21 - d01 * d20) / den
    inside = (v >= 0) & (w >= 0) & (v + w <= 1)
    dplane = np.abs(ap @ nv)

    def segd(p0, p1):
        s = p1 - p0
        t = np.clip(((P - p0) @ s) / (s @ s), 0, 1)
        q = p0 + t[:, None] * s
        return np.linalg.norm(P - q, axis=1)
    de = np.minimum(np.minimum(segd(a, b), segd(b, c)), segd(c, a))
    return np.where(inside, dplane, de)
