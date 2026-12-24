"""Software renderer (numpy only) and the robot model used for the videos. Nothing here affects the masks."""
import numpy as np, cv2
from geo import place

# ---------------------------------------------------------------- UR5e kinematics
D = [0.1625, 0, 0, 0.1333, 0.0997, 0.0996]; A = [0, -0.425, -0.3922, 0, 0, 0]
AL = [np.pi/2, 0, 0, np.pi/2, -np.pi/2, 0]
BASE_Z, FLANGE_Z = 0.02, 0.215          # base flange and tool flange heights above the table (m)

def fk(q):
    T = np.eye(4); T[2, 3] = BASE_Z; out = [T]
    for i in range(6):
        c, s, ca, sa = np.cos(q[i]), np.sin(q[i]), np.cos(AL[i]), np.sin(AL[i])
        T = T @ np.array([[c,-s*ca,s*sa,A[i]*c],[s,c*ca,-c*sa,A[i]*s],[0,sa,ca,D[i]],[0,0,0,1]])
        out.append(T)
    return out

def ik(p, q0):
    """joint angles that put the tool flange above p=(x,y), pointing straight down"""
    def res(q):
        T = fk(q)[-1]
        return np.r_[T[:3,3] - [p[0], p[1], FLANGE_Z], 0.3*(T[:3,2] - [0,0,-1]), 0.3*(T[:3,0] - [1,0,0])]
    q = q0.copy(); r = res(q); lam = 1e-4
    for _ in range(60):
        J = np.stack([(res(q + 1e-6*e) - r)/1e-6 for e in np.eye(6)], 1)
        dq = -np.linalg.solve(J.T@J + lam*np.eye(6), J.T@r)
        r2 = res(q + dq)
        if r2@r2 < r@r: q, r, lam = q + dq, r2, max(lam/3, 1e-7)
        else: lam *= 10
        if r@r < 1e-10 or lam > 1e3: break
    return q

def arm_angles(tips):
    out = []; q = None
    for p in tips:
        rr = max(np.hypot(*p), 0.14)
        seed = np.array([np.arctan2(p[1], p[0]) + np.arcsin(min(0.133/rr, 1)), -1.89, -2.0, -0.81, np.pi/2, -1.38])
        if q is None: q = ik(p, seed)
        else:
            q = ik(p, q)
            T = fk(q)[-1]
            if np.linalg.norm(T[:3,3] - [p[0], p[1], FLANGE_Z]) > 0.01: q = ik(p, seed)
        out.append(q)
    return np.array(out)

# ---------------------------------------------------------------- meshes: (vertices, normals, faces, colour, shine)
def _frame(a):
    a = a/np.linalg.norm(a)
    u = np.cross(a, [0,0,1] if abs(a[2]) < 0.9 else [1,0,0]); u /= np.linalg.norm(u)
    return a, u, np.cross(a, u)

def cylinder(p0, p1, r, col, n=24, shine=0.15, cap0=True, cap1=True):
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    if np.linalg.norm(p1 - p0) < 1e-6: p1 = p0 + [0, 0, 1e-6]
    a, u, v = _frame(p1 - p0)
    th = np.linspace(0, 2*np.pi, n, endpoint=False)
    ring = np.cos(th)[:,None]*u + np.sin(th)[:,None]*v
    V = [p0 + r*ring, p1 + r*ring]; N = [ring, ring]; i = np.arange(n); j = (i+1) % n
    F = [np.c_[i, j, i+n], np.c_[j, j+n, i+n]]; base = 2*n
    for flag, c, nrm in ((cap0, p0, -a), (cap1, p1, a)):
        if not flag: continue
        V.append(np.vstack([c + r*ring, c])); N.append(np.tile(nrm, (n+1, 1)))
        F.append(base + np.c_[i, j, np.full(n, n)]); base += n+1
    return (np.vstack(V), np.vstack(N), np.vstack(F), np.asarray(col, float), shine)

def sphere(c, r, col, n=14, shine=0.1):
    th = np.linspace(0, np.pi, n//2+1); ph = np.linspace(0, 2*np.pi, n, endpoint=False)
    N = np.array([[np.sin(t)*np.cos(p), np.sin(t)*np.sin(p), np.cos(t)] for t in th for p in ph])
    F = []
    for a in range(len(th)-1):
        for b in range(n):
            k, k1, l, l1 = a*n+b, a*n+(b+1)%n, (a+1)*n+b, (a+1)*n+(b+1)%n
            F += [(k, l, k1), (k1, l, l1)]
    return (np.asarray(c) + r*N, N, np.array(F), np.asarray(col, float), shine)

def quad(pts, col, shine=0.0):
    pts = np.asarray(pts, float)
    n = np.cross(pts[1]-pts[0], pts[2]-pts[0]); n /= np.linalg.norm(n) + 1e-12
    return (pts, np.tile(n, (4,1)), np.array([[0,1,2],[0,2,3]]), np.asarray(col, float), shine)

def box(lo, hi, col, shine=0.0):
    x0,y0,z0 = lo; x1,y1,z1 = hi
    return [quad(q, col, shine) for q in (
        [(x0,y0,z1),(x1,y0,z1),(x1,y1,z1),(x0,y1,z1)], [(x0,y0,z0),(x0,y1,z0),(x1,y1,z0),(x1,y0,z0)],
        [(x0,y0,z0),(x1,y0,z0),(x1,y0,z1),(x0,y0,z1)], [(x1,y1,z0),(x0,y1,z0),(x0,y1,z1),(x1,y1,z1)],
        [(x1,y0,z0),(x1,y1,z0),(x1,y1,z1),(x1,y0,z1)], [(x0,y1,z0),(x0,y0,z0),(x0,y0,z1),(x0,y1,z1)])]

def t_mesh(outline, h, pose, col):
    """the block: the T outline extruded from the table to height h"""
    q = place(outline, pose); out = []
    top = np.c_[q, np.full(8, h)]
    for idx in ((0,5,6,7), (2,3,4,1)):                     # bar, stem
        m = quad(top[list(idx)], col)
        out.append((m[0], np.tile([0,0,1.], (4,1)), m[2], m[3], 0.05))
    for i in range(8):
        a, b = q[i], q[(i+1) % 8]; e = b - a
        nrm = np.array([e[1], -e[0], 0]); nrm /= np.linalg.norm(nrm) + 1e-12
        V = np.array([[a[0],a[1],0],[b[0],b[1],0],[b[0],b[1],h],[a[0],a[1],h]])
        out.append((V, np.tile(nrm, (4,1)), np.array([[0,1,2],[0,2,3]]), np.asarray(col, float), 0.05))
    return out

SILVER, JOINT, CAP, BLACK, STICK = (172,172,170), (68,69,70), (156,140,108), (17,18,19), (42,36,34)

def robot_meshes(q, tip, tip_z, stick_r):
    """the arm in pose q, and the stick under its flange; tip = stick centre on the table"""
    T = fk(q); O = [t[:3,3] for t in T]; Z = [t[:3,2] for t in T]
    m = []
    def joint(c, axis, a, b, r, caps=(True, True)):
        m.append(cylinder(c + a*axis, c + b*axis, r, JOINT, shine=0.2))
        if caps[0]: m.append(cylinder(c + (a-0.012)*axis, c + a*axis, r*0.93, CAP, shine=0.25))
        if caps[1]: m.append(cylinder(c + b*axis, c + (b+0.012)*axis, r*0.93, CAP, shine=0.25))
    n1 = Z[1]                                                   # common direction of the pitch axes
    m.append(cylinder(O[0], O[0] + [0,0,0.10], 0.074, JOINT))
    m.append(cylinder(O[0] + [0,0,0.10], O[1], 0.062, JOINT))
    joint(O[1], n1, -0.065, 0.185, 0.062, (True, False))
    a, b = O[1] + 0.138*n1, O[2] + 0.138*n1
    m.append(cylinder(a, b, 0.054, SILVER, shine=0.7))
    joint(O[2], n1, -0.045, 0.185, 0.058)
    a, b = O[2] + 0.060*n1, O[3] + 0.060*n1; u = (b - a)/np.linalg.norm(b - a)
    m.append(cylinder(a, b, 0.040, SILVER, shine=0.8))
    m.append(cylinder(b - 0.110*u, b - 0.072*u, 0.0425, BLACK))
    m.append(cylinder(b - 0.052*u, b - 0.030*u, 0.047, JOINT, shine=0.3))
    joint(O[3] - [0, 0, 0.012], Z[3], -0.012, D[3] + 0.020, 0.045)
    m.append(cylinder(O[3] - [0,0,0.012] + 0.068*Z[3], O[3] - [0,0,0.012] + 0.073*Z[3], 0.0465, (150,150,150), shine=0.4))
    low = np.array([0, 0, 0.010])
    m.append(cylinder(O[4] - 0.040*Z[4] - low, O[5] - 0.035*Z[4] - low, 0.040, JOINT, shine=0.2))
    down = Z[5]
    m.append(cylinder(O[5] + 0.012*down, O[6], 0.045, JOINT, shine=0.2))
    # the large blue lid on top of the wrist, tilted the way it appears in the videos
    top = np.array([0, 0, 1.0]) + 0.6*Z[4]; top /= np.linalg.norm(top)
    c = O[5] - 0.012*Z[4]
    m.append(cylinder(c - 0.030*top, c + 0.002*top, 0.046, JOINT, shine=0.2))
    m.append(cylinder(c + 0.002*top, c + 0.016*top, 0.043, CAP, shine=0.25))
    m.append(sphere(c + 0.016*top + [0.006, 0.012, 0], 0.0045, (60,60,70)))
    x, y = tip
    m.append(cylinder((x,y,0.186), (x,y,0.216), 0.047, (122,124,130), shine=0.45))    # flange ring
    m.append(cylinder((x,y,0.153), (x,y,0.186), 0.047, BLACK, shine=0.05))            # holder
    m.append(cylinder((x,y,0.198), (x,y,0.208), 0.0485, (185,186,188), shine=0.5))
    m.append(sphere((x+0.049,y+0.006,0.203), 0.006, (215,215,215)))
    m += box((x+0.038, y-0.030, 0.150), (x+0.052, y-0.012, 0.205), (120,120,122), 0.3)  # clamp
    m.append(cylinder((x,y,tip_z+stick_r), (x,y,0.155), stick_r, STICK, shine=0.2))
    m.append(sphere((x,y,tip_z+stick_r), stick_r, STICK))
    # cable from the tool to the wrist
    side = np.array([0,1.,0])
    p0 = np.array([x, y+0.045, 0.200]); p3 = O[3] + 0.030*n1 + np.array([0,0,0.035])
    p1 = p0 + 0.13*side + [-0.01, 0, -0.005]; p2 = p3 + 0.16*side + [0.04, 0, -0.02]
    s = np.linspace(0, 1, 15)[:,None]
    path = (1-s)**3*p0 + 3*(1-s)**2*s*p1 + 3*(1-s)*s**2*p2 + s**3*p3
    for i in range(len(path)-1):
        m.append(cylinder(path[i], path[i+1], 0.0055, BLACK, n=6, cap0=False, cap1=False))
    return m

# ---------------------------------------------------------------- rasteriser
LIGHT = np.array([0.35, 0.15, 0.92]); LIGHT /= np.linalg.norm(LIGHT)

def rasterize(meshes, cam, H, W, ss=2, depth=None):
    """returns (colour [H*ss, W*ss, 3], inverse depth [H*ss, W*ss]; 0 where nothing was drawn)"""
    V = np.vstack([m[0] for m in meshes]); N = np.vstack([m[1] for m in meshes])
    off = np.cumsum([0] + [len(m[0]) for m in meshes])
    F = np.vstack([m[2] + off[k] for k, m in enumerate(meshes)])
    col = np.vstack([np.tile(m[3], (len(m[0]), 1)) for m in meshes])
    shine = np.concatenate([np.full(len(m[0]), m[4]) for m in meshes])
    view = cam.center - V; view /= np.linalg.norm(view, axis=1)[:,None]
    N = np.where((np.sum(N*view, 1) < 0)[:,None], -N, N)     # two-sided
    diff = np.clip(N@LIGHT, 0, None)
    half = view + LIGHT; half /= np.linalg.norm(half, axis=1)[:,None]
    spec = np.clip(np.sum(N*half, 1), 0, None)**18
    C = col*(0.52 + 0.55*diff)[:,None] + (255*0.55*shine*spec)[:,None]
    Xc = V@cam.R.T + cam.t
    z = np.maximum(Xc[:,2], 1e-6)
    u = (cam.f*Xc[:,0]/z + cam.cx + 0.5)*ss - 0.5
    v = (cam.f*Xc[:,1]/z + cam.cy + 0.5)*ss - 0.5
    iz = 1.0/z
    h, w = H*ss, W*ss
    out = np.zeros((h*w, 3), np.float32); zbuf = np.zeros(h*w) if depth is None else depth.ravel().copy()
    F = F[(Xc[F, 2] > 0.02).all(1)]
    tu, tv = u[F], v[F]
    area = (tu[:,1]-tu[:,0])*(tv[:,2]-tv[:,0]) - (tu[:,2]-tu[:,0])*(tv[:,1]-tv[:,0])
    y0 = np.maximum(np.ceil(tv.min(1)), 0); y1 = np.minimum(np.floor(tv.max(1)), h-1)
    keep = (y1 >= y0) & (np.abs(area) > 1e-9) & (tu.max(1) >= 0) & (tu.min(1) <= w-1)
    F, tu, tv, area, y0, y1 = F[keep], tu[keep], tv[keep], area[keep], y0[keep].astype(np.int64), y1[keep].astype(np.int64)
    neg = area < 0                                    # make every triangle counter-clockwise
    F[neg, 1:], tu[neg, 1:], tv[neg, 1:] = F[neg, :0:-1], tu[neg, :0:-1], tv[neg, :0:-1]
    area = np.abs(area)
    # edge functions e_i(x, y) = ea x + eb y + ec >= 0 inside
    du = np.roll(tu, -1, 1) - tu; dv = np.roll(tv, -1, 1) - tv
    ea, eb, ec = -dv, du, dv*tu - du*tv
    # one entry per (triangle, image row), then per pixel of that row's span
    rows = y1 - y0 + 1; tr = np.repeat(np.arange(len(F)), rows)
    ry = y0[tr] + np.arange(rows.sum()) - np.repeat(np.cumsum(rows) - rows, rows)
    a, r = ea[tr], eb[tr]*ry[:,None] + ec[tr]
    with np.errstate(divide='ignore', invalid='ignore'):
        x = -r/a
    xl = np.where(a > 1e-12, x, -1e9); xh = np.where(a < -1e-12, x, 1e9)
    lo = np.maximum(np.maximum(xl[:,0], xl[:,1]), xl[:,2]); hi = np.minimum(np.minimum(xh[:,0], xh[:,1]), xh[:,2])
    fo = (np.abs(a) <= 1e-12) & (r < -1e-9); flat_out = fo[:,0] | fo[:,1] | fo[:,2]
    lo = np.maximum(np.ceil(lo - 1e-6), 0); hi = np.minimum(np.floor(hi + 1e-6), w-1)
    n = np.where(flat_out, 0, np.maximum(hi - lo + 1, 0)).astype(np.int64)
    nz = n > 0; tr, ry, lo, n = tr[nz], ry[nz], lo[nz].astype(np.int64), n[nz]
    parts = max(1, int(n.sum()//1_000_000) + 1)
    for sel in np.array_split(np.arange(len(n)), parts):
        if not len(sel): continue
        m = n[sel]; t = np.repeat(tr[sel], m)
        px = np.repeat(lo[sel], m) + np.arange(m.sum()) - np.repeat(np.cumsum(m) - m, m)
        py = np.repeat(ry[sel], m)
        inv = 1.0/area[t]
        w0 = (ea[t,1]*px + eb[t,1]*py + ec[t,1])*inv
        w1 = (ea[t,2]*px + eb[t,2]*py + ec[t,2])*inv
        w2 = 1 - w0 - w1
        vi = F[t]
        d = w0*iz[vi[:,0]] + w1*iz[vi[:,1]] + w2*iz[vi[:,2]]
        pix = py*w + px
        np.maximum.at(zbuf, pix, d)
        win = d >= zbuf[pix]
        vi, w0, w1, w2 = vi[win], w0[win], w1[win], w2[win]
        out[pix[win]] = w0[:,None]*C[vi[:,0]] + w1[:,None]*C[vi[:,1]] + w2[:,None]*C[vi[:,2]]
    zd = zbuf if depth is None else np.where(zbuf > depth.ravel(), zbuf, 0)
    return np.clip(out, 0, 255).reshape(h, w, 3), zd.reshape(h, w)

def composite(back, colour, mask, ss=2):
    """blend a supersampled layer over an image with anti-aliased edges"""
    H, W = back.shape[:2]
    a = cv2.resize(mask.astype(np.float32), (W, H), interpolation=cv2.INTER_AREA)[..., None]
    pm = cv2.resize(colour*mask[..., None].astype(np.float32), (W, H), interpolation=cv2.INTER_AREA)
    return back*(1 - a) + pm

def shadow(img, cam, outlines_z, strength):
    """soft shadow on the table: convex pieces (list of Nx3) projected down along the light"""
    H, W = img.shape[:2]; m = np.zeros((H*2, W*2), np.uint8)
    for P in outlines_z:
        G = P[:, :2] - P[:, 2:3]*LIGHT[:2]/LIGHT[2]*0.6
        uv = cam.proj(np.c_[G, np.zeros(len(G))])
        cv2.fillConvexPoly(m, cv2.convexHull((uv*2).astype(np.int32)), 255)
    m = cv2.resize(cv2.GaussianBlur(m, (0,0), 6), (W, H)).astype(np.float32)/255
    return img*(1 - strength*m[..., None])
