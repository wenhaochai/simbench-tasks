"""Visual meshes of all moving parts and the silhouette of the mug as the camera sees it.
Depth sorting of small triangles (painter's algorithm); no GPU / GL needed."""
import numpy as np, cv2
from scene import handle_path, mug_radius, roty
from fit import RC, TC, CAM


def grid_quad(a, b, c, d, n, m):
    """quad a-b-c-d split into n x m cells -> triangles (k,3,3)"""
    a, b, c, d = map(np.asarray, (a, b, c, d)); u = np.linspace(0, 1, n+1)[:, None, None]; v = np.linspace(0, 1, m+1)[None, :, None]
    G = (1-u)*(1-v)*a+u*(1-v)*b+u*v*c+(1-u)*v*d; A, B, C, D = G[:-1, :-1], G[1:, :-1], G[1:, 1:], G[:-1, 1:]
    return np.concatenate([np.stack([A, B, C], 2).reshape(-1, 3, 3), np.stack([A, C, D], 2).reshape(-1, 3, 3)])


def prism(poly, axis_pts, step=.012):
    """closed hexahedron from two quads (each 4x3)"""
    P, Q = np.asarray(poly, float), np.asarray(axis_pts, float); out = []
    k = lambda e: max(1, int(np.ceil(np.linalg.norm(e)/step)))
    out.append(grid_quad(P[3], P[2], P[1], P[0], k(P[2]-P[3]), k(P[0]-P[3]))); out.append(grid_quad(Q[0], Q[1], Q[2], Q[3], k(Q[1]-Q[0]), k(Q[3]-Q[0])))
    for i in range(4):
        j = (i+1) % 4; out.append(grid_quad(P[i], P[j], Q[j], Q[i], k(P[j]-P[i]), k(Q[i]-P[i])))
    return np.concatenate(out)


def box(lo, hi, step=.012):
    (x0, y0, z0), (x1, y1, z1) = lo, hi
    return prism([[x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0]], [[x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]], step)


def revolve(prof, n=40, caps=True):
    """surface of revolution about z from [(r,z),...]"""
    t = np.linspace(0, 2*np.pi, n+1); out = []
    for (r0, z0), (r1, z1) in zip(prof[:-1], prof[1:]):
        for i in range(n):
            p = [[r0*np.cos(t[i]), r0*np.sin(t[i]), z0], [r0*np.cos(t[i+1]), r0*np.sin(t[i+1]), z0], [r1*np.cos(t[i+1]), r1*np.sin(t[i+1]), z1], [r1*np.cos(t[i]), r1*np.sin(t[i]), z1]]
            if r0 > 1e-9:
                out.append([p[0], p[1], p[2]])
            if r1 > 1e-9:
                out.append([p[0], p[2], p[3]])
    return np.array(out, float)


def cylinder(r, z0, z1, n=32, dz=.02):
    m = max(1, int(np.ceil((z1-z0)/dz))); return revolve([(0, z0), (r, z0)]+[(r, z0+(z1-z0)*i/m) for i in range(1, m+1)]+[(0, z1)], n)


def extrude_y(poly, y0, y1, step=.012):
    """convex polygon in x-z extruded along y"""
    P = np.asarray(poly, float); c = P.mean(0); out = []
    if np.sum(P[:, 0]*np.roll(P[:, 1], -1)-np.roll(P[:, 0], -1)*P[:, 1]) < 0:
        P = P[::-1]                                                   # outward normals
    for y, s in ((y0, 1), (y1, -1)):
        for i in range(len(P)):
            a, b = P[i], P[(i+1) % len(P)]; tri = [[c[0], y, c[1]], [a[0], y, a[1]], [b[0], y, b[1]]]
            out.append(tri if s > 0 else tri[::-1])
    out = [np.array(out)]
    for i in range(len(P)):
        a, b = P[i], P[(i+1) % len(P)]; k = max(1, int(np.ceil(np.linalg.norm(b-a)/step)))
        out.append(grid_quad([a[0], y0, a[1]], [a[0], y1, a[1]], [b[0], y1, b[1]], [b[0], y0, b[1]], max(1, int(np.ceil((y1-y0)/step))), k))
    return np.concatenate(out)


def outward(T):
    """orient the triangles of a convex piece away from its centre"""
    c = T.reshape(-1, 3).mean(0); n = np.cross(T[:, 1]-T[:, 0], T[:, 2]-T[:, 0]); f = np.einsum('ij,ij->i', n, T.mean(1)-c) < 0; T = T.copy(); T[f] = T[f][:, ::-1]; return T


def subdivide(T, h):
    """split triangles until edges are shorter than h (keeps painter's sorting reliable)"""
    done = []
    while len(T):
        e = np.linalg.norm(T-np.roll(T, -1, 1), axis=2); L = e.max(1); ok = L <= h; done.append(T[ok]); T = T[~ok]; e = e[~ok]
        if not len(T):
            break
        k = e.argmax(1); i = np.arange(len(T)); a, b, c = T[i, k], T[i, (k+1) % 3], T[i, (k+2) % 3]; m = (a+b)/2
        T = np.concatenate([np.stack([a, m, c], 1), np.stack([m, b, c], 1)])
    return np.concatenate(done)


def mug_mesh(p, n=40):
    h = p['h']; tw = p['tw']; zs = [0, .001, .0025, .005, .009, .013, .018]+list(np.linspace(.026, h, 8))
    out = [(mug_radius(p, z) if z > 0 else mug_radius(p, 0.)*.98, z) for z in zs]; inner = [(max(r-tw, .001), max(z, tw)) for r, z in out[::-1] if z > .004]
    body = revolve([(0, 0)]+out+inner+[(0, tw)], n); hnd = []
    for s, q, w0, w1 in handle_path(p):
        s, q = np.array(s), np.array(q); d = (q-s)/np.linalg.norm(q-s); t = np.array([-d[1], d[0]])*p['hth']/2
        f = lambda e, w: [[e[0]+t[0], -w/2, e[1]+t[1]], [e[0]+t[0], w/2, e[1]+t[1]], [e[0]-t[0], w/2, e[1]-t[1]], [e[0]-t[0], -w/2, e[1]-t[1]]]
        hnd.append(prism(f(s, w0), f(q, w1), .01))
    return body, np.concatenate(hnd)


def handle_fill(p):
    """the reference masks count the openings of the handle as mug: thin sheet in the handle plane (label image only)"""
    hp = handle_path(p); pts = [hp[0][0], hp[0][1], hp[1][1]]+[q for _, q, _, _ in hp[3:]]; c = np.array([p['rt']*.93, .05]); P = np.array(pts); out = []
    for i in range(len(P)-1):
        out.append([[c[0], 0, c[1]], [P[i][0], 0, P[i][1]], [P[i+1][0], 0, P[i+1][1]]])
    out.append([[c[0], 0, c[1]], [P[-1][0], 0, P[-1][1]], [p['rt']*.93, 0, .012]]); return np.array(out, float)


GREY, BLUE, DARK, STEEL, BLACK, WHITE, ORANGE, GREEN = (.62, .60, .57), (.63, .80, .88), (.24, .23, .22), (.74, .75, .75), (.07, .07, .075), (.93, .92, .89), (.93, .42, .06), (.35, .62, .47)


def finger_parts(p):
    """[(body suffix, triangles, colour)] for the +x finger, in the slide frame of the finger; mirrored for the other one"""
    z0, z1, z2, z3 = p['zf']; w = p['fw']; out = []
    side = [(0, .086), (0, .117), (.0105, .137), (.033, .1555), (.039, .1545), (.0445, .148), (.0475, .104), (.0325, .0865)]
    for y in (-.0145, .0125):
        out.append(('', extrude_y(side, y, y+.002), WHITE))
    out.append(('', extrude_y([(.002, .086), (.0325, .0865), (.031, .089), (.002, .089)], -.0125, .0125), WHITE))
    out.append(('', extrude_y([(.0325, .0865), (.0475, .104), (.045, .105), (.031, .089)], -.0125, .0125), WHITE))
    out.append(('', extrude_y([(.0475, .104), (.0470, .112), (.0445, .112), (.045, .104)], -.0125, .0125), WHITE))
    th = lambda z: np.interp(z, [.100, .152, .190, .222, .230], [.0415, .036, .0235, .0085, .005])      # measured wedge profile
    wv = w+.0005
    out.append(('', extrude_y([(0, .100), (th(.1), .100), (th(z1), z1), (0, z1)], -wv, wv), ORANGE))
    zz = [z1, .152, z2]; out.append(('1', extrude_y([(-.004, 0)]+[(th(z)-.004, z-z1) for z in zz]+[(-.004, z2-z1)], -wv, wv), ORANGE))
    zz = [z2, .190, z3-.002]; out.append(('2', extrude_y([(-.004, 0)]+[(th(z)-.004, z-z2) for z in zz]+[(th(z3)-.0055, z3-z2), (-.004, z3-z2)], -wv, wv), ORANGE))
    return out


def robot_parts(p):
    """[(body name, triangles, colour)]"""
    mir = lambda T: (T*np.array([-1, 1, 1.]))[:, ::-1]; out = []
    for s, tris, col in finger_parts(p):
        for name, f in (('A', lambda x: x), ('B', mir)):
            out.append((f'finger{name}' if s == '' else f'ph{name}{s}', f(tris), col))
    b = lambda lo, hi: box(lo, hi, .02)
    out += [('flange', b((-.069, -.025, .012), (.077, .025, .0755)), DARK), ('flange', b((-.045, -.0255, .0745), (.055, .0255, .079)), DARK), ('flange', b((-.045, -.030, -.003), (.050, .030, .013)), BLACK)]
    out += [('flange', b((.076, -.018, .012), (.096, -.006, .026)), GREEN), ('flange', b((.076, .004, .012), (.096, .016, .026)), GREEN)]
    out += [('flange', cylinder(.0395, -.050, -.012), STEEL), ('flange', cylinder(.0392, -.054, -.050), BLACK), ('flange', cylinder(.0300, -.012, .000), BLACK)]
    cyl = lambda r, a, c, ax: (lambda T: T if ax == 'z' else (T[..., [0, 2, 1]]*np.array([1, -1, 1.]) if ax == 'y' else T[..., [2, 1, 0]]*np.array([1, 1, -1.])))(cylinder(r, a, c, 28, .03))
    # links in the body frames 'armN' (joint N at the origin, axis z) - see scene.build_xml
    out += [('arm0', cylinder(.075, 0, .012), STEEL), ('arm0', cylinder(.0595, .012, .150), GREY), ('arm1', cylinder(.060, -.055, .0165), GREY)]
    out += [('arm1', cylinder(.060, .068, .205), GREY), ('arm1', cylinder(.0605, .205, .222), BLUE)]
    out += [('arm1', cyl(.0545, -.425, 0, 'x')+np.array([0, 0, .137]), GREY), ('arm1', cylinder(.057, .08, .19)+np.array([-.425, 0, 0]), GREY), ('arm1', cylinder(.0575, .19, .205)+np.array([-.425, 0, 0]), BLUE)]
    out += [('arm2', cylinder(.0545, -.065, .078), GREY), ('arm2', cylinder(.055, -.080, -.065), BLUE), ('arm2', cyl(.0405, -.392, 0, 'x')+np.array([0, 0, .015]), GREY)]
    out += [('arm3', cylinder(.0385, -.018, .070), GREY), ('arm3', cylinder(.0395, -.052, -.018), BLUE)]
    out += [('arm4', cylinder(.0385, -.018, .060), GREY), ('arm4', cylinder(.0395, -.052, -.018), BLUE)]
    out += [('arm5', cylinder(.0385, -.015, .0283), GREY), ('arm5', cylinder(.0400, -.050, -.015), BLUE)]
    return out


class MaskCam:
    def __init__(s, p, ss=3):
        s.ss = ss; b, h = mug_mesh(p); s.parts = [('mug', subdivide(np.concatenate([b, h, handle_fill(p)]), .013), 1)]
        near = ('flange', 'finger', 'ph', 'arm5', 'arm4', 'arm3')
        for n, T, _ in robot_parts(p):
            if n.startswith(near):
                s.parts.append((n, subdivide(T, .014), 0))

    def mask(s, names, X, R, shape=(360, 640)):
        idx = {n: i for i, n in enumerate(names)}; ss = s.ss; tri = []; lab = []; box_ = None
        for n, T, l in s.parts:
            i = idx[n]; c = (T@R[i].T+X[i])@RC.T+TC; z = np.maximum(c[..., 2], .05); uv = np.stack([CAM['f']*c[..., 0]/z+CAM['cx'], CAM['f']*c[..., 1]/z+CAM['cy']], -1)
            if l == 1:
                box_ = [uv[..., 0].min()-2, uv[..., 1].min()-2, uv[..., 0].max()+2, uv[..., 1].max()+2]; ok = np.ones(len(T), bool)
            else:
                ok = (uv[..., 0].max(1) > box_[0]) & (uv[..., 0].min(1) < box_[2]) & (uv[..., 1].max(1) > box_[1]) & (uv[..., 1].min(1) < box_[3]) & (c[..., 2].min(1) > .06)
            tri.append(np.concatenate([uv[ok], c[ok][..., 2:]], -1)); lab.append(np.full(ok.sum(), l))
        x0, y0 = max(int(box_[0]), 0), max(int(box_[1]), 0); x1, y1 = min(int(box_[2])+1, shape[1]), min(int(box_[3])+1, shape[0]); out = np.zeros(shape, bool)
        if x1 <= x0 or y1 <= y0:
            return out
        tri = np.concatenate(tri); lab = np.concatenate(lab); o = np.argsort(-tri[..., 2].mean(1)); im = np.zeros(((y1-y0)*ss, (x1-x0)*ss), np.uint8)
        P = np.round((((tri[..., :2]-[x0, y0]+.5)*ss)-.5)*16).astype(np.int32)
        for i in o:
            cv2.fillConvexPoly(im, P[i], int(lab[i]), cv2.LINE_8, 4)
        a = cv2.resize(im.astype(np.float32), (x1-x0, y1-y0), interpolation=cv2.INTER_AREA) > .5
        out[y0:y1, x0:x1] = a; return out

    def masks(s, sim, cache=True):
        out = []; last = None
        for X, R in zip(sim['X'], sim['R']):
            if last is not None and np.abs(X-last[0]).max() < 2e-5 and np.abs(R-last[1]).max() < 1e-4:
                out.append(out[-1]); continue
            out.append(s.mask(sim['names'], X, R)); last = (X, R)
        return np.array(out)
