"""Visual shapes (group 2, never in contact) attached to the simulated bodies, and the static props of the novel view."""
import numpy as np
from model import CAL, P, ARMS, AX, project, pixel_rays, CAM_T

WHITE, BLACK, GREY = '.86 .84 .84 1', '.075 .075 .085 1', '.25 .25 .27 1'
RIM, GRIP, CAP = '.56 .73 .92 1', '.02 .42 .68 1', '.68 .77 .95 1'


class Look:
    def __init__(s): s.assets, s.n = [], 0

    def mesh(s, V, F=None):
        s.n += 1; v = ' '.join('%.5f' % a for a in np.asarray(V).ravel()); f = '' if F is None else f' face="{" ".join(map(str, np.asarray(F).ravel()))}"'
        s.assets.append(f'<mesh name="v{s.n}" vertex="{v}"{f} smoothnormal="true" inertia="shell"/>' if F is not None else f'<mesh name="v{s.n}" vertex="{v}" smoothnormal="true"/>')
        return f'v{s.n}'

    def geom(s, mesh, col, spec=.4, shin=.5): return f'<geom class="vis" type="mesh" mesh="{mesh}" rgba="{col}"/>'

    def rbox(s, c, h, col, e=.45, taper=(1, 1), ax=2, rot=None, m=1.):
        """rounded box (superellipsoid), optionally narrower towards +axis"""
        a, b = np.meshgrid(np.linspace(-np.pi, np.pi, 28, endpoint=False), np.linspace(-np.pi / 2, np.pi / 2, 15)); p = lambda x: np.sign(x) * np.abs(x) ** e
        V = np.stack([p(np.cos(b)) * p(np.cos(a)), p(np.cos(b)) * p(np.sin(a)), p(np.sin(b))], -1).reshape(-1, 3)
        o = [i for i in range(3) if i != ax]; t = (V[:, ax] + 1) / 2
        for i, k in zip(o, taper): V[:, i] *= 1 + (k - 1) * t
        V = V * np.array(h); V = V if rot is None else V @ rot.T
        return s.geom(s.mesh((V + np.array(c)) * np.array([m, 1, 1])), col)

    def tube(s, X, r, col, closed=False, k=14):
        X = np.asarray(X, float); n = len(X); T = np.roll(X, -1, 0) - np.roll(X, 1, 0) if closed else np.gradient(X, axis=0); T /= np.linalg.norm(T, axis=1)[:, None]
        U = np.cross(T, [0, 0, 1.]); U /= np.linalg.norm(U, axis=1)[:, None]; W = np.cross(U, T); a = np.linspace(0, 2 * np.pi, k, endpoint=False); r = np.broadcast_to(r, n)
        V = (X[:, None] + r[:, None, None] * (np.cos(a)[None, :, None] * U[:, None] + np.sin(a)[None, :, None] * W[:, None])).reshape(-1, 3); F = []
        for i in range(n if closed else n - 1):
            j = (i + 1) % n
            for q in range(k):
                q2 = (q + 1) % k; F += [(i * k + q, j * k + q2, i * k + q2), (i * k + q, j * k + q, j * k + q2)]
        return s.geom(s.mesh(V, F), col)


def frame(z, x):
    z = z / np.linalg.norm(z); x = x - z * (x @ z); x = x / np.linalg.norm(x); return np.stack([x, np.cross(z, x), z], 1)


def hand_looks(s, side):
    """dict body -> geoms; right-hand coordinates mirrored in x for the left hand"""
    g = {k: np.array(v) for k, v in CAL['g'].items()}; m = 1. if side == 'right' else -1.; o = {}
    cyl = lambda a, b, r, col: f'<geom class="vis" type="cylinder" fromto="{a[0] * m:.5f} {a[1]:.5f} {a[2]:.5f} {b[0] * m:.5f} {b[1]:.5f} {b[2]:.5f}" size="{r}" rgba="{col}"/>'
    cp = lambda a, b, r, col: cyl(a, b, r, col).replace('cylinder', 'capsule')
    ball = lambda a, r, col: f'<geom class="vis" type="sphere" pos="{a[0] * m:.5f} {a[1]:.5f} {a[2]:.5f}" size="{r}" rgba="{col}"/>'
    # palm: white shell on the back, black palm side, knuckle bar, wrist
    b = [s.rbox((-.003, .0125, .043), (.043, .0135, .047), WHITE, .38, (1., 1.), rot=None, m=m), s.rbox((-.003, -.002, .045), (.041, .0125, .044), BLACK, .4, m=m),
         s.rbox((-.003, .002, .0985), (.040, .0085, .012), BLACK, .5, m=m), s.rbox((-.002, .006, -.012), (.034, .021, .022), BLACK, .5, m=m),
         cyl((0, .006, -.055), (0, .006, -.02), .027, GREY), cyl((0, .006, -.062), (0, .006, -.055), .031, BLACK)]
    for k in ('sA', 'sB'): b.append(ball(g[k] + [0, .0022, 0], .0024, BLACK))
    b.append(s.rbox((.006, .0262, .040), (.022, .0008, .030), '.89 .87 .87 1', .3, m=m))
    o['base'] = b
    a2 = g['a2'] / np.linalg.norm(g['a2']); u = g['u'] / np.linalg.norm(g['u']); Q = frame(u, np.cross(a2, u))   # x of Q: pad side (flexion side)
    L = np.linalg.norm(g['u']); p1 = g['o1']
    o['t0'] = [cp((0, 0, -.004), p1 * .8, .0115, BLACK), cp(p1 - .012 * a2, p1 + .012 * a2, .0115, BLACK)]
    R1 = lambda c, h, col, e, Q, tp=(1, 1): s.rbox(Q @ np.array(c), h, col, e, tp, rot=Q, m=m)
    o['t1'] = [R1((-.0015, 0, L * .52), (.0115, .0128, L * .44), WHITE, .35, Q), R1((.0070, 0, L * .5), (.0052, .0105, L * .44), BLACK, .45, Q),
               cyl(g['u'] - .0115 * a2, g['u'] + .0115 * a2, .0105, BLACK)]
    v = g['tt'] / np.linalg.norm(g['tt']); Q2 = frame(v, np.cross(a2, v)); L2 = np.linalg.norm(g['tt'])
    o['t2'] = [R1((-.0032, 0, L2 * .55), (.0088, .0112, L2 * .47), WHITE, .6, Q2, (.75, .72)), R1((.0050, 0, L2 * .53), (.0070, .0100, L2 * .45), BLACK, .6, Q2, (.7, .7))]
    ring = lambda c, n, r: [cp(c + r * (np.cos(t) * n[0] + np.sin(t) * n[1]), c + r * (np.cos(t2) * n[0] + np.sin(t2) * n[1]), .0011, BLACK) for t, t2 in zip(np.linspace(0, 2 * np.pi, 9)[:-1], np.linspace(0, 2 * np.pi, 9)[1:])]
    o['t2'] += ring(-Q2[:, 0] * .0155 + v * .001, (Q2[:, 0], v), .005)
    for n in ('index', 'mid', 'ring', 'pinky'):
        for i, d, h, tp in ((1, g['i2'], (.0092, .0055), (1, 1)), (2, g['it'], (.0086, .0055), (.7, .72))):
            l = np.linalg.norm(d); w = d / l; q = frame(w, np.array([1., 0, 0])); mid, hl = (l * .56, l * .36) if i == 1 else (l * .57, l * .46)
            f = lambda c, hh, col, e: s.rbox(q @ np.array(c), hh, col, e, tp, rot=q, m=m)
            G = [f((0, .0032, mid), (h[0] + .0004, h[1] + .0014, hl), WHITE, .45 if i == 1 else .6), f((0, -.0048, mid), (h[0] - .0006, h[1] - .0008, hl), BLACK, .5 if i == 1 else .62)]
            G.append(cyl((-.0088, 0, 0), (.0088, 0, 0), .0088 if i == 1 else .0075, BLACK))
            if i == 2: G += ring(np.array([0, .0118, .002]), (np.array([.55, .835, 0]), np.array([0, .3, .95])), .0046)
            o[f'{n}{i}'] = G
    return o


def racket_looks(s, p):
    a = np.linspace(0, 2 * np.pi, 96, endpoint=False); z, hz = p['rim_z'], p['handle_z']; o = [s.tube(np.c_[np.cos(a) * p['rim_R'], np.sin(a) * p['rim_R'], a * 0 + z], p['rim_r'], RIM, True, 18)]
    from scipy.interpolate import CubicSpline
    for A in ARMS:
        t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(A, axis=0), axis=1))]; C = CubicSpline(t, A)(np.linspace(0, t[-1], 26))
        o.append(s.tube(np.c_[C, np.linspace(hz, z, 26)], np.linspace(.0095, .0082, 26), RIM))
    x0, x1, r = p['grip_a'], p['grip_b'], p['handle_r']; q = lambda x: '%.5f %.5f %.5f' % (*AX(x), hz)
    c = lambda a, b, r, col: f'<geom class="vis" type="cylinder" fromto="{q(a)} {q(b)}" size="{r}" rgba="{col}"/>'
    e = np.linspace(x0, x1, 9)
    for i in range(8): o += [c(e[i], e[i + 1] - .0016, r, GRIP), c(e[i + 1] - .0016, e[i + 1], r - .0012, GRIP)]
    o += [c(x1, x1 + .006, r * .93, RIM), f'<geom class="vis" type="capsule" fromto="{q(x0 - .008)} {q(x0)}" size="{r * .96}" rgba="{CAP}"/>']
    for h in CAL['holes']: o.append(f'<geom class="vis" type="sphere" pos="{h[0]} {h[1]} {z + p["rim_r"] - .0014}" size=".0024" rgba=".12 .2 .33 1"/>')
    return o


def props(s, red_xy):
    """toys on the table (novel view only); image position -> table position"""
    z = P['table_z']; o = []

    def at(u, v, h=0.): d = pixel_rays([u, v]); return CAM_T + d * (z + h - CAM_T[2]) / d[2]

    def tri(px, h, col, hole='.08 .08 .09 1'):
        C = np.array([at(*q, h)[:2] for q in px]); m = C.mean(0); V = []
        for q in C:
            for t in np.linspace(0, 2 * np.pi, 9)[:-1]: V += [[*(q + (m - q) * .10 + .004 * np.array([np.cos(t), np.sin(t)])), z], [*(q + (m - q) * .10 + .004 * np.array([np.cos(t), np.sin(t)])), z + h]]
        o.append(s.geom(s.mesh(V), col))
        for q in C: c = m + (q - m) * .47; o.append(f'<geom class="vis" type="cylinder" pos="{c[0]} {c[1]} {z + h}" size=".0075 .0006" rgba="{hole}"/>')
    tri([(80, 376), (38, 440), (110, 437)], .012, '.86 .68 .05 1'); tri([(100, 453), (172, 449), (138, 512)], .012, '.72 .07 .08 1')
    tri([(444, 410), (514, 452), (450, 498)], .012, '.10 .42 .16 1'); tri([(426, 55), (386, 78), (435, 94)], .012, '.05 .36 .66 1')
    cy = lambda c, r, a, b, col: o.append(f'<geom class="vis" type="cylinder" fromto="{c[0]} {c[1]} {z + a} {c[0]} {c[1]} {z + b}" size="{r}" rgba="{col}"/>')
    c = at(354, 84); [cy(c, .0245, a, b, col) for a, b, col in ((0, .012, '.45 .12 .14 1'), (.012, .022, '.16 .36 .55 1'), (.022, .032, '.80 .66 .18 1'), (.032, .046, '.27 .52 .30 1'))]; cy(c, .007, .046, .0465, '.05 .05 .05 1')
    cy(at(293, 93), .021, 0, .010, '.80 .58 .28 1'); cy(at(293, 93), .010, .010, .013, '.72 .48 .20 1')
    cy(at(192, 474), .028, 0, .012, '.13 .08 .07 1'); cy(at(238, 474), .026, 0, .012, '.55 .72 .10 1')
    c = at(*red_xy); cy(c, .024, 0, .042, '.62 .05 .07 1'); cy(c, .013, .042, .0426, '.85 .80 .80 1'); cy(c, .008, .0426, .0430, '.62 .05 .07 1')
    c = at(213, 78); o.append(f'<geom class="vis" type="box" pos="{c[0]} {c[1]} {z + .016}" size=".034 .017 .016" euler="0 0 .75" rgba=".66 .08 .09 1"/>')
    for u, v, k in ((150, 97, 0), (498, 87, 1)):
        c = at(u, v); a = np.linspace(0, 2 * np.pi, 20, endpoint=False); V = [[c[0] + r * np.cos(t), c[1] + r * np.sin(t), z + h] for t in a for r, h in ((.024, 0), (.035, .034))]
        o.append(s.geom(s.mesh(V), '.80 .45 .18 1')); el = lambda dx, dy, h, sz, col: o.append(f'<geom class="vis" type="ellipsoid" pos="{c[0] + dx} {c[1] + dy} {z + h}" size="{sz}" rgba="{col}"/>')
        el(0, 0, .036, '.037 .037 .014', '.85 .42 .12 1'); el(0, 0, .050, '.023 .023 .012', '.95 .93 .90 1')
        if k: el(.004, .004, .064, '.014 .017 .014', '.75 .05 .06 1'); el(-.004, .017, .062, '.007 .007 .013', '.65 .70 .15 1'); el(.0, -.017, .060, '.009 .009 .009', '.08 .06 .10 1')
        else: el(-.004, .006, .060, '.012 .026 .006', '.95 .72 .05 1'); el(-.007, .008, .067, '.010 .024 .005', '.97 .60 .06 1'); el(.004, -.012, .064, '.007 .007 .007', '.75 .08 .12 1')
    return o
