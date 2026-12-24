"""Geometry of the xArm and its gripper relative to the recorded pose (occlusion and drawing only).  Units: m; TCP = recorded position."""
import numpy as np
from physics import PAR, q_of, half_gap, finger_z, tool_rotation
from raster import box, prism

def rot(st): return tool_rotation(st[3:6]).as_matrix()       # gripper frame -> world

def occluders(st, give=(0., 0., 0., 0.), margin=0.):
    """coarse gripper used as occluder for the block masks; margin: how far the bright plates bleed into the picture of the block (m)"""
    q = q_of(st[6]); hg = half_gap(q)-PAR['squeeze']; tz = 0.172-(finger_z(q)+PAR['tip']); tcp = st[:3]*0.1; T = []
    for s, g, r in ((-1, give[0], give[2]), (1, give[1], give[3])):
        a = s*hg+g; lo, hi = sorted([a-s*margin, a+s*0.0125]); T.append(box([lo, PAR['y_front'], tz+r], [hi, PAR['y_back'], tz+r+.062]))
    T.append(box([-.052, -.030, .066], [.052, .040, .17])); return np.concatenate(T) @ rot(st).T+tcp

# ------------------------------------------------------------------------------------------------ detailed model for the videos
WHITE, SILVER, DARK, PLATE, PIN, CABLE, BLOCK, SCREW, SEAM = range(9)
PLATE_T = 1.7                                      # thickness of the bright inner plate of the fingers (mm)

def flat(T):                                      # flat normals
    n = np.cross(T[:, 1]-T[:, 0], T[:, 2]-T[:, 0]); n /= np.linalg.norm(n, axis=1, keepdims=True)+1e-12; return np.repeat(n[:, None], 3, 1)
def tube(pts, rad, n=28, caps=True):
    """smooth tube through the points with given radii"""
    P = np.asarray(pts, float); r = np.asarray(rad, float); D = np.gradient(P, axis=0); D /= np.linalg.norm(D, axis=1, keepdims=True); a = np.arange(n)*2*np.pi/n
    ref = np.array([0, 1., 0]) if abs(D[:, 1]).max() < 0.9 else np.array([1., 0, 0]); V, N = [], []
    for p, d, q in zip(P, D, r):
        u = np.cross(ref, d); u /= np.linalg.norm(u); v = np.cross(d, u); c = np.cos(a)[:, None]*u+np.sin(a)[:, None]*v; V.append(p+q*c); N.append(c)
    T, M = [], []
    for i in range(len(P)-1):
        sl = (r[i]-r[i+1])/max(np.linalg.norm(P[i+1]-P[i]), 1e-9)
        for k in range(n):
            j = (k+1) % n; f = lambda x: (x+sl*D[i])/np.sqrt(1+sl*sl); a0, a1, b0, b1 = f(N[i][k]), f(N[i][j]), f(N[i+1][k]), f(N[i+1][j])
            T += [[V[i][k], V[i][j], V[i+1][j]], [V[i][k], V[i+1][j], V[i+1][k]]]; M += [[a0, a1, b1], [a0, b1, b0]]
    if caps:
        for i, s in ((0, -1), (len(P)-1, 1)):
            for k in range(n): j = (k+1) % n; T.append([P[i], V[i][k], V[i][j]]); M.append([s*D[i]]*3)
    return np.array(T), np.array(M)
def ball(c, r, n=20, m=12, sq=(1, 1, 1)):
    t = np.linspace(1e-3, np.pi-1e-3, m); z = np.cos(t); q = np.sin(t); T, N = tube(np.c_[0*z, 0*z, z][::-1], q[::-1], n, False)
    N = T/np.linalg.norm(T, axis=2, keepdims=True); return T*r*np.array(sq)+c, N
def extrude(poly, y0, y1):
    """polygon in the x-z plane (counter-clockwise seen from the camera side, i.e. from -y) extruded along y"""
    T = prism(np.asarray(poly)*[1, 1], -y1, -y0); return np.stack([T[..., 0], -T[..., 2], T[..., 1]], -1)
mm = 1e-3

def body():
    """static parts of the gripper and wrist, in the TCP frame"""
    P = []; add = lambda T, m, N=None: P.append((T, flat(T) if N is None else N, m))
    side = lambda s, c: [(c+s*x, z) for x, z in ((38, 75.5), (44, 77.5), (49, 82), (51.5, 90), (52.5, 105), (52.5, 122), (51.5, 138), (49, 153), (46, 164), (43, 169.5))]
    R, L = side(1, 1.5), side(-1, 1.5); add(extrude(np.array(R+L[::-1])*mm, -25*mm, 24*mm), WHITE)
    add(box(np.array([-39, -22, 70])*mm, np.array([41, 24, 76])*mm), DARK)
    for x, y, z in ((-32, -27, 152), (-40, -25.6, 133), (-40, -25.5, 98), (34, -25.5, 151), (41.7, -25.5, 132.5), (41.4, -25.5, 98.5)):
        T, N = tube(np.array([[x, -24.5, z], [x, -25.3, z]])*mm, [1.3*mm]*2, 8); P.append((T, N, SCREW))
    c = 2.5; T, N = tube(np.array([[c, 0, 169], [c, 0, 175.6]])*mm, [36.8*mm]*2, 40); P.append((T, N, CABLE))
    T, N = tube(np.array([[c, 0, 175.5], [c, 0, 204], [c, 0, 204.2], [c, 0, 206.2], [c, 0, 206.4], [c, 0, 241]])*mm, np.array([37.5, 37.5, 38.3, 38.3, 37.5, 37.5])*mm, 40, False); P.append((T, N, SILVER))
    T, N = tube(np.array([[c, 0, 240], [c, 0, 288], [c, 0, 299], [c, 0, 307], [c, 0, 312], [c, 0, 314]])*mm, np.array([38.5, 38.5, 36.5, 31, 22, 8])*mm, 36); P.append((T, N, WHITE))
    for p, r, m in (([[-36, -4, 206], [-46, -4, 206]], 7.5, SILVER), ([[-46, -4, 206], [-52, -4, 206]], 9, WHITE), ([[-52, 0, 205], [-66, 2, 203], [-67, 4, 180], [-66, 4, 158]], 2.2, CABLE), ([[-66, 4, 158], [-46, 4, 158]], 1.8, PLATE)):
        T, N = tube(np.array(p, float)*mm, [r*mm]*len(p), 12); P.append((T, N, m))
    T, N = tube(np.array([[-88, 3, 279], [-70, 2, 283], [-45, 1, 284], [-15, 0, 279], [0, 0, 277]])*mm, np.array([36, 40, 39.5, 36, 34])*mm, 28); P.append((T, N, WHITE))   # neck
    T, N = ball(np.array([-95, 4, 274])*mm, 44*mm); P.append((T, N, WHITE))
    T, N = tube(np.array([[-53, 2, 285], [-51, 2, 282]])*mm, [40.6*mm]*2, 60, False); k = (T[..., 2].min(1) > .300); P.append((T[k], N[k], SEAM))
    return P

def bar(a, b, w0, w1, n=8):
    """rounded bar between two points in the x-z plane"""
    a, b = np.asarray(a, float), np.asarray(b, float); t = np.arctan2(*(b-a)[::-1]); q = np.linspace(-np.pi/2, np.pi/2, n)
    return np.r_[b+w1*np.c_[np.cos(t+q), np.sin(t+q)], a+w0*np.c_[np.cos(t+np.pi+q), np.sin(t+np.pi+q)]]

def moving(st, give):
    """fingers, knuckles and pins for the recorded opening, in the TCP frame"""
    P = []; q = float(q_of(st[6])); c, s = np.cos(q), np.sin(q); v = np.array([35.465*c-42.039*s, -(35.465*s+42.039*c)]); hg = half_gap(q)-PAR['squeeze']; tz = 0.172-(finger_z(q)+PAR['tip'])
    add = lambda T, m: P.append((T, flat(T), m))
    for sg, g, rise in ((-1, give[0], give[2]), (1, give[1], give[3])):
        M = np.array([sg, 1.]); a = sg*hg+g; o1, o2 = np.array([35, 172-59.098]), np.array([20, 172-74.098]); p1, p2 = o1+v, o2+v
        def poly(pts, y0, y1, m):
            p = np.asarray(pts)*M*mm
            if sg < 0: p = p[::-1]
            add(extrude(p, y0*mm, y1*mm), m)
        poly(bar(o2, p2, 7, 6), 2.5, 9, DARK); th = q-0.054; C, S_ = np.cos(th), np.sin(th)
        k = np.array([[-4, 9], [17, 7], [46, -15], [44, -34], [40, -48], [33, -52], [25, -47], [8, -14], [-6, -6]])[::-1].astype(float); k = np.c_[C*k[:, 0]+S_*k[:, 1], -S_*k[:, 0]+C*k[:, 1]]; poly((o1+k)[::1], 1.5, 11, DARK)
        e = np.array([[17.5, 7.5], [46.5, -15], [46, -17.2], [17, 5]])[::-1].astype(float); e = np.c_[C*e[:, 0]+S_*e[:, 1], -S_*e[:, 0]+C*e[:, 1]]; poly(o1+e, 0.2, 1.5, PLATE if sg < 0 else DARK)
        z0 = (tz+rise)/mm; h = sg*a/mm                   # finger: thin light metal plate on the inside, dark shell outside
        e = PLATE_T; poly([(h, z0), (h+e, z0), (h+e, z0+48), (h+.6, z0+58), (h, z0+58)], PAR['y_front']/mm, 9, PLATE)
        poly([(h+e, z0+2), (h+9, z0+3), (h+12.5, z0+16), (h+13, z0+40), (h+10, z0+46), (h+e, z0+46)], PAR['y_front']/mm+1.5, 11, DARK)
        poly([(h+3.8, z0+38), (h+13, z0+38), (h+26, z0+50), (h+31, z0+60), (h+12, z0+66), (h+2, z0+58)], 1.5, 11, DARK)
        for p in (p1, p2):
            T, N = tube(np.array([[p[0]*sg, 3, p[1]], [p[0]*sg, -1., p[1]], [p[0]*sg, -2.2, p[1]]])*mm, np.array([3.3, 3.3, 2.2])*mm, 12); P.append((T, N, PIN))
    return P

def arm(tcp, R=np.eye(3)):
    """forearm, upper arm and base; the elbow comes from planar inverse kinematics of the xArm (it is not recorded)"""
    P = []; w = tcp+R @ np.array([-90, 4, 281])*mm; S = np.array([0, 0, .267]); L1, L2 = .2977, .3512; d = w-S; D = min(np.linalg.norm(d), L1+L2-1e-3); u = d/np.linalg.norm(d)
    A = np.arccos(np.clip((L1**2+D**2-L2**2)/(2*L1*D), -1, 1)); up = np.array([0, 0, 1.])-u[2]*u; up /= np.linalg.norm(up); E = S+L1*(np.cos(A)*u+np.sin(A)*up)
    p1 = w+np.array([-33, 2, 35])*mm; p2 = w+np.array([-56, 9, 74])*mm; e = E+np.array([.01, 0, .01])
    path = np.array([w+np.array([-8, 0, -6])*mm, w+np.array([-20, 1, 14])*mm, p1, p2, p2*.55+e*.45+np.array([0, 0, .012]), e]); T, N = tube(path, np.array([42, 36.5, 30, 29.5, 34, 46])*mm, 28); P.append((T, N, WHITE))
    T, N = ball(e, 50*mm); P.append((T, N, WHITE)); T, N = tube(np.array([e, e*.5+S*.5, S]), np.array([44, 42, 50])*mm, 24); P.append((T, N, WHITE)); T, N = ball(S, 56*mm); P.append((T, N, WHITE))
    T, N = tube(np.array([[0, 0, 0], [0, 0, .02], [0, 0, .021], [0, 0, .267]]), np.array([75, 75, 58, 55])*mm, 28); P.append((T, N, WHITE)); return P

_BODY = body()
def full(st, give):
    """all triangles of the robot: positions, normals, material"""
    tcp = st[:3]*0.1; R = rot(st); a = R[:, 2]; v = np.array([[0, 0, a[0]], [0, 0, a[1]], [-a[0], -a[1], 0]]); U = np.eye(3)+v+v @ v/(1+a[2])   # U: tilt only, the wrist does not turn with the flange
    G = [(T @ Q.T+tcp, N @ Q.T, m) for T, N, m in _BODY+moving(st, give) for Q in (U if T[..., 2].min() > .2 else R,)]+arm(tcp, U)
    return np.concatenate([g[0] for g in G]), np.concatenate([g[1] for g in G]), np.concatenate([np.full(len(g[0]), g[2]) for g in G])
