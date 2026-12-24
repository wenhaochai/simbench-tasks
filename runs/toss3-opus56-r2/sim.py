"""Simulator of the SO-100 cube throw.   python sim.py IN OUT [--render]
The recorded joints move the robot bodies; the cubes move only through MuJoCo contact, friction and gravity."""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ.setdefault(_v, '1')
import sys, json, numpy as np, cv2, mujoco
from scipy.interpolate import PchipInterpolator, CubicSpline
from scipy.optimize import least_squares
from scipy.ndimage import map_coordinates
from scipy.spatial.transform import Rotation as R
cv2.setNumThreads(1)
HERE = os.path.dirname(os.path.abspath(__file__))
W, H = 640, 480
RED, BLACK = .030, .020          # cube edges (m)

# ---------------------------------------------------------------- parameters
CAL = json.load(open(os.path.join(HERE, 'calib.json')))   # camera, joint offsets, time lag (fitted on dev)
P0 = dict(mu_grip=1.0, mu_table=.35, mu_cube=.3, mu_spin=.004, mu_roll=.0003, bias=3.0, fmax=.35, kp=8., kd=.12, zc=-.012, hw=.009,
          xf=.0095, xm=-.0095, tip=.105, mtip=.0815, rest_t=.012, rest_d=.5, soft=.004, dtj=0., dtg=0., mass=.02, zoff=0., mang=0.)
PF = os.path.join(HERE, 'params.json')
if os.path.exists(PF): P0.update(json.load(open(PF)))

# ---------------------------------------------------------------- camera
class Cam:
    def __init__(s, f, M, C, w=W, h=H, k=1.):
        s.f, s.M, s.C, s.w, s.h = f*k, np.asarray(M), np.asarray(C), int(w*k), int(h*k)
        s.c = np.array([w*k/2+(k-1)/2, h*k/2+(k-1)/2])
    def cam(s, X): return (X-s.C)@s.M.T
    def proj(s, X):
        Y = s.cam(X); return s.f*Y[..., :2]/Y[..., 2:3]+s.c
    def rays(s, uv): return np.concatenate([(uv-s.c)/s.f, np.ones(uv.shape[:-1]+(1,))], -1)@s.M
    def scaled(s, k): return Cam(s.f, s.M, s.C, s.w, s.h, k)
def real_cam(k=1.):
    g = CAL['cam']; return Cam(g[0], R.from_rotvec(g[1:4]).as_matrix(), g[4:7], k=k)
def look_at(C, T, f):
    z = np.array(T)-C; z = z/np.linalg.norm(z); r = np.cross(z, [0, 0, 1.]); r /= np.linalg.norm(r)
    return Cam(f, np.stack([r, np.cross(z, r), z]), C)

# ---------------------------------------------------------------- start state from the first frame
CV = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (0, 2)])*.5
def fit_cube(mask, size, cam):
    """x, y, yaw of a cube of known size that rests on the table, from its silhouette."""
    m = (mask > 0).astype(np.uint8)
    sd = cv2.distanceTransform(m, 2, 5)-cv2.distanceTransform(1-m, 2, 5)-np.where(m > 0, .5, -.5)
    uv = np.argwhere(m).mean(0)[::-1]; d = cam.rays(uv); x0 = (cam.C+d*(size*.5-cam.C[2])/d[2])[:2]
    def f(q):
        X = CV*size@R.from_euler('z', q[2]).as_matrix().T+[q[0]*.03+x0[0], q[1]*.03+x0[1], 0]
        h = cv2.convexHull(cam.proj(X).astype(np.float32))[:, 0].astype(float); ce = h.mean(0); t = np.linspace(0, 2*np.pi, 72, False)
        D = np.stack([np.cos(t), np.sin(t)], 1); p = h; e = np.roll(h, -1, 0)-h; w = p-ce
        den = D[:, :1]*e[None, :, 1]-D[:, 1:]*e[None, :, 0]; den = np.where(np.abs(den) < 1e-9, 1e-9, den)
        l = (w[:, 0]*e[:, 1]-w[:, 1]*e[:, 0])[None]/den; u = (w[None, :, 0]*D[:, 1:]-w[None, :, 1]*D[:, :1])/den
        l = np.where((l > 0) & (u >= -1e-6) & (u <= 1+1e-6), l, 0).max(1); s = ce+D*l[:, None]
        r = map_coordinates(sd, [s[:, 1], s[:, 0]], order=1, mode='nearest'); r[(s[:, 0] < 2) | (s[:, 0] > W-3) | (s[:, 1] > H-3)] = 0
        return r
    best = None
    for y in (-.7, -.35, 0, .35, .7):
        r = least_squares(f, [0, 0, y], diff_step=1e-3, loss='soft_l1', max_nfev=60)
        if best is None or r.cost < best.cost: best = r
    q = best.x; yaw = (q[2]+np.pi/4) % (np.pi/2)-np.pi/4
    return np.array([q[0]*.03+x0[0], q[1]*.03+x0[1], yaw])
def find_black(img, cam):
    """Black cube standing free on the table, or None."""
    m = (img.max(2) < 75).astype(np.uint8); m[:300] = 0; n, l, s, c = cv2.connectedComponentsWithStats(m); best = None
    robot = cv2.dilate(((img.max(2)-img.min(2).astype(int)) > 90).astype(np.uint8), np.ones((5, 5)))
    for i in range(1, n):
        x, y, w, h, a = s[i]
        if a < 350 or a < .55*w*h or h > 120 or w > 140: continue
        if (robot[l == i]).mean() > .12: continue               # dark part of the robot
        if best is None or a > s[best, 4]: best = i
    if best is None: return None
    mm = (l == best).astype(np.uint8); q = fit_cube(mm, BLACK, cam)
    return q

# ---------------------------------------------------------------- robot kinematics (public SO-100 model)
s2 = '0.7071068'
CHAIN = [('0 -.0452 .0165', f'{s2} {s2} 0 0', '0 1 0'), ('0 .1025 .0306', f'{s2} {s2} 0 0', '1 0 0'), ('0 .11257 .028', f'{s2} -{s2} 0 0', '1 0 0'),
         ('0 .0052 .1349', f'{s2} -{s2} 0 0', '1 0 0'), ('0 -.0601 0', f'{s2} 0 {s2} 0', '0 1 0')]
SIGN = np.array([-1, -1, 1, 1, -1])
def refs(rob, p):
    """recorded motion -> smooth joint references (rad) as functions of video time"""
    t = np.asarray(rob['t'], float); fr = np.median(np.diff(t)) if len(t) > 1 else 1/30
    J = np.radians(np.asarray(rob['joints'], float)*SIGN+np.array(CAL['joint_offset'])); G = CAL['grip'][0]+CAL['grip'][1]*np.asarray(rob['gripper'], float)
    return t, fr, PchipInterpolator(t+(-CAL['lag']+p['dtj'])*fr, J, extrapolate=False), PchipInterpolator(t+(-CAL['lag']+p['dtg'])*fr, G, extrapolate=False), J, G

def build(p, red, black):
    x = f"""<mujoco><option timestep=".001" gravity="0 0 -9.81" cone="elliptic" impratio="10" integrator="implicitfast" iterations="50"/>
<default><geom condim="6"/></default><worldbody>
<geom name="table" type="plane" size="3 3 .1" friction="{p['mu_table']} {p['mu_spin']} {p['mu_roll']}" priority="1" solref="{p['rest_t']} {p['rest_d']}" solimp=".9 .98 .001"/>"""
    for i, (a, q, ax) in enumerate(CHAIN):
        x += f'<body name="b{i}" pos="{a}" quat="{q}" gravcomp="1"><joint name="j{i}" axis="{ax}" armature="50"/><inertial pos="0 0 0" mass=".1" diaginertia="1e-4 1e-4 1e-4"/>'
    pad = f'type="box" priority="2" friction="{p["mu_grip"]} .003 .0001" solref="{p["soft"]} 1" solimp=".8 .95 .002"'
    ya, yb = -p['tip'], -.042; y = (ya+yb)/2; hy = (yb-ya)/2
    x += f'<geom name="pf" {pad} pos="{p["xf"]+.004} {y} {p["zc"]}" size=".004 {hy} {p["hw"]}"/>'
    x += f'<geom name="pf2" type="box" priority="2" friction=".4 .003 .0001" pos=".026 -.05 {p["zc"]}" size=".009 .04 .014"/>'
    x += f'<body name="b5" pos="-.0202 -.0244 0" quat="0 0 1 0" gravcomp="1"><joint name="jaw" axis="0 0 1" armature=".0004"/><inertial pos="0 -.03 0" mass=".03" diaginertia="2e-5 2e-5 2e-5"/>'
    ya, yb = -p['mtip'], -.03; y = (ya+yb)/2; hy = (yb-ya)/2
    x += f'<geom name="pm" {pad} pos="{p["xm"]+.004} {y} {-p["zc"]}" euler="0 0 {p["mang"]}" size=".004 {hy} {p["hw"]}"/>'
    x += '</body>'+'</body>'*5
    for n, q, s, rgba, k in (('red', red, RED, '1 0 0 1', 1.), ('black', black, BLACK, '0 0 0 1', (BLACK/RED)**3)):
        if q is None: continue
        x += f"""<body name="{n}" pos="{q[0]} {q[1]} {s/2}" euler="0 0 {np.degrees(q[2])}"><freejoint name="{n}"/><geom name="{n}" type="box" size="{s/2} {s/2} {s/2}" mass="{p['mass']*k}" rgba="{rgba}" friction="{p['mu_cube']} .003 .0001" solref=".006 .5"/></body>"""
    return mujoco.MjModel.from_xml_string(x+'</worldbody></mujoco>')

def simulate(rob, red, black, p=P0, sub=1):
    """-> body poses at sub samples per frame (camera exposure centred on the frame): dict name -> (pos, mat)"""
    t, fr, fj, fg, J, G = refs(rob, p); m = build(p, red, black); d = mujoco.MjData(m); h = m.opt.timestep
    n = len(t); vj, vg = fj.derivative(), fg.derivative()
    TT = t[0]+h*np.arange(int(np.ceil((t[-1]-t[0]+fr)/h))+3)
    def ref(f, v, first, last):
        y = f(TT); w = v(TT); lo, hi = TT < f.x[0], TT > f.x[-1]; y[lo], y[hi] = first, last; w[lo | hi] = 0; return y, w
    (Q, QV), (GR, GV) = ref(fj, vj, J[0], J[-1]), ref(fg, vg, G[0], G[-1])
    names = ['b0', 'b1', 'b2', 'b3', 'b4', 'b5', 'red']+(['black'] if black is not None else []); ids = [m.body(k).id for k in names]
    out_t = (t[:, None]+np.arange(sub)*fr*.5/sub).ravel(); P = np.zeros((len(out_t), len(ids), 3)); M = np.zeros((len(out_t), len(ids), 3, 3))
    d.qpos[:5] = Q[0]; d.qpos[5] = GR[0]; i = 0
    T = t[0]; k = 0; bias = np.radians(p['bias']); mujoco.mj_forward(m, d); qv0 = np.zeros(5); arm = m.dof_armature[:5]
    while True:
        while k < len(out_t) and out_t[k] <= T+h/2:
            mujoco.mj_kinematics(m, d); P[k] = d.xpos[ids]; M[k] = d.xmat[ids].reshape(-1, 3, 3); k += 1
        if k >= len(out_t): break
        q, v, g, w = Q[i], QV[i], GR[i], GV[i]; i += 1
        d.qpos[:5] = q; d.qvel[:5] = v                                     # the recorded motion moves the arm ...
        d.qfrc_applied[:5] = arm*(v-qv0)/h; qv0 = v
        e = p['kp']*(g-bias-d.qpos[5])+p['kd']*(w-d.qvel[5])               # ... and is the target of the jaw servo (limited torque)
        d.qfrc_applied[5] = np.clip(e, -p['fmax'], 3.)
        mujoco.mj_step(m, d); T += h
    return names, P, M

# ---------------------------------------------------------------- shapes for the pictures (measured in the frames of the bodies, mm)
CR, CB, CK, CD = (22, 16, 172), (128, 52, 10), (24, 26, 26), (62, 62, 58)       # BGR red, blue, black, dark grey
def circ(cx, cy, r, n=14): return [(cx+r*np.cos(a), cy+r*np.sin(a)) for a in np.linspace(0, 2*np.pi, n, False)]
def box(x0, x1, y0, y1): return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
# body, in-plane axes, extrusion range on the third axis, convex polygon, colour
SHAPES = [
 (4, (0, 1), (-9, 11), [(17, -7), (36.5, -8), (37.5, -45), (18, -95)], CR),
 (4, (0, 1), (-11, 8), [(10, -7), (19, -6), (19, -93), (14.5, -106), (11.5, -105.5), (9.7, -98), (11, -40)], CB),
 (4, (0, 1), (-12, 14), [(-10, -6), (19, -5), (19, -34), (11, -40), (-3, -37)], CB),
 (4, (0, 1), (-13, 12), [(-33, -8), (-31, -13), (8, -14), (8, -7)], CB),
 (4, (0, 1), (-8, 16), [(-14, -12), (12, -12), (12, -39), (-12, -39)], CK),
 (4, (0, 1), (-2, 18), [(-34, -14), (-12, -14), (-12, -38), (-31, -34)], CD),
 (5, (0, 1), (-6, 20), [(-9, 0), (-6, 7), (0, 9), (6, 7), (10, 1), (10.5, -12), (8, -42), (-7, -50), (-9.5, -22)], CR),
 (5, (0, 1), (-10, 15), [(-7, -45), (8, -40), (6, -58), (-4.5, -82), (-7, -80), (-8, -62)], CR),
 (5, (0, 1), (-9.5, 15.3), [(-9.5, -64), (-7, -62), (-4.5, -82.5), (-7.5, -83), (-11, -78)], CB),
 (3, (2, 1), (-30, 12), circ(0, 0, 13.5), CR),
 (3, (2, 1), (-28, 10), [(-16.5, -63), (-16.5, -26), (-7, -12), (8, -12), (16, -28), (17.5, -63)], CR),
 (3, (2, 1), (-30.5, -27), [(-13.5, -60), (-13.5, -28), (-10, -26), (8, -26), (11.5, -30), (11.5, -57), (6, -61.5), (-7, -61.5)], CK),
 (3, (2, 1), (-14, 16), [(14, -62), (20, -60), (25, -48), (22, -32), (14, -22)], CB),
 (3, (2, 1), (-6, 22), [(8, -22), (15, -23), (24, -10), (23, 0), (10, 8)], CD),
 (3, (2, 1), (4, 24), [(20, -20), (27, -10), (26, 2), (18, 2)], CB),
 (2, (2, 1), (-24, 22), [(0, -12), (100, -12), (100, 6), (0, 6)], CR),
 (2, (2, 1), (-24, 22), [(0, 6), (100, 6), (100, 10.5), (0, 10.5)], CB),
 (2, (2, 1), (-28, 26), [(97, -14), (99, -16), (106, -16), (106, 17.5), (99, 17.5), (97, 15)], CB),
 (2, (2, 1), (-28, -10), [(106, -16), (124, -15), (138, -9), (138, 18), (106, 17.5)], CR),
 (2, (2, 1), (-9, 22), [(106, -14), (146, -10), (146, 16), (106, 16)], CD),
 (2, (2, 1), (-22, 22), [(-16, -14), (12, -14), (12, 14), (-16, 14)], CK),
 (1, (1, 2), (-22, 22), [(-14, -12), (118, 14), (118, 42), (-14, 16)], CR),
 (1, (1, 2), (-25, 25), circ(0, 0, 17), CK),
 (0, (0, 1), (-20, 24), [(-26, 30), (26, 30), (24, 116), (-24, 116)], CB)]
CABLE = np.array([(8, -20), (16, -17), (25, -19), (37, -25), (45, -37), (46, -46), (41, -55), (27, -61), (18, -67), (12, -76), (11, -84)], float)
SCREWS = [(-6, -5), (4, -6), (4, 4.5), (-5, 4.5)]
def prism(ax, ext, poly):
    i, j = ax; k = 3-i-j; q = np.array(poly, float); V = np.zeros((2, len(q), 3))
    for s in (0, 1): V[s, :, i] = q[:, 0]; V[s, :, j] = q[:, 1]; V[s, :, k] = ext[s]
    V /= 1000; n = len(q); return [V[0], V[1]]+[np.stack([V[0, a], V[0, (a+1) % n], V[1, (a+1) % n], V[1, a]]) for a in range(n)]
PRISMS = [(b, prism(a, e, q), np.array(c, float)) for b, a, e, q, c in SHAPES]
def cube_faces(s):
    out = []
    for a in range(3):
        for g in (-1, 1):
            i, j = (a+1) % 3, (a+2) % 3; v = np.zeros((4, 3)); v[:, a] = g; v[:, i] = [-1, 1, 1, -1]; v[:, j] = [-1, -1, 1, 1]; out.append(v*s/2)
    return out
FRED, FBLACK = cube_faces(RED), cube_faces(BLACK)
LIGHT = np.array([-.35, .1, .93]); LIGHT = LIGHT/np.linalg.norm(LIGHT)

def cross(a, b): return np.array([a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]])
def draw(cam, faces, ids, zb, ib, col=None, cols=None):
    """z-buffer for planar convex faces; 1/z is affine in the pixel. ids: integer label per face"""
    h, w = zb.shape
    for n, F in enumerate(faces):
        Y = cam.cam(F)
        if Y[:, 2].min() < .02: continue
        u = cam.f*Y[:, :2]/Y[:, 2:]+cam.c; N = cross(Y[1]-Y[0], Y[2]-Y[0]); dd = N@Y[0]
        if abs(dd) < 1e-12: continue
        x0, y0 = np.maximum(np.floor(u.min(0)).astype(int), 0); x1, y1 = np.minimum(np.ceil(u.max(0)).astype(int)+1, [w, h])
        if x1 <= x0 or y1 <= y0: continue
        m = np.zeros((y1-y0, x1-x0), np.uint8); cv2.fillConvexPoly(m, np.round((u-[x0, y0])*16).astype(np.int32), 1, shift=4)
        gx = (np.arange(x0, x1)-cam.c[0])/cam.f; gy = (np.arange(y0, y1)-cam.c[1])/cam.f
        iz = (N[0]*gx[None]+N[1]*gy[:, None]+N[2])/dd; z = zb[y0:y1, x0:x1]; k = (m > 0) & (iz > z)
        z[k] = iz[k]; ib[y0:y1, x0:x1][k] = ids[n]
        if col is not None: col[y0:y1, x0:x1][k] = cols[n]
def world(F, p, M): return [f@M.T+p for f in F]
def robot_faces(P, M, only=None):
    out = [];
    for b, F, c in PRISMS:
        if only is None or b in only: out.append((world(F, P[b], M[b]), c))
    return out
def red_mask(cam, names, P, M):
    zb = np.zeros((cam.h, cam.w)); ib = np.zeros((cam.h, cam.w), np.uint8); r = names.index('red'); C = world(FRED, P[r], M[r])
    if cam.cam(np.concatenate(C))[:, 2].min() < .02: return ib == 1
    draw(cam, C, [1]*6, zb, ib); u = cam.proj(np.concatenate(C)); lo, hi = u.min(0)-1, u.max(0)+1
    parts = [world(PRISMS[i][1], P[b], M[b]) for i, b in FRONT]
    if 'black' in names: b = names.index('black'); parts.append(world(FBLACK, P[b], M[b]))
    for F in parts:                                             # only what can cover the cube
        A = np.concatenate(F[:2]); Y = cam.cam(A)
        if Y[:, 2].min() < .02: continue
        v = cam.f*Y[:, :2]/Y[:, 2:]+cam.c
        if (v.max(0) < lo).any() or (v.min(0) > hi).any(): continue
        ce = A.mean(0); G = []
        for f in F:
            N = cross(f[1]-f[0], f[2]-f[0]); q = f[0]
            if (N@(q-ce))*(N@(cam.C-q)) > 0: G.append(f)
        draw(cam, G, [3]*len(G), zb, ib)
    return ib == 1
FRONT = [(i, b) for i, (b, F, c) in enumerate(PRISMS) if b >= 3]

def load(d):
    rob = dict(np.load(os.path.join(d, 'robot.npz'))); img = cv2.imread(os.path.join(d, 'first.png')); mask = cv2.imread(os.path.join(d, 'mask_cube.png'), 0) > 127
    cam = real_cam(); return rob, img, mask, fit_cube(mask, RED, cam), find_black(img, cam)

if __name__ == '__main__':
    IN, OUT = sys.argv[1:3]; os.makedirs(OUT, exist_ok=True); rob, img, mask, red, black = load(IN)
    render = '--render' in sys.argv; sub = 5 if render else 1
    names, P, M = simulate(rob, red, black, P0, sub); cam = real_cam()
    np.savez_compressed(os.path.join(OUT, 'masks.npz'), cube=np.stack([red_mask(cam, names, P[k], M[k]) for k in range(0, len(P), sub)]))
    if render:
        import render as RR; RR.videos(OUT, img, mask, names, P, M, sub, red, black)
