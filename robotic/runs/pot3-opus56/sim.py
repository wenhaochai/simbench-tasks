"""Pot / stove / sink simulator.  python sim.py IN OUT [--render]
Units: 1 = 0.1 m (as robot.npz), kg, s.  Physics: MuJoCo rigid bodies; the pot is a free body
touched only by contacts.  See NOTES.md."""
import os
for _k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS'): os.environ.setdefault(_k, '1')
import sys, numpy as np, cv2, mujoco
from scipy.optimize import minimize

# ---------------------------------------------------------------- fitted constants
CAM = np.array([1.937, .326, -.214, -3.932, .540, 10.063, 382.1])     # rounded; full precision in camera.txt
_f = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'camera.txt')
if os.path.exists(_f): CAM = np.loadtxt(_f)
P = dict(
    lag=0.1,   # camera is this many frames behind the robot log
    Rt=0.599, Rb=0.528, H=0.584, bev=0.13, wall=0.0334,   # pot: radii, height, bevel, wall
    hl=0.1239, hw=0.14, hz=0.42, hh=0.11,   # handles: length, half width, height above the bottom, thickness
    mass=0.25,   # kg
    ztab=0.389, zstove=0.4896, zsink=-0.2256,   # heights of counter, hob and sink floor
    fx=-0.3691, fy=0.7812, tip=0.5849, tipr=0.0648, padw=0.196, padt=0.0901, rub=0.038,   # finger centre relative to the logged point; tip, rounding, widths, rubber thickness
    force=322.4032, squeeze=0.0229,   # finger drive: force limit (0.1 N), over-closing
    mu_f=0.9818, mu_p=0.2782, mu_tors=0.037, mu_t=0.3243, mu_g=0.1143, mu_s=0.2784,   # friction: finger rubber / finger plastic / torsional / counter / hob / sink
)
STOVE = (.37, 2.41, 2.17, 4.95)
SINK = (3.65, 6.05, 2.40, 4.50)
SINK_R = .40
COUNTER = (-.6, 6.35, 1.75, 5.5)
TILT = np.deg2rad(20)
ZT = np.array([0, np.sin(TILT), -np.cos(TILT)])           # tool direction (roll 180, pitch -20, yaw 90)

# ---------------------------------------------------------------- camera
def cam_from(c): return cv2.Rodrigues(np.asarray(c[:3], float))[0], np.asarray(c[3:6], float), float(c[6])
def proj(X, cam, s=1, c0=112):
    R, t, f = cam; Y = X @ R.T + t; z = Y[..., 2]
    return np.stack([((f * Y[..., 0] / z + c0) + .5) * s - .5, ((f * Y[..., 1] / z + c0) + .5) * s - .5, z], -1)

def raster(tris, cam, n=224, s=1, zbuf=None, ids=None, base=0):
    """z-buffer of triangles (m,3,3); returns depth and triangle id per pixel."""
    N = n * s
    zb = np.full((N, N), np.inf) if zbuf is None else zbuf
    idb = np.full((N, N), -1, int) if ids is None else ids
    q = proj(tris, cam, s, n/2)
    ok = (q[..., 2] > .2).all(1)
    e = (q[:, 1, 0]-q[:, 0, 0])*(q[:, 2, 1]-q[:, 0, 1])-(q[:, 1, 1]-q[:, 0, 1])*(q[:, 2, 0]-q[:, 0, 0])
    lo = np.ceil(q[..., :2].min(1)).clip(0).astype(int); hi = np.floor(q[..., :2].max(1)).clip(None, N-1).astype(int)
    for i in np.nonzero(ok & (abs(e) > 1e-9) & (hi >= lo).all(1))[0]:
        x0, y0 = lo[i]; x1, y1 = hi[i]
        (ax, ay, az), (bx, by, bz), (cx, cy, cz) = q[i]
        X = np.arange(x0, x1+1)[None]; Y = np.arange(y0, y1+1)[:, None]
        w1 = ((X-ax)*(cy-ay)-(Y-ay)*(cx-ax))/e[i]; w2 = ((bx-ax)*(Y-ay)-(by-ay)*(X-ax))/e[i]; w0 = 1-w1-w2
        m = (w0 >= -1e-9) & (w1 >= -1e-9) & (w2 >= -1e-9)
        if not m.any(): continue
        z = 1/(w0/az+w1/bz+w2/cz)
        sub = zb[y0:y1+1, x0:x1+1]; m &= z < sub
        sub[m] = z[m]; idb[y0:y1+1, x0:x1+1][m] = i+base
    return zb, idb

# ---------------------------------------------------------------- geometry (visual)
def quads(a, b):   # strip between two closed rings
    a2, b2 = np.roll(a, -1, 0), np.roll(b, -1, 0)
    return np.concatenate([np.stack([a, a2, b2], 1), np.stack([a, b2, b], 1)])
def box_tris(lo, hi):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    c = np.array([[(lo, hi)[(i >> k) & 1][k] for k in range(3)] for i in range(8)])
    F = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    return np.concatenate([[c[[a, b, d]], c[[a, d, e]]] for a, b, d, e in F])
def ring(r, z, n=40):
    a = np.arange(n)*2*np.pi/n
    return np.stack([r*np.cos(a), r*np.sin(a), np.full(n, float(z))], 1)
def fan(r): return np.stack([np.repeat(r.mean(0)[None], len(r), 0), r, np.roll(r, -1, 0)], 1)
BLUE, TAN = 0, 1
def pot_mesh():
    p = P; T = []; L = []
    def add(t, l): T.append(t); L.append(np.full(len(t), l))
    b0, b1 = p['H']-.20, p['H']-.025
    r0, r1, r2, r3 = ring(p['Rb'], 0), ring(p['Rt'], p['bev']), ring(p['Rt'], p['H']), ring(p['Rt']-p['wall'], p['H'])
    add(fan(r0), BLUE); add(quads(r0, r1), BLUE); add(quads(r1, r2), BLUE); add(quads(r2, r3), BLUE)
    add(quads(r3, ring(p['Rt']-p['wall'], .1)), BLUE); add(quads(ring(p['Rt']-p['wall'], .1), ring(p['Rb']-.04, .03)), BLUE)
    add(fan(ring(p['Rb']-.04, .03)), BLUE)
    add(quads(ring(p['Rt']+.004, b0), ring(p['Rt']+.004, b1)), TAN)
    for s in (1, -1):
        x = sorted([s*(p['Rt']-.05), s*(p['Rt']+p['hl'])])
        add(box_tris((x[0], -p['hw'], p['hz']), (x[1], p['hw'], p['hz']+p['hh'])), TAN)
    return np.concatenate(T), np.concatenate(L)

# ---------------------------------------------------------------- physics
def build(pot_xy, yaw):
    p = P; g = []
    def box(lo, hi, mu, name=''):
        c = [(a+b)/2 for a, b in zip(lo, hi)]; h = [(b-a)/2 for a, b in zip(lo, hi)]
        g.append(f'<geom type="box" pos="{c[0]} {c[1]} {c[2]}" size="{h[0]} {h[1]} {h[2]}" friction="{mu} .01 .001"/>')
    x0, x1, y0, y1 = SINK; X0, X1, Y0, Y1 = COUNTER; zt, zs = p['ztab'], p['zsink']; lo = zs-.5; R = SINK_R
    box((X0-2, Y0, lo), (x0, Y1, zt), p['mu_t']); box((x1, Y0, lo), (X1+2, Y1, zt), p['mu_t'])
    box((x0, Y0, lo), (x1, y0, zt), p['mu_t']); box((x0, y1, lo), (x1, Y1, zt), p['mu_t'])
    box((x0-.1, y0-.1, zs-.4), (x1+.1, y1+.1, zs), p['mu_s'])
    for sx, cx in ((-1, x0+R), (1, x1-R)):                  # rounded sink corners
        for sy, cy in ((-1, y0+R), (1, y1-R)):
            for a in np.deg2rad([22.5, 45, 67.5]):
                n = np.array([sx*np.cos(a), sy*np.sin(a)]); q = np.array([cx, cy])+n*(R+.1)
                g.append(f'<geom type="box" pos="{q[0]} {q[1]} {(zt+lo)/2}" size=".1 .1 {(zt-lo)/2}" euler="0 0 {np.arctan2(n[1], n[0])}" friction="{p["mu_s"]} .01 .001"/>')
    box((STOVE[0], STOVE[2], zt-.1), (STOVE[1], STOVE[3], p['zstove']), p['mu_g'])
    box((X0-2, Y1, lo), (X1+2, Y1+.5, 6), p['mu_t'])        # back wall
    N = 28; w = []; rm = p['Rt']-p['wall']/2; hw = np.pi/N*p['Rt']*1.02
    for i in range(N):
        a = 2*np.pi*i/N
        w.append(f'<geom class="pot" type="box" pos="{rm*np.cos(a)} {rm*np.sin(a)} {(p["bev"]+p["H"])/2}" size="{p["wall"]/2} {hw} {(p["H"]-p["bev"])/2}" euler="0 0 {a}" mass="{p["mass"]*.65/N}"/>')
    w.append(f'<geom class="pot" type="cylinder" pos="0 0 .03" size="{p["Rb"]} .03" mass="{p["mass"]*.3}"/>')
    w.append(f'<geom class="pot" type="cylinder" pos="0 0 .1" size="{(p["Rb"]+p["Rt"])/2} .035" mass="{p["mass"]*.01}"/>')
    for s in (1, -1):
        w.append(f'<geom class="pot" type="box" pos="{s*(p["Rt"]+p["hl"]/2-.01)} 0 {p["hz"]+p["hh"]/2}" size="{p["hl"]/2+.01} {p["hw"]} {p["hh"]/2}" mass="{p["mass"]*.02}"/>')
    z0 = p['ztab']
    if STOVE[0]-.3 < pot_xy[0] < STOVE[1]+.25 and pot_xy[1] < STOVE[3]+.3: z0 = p['zstove']
    fg = ''
    for nm, s in (('L', -1), ('R', 1)):
        fg += f'''<body name="{nm}"><joint name="{nm}" type="slide" axis="{s} 0 0" range="-.05 .5" damping="20" armature=".5"/>
          <geom class="pad" type="box" pos="{s*p["rub"]/2} 0 {-(p["tip"]-p["tipr"])+.3}" size="{p["rub"]/2} {p["padw"]/2} .3" mass=".03"/>
          <geom class="tip" type="box" pos="{s*(p["rub"]+p["padt"])/2} 0 {-(p["tip"]-p["tipr"])+.3}" size="{(p["padt"]-p["rub"])/2} {p["padw"]/2-.004} .3" mass=".03"/>
          <geom class="tip" type="ellipsoid" pos="{s*p["padt"]/2} 0 {-(p["tip"]-p["tipr"])}" size="{p["padt"]/2} {p["padw"]/2} {p["tipr"]}" mass=".01"/></body>'''
    xml = f'''<mujoco><compiler angle="radian"/><option timestep=".001" gravity="0 0 -98.1" cone="elliptic" impratio="10" integrator="implicitfast" iterations="50"/>
    <size memory="50M"/>
    <default><geom condim="4" solref=".004 1" solimp=".9 .98 .01"/>
      <default class="pot"><geom contype="1" conaffinity="1" friction=".1 .01 .001"/></default>
      <default class="pad"><geom contype="2" conaffinity="1" condim="6" friction="{p["mu_f"]} {p["mu_tors"]} .005" priority="1"/></default>
      <default class="tip"><geom contype="2" conaffinity="1" friction="{p["mu_p"]} .01 .001" priority="1"/></default></default>
    <worldbody>{"".join(g)}
      <body name="pot" pos="{pot_xy[0]} {pot_xy[1]} {z0+.002}" euler="0 0 {yaw}"><freejoint name="pot"/>{"".join(w)}</body>
      <body name="base"><joint name="bx" type="slide" axis="1 0 0" armature="1000"/><joint name="by" type="slide" axis="0 1 0" armature="1000"/><joint name="bz" type="slide" axis="0 0 1" armature="1000"/>
        <geom type="sphere" size=".01" mass="1" contype="0" conaffinity="0"/>
        <body name="tool" euler="{TILT} 0 0">{fg}</body></body>
    </worldbody>
    <equality><joint joint1="L" joint2="R" solref=".004 1"/></equality>
    <actuator><position joint="L" kp="20000" kv="200" forcerange="-{p["force"]} {p["force"]}"/><position joint="R" kp="20000" kv="200" forcerange="-{p["force"]} {p["force"]}"/></actuator>
    </mujoco>'''
    return mujoco.MjModel.from_xml_string(xml)

def simulate(t, state, pot_xy, yaw):
    """one forward run; returns per-frame pot pose, finger opening and logged point (at camera time)."""
    m = build(pot_xy, yaw); d = mujoco.MjData(m); dt = m.opt.timestep
    bx = m.jnt_qposadr[m.joint('bx').id]; bv = m.jnt_dofadr[m.joint('bx').id]
    jl, jr = m.joint('L').qposadr[0], m.joint('R').qposadr[0]
    off = np.array([P['fx'], P['fy'], 0.])
    t = np.asarray(t, float); per = np.median(np.diff(t)) if len(t) > 1 else .2
    path = lambda T: np.array([np.interp(T, t, state[:, k]) for k in range(3)])
    opening = lambda T: float(np.interp(T, t, state[:, 6]))*.1
    cam_t = t-P['lag']*per
    d.qpos[jl] = d.qpos[jr] = opening(t[0])/2
    pid = m.body('pot').id; out = []; k = 0
    T = t[0]-.3                                            # settle
    while k < len(t):
        a, b = path(T), path(T+dt)
        d.qpos[bx:bx+3] = a+off; d.qvel[bv:bv+3] = (b-a)/dt  # robot follows its log
        d.ctrl[:] = opening(T)/2-P['squeeze']
        while k < len(t) and T >= cam_t[k]-1e-9:
            mujoco.mj_kinematics(m, d)
            out.append((d.xpos[pid].copy(), d.xmat[pid].reshape(3, 3).copy(), d.qpos[jl], d.qpos[jr], a)); k += 1
        mujoco.mj_step(m, d); T += dt
    return out

# ---------------------------------------------------------------- picture geometry of the robot
def tool_frame(): return np.stack([[1, 0, 0], -np.cross(ZT, [1., 0, 0]), -ZT], 1)   # columns: x, depth, up
def finger_tris(l, r):
    p = P; T = []
    for s, q in ((-1, l), (1, r)):
        a, b = sorted([s*q, s*(q+p['padt'])])
        T.append(box_tris((a, -p['padw']/2, -p['tip']), (b, p['padw']/2, .15)))
    return np.concatenate(T)
def to_world(tris, pt): return tris @ tool_frame().T+pt+np.array([P['fx'], P['fy'], 0])

POT_T, POT_L = pot_mesh()
def in_sink(x, y, grow=0.):
    x0, x1, y0, y1 = SINK; R = SINK_R
    dx = np.maximum(np.maximum(x0+R-x, x-x1+R), 0); dy = np.maximum(np.maximum(y0+R-y, y-y1+R), 0)
    return np.hypot(dx, dy) <= R+grow
def rays(cam, n=224, s=1):
    R, t, f = cam; u = (np.arange(n*s)+.5)/s-.5; U, V = np.meshgrid((u-112)/f, (u-112)/f)
    D = np.stack([U, V, np.ones_like(U)], -1) @ R; return -R.T @ t, D       # depth z = ray parameter
def counter_depth(cam, n=224, s=1):
    e, D = rays(cam, n, s); k = (P['ztab']-e[2])/D[..., 2]; X = e+D*k[..., None]
    ok = (k > 0) & (X[..., 1] > COUNTER[2]) & (X[..., 1] < COUNTER[3]) & ~in_sink(X[..., 0], X[..., 1])
    kf = (COUNTER[2]-e[1])/np.where(abs(D[..., 1]) < 1e-9, 1e-9, D[..., 1]); F = (e+D*kf[..., None])[..., 2]    # cabinet front
    return np.where(ok, k, np.where((kf > 0) & (F <= P['ztab']), kf, np.inf))

CAMT = cam_from(CAM); CD2 = counter_depth(CAMT, s=2)
from look import hand_tris
def visible(pose, robot=True):
    x, R, l, r, pt = pose
    z, _ = raster(POT_T @ R.T+x, CAMT, s=2)
    occ = CD2.copy()
    if robot:
        raster(to_world(finger_tris(l, r), pt), CAMT, s=2, zbuf=occ)
        raster(hand_tris(pt), CAMT, s=2, zbuf=occ)
    v = np.isfinite(z) & (z < occ+.01)
    return v.reshape(224, 2, 224, 2).sum((1, 3)) >= 2

# ---------------------------------------------------------------- start pose from the first frame
def pot_pose(xy, yaw):
    on = STOVE[0]-.3 < xy[0] < STOVE[1]+.25 and xy[1] < STOVE[3]+.3
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([xy[0], xy[1], P['zstove'] if on else P['ztab']]), np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])
def fit_start(img, mask):
    m = mask > 127; f = cv2.GaussianBlur(img.astype(np.float32), (0, 0), .6)
    tan = np.clip((f[..., 2]-f[..., 0]+10)/40, 0, 1)       # wood is red > blue, the pot blue > red
    ys, xs = np.nonzero(m); e, D = rays(CAMT)
    def back(u, v, z): q = D[int(np.clip(v, 0, 223)), int(np.clip(u, 0, 223))]; return e+q*(z-e[2])/q[2]
    c = back(xs.mean(), (ys.min()+ys.max())/2, P['zstove']+.3)[:2]
    def cost(x):
        X, R = pot_pose(x[:2], x[2]); z, i = raster(POT_T @ R.T+X, CAMT)
        a = i >= 0; lab = (POT_L[np.maximum(i, 0)] == TAN) & a
        both = a & m
        return (a ^ m).sum()+1.0*np.abs(lab[both]-tan[both]).sum()
    best = min(((cost((*c, y)), y) for y in [0]), key=lambda q: q[0])
    r = minimize(lambda q: cost((*q, 0.)), c, method='Nelder-Mead', options=dict(initial_simplex=c+np.array([[0, 0], [.2, 0], [0, .2]]), maxiter=40))
    ysc = [(cost((*r.x, y)), y) for y in np.arange(0, np.pi, np.pi/24)]
    res = []
    for _, y in sorted(ysc)[:3]:
        x0 = np.r_[r.x, y]
        res.append(minimize(cost, x0, method='Nelder-Mead', options=dict(initial_simplex=x0+np.array([[0, 0, 0], [.06, 0, 0], [0, .06, 0], [0, 0, .15]]), maxiter=70)))
    b = min(res, key=lambda q: q.fun); return b.x[:2], float(b.x[2]), b.fun

def load(d):
    r = np.load(os.path.join(d, 'robot.npz'))
    return cv2.imread(os.path.join(d, 'first.png')), cv2.imread(os.path.join(d, 'mask_pot.png'), 0), r['t'], r['state'].astype(float)

if __name__ == '__main__':
    IN, OUT = sys.argv[1:3]; os.makedirs(OUT, exist_ok=True)
    img, mask, t, state = load(IN)
    xy, yaw, _ = fit_start(img, mask)
    run = simulate(t, state, xy, yaw)
    np.savez_compressed(os.path.join(OUT, 'masks.npz'), pot=np.array([visible(q) for q in run]))
    if '--render' in sys.argv[3:]:
        import render
        render.main(img, mask, t, state, run, OUT)
