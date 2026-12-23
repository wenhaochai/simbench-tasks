#!/usr/bin/env python
"""Toy-kitchen simulator: python sim.py IN OUT [--render].  MuJoCo physics, own numpy renderer.

Units inside this file are "robot units" (about 0.1 m); MuJoCo gets metres (x S).
The robot bodies follow robot.npz; the pot is a free body moved only by gravity and contact.
"""
import sys, os, json
os.environ.setdefault('OMP_NUM_THREADS', '1')
import numpy as np, cv2, mujoco
from scipy.optimize import minimize

cv2.setNumThreads(1)
HERE = os.path.dirname(os.path.abspath(__file__))
S = 0.1  # metres per unit

DEFAULT = dict(
    zc=0.70,                       # counter height
    tdx=0.0, tdy=0.0, tdz=0.0,     # finger position relative to the recorded point
    tau=0.0,                       # time shift of the robot record, s
    R=0.60, H=0.65, wall=0.08, hl=0.20, hw=0.28, ht=0.10,  # pot
    tip=-0.20, plen=0.45, pwid=0.20, pth=0.10, gapk=0.10, gap0=0.0,  # finger pads
    mass=0.15, mu=1.0, mus=0.5, grip=20.0, kp=2000.0, tors=0.005,
    sx0=4.33, sx1=6.60, sy0=1.20, sy1=3.05, sd=0.85,  # sink
    camx=0.0, camy=0.0, camz=0.0, crx=0.0, cry=0.0, crz=0.0, cf=1.0,  # camera correction
)

def load_params():
    p = dict(DEFAULT)
    f = os.path.join(HERE, 'params.json')
    if os.path.exists(f):
        p.update(json.load(open(f)))
    return p

# ---------------------------------------------------------------- camera and rasteriser
class Camera:
    def __init__(s, R, t, fx, fy, w=224, h=224, cx=112, cy=112):
        s.R, s.t, s.fx, s.fy, s.w, s.h, s.cx, s.cy = R, t, fx, fy, w, h, cx, cy
    def project(s, X):
        Xc = X @ s.R.T + s.t
        z = Xc[..., 2]
        return np.stack([s.fx * Xc[..., 0] / z + s.cx, s.fy * Xc[..., 1] / z + s.cy], -1), z
    def scaled(s, k):
        return Camera(s.R, s.t, s.fx * k, s.fy * k, s.w * k, s.h * k, (s.cx + .5) * k - .5, (s.cy + .5) * k - .5)

def main_camera(P):
    c = json.load(open(os.path.join(HERE, 'camera.json')))
    R = cv2.Rodrigues(np.array([P['crx'], P['cry'], P['crz']]))[0] @ cv2.Rodrigues(np.array(c['rvec']))[0]
    C0 = -cv2.Rodrigues(np.array(c['rvec']))[0].T @ np.array(c['tvec'])
    C = C0 + np.array([P['camx'], P['camy'], P['camz']])
    return Camera(R, -R @ C, c['fx'] * P['cf'], c['fy'] * P['cf'])

def raster(cam, tris, depth, color=None, cols=None):
    """z-buffer triangles (n,3,3) into depth (h,w) in place; returns mask of pixels written."""
    h, w = depth.shape
    written = np.zeros(h * w, bool)
    if not len(tris):
        return written.reshape(h, w)
    uv, z = cam.project(tris)
    ok = (z > 0.3).all(1)
    idx = np.nonzero(ok)[0]
    uv, z = uv[idx], z[idx]
    lo = np.maximum(np.ceil(uv.min(1)), 0).astype(int)
    hi = np.minimum(np.floor(uv.max(1)), [w - 1, h - 1]).astype(int)
    size = np.maximum(hi - lo + 1, 0)
    a, b, c = uv[:, 0], uv[:, 1], uv[:, 2]
    area = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    n = size[:, 0] * size[:, 1]
    n[np.abs(area) < 1e-9] = 0
    total = int(n.sum())
    if not total:
        return written.reshape(h, w)
    t = np.repeat(np.arange(len(n)), n)
    k = np.arange(total) - np.repeat(np.cumsum(n) - n, n)
    px = lo[t, 0] + k % size[t, 0]
    py = lo[t, 1] + k // size[t, 0]
    ax, ay = a[t, 0] - px, a[t, 1] - py
    bx, by = b[t, 0] - px, b[t, 1] - py
    cx, cy = c[t, 0] - px, c[t, 1] - py
    w0 = (bx * cy - by * cx) / area[t]
    w1 = (cx * ay - cy * ax) / area[t]
    w2 = 1 - w0 - w1
    inside = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6)
    t, px, py, w0, w1, w2 = t[inside], px[inside], py[inside], w0[inside], w1[inside], w2[inside]
    d = 1.0 / (w0 / z[t, 0] + w1 / z[t, 1] + w2 / z[t, 2])
    lin = py * w + px
    flat = depth.reshape(-1)
    np.minimum.at(flat, lin, d)
    win = d <= flat[lin]
    written[lin[win]] = True
    if color is not None:
        color.reshape(-1, 3)[lin[win]] = cols[idx[t[win]]]
    return written.reshape(h, w)

# ---------------------------------------------------------------- meshes
def box(c, half, R=None):
    v = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float) * half
    if R is not None:
        v = v @ R.T
    v = v + c
    q = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    return np.array([v[[i, j, k]] for f in q for i, j, k in ((f[0], f[1], f[2]), (f[0], f[2], f[3]))])

def quad(a, b, c, d):
    return np.array([[a, b, c], [a, c, d]], float)

def tube(p0, p1, r0, r1, n=14, caps=True):
    p0, p1 = np.array(p0, float), np.array(p1, float)
    a = p1 - p0
    a /= np.linalg.norm(a)
    e = np.cross(a, [1, 0, 0] if abs(a[0]) < .9 else [0, 1, 0])
    e /= np.linalg.norm(e)
    f = np.cross(a, e)
    th = np.linspace(0, 2 * np.pi, n + 1)
    ring = np.outer(np.cos(th), e) + np.outer(np.sin(th), f)
    A, B = p0 + r0 * ring, p1 + r1 * ring
    out = []
    for i in range(n):
        out += [[A[i], A[i + 1], B[i + 1]], [A[i], B[i + 1], B[i]]]
        if caps:
            out += [[p0, A[i + 1], A[i]], [p1, B[i], B[i + 1]]]
    return np.array(out)

BLUE, WOOD, INSIDE = (172, 156, 112), (140, 172, 200), (135, 122, 88)  # BGR

def pot_mesh(P):
    """pot in its own frame: origin at the centre of the bottom face. returns tris, colours"""
    R, H, w = P['R'], P['H'], P['wall']
    n = 24
    th = np.linspace(0, 2 * np.pi, n + 1)
    ring = np.stack([np.cos(th), np.sin(th), 0 * th], 1)
    T, C = [], []
    def band(r0, z0, r1, z1, col):
        for i in range(n):
            T.extend(quad(ring[i] * r0 + [0, 0, z0], ring[i + 1] * r0 + [0, 0, z0],
                          ring[i + 1] * r1 + [0, 0, z1], ring[i] * r1 + [0, 0, z1]))
            C.extend([col] * 2)
    band(R * .93, 0, R, .1 * H, BLUE)
    band(R, .1 * H, R, .68 * H, BLUE)
    band(R * 1.03, .68 * H, R * 1.03, .9 * H, WOOD)
    band(R, .9 * H, R, H, BLUE)
    band(R, H, R - w, H, BLUE)
    band(R - w, H, R - w, w, INSIDE)
    band(R - w, w, 0, w, INSIDE)
    band(0, 0, R * .93, 0, BLUE)
    for s in (-1, 1):
        b = box([s * (R + P['hl'] / 2), 0, .8 * H], [P['hl'] / 2, P['hw'] / 2, P['ht'] / 2])
        T.extend(b)
        C.extend([WOOD] * len(b))
    return np.array(T, float), np.array(C, np.uint8)

FAUCET = (5.53, 3.50)

def static_mesh(P):
    zc = P['zc']
    x0, x1, y0, y1, sd = P['sx0'], P['sx1'], P['sy0'], P['sy1'], P['sd']
    X0, X1, Y0, Y1 = 0.2, 7.05, 0.47, 4.22
    T, C = [], []
    def add(t, col):
        T.extend(t)
        C.extend([col] * len(t))
    def top(a, b, c, d, z, col):
        add(quad([a, c, z], [b, c, z], [b, d, z], [a, d, z]), col)
    counter = (175, 205, 235)
    for r in ((X0, x0, Y0, Y1), (x1, X1, Y0, Y1), (x0, x1, Y0, y0), (x0, x1, y1, Y1)):
        top(*r, zc, counter)
    top(0.96, 3.03, 1.2, 3.9, zc + .02, (42, 38, 36))
    for cy in (1.83, 3.36):
        add(tube([1.83, cy, zc + .02], [1.83, cy, zc + .03], .32, .32, 16), (40, 40, 150))
    steel = (90, 88, 86)
    f = zc - sd
    top(x0, x1, y0, y1, f, (105, 102, 100))
    add(quad([x0, y0, zc], [x1, y0, zc], [x1, y0, f], [x0, y0, f]), steel)
    add(quad([x0, y1, zc], [x1, y1, zc], [x1, y1, f], [x0, y1, f]), (70, 68, 66))
    add(quad([x0, y0, zc], [x0, y1, zc], [x0, y1, f], [x0, y0, f]), (80, 78, 76))
    add(quad([x1, y0, zc], [x1, y1, zc], [x1, y1, f], [x1, y0, f]), (80, 78, 76))
    # cabinet front, sides, back wall, post, faucet, floor
    add(quad([X0, Y0, zc], [X1, Y0, zc], [X1, Y0, zc - .35], [X0, Y0, zc - .35]), (170, 200, 225))
    add(quad([X0, Y0 + .05, zc - .35], [X1, Y0 + .05, zc - .35], [X1, Y0 + .05, -4.3], [X0, Y0 + .05, -4.3]), (240, 243, 243))
    for x in (X0, X1):
        add(quad([x, Y0, zc], [x, Y1, zc], [x, Y1, -4.6], [x, Y0, -4.6]), (130, 165, 195))
    add(quad([-3, 4.6, 7], [11, 4.6, 7], [11, 4.6, -5], [-3, 4.6, -5]), (64, 56, 46))
    add(box([0.4, 4.2, (zc + 5) / 2], [0.46, 0.3, (5 - zc) / 2]), (130, 160, 185))
    add(quad([-3, -3, -5], [11, -3, -5], [11, 4.6, -5], [-3, 4.6, -5]), (120, 125, 130))
    fx, fy = FAUCET
    metal = (110, 108, 106)
    add(tube([fx, fy, zc], [fx, fy, zc + 1.45], .22, .18), metal)
    add(tube([fx, fy, zc + 1.45], [fx, fy - .1, zc + 2.3], .12, .12), metal)
    add(tube([fx, fy - .1, zc + 2.3], [fx, fy - .75, zc + 2.2], .12, .12), metal)
    add(tube([fx, fy, zc + .85], [fx + .6, fy, zc + .95], .12, .1), metal)
    return np.array(T, float), np.array(C, np.uint8)

# ---------------------------------------------------------------- robot
def eul(a):
    """recorded orientation: roll, pitch, yaw in units of 100 degrees (roll of +-1.8 = pointing down)"""
    r, p, y = np.radians(np.asarray(a, float) * 100)
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return (np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]]) @ np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
            @ np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]]))

# hand frame: X = finger axis, Z = up along the tool
def hand_axes(rpy):
    M = eul(rpy)
    X, Z = M[:, 1], -M[:, 2]
    return np.stack([X, np.cross(Z, X), Z], 1)  # right handed

def robot_mesh(P, pos, R, half):
    """hand, fingers and arm at recorded pose; half = half gap of the pads"""
    T, C = [], []
    def add(t, col, local=True):
        t = t @ R.T + pos if local else t
        T.extend(t)
        C.extend([col] * len(t))
    white, metal, black = (238, 232, 225), (150, 155, 158), (40, 35, 32)
    tip, L = P['tip'], P['plen']
    for s in (-1, 1):
        x = s * (half + P['pth'] / 2)
        add(box([x, 0, tip + L / 2], [P['pth'] / 2, P['pwid'] / 2, L / 2]), black)
        add(tube([x, 0, tip + L], [s * .3, 0, .42], .08, .11, 6), black)
    # hand body, wrist and arm are placed where the camera calibration saw the hand (screw positions),
    # i.e. relative to the recorded point, not to the fitted finger offset
    base = pos - np.array([P['tdx'], P['tdy'], P['tdz']])
    a = np.radians(-7.4)
    Y = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    c = np.array([.11, -.055, 0])
    def hand(t, col):
        T.extend((t @ Y.T + c) @ R.T + base)
        C.extend([col] * len(t))
    body = np.array([[x, y, z] for z, hx in ((.28, .39), (.45, .54), (1.12, .50)) for x, y in
                     ((-hx, .02), (hx, .02), (hx, .55), (-hx, .55))], float)
    for k in (0, 4):
        for i in range(4):
            j = (i + 1) % 4
            hand(quad(body[k + i], body[k + j], body[k + 4 + j], body[k + 4 + i]), white)
    hand(quad(*body[:4]), white)
    hand(quad(*body[8:]), white)
    for x in (-.41, .41):
        for z in (.45, .78, .99):
            hand(box([x, .012, z], [.035, .012, .035]), black)
    hand(tube([0, .28, 1.12], [0, .28, 1.75], .42, .42, 16), metal)
    hand(tube([0, .28, 1.75], [0, .28, 2.5], .40, .40, 16), white)
    w = base + R @ [.11, .22, 2.6]
    e = w + [-1.3, -0.2, 0.9]
    add(tube(w, e, .40, .42), white, False)
    add(tube(e, [-0.8, 2.0, 3.0], .45, .5), white, False)
    return np.array(T, float), np.array(C, np.uint8)

# ---------------------------------------------------------------- physics
def build_model(P):
    s = S
    zc = P['zc']
    x0, x1, y0, y1, sd = P['sx0'], P['sx1'], P['sy0'], P['sy1'], P['sd']
    def v(a):
        return ' '.join(f'{q * s:.6f}' for q in a)
    def bx(a, b, c, d, lo, hi, mu=None):
        return (f'<geom type="box" pos="{v([(a+b)/2, (c+d)/2, (lo+hi)/2])}" size="{v([(b-a)/2, (d-c)/2, (hi-lo)/2])}" '
                f'friction="{mu or P["mus"]} {P["tors"]} 0.0001"/>')
    f = zc - sd
    g = [bx(0.2, x0, 0.47, 4.22, f - .3, zc), bx(x1, 7.05, 0.47, 4.22, f - .3, zc),
         bx(x0, x1, 0.47, y0, f - .3, zc), bx(x0, x1, y1, 4.22, f - .3, zc),
         bx(x0, x1, y0, y1, f - .3, f), bx(0.96, 3.03, 1.2, 3.9, zc - .1, zc + .02),
         bx(-3, 11, 4.6, 5.0, -5, 7), bx(-.06, .86, 3.9, 4.5, zc, 5), bx(-3, 11, -3, 4.6, -5.4, -5),
         f'<geom type="cylinder" pos="{v([FAUCET[0], FAUCET[1], zc+.75])}" size="{v([.2, .75])}"/>']
    R, H, w, n = P['R'], P['H'], P['wall'], 20
    seg = R * np.tan(np.pi / n)
    pg = []
    contact = f'friction="{P["mu"]} {P["tors"]} 0.0001" condim="4" priority="1"'
    for i in range(n):
        a = 2 * np.pi * i / n
        c, sn = np.cos(a), np.sin(a)
        pg.append(f'<geom class="pot" type="box" pos="{v([(R-w/2)*c, (R-w/2)*sn, (H+w)/2])}" '
                  f'size="{v([w/2, seg, (H-w)/2])}" euler="0 0 {a}"/>')
    pg.append(f'<geom class="pot" type="cylinder" pos="{v([0, 0, w/2])}" size="{v([R*.97, w/2])}"/>')
    for sg in (-1, 1):
        pg.append(f'<geom class="pot" type="box" pos="{v([sg*(R+P["hl"]/2), 0, .8*H])}" '
                  f'size="{v([P["hl"]/2, P["hw"]/2, P["ht"]/2])}"/>')
    share = P['mass'] / len(pg)
    fg = []
    L, th, wd, tip = P['plen'], P['pth'], P['pwid'], P['tip']
    for name, sg in (('fl', -1), ('fr', 1)):
        fg.append(f'''<body name="{name}" pos="0 0 0" gravcomp="1"><joint name="{name}" type="slide" axis="{sg} 0 0"
          damping="20" armature="0.05" limited="true" range="0 {0.6*s}"/>
          <geom type="box" pos="{v([sg*th/2, 0, tip+L/2])}" size="{v([th/2, wd/2, L/2])}" mass="0.05" {contact}/></body>''')
    xml = f'''<mujoco><option timestep="0.002" integrator="implicitfast" cone="elliptic" impratio="10"/>
<compiler angle="radian"/>
<default><geom solref="0.006 1" solimp="0.95 0.99 0.001"/>
<default class="pot"><geom mass="{share}" friction="{P["mus"]} {P["tors"]} 0.0001"/></default></default>
<worldbody>{''.join(g)}
<body name="pot"><freejoint name="pot"/>{''.join(pg)}</body>
<body name="hand" gravcomp="1"><freejoint name="hand"/>
  <inertial pos="0 0 0.08" mass="200" diaginertia="5 5 5"/>
  <geom type="box" pos="{v([0, 0, .72])}" size="{v([.58, .34, .43])}" friction="0.3 {P["tors"]} 0.0001"/>
  {''.join(fg)}</body>
</worldbody>
<actuator>
 <position joint="fl" kp="{P['kp']}" forcerange="-{P['grip']} {P['grip']}"/>
 <position joint="fr" kp="{P['kp']}" forcerange="-{P['grip']} {P['grip']}"/>
</actuator></mujoco>'''
    return mujoco.MjModel.from_xml_string(xml)

class Motion:
    def __init__(s, P, t, state):
        s.t = np.asarray(t, float) + P['tau']
        s.state = np.asarray(state, float)
        s.off = np.array([P['tdx'], P['tdy'], P['tdz']])
        R = [hand_axes(a[3:6]) for a in s.state]
        s.q = np.array([quat(r) for r in R])
        for i in range(1, len(s.q)):
            if s.q[i] @ s.q[i - 1] < 0:
                s.q[i] *= -1
        s.half = np.maximum(P['gap0'] + P['gapk'] * s.state[:, 6], 0.0)
    def many(s, times):
        """positions, quaternions, half gaps at many times (linear between the records)"""
        pos = np.stack([np.interp(times, s.t, s.state[:, i]) for i in range(3)], 1) + s.off
        q = np.stack([np.interp(times, s.t, s.q[:, i]) for i in range(4)], 1)
        q /= np.linalg.norm(q, axis=1)[:, None]
        return pos, q, np.interp(times, s.t, s.half)
    def __call__(s, time):
        pos, q, half = s.many(np.array([time]))
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, q[0])
        return pos[0], R.reshape(3, 3), float(half[0])

def quat(R):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, float).reshape(9))
    return q

def simulate(P, t, state, pose0, settle=0.3):
    """pose0 = (x, y, z of the bottom, yaw). returns per frame (pot pos, pot rot, half gap)"""
    m = build_model(P)
    d = mujoco.MjData(m)
    mot = Motion(P, t, state)
    jp, jh = m.joint('pot'), m.joint('hand')
    qp, vp, qh, vh = jp.qposadr[0], jp.dofadr[0], jh.qposadr[0], jh.dofadr[0]
    qf = [m.joint(n).qposadr[0] for n in ('fl', 'fr')]
    pid = m.body('pot').id
    x, y, z, yaw = pose0
    d.qpos[qp:qp + 3] = np.array([x, y, z + .003]) * S
    d.qpos[qp + 3:qp + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
    pos, R, half = mot(t[0])
    for q in qf:
        d.qpos[q] = min(half, 0.6) * S
    dt = m.opt.timestep
    times = np.arange(t[0] - settle, t[-1] + dt * 1.5, dt)
    hp, hq, hh = mot.many(times)
    hv = np.diff(hp, axis=0) * S / dt
    qc = hq * [1, -1, -1, -1]
    w = np.zeros((len(times) - 1, 3))  # angular velocity in the hand frame
    for i in np.nonzero(np.abs(np.diff(hq, axis=0)).max(1) > 1e-9)[0]:
        dq = np.zeros(4)
        mujoco.mju_mulQuat(dq, qc[i], hq[i + 1])
        mujoco.mju_quat2Vel(w[i], dq, dt)
    hp = hp * S
    hh = np.minimum(hh, 0.6) * S
    stops = np.searchsorted(times, np.asarray(t, float) - dt / 2)
    out = []
    i = 0
    def place(i):
        d.qpos[qh:qh + 3] = hp[i]
        d.qpos[qh + 3:qh + 7] = hq[i]
        d.qvel[vh:vh + 3] = hv[i]
        d.qvel[vh + 3:vh + 6] = w[i]
        d.ctrl[:] = hh[i]
    for k in range(len(t)):
        while i < stops[k]:
            place(i)
            mujoco.mj_step(m, d)
            i += 1
        place(i)
        mujoco.mj_kinematics(m, d)
        out.append((d.xpos[pid] / S, d.xmat[pid].reshape(3, 3).copy(),
                    float((d.qpos[qf[0]] + d.qpos[qf[1]]) / 2 / S)))
    return out

# ---------------------------------------------------------------- masks and start pose
class Scene:
    def __init__(s, P):
        s.P = P
        s.cam = main_camera(P)
        s.static, s.scol = static_mesh(P)
        s.depth = np.full((224, 224), 1e9)
        raster(s.cam, s.static, s.depth)
        s.pot, s.pcol = pot_mesh(P)
    def masks(s, t, state, traj):
        mot = Motion(s.P, t, state)
        out = np.zeros((len(t), 224, 224), bool)
        for k, (pos, R, half) in enumerate(traj):
            dp = np.full((224, 224), 1e9)
            m = raster(s.cam, s.pot @ R.T + pos, dp)
            m &= dp < s.depth + 0.02
            if m.any():
                p, Rh, _ = mot(t[k])
                rt, _ = robot_mesh(s.P, p, Rh, half)
                dr = np.full((224, 224), 1e9)
                raster(s.cam, rt, dr)
                m &= dp < dr
            out[k] = m
        return out

def yaw_rot(a):
    return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])

def fit_pose(sc, mask, state0, image=None):
    """pot position and yaw from the first mask (and the wood colour of handles and rim)"""
    P = sc.P
    target = mask > 0
    mot = Motion(P, [0, 1], np.stack([state0, state0]))
    p, Rh, half = mot(0)
    rob = np.full((224, 224), 1e9)
    raster(sc.cam, robot_mesh(P, p, Rh, half)[0], rob)
    occ = np.minimum(rob, sc.depth + .02)
    wood = None
    if image is not None:
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV).astype(int)
        wood = target & (hsv[..., 0] < 35)
    iswood = (sc.pcol == np.array(WOOD)).all(1)
    def render(x, yaw, z):
        tris = sc.pot @ yaw_rot(yaw).T + [x[0], x[1], z]
        col = np.zeros((224, 224, 3), np.uint8)
        dp = np.full((224, 224), 1e9)
        raster(sc.cam, tris, dp, col, sc.pcol)
        m = dp < occ
        return m, m & (col == np.array(WOOD)).all(-1)
    def loss(q, z):
        m, w = render(q[:2], q[2], z)
        l = 1 - (m & target).sum() / max((m | target).sum(), 1)
        if wood is not None:
            l += 0.15 * (1 - (w & wood).sum() / max((w | wood).sum(), 1))
        return l
    v, u = np.nonzero(target)
    ray = sc.cam.R.T @ [(u.mean() - sc.cam.cx) / sc.cam.fx, (v.mean() - sc.cam.cy) / sc.cam.fy, 1]
    C = -sc.cam.R.T @ sc.cam.t
    zc = P['zc']
    best = None
    for z in (zc, zc + .02, zc - P['sd']):
        hit = C + ray * (z + P['H'] * .55 - C[2]) / ray[2]
        x, y = hit[:2]
        if z == zc + .02 and not (0.96 - .3 < x < 3.03 + .3 and 1.0 < y < 4.0):
            continue
        if z < zc and not (P['sx0'] < x < P['sx1'] and P['sy0'] < y < P['sy1']):
            continue
        if z == zc and (0.96 < x < 3.03 and 1.2 < y < 3.9):
            continue
        starts = sorted((loss([x, y, a], z), a) for a in np.linspace(0, np.pi, 8, endpoint=False))
        for l0, a in starts[:1]:
            simplex = np.array([[x, y, a], [x + .2, y, a], [x, y + .2, a], [x, y, a + .3]])
            r = minimize(loss, [x, y, a], args=(z,), method='Nelder-Mead',
                         options=dict(initial_simplex=simplex, maxiter=110, xatol=.005, fatol=1e-4))
            if best is None or r.fun < best[0]:
                best = (r.fun, (r.x[0], r.x[1], z, r.x[2]))
    if best is None:
        hit = C + ray * (zc + P['H'] * .55 - C[2]) / ray[2]
        best = (1, (hit[0], hit[1], zc + .02, 0.0))
    return best[1]

# ---------------------------------------------------------------- video
def shade(tris, cols):
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    n /= np.linalg.norm(n, axis=1)[:, None] + 1e-12
    L = np.array([.3, -.6, .75])
    k = .68 + .38 * np.abs(n @ (L / np.linalg.norm(L)))
    return np.clip(cols * k[:, None], 0, 255).astype(np.uint8)

def subdivide(T, C, size=.22):
    out, col = [], []
    todo, tc = T, C
    while len(todo):
        e = np.linalg.norm(todo - np.roll(todo, -1, 1), axis=2)
        big = e.max(1) > size
        out.append(todo[~big])
        col.append(tc[~big])
        t, c, e = todo[big], tc[big], e[big]
        if not len(t):
            break
        r = (np.arange(3)[None, :] + e.argmax(1)[:, None]) % 3
        t = np.take_along_axis(t, r[:, :, None], 1)
        a, b, d = t[:, 0], t[:, 1], t[:, 2]
        m = (a + b) / 2
        todo = np.concatenate([np.stack([a, m, d], 1), np.stack([m, b, d], 1)])
        tc = np.concatenate([c, c])
    return np.concatenate(out), np.concatenate(col)

def surface_colors(sc, image, hole):
    """each surface colour of the model replaced by the median colour the first frame shows there"""
    col = np.zeros((224, 224, 3), np.uint8)
    d = np.full((224, 224), 1e9)
    raster(sc.cam, sc.static, d, col, sc.scol)
    out = sc.scol.astype(float).copy()
    for c in np.unique(sc.scol, axis=0):
        seen = (col == c).all(-1) & ~hole
        if seen.sum() > 30:
            out[(sc.scol == c).all(1)] = np.median(image[seen], axis=0)
    return out.astype(np.uint8)

def clean_plate(sc, image, mask, state0):
    """first frame with robot and pot replaced by what the scene model has behind them"""
    mot = Motion(sc.P, [0, 1], np.stack([state0, state0]))
    p, Rh, half = mot(0)
    d = np.full((224, 224), 1e9)
    raster(sc.cam, robot_mesh(sc.P, p, Rh, half)[0], d)
    hole = ((d < 1e8) | (mask > 0)).astype(np.uint8)
    hole = cv2.dilate(hole, np.ones((5, 5), np.uint8)) > 0
    cols = surface_colors(sc, image, hole)
    fill = image.copy()
    dd = np.full((224, 224), 1e9)
    raster(sc.cam, sc.static, dd, fill, cols)
    soft = cv2.GaussianBlur(hole.astype(np.float32), (5, 5), 1.0)
    soft = np.maximum(soft, hole.astype(np.float32))[..., None]
    plate = (image * (1 - soft) + fill * soft).astype(np.uint8)
    return plate, hole, cols

def textured_view(sc, cam, plate, hole, cols):
    """static scene from another camera: every pixel is looked up in the first frame where that saw the point"""
    h, w = cam.h, cam.w
    depth = np.full((h, w), 1e9)
    img = np.full((h, w, 3), (60, 52, 45), np.uint8)
    raster(cam, sc.static, depth, img, shade(sc.static, cols.astype(float)))
    v, u = np.nonzero(depth < 1e8)
    d = depth[v, u]
    Xc = np.stack([(u - cam.cx) / cam.fx * d, (v - cam.cy) / cam.fy * d, d], 1)
    X = (Xc - cam.t) @ cam.R
    uv, z = sc.cam.project(X)
    iu, iv = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int)
    vis = (iu >= 0) & (iu < 224) & (iv >= 0) & (iv < 224) & (z > 0)
    vis[vis] &= z[vis] < sc.depth[iv[vis], iu[vis]] + .12
    mapx = np.full((h, w), -10, np.float32)
    mapy = mapx.copy()
    mapx[v[vis], u[vis]] = uv[vis, 0]
    mapy[v[vis], u[vis]] = uv[vis, 1]
    tex = cv2.remap(plate, mapx, mapy, cv2.INTER_LINEAR)
    img[v[vis], u[vis]] = tex[v[vis], u[vis]]
    return img, depth

def novel_camera(k=1):
    C = np.array([-3.2, -7.0, 7.0])
    target = np.array([3.4, 2.0, 0.0])
    z = target - C
    z /= np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1])
    x /= np.linalg.norm(x)
    R = np.stack([x, np.cross(z, x), z])
    return Camera(R, -R @ C, 370, 370).scaled(k)

def write_video(path, frames):
    import imageio_ffmpeg
    h, w = frames[0].shape[:2]
    g = imageio_ffmpeg.write_frames(path, (w, h), fps=5, quality=8, macro_block_size=8,
                                    pix_fmt_in='bgr24', ffmpeg_log_level='error')
    g.send(None)
    for f in frames:
        g.send(np.ascontiguousarray(f))
    g.close()

def render_videos(sc, image, mask, t, state, traj, out):
    k = 2
    cam = sc.cam.scaled(k)
    plate, hole, cols = clean_plate(sc, image, mask, state[0])
    bg = cv2.resize(plate, (224 * k, 224 * k), interpolation=cv2.INTER_CUBIC)
    sdepth = np.full((224 * k, 224 * k), 1e9)
    raster(cam, sc.static, sdepth)
    nc = novel_camera(k)
    nbg, nd = textured_view(sc, nc, plate, hole, cols)
    mot = Motion(sc.P, t, state)
    A, B = [], []
    for i, (pos, R, half) in enumerate(traj):
        p, Rh, _ = mot(t[i])
        rt, rc = robot_mesh(sc.P, p, Rh, half)
        pt = sc.pot @ R.T + pos
        tris = np.concatenate([pt, rt])
        col = shade(tris, np.concatenate([sc.pcol, rc]).astype(float))
        for cm, base, dep, lst in ((cam, bg, sdepth, A), (nc, nbg, nd, B)):
            img = base.copy()
            d = dep.copy()
            if cm is cam:
                d += .02
            raster(cm, tris, d, img, col)
            lst.append(img)
    write_video(os.path.join(out, 'camera.mp4'), A)
    write_video(os.path.join(out, 'novel.mp4'), B)

def run(inp, out, render):
    P = load_params()
    image = cv2.imread(os.path.join(inp, 'first.png'))
    mask = cv2.imread(os.path.join(inp, 'mask_pot.png'), 0)
    rec = np.load(os.path.join(inp, 'robot.npz'))
    t, state = rec['t'].astype(float), rec['state'].astype(float)
    sc = Scene(P)
    pose = fit_pose(sc, mask, state[0], image)
    if len(t) > 1:
        traj = simulate(P, t, state, pose)
    else:
        traj = [(np.array(pose[:3]), yaw_rot(pose[3]), 0.4)]
    os.makedirs(out, exist_ok=True)
    np.savez_compressed(os.path.join(out, 'masks.npz'), pot=sc.masks(t, state, traj))
    if render:
        render_videos(sc, image, mask, t, state, traj, out)

if __name__ == '__main__':
    run(sys.argv[1], sys.argv[2], '--render' in sys.argv[3:])
