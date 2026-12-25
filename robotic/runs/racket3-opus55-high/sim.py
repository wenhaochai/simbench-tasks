"""Physics simulator of the MMK2 racket-and-ball scene.

python sim.py IN OUT [--render]
"""
import os, sys, time
if '--render' in sys.argv:
    # offscreen OpenGL: EGL, else OSMesa (render.py falls back to an OpenCV renderer without GL)
    os.environ.setdefault('MUJOCO_GL', 'egl')
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import calib as C
import perceive
import fkparams

import mujoco
from scipy.spatial.transform import Rotation as Rot, Slerp

# ----------------------------------------------------------------------------------------------
# tunable physical parameters (fitted on the dev videos, see NOTES.md)
P = dict(
    dt=0.001,
    ball_mass=0.025, ball_fric=1.0, ball_roll=2e-4, ball_spin=2e-3,
    ball_solref=(0.004, 0.6),          # soft foam ball
    bed_solref=(0.020, 0.7),           # compliant string bed
    bed_slab=0.03,                     # thickness of the string bed's collision volume (below the strings)
    bed_roll=0.01, bed_spin=0.01,
    racket_mass=0.085, racket_fric=0.8,
    handle_box=(0.013, 0.00868844),        # flat racket handle: half width, half thickness
    table_fric=0.8,
    hand_fric=1.5,
    finger_kp=1.2, finger_damp=0.04, finger_frc=0.25,
    thumb_kp=2.0, thumb_frc=0.5,
    finger_frc_l=0.445148, thumb_frc_l=0.04,   # left hand: the fingers hold the racket, the thumb barely pushes
    # finger joint angles (proximal a, distal b) for an open / closed hand; thumb likewise
    f_a0=-0.25, f_a1=1.30, f_b0=0.0, f_b1=1.10,
    t_a0=-0.70, t_a1=0.30, t_b0=0.0, t_b1=0.60,
    # recorded proximal finger values (index, middle, ring, little) for an open / closed hand, and thumb values
    f_open_r=(0.53, 0.60, 0.64, 0.32), f_closed_r=(0.90, 0.97, 0.92, 0.70), t_open_r=0.95, t_closed_r=1.18,
    f_open_l=(0.15, 0.25, 0.25, 0.02), f_closed_l=(0.85, 1.00, 1.10, 0.90), t_open_l=0.75, t_closed_l=1.45,
    grip_scale_r=1.0, grip_scale_l=2.7092,
    # left hand: own open/closed joint angles (found by a random search, see NOTES.md)
    f_a0_l=-0.297645, f_a1_l=0.479344, t_a0_l=0.125716, t_a1_l=0.407811, t_b0_l=0.0, t_b1_l=1.03805,
    dist_direct_l=(1.02072, 0.906762),     # left middle/distal finger links follow the recorded distal value
    weld_tc=0.004,
    hand_mass=0.4,
)

# ----------------------------------------------------------------------------------------------
# hand geometry. Each hand is a palm, four two-link fingers and a two-link thumb, placed in the recorded hand
# frame (z: wrist -> hand point). The layout is given in a "grip frame" (u: from the fingers toward the thumb,
# v: finger spread, w: finger direction) whose origin is where the held object sits; it was fitted from the
# camera: the ball sits at GRIP['r'] in the right hand, the racket handle along GRIP['l'] in the left hand.
GRIP = {
    # origin (hand frame), u axis, v axis, object radius, finger spacing, palm gap
    'r': dict(o=(0.036, 0, 0.11), u=(0.55, 0.8, 0), v=(-0.8, 0.55, 0), r=0.027, sp=0.018, gap=0.020,
              palm_hv=0.03, voff=0.008, tu=0.026),
    'l': dict(o=(-0.0321575, 0.0974931, 0.0465314), u=(0.961748, -0.225742, 0.114384), v=(0.219129, 0.972569, 0.078048), r=0.013, sp=0.022,
              gap=0.002, fu=-0.0200673, tu=0.0335317, L1=0.0630913, L2=0.0381969, L3=0.0096784, TL1=0.0322474, TL2=0.0187394,
              nth=2, tsp=0.03, voff=-0.0169655, tvoff=-0.0169655, ftilt=0.31601, ttilt=0.245557),
}
FL1, FL2, FR1, FR2 = 0.045, 0.040, 0.0085, 0.0075   # finger links
TL1, TL2, TR = 0.042, 0.036, 0.0095                 # thumb links


def grip_cfg(side, p):
    g = dict(GRIP[side]); g.update(p.get('grip_' + side + '_cfg', {}))
    return g


def grip_frame(side, p):
    g = grip_cfg(side, p)
    u = np.array(g['u'], float); v = np.array(g['v'], float)
    v = v - (v @ u) * u; v /= np.linalg.norm(v)
    w = np.cross(u, v)
    return np.array(g['o'], float), np.stack([u, v, w], 1)   # columns u v w


def finger_targets(F, p, side):
    """map one row of recorded finger values (12) to joint targets of the simulated hand"""
    dm = p.get('direct_' + side)
    if dm:   # recorded proximal / distal finger angles drive the two finger joints directly
        t = []
        for k in range(4):
            t += [dm['sa'] * F[4 + 2 * k] + dm['oa'], dm['sb'] * F[5 + 2 * k] + dm['ob']]
        t += [dm['st'] * (F[0] - dm['t0']) + dm['ot'], dm['t1']]
        t += [dm.get('sc', 0.0) * F[5 + 2 * k] + dm.get('oc', 0.0) for k in range(4)]
        return np.array(t)
    cl = []
    fo, fc = p['f_open_' + side], p['f_closed_' + side]
    for j, k in enumerate((4, 6, 8, 10)):
        cl.append(np.clip((F[k] - fo[j]) / (fc[j] - fo[j]), 0, 1))
    ct = np.clip((F[0] - p['t_open_' + side]) / (p['t_closed_' + side] - p['t_open_' + side]), 0, 1)
    t = []
    q = {k: p.get(k + '_' + side, p[k]) for k in ('f_a0', 'f_a1', 'f_b0', 'f_b1', 't_a0', 't_a1', 't_b0', 't_b1')}
    dd = p.get('dist_direct_' + side)   # (kb, kc): middle / distal links follow the recorded distal value
    for k, c in enumerate(cl):
        if dd:
            t += [q['f_a0'] + c * (q['f_a1'] - q['f_a0']), dd[0] * F[5 + 2 * k]]
        else:
            t += [q['f_a0'] + c * (q['f_a1'] - q['f_a0']), q['f_b0'] + c * (q['f_b1'] - q['f_b0'])]
    t += [q['t_a0'] + ct * (q['t_a1'] - q['t_a0']), q['t_b0'] + ct * (q['t_b1'] - q['t_b0'])]
    c0, c1 = p.get('f_c0_' + side, 0.0), p.get('f_c1_' + side, 0.0)
    if dd:
        t += [dd[1] * F[5 + 2 * k] for k in range(4)]
    else:
        t += [c0 + c * (c1 - c0) for c in cl]
    return np.array(t)


def _quat_from_R(R):
    q = Rot.from_matrix(R).as_quat()
    return f'{q[3]:.6f} {q[0]:.6f} {q[1]:.6f} {q[2]:.6f}'


def _hand_xml(side, p):
    fr = p['hand_fric']
    O, G = grip_frame(side, p)
    g = grip_cfg(side, p); r = g['r']
    fx = f'friction="{fr} 0.02 0.001"'
    # the right hand only touches the ball and the table: our boxy hand is bulkier than the real one, which
    # reaches over the racket rim without moving it
    hc = 'hand' if side == 'l' or p.get('rhand_racket', False) else 'handr'
    xml = [f'<body name="hand_{side}" pos="0 0 2" gravcomp="1"><freejoint name="hand_{side}_free"/>',
           f'<inertial pos="0 0 -0.05" mass="{p["hand_mass"]}" diaginertia="0.002 0.002 0.001"/>',
           # grip frame body (fixed to the hand)
           f'<body name="grip_{side}" pos="{O[0]:.5f} {O[1]:.5f} {O[2]:.5f}" quat="{_quat_from_R(G)}" gravcomp="1">']
    # palm plate below the object (normal +w)
    wp = -(r + g['gap'])
    fu_ = g.get('fu', -(r + 0.0125)); tu_ = g.get('tu', r + 0.0125)
    pc = 0.5 * (fu_ + tu_); hu = 0.5 * (tu_ - fu_) + 0.0055
    hv = g.get('palm_hv', 0.052)
    xml.append(f'<geom name="palm_{side}" type="box" pos="{pc:.4f} 0 {wp - 0.012:.5f}" size="{hu:.4f} {hv:.4f} 0.012" class="{hc}" {fx}/>')
    # back of the hand (visual only) extending toward the wrist
    xml.append(f'<geom name="back_{side}" type="box" pos="{pc - hu * 0.25:.4f} 0 {wp - 0.07:.5f}" size="{hu * 0.75:.4f} {hv * 0.92:.4f} 0.046" class="handvis"/>')
    # fingers: rooted on the -u side, extend along +w, bend toward +u (rotation about +v)
    ur = g.get('fu', -(r + 0.0125))
    box = g.get('box', False)
    def seg(L, rad, hw, mass):
        if box:   # flat finger plate (half thickness rad, half width hw)
            return f'<geom type="box" pos="0 0 {L / 2:.4f}" size="{rad:.4f} {hw:.4f} {L / 2:.4f}" class="{hc}" {fx} mass="{mass}"/>'
        return f'<geom type="capsule" fromto="0 0 0 0 0 {L:.4f}" size="{rad:.4f}" class="{hc}" {fx} mass="{mass}"/>'
    fhw = g['sp'] / 2 - 0.0005
    ft, tt = g.get('ftilt', 0.0), g.get('ttilt', 0.0)   # tilt of the finger / thumb curl planes about u
    fl = g.get('fl', 1.0); L1, L2 = g.get('L1', FL1 * fl), g.get('L2', FL2 * fl)
    L3 = g.get('L3', 0.0)   # optional third (distal) finger link, coupled to the middle one
    for k in range(4):
        vk = (k - 1.5) * g['sp'] + g.get('voff', 0.0)
        xml.append(f'<body name="f{k}a_{side}" pos="{ur:.5f} {vk:.5f} {wp:.5f}" quat="{np.cos(ft / 2):.6f} {np.sin(ft / 2):.6f} 0 0" gravcomp="1">'
                   f'<joint name="f{k}a_{side}" axis="0 1 0" range="-1.2 1.8" class="finger"/>'
                   + seg(L1, FR1, fhw, 0.012) +
                   f'<body name="f{k}b_{side}" pos="0 0 {L1:.4f}" gravcomp="1">'
                   f'<joint name="f{k}b_{side}" axis="0 1 0" range="-0.5 1.8" class="finger"/>'
                   + seg(L2, FR2, fhw, 0.008) +
                   (f'<body name="f{k}c_{side}" pos="0 0 {L2:.4f}" gravcomp="1">'
                    f'<joint name="f{k}c_{side}" axis="0 1 0" range="-0.5 1.8" class="finger"/>'
                    + seg(L3, FR2 * 0.9, fhw, 0.006) + '</body>' if L3 > 0 else '') +
                   f'</body></body>')
    # thumb(s): rooted on the +u side, extend along +w, bend toward -u (rotation about -v)
    ut = g.get('tu', r + 0.0125)
    nth = g.get('nth', 1); tsp = g.get('tsp', 0.03); tl = g.get('tl', 1.0)
    TL1_, TL2_ = g.get('TL1', TL1), g.get('TL2', TL2)
    thw = tsp / 2 - 0.0005
    for k in range(nth):
        vt = (k - (nth - 1) / 2) * tsp + g.get('tvoff', 0.0)
        sfx = '' if k == 0 else str(k)
        xml.append(f'<body name="t0{sfx}_{side}" pos="{ut:.5f} {vt:.5f} {wp:.5f}" quat="{np.cos(tt / 2):.6f} {np.sin(tt / 2):.6f} 0 0" gravcomp="1">'
                   f'<joint name="t0{sfx}_{side}" axis="0 -1 0" range="-1.5 1.5" class="finger"/>'
                   + seg(TL1_ * tl, TR, thw, 0.015) +
                   f'<body name="t1{sfx}_{side}" pos="0 0 {TL1_ * tl:.4f}" gravcomp="1">'
                   f'<joint name="t1{sfx}_{side}" axis="0 -1 0" range="-0.5 1.5" class="finger"/>'
                   + seg(TL2_ * tl, TR * 0.9, thw, 0.01) +
                   f'</body></body>')
    xml.append('</body></body>')
    return '\n'.join(xml)


HANDLE_BOX = None   # (half width in plane, half thickness) of a flat handle; None: round handle


def racket_parts():
    """list of (type, params) of the racket collision geometry in the racket frame"""
    parts = []
    a, b = C.RK_AI + C.RK_RIM, C.RK_BI + C.RK_RIM
    n = 28
    th = np.linspace(0, 2 * np.pi, n + 1)
    pts = np.c_[a * np.cos(th), b * np.sin(th), np.zeros(n + 1)]
    for i in range(n):
        parts.append(('capsule', pts[i], pts[i + 1], C.RK_RIM))
    # throat: two arms from the rim to the junction
    J = np.array([C.RK_J, 0, 0])
    for sgn in (1, -1):
        t0 = np.radians(38)
        q = np.array([a * np.cos(t0), sgn * b * np.sin(t0), 0])
        parts.append(('capsule', q, J, 0.0075))
    if HANDLE_BOX is None:
        parts.append(('capsule', J, J + np.array([C.RK_HANDLE_LEN, 0, 0]), C.RK_HANDLE_R))
    else:
        parts.append(('box', J + np.array([C.RK_HANDLE_LEN / 2, 0, 0]), np.array([C.RK_HANDLE_LEN / 2, *HANDLE_BOX]), None))
    parts.append(('sphere', J + np.array([C.RK_HANDLE_LEN + 0.004, 0, 0]), None, 0.0145))
    return parts


def _bed_mesh(z0, z1, grow=0.004):
    n = 40
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    a, b = C.RK_AI + grow, C.RK_BI + grow
    v = []
    for z in (z0, z1):
        for t in th:
            v.append(f'{a * np.cos(t):.5f} {b * np.sin(t):.5f} {z}')
    return ' '.join(v)


NOVEL_POS, NOVEL_TARGET = (1.25, -0.62, 1.55), (0.62, 0.05, 1.08)   # second viewpoint for novel.mp4


def _lookat_xyaxes(pos, target):
    f = np.subtract(target, pos); f = f / np.linalg.norm(f)
    x = np.cross(f, [0, 0, 1.0]); x /= np.linalg.norm(x)
    y = np.cross(x, f)
    return ' '.join(f'{v:.5f}' for v in np.r_[x, y])


def build_xml(ball0, rk0, p):
    x, y, yaw = rk0
    rz = C.Z_TABLE + C.RK_RIM + 0.0005
    quat = Rot.from_euler('z', yaw).as_quat()  # x y z w
    rq = f'{quat[3]} {quat[0]} {quat[1]} {quat[2]}'
    rparts = []
    total_len = 0
    for kind, a, b, r in racket_parts():
        if kind == 'capsule':
            rparts.append(f'<geom type="capsule" fromto="{a[0]:.5f} {a[1]:.5f} {a[2]:.5f} {b[0]:.5f} {b[1]:.5f} {b[2]:.5f}" size="{r}" class="racket"/>')
        elif kind == 'box':
            rparts.append(f'<geom type="box" pos="{a[0]:.5f} {a[1]:.5f} {a[2]:.5f}" size="{b[0]:.5f} {b[1]:.5f} {b[2]:.5f}" class="racket"/>')
        else:
            rparts.append(f'<geom type="sphere" pos="{a[0]:.5f} {a[1]:.5f} {a[2]:.5f}" size="{r}" class="racket"/>')
    bsr = p['ball_solref']; bedsr = p['bed_solref']
    xml = f'''<mujoco model="mmk2_racket_ball">
<compiler angle="radian" autolimits="true"/>
<option timestep="{p['dt']}" gravity="0 0 -9.81" cone="elliptic" impratio="10" integrator="implicitfast"/>
<size memory="64M"/>
<asset><mesh name="bed" vertex="{_bed_mesh(-0.0015, 0.0015)}"/><mesh name="bedslab" vertex="{_bed_mesh(-p['bed_slab'], 0.0, 0.0)}"/>
  <texture name="plaid" type="2d" builtin="checker" rgb1="0.70 0.72 0.78" rgb2="0.58 0.62 0.70" width="64" height="64"/>
  <material name="cloth" texture="plaid" texrepeat="12 20"/>
</asset>
<visual><global offwidth="{C.W}" offheight="{C.H}"/><quality shadowsize="2048"/></visual>
<default>
  <default class="hand"><geom contype="2" conaffinity="1" condim="4" solref="0.003 1" rgba="0.92 0.92 0.92 1" group="1"/></default>
  <default class="handr"><geom contype="0" conaffinity="12" condim="4" solref="0.003 1" rgba="0.92 0.92 0.92 1" group="1"/></default>
  <default class="handvis"><geom contype="0" conaffinity="0" rgba="0.95 0.95 0.95 1" group="3"/></default>
  <default class="finger"><joint damping="{p['finger_damp']}" armature="0.0005"/></default>
  <default class="racket"><geom contype="1" conaffinity="3" condim="4" friction="{p['racket_fric']} 0.01 0.001" rgba="0.55 0.78 0.92 1" density="400" group="2"/></default>
</default>
<worldbody>
  <light name="top" pos="0.6 0 2.6" dir="0 0 -1" diffuse="0.6 0.6 0.6" specular="0.1 0.1 0.1" castshadow="true"/>
  <light name="front" pos="1.8 0.3 2.0" dir="-0.7 -0.1 -0.6" diffuse="0.35 0.35 0.35" specular="0 0 0" castshadow="false"/>
  <camera name="rec" pos="{C.CAM[0]:.5f} {C.CAM[1]:.5f} {C.CAM[2]:.5f}" xyaxes="{C.RWC[0,0]:.6f} {C.RWC[0,1]:.6f} {C.RWC[0,2]:.6f} {-C.RWC[1,0]:.6f} {-C.RWC[1,1]:.6f} {-C.RWC[1,2]:.6f}" fovy="{2 * np.degrees(np.arctan(C.H / 2 / C.FOC)):.4f}"/>
  <camera name="novel" pos="{NOVEL_POS[0]} {NOVEL_POS[1]} {NOVEL_POS[2]}" xyaxes="{_lookat_xyaxes(NOVEL_POS, NOVEL_TARGET)}" fovy="42"/>
  <geom name="table" type="plane" pos="0.75 0 {C.Z_TABLE}" size="0.45 0.8 0.01" contype="9" conaffinity="1" friction="{p['table_fric']} 0.01 0.001" rgba="0.62 0.66 0.74 1" material="cloth"/>
  <geom name="tablebody" type="box" pos="0.75 0 {C.Z_TABLE / 2 - 0.01:.4f}" size="0.44 0.79 {C.Z_TABLE / 2 - 0.012:.4f}" contype="0" conaffinity="0" group="4" rgba="0.55 0.45 0.35 1"/>
  <geom name="floor" type="plane" pos="0.5 0 0" size="3 3 0.01" contype="0" conaffinity="0" group="4" rgba="0.5 0.5 0.52 1"/>
  <body name="ball" pos="{ball0[0]:.5f} {ball0[1]:.5f} {ball0[2] + 0.0005:.5f}">
    <freejoint name="ball_free"/>
    <geom name="ball" type="sphere" size="{C.BALL_R}" mass="{p['ball_mass']}" contype="5" conaffinity="3" condim="6"
      friction="{p['ball_fric']} {p['ball_spin']} {p['ball_roll']}" solref="{bsr[0]} {bsr[1]}" rgba="0.95 0.85 0.1 1"/>
  </body>
  <body name="racket" pos="{x:.5f} {y:.5f} {rz:.5f}" quat="{rq}">
    <freejoint name="racket_free"/>
    {''.join(rparts)}
    <geom name="bed" type="mesh" mesh="bed" contype="0" conaffinity="0" group="3" rgba="0.95 0.95 0.95 0.45" density="100"/>
    <geom name="bedslab" type="mesh" mesh="bedslab" contype="0" conaffinity="4" condim="4" friction="{p['racket_fric']} {p['bed_spin']} {p['bed_roll']}" solref="{bedsr[0]} {bedsr[1]}" group="5" rgba="0 0 0 0" density="0"/>
  </body>
  <body name="mocap_r" mocap="true" pos="0 0 2"/>
  <body name="mocap_l" mocap="true" pos="0 0 2"/>
  {_hand_xml('r', p)}
  {_hand_xml('l', p)}
</worldbody>
<equality>
  <weld body1="mocap_r" body2="hand_r" solref="{p['weld_tc']} 1"/>
  <weld body1="mocap_l" body2="hand_l" solref="{p['weld_tc']} 1"/>
</equality>
<actuator>
'''
    for side in 'rl':
        sc = p['grip_scale_' + side]
        ps = lambda k: p.get(k + '_' + side, p[k])
        for k in range(4):
            for seg in 'ab':
                xml += f'  <position name="a_f{k}{seg}_{side}" joint="f{k}{seg}_{side}" kp="{ps("finger_kp") * sc}" forcerange="-{ps("finger_frc") * sc} {ps("finger_frc") * sc}"/>\n'
        if grip_cfg(side, p).get('L3', 0.0) > 0:
            for k in range(4):
                xml += f'  <position name="a_f{k}c_{side}" joint="f{k}c_{side}" kp="{ps("finger_kp") * sc}" forcerange="-{ps("finger_frc") * sc} {ps("finger_frc") * sc}"/>\n'
        for j in range(grip_cfg(side, p).get('nth', 1)):
            sfx = '' if j == 0 else str(j)
            for k in range(2):
                xml += f'  <position name="a_t{k}{sfx}_{side}" joint="t{k}{sfx}_{side}" kp="{ps("thumb_kp") * sc}" forcerange="-{ps("thumb_frc") * sc} {ps("thumb_frc") * sc}"/>\n'
    xml += '</actuator>\n</mujoco>\n'
    return xml


class Motion:
    """recorded hand poses and finger targets, interpolated in time"""
    def __init__(self, rob, p):
        self.t = rob['t'] - rob['t'][0]
        self.n = len(self.t)
        self.pos = {s: rob['hand_' + n] for s, n in (('r', 'right'), ('l', 'left'))}
        self.rot = {s: Rot.from_euler('xyz', rob['hand_rot_' + n]) for s, n in (('r', 'right'), ('l', 'left'))}
        self.fing = {s: np.array([finger_targets(f, p, s) for f in rob['fingers_' + n]]) for s, n in (('r', 'right'), ('l', 'left'))}
        self.slerp = {s: Slerp(self.t, self.rot[s]) if self.n > 1 else None for s in 'rl'}

    def at(self, s, t):
        t = float(np.clip(t, self.t[0], self.t[-1]))
        i = int(np.clip(np.searchsorted(self.t, t) - 1, 0, max(self.n - 2, 0)))
        if self.n == 1:
            return self.pos[s][0], self.rot[s][0].as_quat(), self.fing[s][0]
        a = (t - self.t[i]) / max(self.t[i + 1] - self.t[i], 1e-9)
        p = self.pos[s][i] * (1 - a) + self.pos[s][i + 1] * a
        q = self.slerp[s]([t]).as_quat()[0]
        f = self.fing[s][i] * (1 - a) + self.fing[s][i + 1] * a
        return p, q, f


def simulate(ind, p=P, want_states=False):
    import cv2
    global HANDLE_BOX
    HANDLE_BOX = p.get('handle_box', None)
    rob = dict(np.load(os.path.join(ind, 'robot.npz')))
    im = cv2.imread(os.path.join(ind, 'first.png'))
    bm = cv2.imread(os.path.join(ind, 'mask_ball.png'), 0)
    ball0 = perceive.ball_start(bm)
    rk0 = perceive.racket_start(im, bm)
    if '_jit' in p:   # (testing only) perturbation of the fitted start state
        j = p['_jit']
        ball0 = ball0 + np.array([j[0], j[1], 0.0]); rk0 = (rk0[0] + j[2], rk0[1] + j[3], rk0[2] + j[4])
    mot = Motion(rob, p)
    m = mujoco.MjModel.from_xml_string(build_xml(ball0, rk0, p))
    # scale the racket's geometry masses to the fitted total mass
    rb = m.body('racket').id
    sc = p['racket_mass'] / m.body_mass[rb]
    m.body_mass[rb] *= sc
    m.body_inertia[rb] *= sc
    d = mujoco.MjData(m)
    bid = {s: m.body('mocap_' + s).mocapid[0] for s in 'rl'}
    hq = {s: m.joint(f'hand_{s}_free').qposadr[0] for s in 'rl'}
    act = {s: [m.actuator(f'a_f{k}{g}_{s}').id for k in range(4) for g in 'ab'] + [m.actuator(f'a_t{k}_{s}').id for k in range(2)] for s in 'rl'}
    # extra thumbs (if any) follow the thumb targets
    act_x = {s: [] for s in 'rl'}
    for s in 'rl':
        for j in range(1, grip_cfg(s, p).get('nth', 1)):
            act_x[s] += [(m.actuator(f'a_t{k}{j}_{s}').id, 8 + k) for k in range(2)]
        if grip_cfg(s, p).get('L3', 0.0) > 0:
            act_x[s] += [(m.actuator(f'a_f{k}c_{s}').id, 10 + k) for k in range(4)]
    def set_targets(t):
        for s in 'rl':
            pp, q, f = mot.at(s, t)
            d.mocap_pos[bid[s]] = pp
            d.mocap_quat[bid[s]] = [q[3], q[0], q[1], q[2]]
            d.ctrl[act[s]] = f[:10]
            for aid, k in act_x[s]:
                d.ctrl[aid] = f[k]
    # start: hands at their first recorded pose, fingers at their first targets
    set_targets(0.0)
    for s in 'rl':
        d.qpos[hq[s]:hq[s] + 3] = d.mocap_pos[bid[s]]
        d.qpos[hq[s] + 3:hq[s] + 7] = d.mocap_quat[bid[s]]
        _, _, f = mot.at(s, 0.0)
        for k, aid in enumerate(act[s]):
            d.qpos[m.jnt_qposadr[m.actuator_trnid[aid, 0]]] = f[k]
        for aid, k in act_x[s]:
            d.qpos[m.jnt_qposadr[m.actuator_trnid[aid, 0]]] = f[k]
    mujoco.mj_forward(m, d)
    # let the scene settle for a moment with the hands at rest (objects come to rest on the table)
    bq = m.joint('ball_free').qposadr[0]; rq = m.joint('racket_free').qposadr[0]
    states = []; n_redo = 0
    nsub = int(round(0.1 / p['dt']))
    ball_traj = np.zeros((mot.n, 7)); racket_traj = np.zeros((mot.n, 7))
    hands = {s: np.zeros((mot.n, 7)) for s in 'rl'}
    for i in range(mot.n):
        if i > 0:
            t0 = mot.t[i - 1]; t1 = mot.t[i]
            # guard against numerical blow-ups: redo a bad frame with smaller steps, as a last resort
            # continue from the last good state at rest
            spec = mujoco.mjtState.mjSTATE_INTEGRATION
            snap = np.zeros(mujoco.mj_stateSize(m, spec)); mujoco.mj_getState(m, d, snap, spec)
            for refine in (1, 4, 0):
                if refine == 0:
                    mujoco.mj_setState(m, d, snap, spec); d.qvel[:] = 0.0; refine = 4
                wn = d.warning[mujoco.mjtWarning.mjWARN_BADQACC].number
                m.opt.timestep = p['dt'] / refine
                ns = max(1, int(round((t1 - t0) / m.opt.timestep)))
                for k in range(ns):
                    set_targets(t0 + (k + 1) * (t1 - t0) / ns)
                    mujoco.mj_step(m, d)
                m.opt.timestep = p['dt']
                if d.warning[mujoco.mjtWarning.mjWARN_BADQACC].number == wn and np.all(np.isfinite(d.qpos)) \
                        and np.abs(d.qvel).max() < 1e3:
                    break
                mujoco.mj_setState(m, d, snap, spec); n_redo += 1
        ball_traj[i] = d.qpos[bq:bq + 7]
        racket_traj[i] = d.qpos[rq:rq + 7]
        for s in 'rl':
            hands[s][i] = d.qpos[hq[s]:hq[s] + 7]
        if want_states:
            states.append((d.qpos.copy(), d.mocap_pos.copy(), d.mocap_quat.copy()))
    return dict(m=m, d=d, ball=ball_traj, racket=racket_traj, hands=hands, states=states, rob=rob, mot=mot, ball0=ball0, rk0=rk0, n_redo=n_redo)


# ----------------------------------------------------------------------------------------------
# silhouette of the visible ball
def pixel_rays(us, vs):
    dc = np.c_[(us - C.CX) / C.FOC, (vs - C.CY) / C.FOC, np.ones(len(us))]
    dw = dc @ C.RWC  # camera->world (RWC rows are camera axes in world)
    return dw / np.linalg.norm(dw, axis=1, keepdims=True)


def ball_masks(res):
    m, d = res['m'], res['d']
    n = len(res['ball'])
    out = np.zeros((n, C.H, C.W), bool)
    ball_gid = m.geom('ball').id
    qsave = d.qpos.copy()
    for i in range(n):
        if res['states']:
            d.qpos[:] = res['states'][i][0]
        else:
            d.qpos[m.joint('ball_free').qposadr[0]:][:7] = res['ball'][i]
        mujoco.mj_kinematics(m, d)
        c = d.geom_xpos[ball_gid].copy()
        uv, z = C.project(c)
        if z[0] <= 0.05:
            continue
        r_px = C.FOC * C.BALL_R / z[0] * 1.15 + 3
        u0, v0 = uv[0]
        x0, x1 = int(max(0, np.floor(u0 - r_px))), int(min(C.W - 1, np.ceil(u0 + r_px)))
        y0, y1 = int(max(0, np.floor(v0 - r_px))), int(min(C.H - 1, np.ceil(v0 + r_px)))
        if x1 < x0 or y1 < y0:
            continue
        uu, vv = np.meshgrid(np.arange(x0, x1 + 1), np.arange(y0, y1 + 1))
        uu = uu.ravel().astype(float); vv = vv.ravel().astype(float)
        rays = pixel_rays(uu, vv)
        oc = c - C.CAM
        tca = rays @ oc
        d2 = oc @ oc - tca ** 2
        hit = d2 <= C.BALL_R ** 2
        if not hit.any():
            continue
        idx = np.nonzero(hit)[0]
        geomid = np.full(len(idx), -1, np.int32)
        dist = np.full(len(idx), -1.0)
        geomgroup = np.array([1, 1, 1, 0, 0, 0], np.uint8)  # ball(0), hands(1), racket(2)
        mujoco.mj_multiRay(m, d, C.CAM.astype(float), rays[idx].ravel().astype(float), geomgroup, 1, -1,
                           geomid, dist, None, len(idx), 10.0)
        vis = geomid == ball_gid
        out[i, vv[idx[vis]].astype(int), uu[idx[vis]].astype(int)] = True
    d.qpos[:] = qsave
    return out


def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    render = '--render' in sys.argv
    ind, outd = args[0], args[1]
    os.makedirs(outd, exist_ok=True)
    t0 = time.time()
    res = simulate(ind, P, want_states=True)
    masks = ball_masks(res)
    np.savez_compressed(os.path.join(outd, 'masks.npz'), ball=masks)
    print(f'simulated {len(masks)} frames in {time.time() - t0:.1f}s')
    if render:
        import render as R
        R.render_all(res, outd)
        print(f'rendered in {time.time() - t0:.1f}s')


if __name__ == '__main__':
    main()
