"""Physics of the scene: two arms that follow the recorded joints, a rigid foam box, a table.
World frame = base frame of the left arm (x to the right in the image, y away from the camera, z up), metres."""
import json, os
import numpy as np
import mujoco
from scipy.interpolate import CubicSpline

HERE = os.path.dirname(os.path.abspath(__file__))
P0 = json.load(open(os.path.join(HERE, 'params.json')))


def rotvec(r):
    r = np.asarray(r, float); a = np.linalg.norm(r)
    if a < 1e-12: return np.eye(3)
    k = r / a; K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def quat2mat(q):
    m = np.zeros(9); mujoco.mju_quat2Mat(m, np.asarray(q, float)); return m.reshape(3, 3)


# ---------------------------------------------------------------- foam box
def block(lo, hi): return np.array([(x, y, z) for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])], float)


def prism(xy, z0, z1): return np.array([(x, y, z) for z in (z0, z1) for x, y in xy], float)


def foam_parts(P):
    """The foam body as convex parts [(kind, vertices)] in its own frame: x across, y away, z up when it lies flat.
    A tray: a high wall on the left, lower ones on the right and near side, a low platform in the middle, open at the far side.
    Half way along each side wall is a notch with a shallow, wider pocket at the outer face."""
    W, L, H, HR, w, n, f, b, zn, c = (P[k] for k in ('W', 'L', 'H', 'HR', 'wall', 'near', 'floor', 'plat_z', 'notch_z', 'notch_c'))
    (a0, a1), (i0, i1), (r0, r1), (j0, j1) = P['notch_l'], P['notch_li'], P['notch_r'], P['notch_ri']; pl, pr = P['plat_far']
    B = [((0, 0, 0), (w, L, zn)), ((0, 0, zn), (w, a0, H)), ((c, a0, zn), (w, i0, H)), ((0, a1, zn), (w, L, H)), ((c, i1, zn), (w, a1, H)),                     # left wall
         ((W - w, 0, 0), (W, L, zn)), ((W - w, 0, zn), (W, r0, HR)), ((W - w, r0, zn), (W - c, j0, HR)), ((W - w, r1, zn), (W, L, HR)), ((W - w, j1, zn), (W - c, r1, HR)),   # right wall
         ((w, 0, 0), (.150, n, HR)), ((.150, 0, 0), (.183, n, zn)), ((.183, 0, 0), (W - w, n, HR)),                                                               # near wall
         ((w, n, 0), (.053, L - .006, b)), ((.053, n, 0), (.071, .066, b)), ((.053, .066, 0), (.071, L, f)),                                                     # left ledge, channel
         ((.250, n, 0), (W - w, .045, b)), ((.250, .045, 0), (W - w, L, f))]                                                                                      # right channel
    return [('box', block(lo, hi)) for lo, hi in B] + [('mesh', prism([(.071, n), (.250, n), (.250, pr - .008), (.244, pr), (.071, pl)], 0, b))]                   # platform


# ---------------------------------------------------------------- gripper, in the frame of the hand point
def finger_hull(P, x0=None, x1=None):
    """Hull of the two closed fingers between x0 and x1 (default: from the root to the tip); it tapers towards the tip."""
    tx, bx = P['tip_x'], -P['fin_len']; out = []
    for x in (tx if x1 is None else x1, bx if x0 is None else x0):
        a = (x - bx) / (tx - bx); w = P['fin_w'] + a * (P['tip_w'] - P['fin_w']); h = P['fin_h'] + a * (P['tip_h'] - P['fin_h'])
        out += [(x, sy * w, P['tip_z'] + sz * h) for sy in (-1, 1) for sz in (-1, 1)]
    return np.array(out)


def gripper_shapes(P):
    """[(name, vertices)] convex parts of one gripper; x = approach direction, origin = point between the finger tips."""
    cut = P['tip_x'] - P['tip_l']
    k = P['knob']      # x0, x1, y0, y1, half height
    f, r = P['body_f'], P['body_r']      # front face x, half width, z0, z1; rear block x, half width, z0, z1
    body = [(f[0], y, z) for y in (-f[1], f[1]) for z in (f[2], f[3])] + [(x, y, z) for x in (r[0], r[1]) for y in (-r[2], r[2]) for z in (r[3], r[4])]
    c = P['cap_h'] * P['tip_h']      # the flat end of the tips stands out a little between their sharp edges
    S = [('tip', finger_hull(P, x0=cut)), ('fingers', finger_hull(P, x1=cut)),
         ('cap', block((P['tip_x'] - .004, -P['tip_w'], P['tip_z'] - c), (P['tip_x'] + P['cap_d'], P['tip_w'], P['tip_z'] + c))),
         ('knobA', block((k[0], k[2], P['knob_z'] - k[4]), (k[1], k[3], P['knob_z'] + k[4]))),
         ('knobB', block((k[0], -k[3], P['knob_z'] - k[4]), (k[1], -k[2], P['knob_z'] + k[4]))),
         ('body', body),
         ('cam', block((-.135, -.030, .040), (-.095, .030, .066)))]
    return [(n, np.array(v, float)) for n, v in S]


def build_xml(P):
    fr_t, fr_g = P['mu_table'], P['mu_grip']
    rho = P['rho']; g = ''; fm = ''
    for i, (kind, V) in enumerate(foam_parts(P)):
        if kind == 'box':
            c = (V[0] + V[-1]) / 2; h = (V[-1] - V[0]) / 2
            g += f'<geom name="f{i}" type="box" pos="{c[0]} {c[1]} {c[2]}" size="{h[0]} {h[1]} {h[2]}" density="{rho}" class="foam"/>\n'
        else:
            fm += '<mesh name="fm%d" vertex="%s"/>\n' % (i, ' '.join('%.5f' % x for x in V.ravel()))
            g += f'<geom name="f{i}" type="mesh" mesh="fm{i}" density="{rho}" class="foam"/>\n'
    mesh = fm + ''.join('<mesh name="m_%s" vertex="%s"/>\n' % (n, ' '.join('%.5f' % x for x in v.ravel())) for n, v in gripper_shapes(P))
    # Friction of the gripper on foam: high at the pointed tips (they dig into the foam), lower at the sides of the fingers and at the body.
    # The flat end of the tips has its own value; in the final fit it is the same as at the edges.
    mu = {'tip': fr_g, 'cap': P['mu_cap']}
    hand = ''.join(f'<geom name="{{s}}_{n}" type="mesh" mesh="m_{n}" class="grip" friction="{mu.get(n, P["mu_side"])} {P["tors_g"]} 0.0001"/>' for n, _ in gripper_shapes(P))
    a = P['arm_I']
    def arm(s, pos, yaw):
        return f'''<body name="{s}_base" pos="{pos[0]} {pos[1]} {pos[2]}" euler="0 0 {yaw}">
<body name="{s}_1" pos="0 0 .05175"><joint name="{s}_j0" axis="0 0 1" armature="{a[0]}"/>{I}
<body name="{s}_2" pos=".02 0 .05175"><joint name="{s}_j1" axis="0 1 0" armature="{a[1]}"/>{I}
<body name="{s}_3" pos="-.264 0 0"><joint name="{s}_j2" axis="0 -1 0" armature="{a[2]}"/>{I}
<body name="{s}_4" pos=".245 0 .06"><joint name="{s}_j3" axis="0 -1 0" armature="{a[3]}"/>{I}
<body name="{s}_5" pos=".06775 0 0"><joint name="{s}_j4" axis="0 0 -1" armature="{a[4]}"/>{I}
<body name="{s}_6" pos="0 0 0"><joint name="{s}_j5" axis="1 0 0" armature="{a[5]}"/>{I}
<body name="{s}_hand" pos=".18501 0 0">{I}{hand.format(s=s)}</body>
</body></body></body></body></body></body></body>'''
    I = '<inertial pos="0 0 0" mass="1e-4" diaginertia="1e-7 1e-7 1e-7"/>'
    k = np.array(P['arm_k']); kv = 2 * P['arm_z'] * np.sqrt(k * np.array(a))
    lim = P['torque'] * np.array([27, 27, 27, 7, 7, 7.])      # the motors have a limited torque (N m)
    servo = ''.join(f'<position joint="{s}_j{i}" kp="{k[i]:.6g}" kv="{kv[i]:.6g}" forcerange="{-lim[i]:.6g} {lim[i]:.6g}"/>' for s in ('left', 'right') for i in range(6))
    return f'''<mujoco><compiler angle="radian" autolimits="true"/>
<option timestep="{P['dt']}" gravity="0 0 -9.81" cone="elliptic" integrator="implicitfast" impratio="{P['impratio']}" iterations="50" noslip_iterations="{P['noslip']}"/>
<size memory="20M"/>
<default><joint type="hinge" armature="1" damping="0"/>
<default class="foam"><geom condim="4" friction="{fr_t} {P['tors']} 0.0001" solref="{P['tc']} 1" solimp="{P['dmin']} .97 {P['width']}" contype="1" conaffinity="2" priority="0" margin="0"/></default>
<default class="grip"><geom condim="4" friction="{fr_g} {P['tors_g']} 0.0001" solref="{-P['k_g'] * (1 - P['d_g']) / P['d_g'] / P['m_eff']} {-P['b_g']}" solimp="{P['d_g']} {P['d_g']} .001" contype="2" conaffinity="1" priority="2" mass="0"/></default></default>
<asset>{mesh}</asset>
<worldbody>
<geom name="table" type="plane" pos="0 0 {P['zt']}" size="3 3 .1" contype="2" conaffinity="1" priority="1" condim="4" friction="{fr_t} {P['tors']} 0.0001" solref="{P['tc']} 1" solimp="{P['dmin']} .97 {P['width']}"/>
<body name="foam"><freejoint name="foam"/>
{g}</body>
{arm('left', P['base_l'], 0)}
{arm('right', P['base_r'], P['yaw_r'])}
</worldbody>
<actuator>{servo}</actuator></mujoco>'''


class Sim:
    def __init__(self, rob, P=None):
        self.P = P = dict(P0, **(P or {}))
        self.m = mujoco.MjModel.from_xml_string(build_xml(P)); self.d = mujoco.MjData(self.m)
        m = self.m
        self.t = np.asarray(rob['t'], float) - float(rob['t'][0])
        J = np.concatenate([rob['joints_left'], rob['joints_right']], 1)
        self.J = CubicSpline(self.t, J, axis=0) if len(self.t) > 3 else None
        self.J0 = J; self.dJ = self.J.derivative() if self.J is not None else None
        self.qa = np.array([m.jnt_qposadr[m.joint(f'{s}_j{i}').id] for s in ('left', 'right') for i in range(6)])
        self.va = np.array([m.jnt_dofadr[m.joint(f'{s}_j{i}').id] for s in ('left', 'right') for i in range(6)])
        self.fq = m.jnt_qposadr[m.joint('foam').id]; self.fv = m.jnt_dofadr[m.joint('foam').id]
        self.fb = m.body('foam').id
        m.body_ipos[self.fb] += [P['com_x'], P['com_y'], P['com_z']]
        # Joints are springs around the recorded angles (the real arms give way by up to 2 cm when they squeeze the box).
        self.I = np.tile(P['arm_I'], 2); self.kp = np.tile(P['arm_k'], 2); self.kd = 2 * P['arm_z'] * np.sqrt(self.kp * self.I)
        self.ddJ = self.dJ.derivative() if self.dJ is not None else None

    def joints(self, t):
        """Recorded joint angles, speeds and accelerations at time t (cubic spline through the rows of robot.npz)."""
        if t <= 0 or self.J is None: return self.J0[0], np.zeros(12), np.zeros(12)
        if t >= self.t[-1]: return self.J0[-1], np.zeros(12), np.zeros(12)
        return self.J(t), self.dJ(t), self.ddJ(t)

    def table(self, n0, dt):
        """joints() at every time step, from n0 steps before the first frame to a little after the last one."""
        t = np.arange(-n0, int(self.t[-1] / dt) + 100) * dt; c = np.clip(t, 0, self.t[-1])
        if self.J is None: return np.repeat(self.J0[:1], len(t), 0), np.zeros((len(t), 12)), np.zeros((len(t), 12))
        on = ((t > 0) & (t < self.t[-1]))[:, None]
        return self.J(c), self.dJ(c) * on, self.ddJ(c) * on

    def run(self, x, y, yaw, log=False):
        """Start with the box flat on the table at (x, y, yaw) and at rest; the only later input is the recorded motion of the joints.
        Returns box position (n,3), rotation (n,3,3) and the joints (n,12) at the time of each video frame."""
        P, m, d = self.P, self.m, self.d
        mujoco.mj_resetData(m, d); dt = m.opt.timestep
        d.qpos[self.fq:self.fq + 7] = [x, y, P['zt'] - 0.0002, np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        n0 = int(round(P['settle'] / dt)); T = self.t + P['tau']
        pos, rot, jj, con = [], [], [], []
        Q, V, A = self.table(n0, dt); C = Q + (self.kd * V + self.I * A) / self.kp      # servo target with speed and inertia feed-forward: no lag without load
        d.qpos[self.qa] = self.J0[0]; stops = np.maximum(np.round(T / dt).astype(int), 0) + n0; i = 0; NS = 2
        for st in stops:
            while i < st:
                n = min(NS, st - i); d.ctrl[:] = C[i + n // 2]; mujoco.mj_step(m, d, n); i += n
            pos.append(d.qpos[self.fq:self.fq + 3].copy()); rot.append(quat2mat(d.qpos[self.fq + 3:self.fq + 7])); jj.append(d.qpos[self.qa].copy())
            if log: con.append(self.contacts())
        self.con = con
        return np.array(pos), np.array(rot), np.array(jj)

    def contacts(self):
        """Names, depth and normal force of the contacts of the robot with the box (for debugging)."""
        m, d = self.m, self.d; out = []; f = np.zeros(6)
        for c in range(d.ncon):
            g1, g2 = d.contact[c].geom; n1, n2 = m.geom(g1).name, m.geom(g2).name
            if 'table' in (n1, n2): continue
            mujoco.mj_contactForce(m, d, c, f); out.append((n1, n2, round(float(d.contact[c].dist), 4), round(float(f[0]), 2)))
        return out


def arm_links(P, j):
    """Poses (R, p) of the frames 0..6 and of the hand, world frame, for both arms from the 12 joint angles."""
    def rz(a): c, s = np.cos(a), np.sin(a); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    def ry(a): c, s = np.cos(a), np.sin(a); return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    def rx(a): c, s = np.cos(a), np.sin(a); return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    out = {}
    for s, q in (('left', j[:6]), ('right', j[6:])):
        R = np.eye(3) if s == 'left' else rz(P['yaw_r']); p = np.array(P['base_l'] if s == 'left' else P['base_r'], float)
        L = [(R, p)]
        for off, M in (((0, 0, .05175), rz(q[0])), ((.02, 0, .05175), ry(q[1])), ((-.264, 0, 0), ry(-q[2])), ((.245, 0, .06), ry(-q[3])), ((.06775, 0, 0), rz(-q[4])), ((0, 0, 0), rx(q[5]))):
            p = p + R @ np.array(off, float); R = R @ M; L.append((R, p))
        L.append((R, p + R @ np.array([.18501, 0, 0]))); out[s] = L
    return out
