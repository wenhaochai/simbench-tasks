"""MuJoCo simulation of the three cups.

The cups are free rigid bodies (convex frusta, upside down) on a table. The robot links are
kinematic bodies: their pose and velocity are set from the recorded joints every step. The two
fingers slide on the hand (mechanically coupled, like the real gripper) on position servos with
a limited force, commanded by the recorded opening. Nothing else acts on the cups: only gravity, contact and friction.
"""
import numpy as np
import mujoco
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation
import robot

N_SIDES = 40
LINKS = {1: ['sh'], 2: ['j2', 'ua'], 3: ['j3', 'fa1', 'fa2'], 4: ['j4'], 5: ['j5']}   # moving arm links
HAND = ['w6', 'gb', 'gb2', 'rail', 'wing0', 'wing1', 'camb', 'plate', 'brk']


def cup_vertices(cup):
    a = np.linspace(0, 2 * np.pi, N_SIDES, endpoint=False)
    c = np.stack([np.cos(a), np.sin(a), 0 * a], 1)
    return np.concatenate([c * cup['rim_r'], c * cup['base_r'] + [0, 0, cup['height']]])


def _mesh(name, v):
    return '<mesh name="%s" vertex="%s"/>' % (name, ' '.join('%.6f' % x for x in np.ravel(v)))


def build(cfg, rb_params, cups_xy, grip0):
    cup, ph, zt = cfg['cup'], cfg['phys'], cfg['table_z']
    H, m = cup['height'], cup['mass']
    r1, r2 = cup['rim_r'], cup['base_r']
    parts = robot.parts(rb_params, 0.0)
    fc = robot.FC
    assets = [_mesh('cup', cup_vertices(cup))]
    links = {k: [] for k in LINKS}
    hand, fingers, static = [], {'fingA': [], 'fingB': []}, []
    for f, v, _, n in parts:
        if n in HAND:
            assets.append(_mesh(n, v))
            hand.append('<geom type="mesh" mesh="%s" friction="0.5 0.005 0.0001"/>' % n)
        elif n[:5] in fingers:
            assets.append(_mesh(n, v - [0, fc, 0]))
            fingers[n[:5]].append(
                '<geom type="mesh" mesh="%s" friction="%g %g 0.0001" condim="4" priority="1" '
                'solref="%g %g" solimp="0.95 0.99 0.001"/>' % (n, ph['mu_finger'], ph.get('torsion', 0.005), 2.5 * ph['dt'], ph.get('finger_dr', 1.0)))
        elif n == 'base':
            assets.append(_mesh(n, v))
            static.append('<geom type="mesh" mesh="%s" friction="0.5 0.005 0.0001"/>' % n)
        else:
            for k, names in LINKS.items():
                if n in names:
                    assets.append(_mesh(n, v))
                    links[k].append('<geom type="mesh" mesh="%s" friction="0.5 0.005 0.0001"/>' % n)
    # table top: a slab that ends at the edge seen in the video (y = a + b x), with the floor far below
    a, b = cfg['table_edge']
    yaw = np.arctan(b)
    half = np.array([0.8, 0.6, 0.02])
    centre = np.array([0.3, a + 0.3 * b]) - half[1] * np.array([-np.sin(yaw), np.cos(yaw)])
    table = ('<geom name="table" type="box" pos="%.6f %.6f %.6f" euler="0 0 %.6f" size="%g %g %g" '
             'friction="%g 0.005 0.0001" contype="1" conaffinity="0" condim="3" priority="1" solref="%g %g"/>'
             '<geom name="floor" type="plane" pos="0 0 %g" size="3 3 0.1" contype="1" conaffinity="0"/>'
             % (centre[0], centre[1], zt - half[2], np.degrees(yaw), *half, ph['mu_table'], 2.5 * ph['dt'], ph.get('table_dr', 1.0),
                zt - 0.72))
    body = []
    zc = 0.52 * H
    rm = 0.5 * (r1 + r2)
    ixx = m * (0.5 * rm * rm + H * H / 12.0)
    izz = m * rm * rm
    for i, (x, y) in enumerate(cups_xy):
        body.append(
            '<body name="cup%d" pos="%.6f %.6f %.6f"><freejoint/>'
            '<inertial pos="0 0 %.5f" mass="%g" diaginertia="%g %g %g"/>'
            '<geom type="mesh" mesh="cup" friction="%g %g %g" condim="4" contype="1" conaffinity="3"/></body>'
            % (i, x, y, zt, zc, m, ixx, ixx, izz, ph['mu_cup'], ph.get('cup_torsion', 0.002), 0.0001))
    kin = lambda name, inner: ('<body name="%s" gravcomp="1"><freejoint/>'
                               '<inertial pos="0 0 0" mass="200" diaginertia="20 20 20"/>%s</body>' % (name, inner))
    for k, g in links.items():
        body.append(kin('link%d' % k, ''.join(g)))
    fg = ''
    for n, s in (('fingA', -1), ('fingB', 1)):
        fg += ('<body name="%s" pos="0 %g 0" gravcomp="1"><joint name="%s" type="slide" axis="0 %d 0" damping="%g" armature="0.02"/>'
               '<inertial pos="0 0 0.09" mass="0.05" diaginertia="2e-5 2e-5 2e-5"/>%s</body>'
               % (n, fc, n, s, ph.get('grip_damp', 8.0), ''.join(fingers[n])))
    body.append(kin('hand', ''.join(hand) + fg))
    act = ''.join('<position name="%s" joint="%s" kp="%g" forcerange="%g %g"/>'
                  % (n, n, ph['grip_kp'], -ph['grip_force'], ph['grip_force']) for n in ('fingA', 'fingB'))
    # robot bodies only interact with the cups, not with each other or the table
    xml = ('<mujoco><option timestep="%g" cone="elliptic" impratio="%g" integrator="implicitfast" noslip_iterations="%d"/>'
           '<default><geom solref="%g 1" contype="2" conaffinity="1"/></default>'
           '<asset>%s</asset><worldbody>'
           '%s%s%s</worldbody><actuator>%s</actuator>'
           # one motor drives both fingers: they always move symmetrically about the grip centre
           '<equality><joint joint1="fingA" joint2="fingB" polycoef="0 1 0 0 0" solref="%g 1"/></equality></mujoco>'
           % (ph['dt'], ph.get('impratio', 5.0), ph.get('noslip', 4), 2.5 * ph['dt'], ''.join(assets), table,
              ''.join(static), ''.join(body), act, 2 * ph['dt']))
    model = mujoco.MjModel.from_xml_string(xml)
    return model


class Motion:
    """smooth interpolation of the 10 Hz robot recording"""

    def __init__(self, t, joints, gripper):
        keep = np.r_[True, t[1:] > np.maximum.accumulate(t)[:-1]]     # drop repeated time stamps
        t, joints, gripper = t[keep], joints[keep], gripper[keep]
        if len(t) > 1:
            self.q = PchipInterpolator(t, joints, axis=0)
            self.g = PchipInterpolator(t, gripper)
        else:
            self.q = lambda x: joints[0]
            self.g = lambda x: gripper[0]
        self.t0, self.t1 = t[0], t[-1]


def simulate(cfg, cups_xy, t, joints, gripper, rb_params=None, log=None, sample=None):
    """returns cup poses at the recording times (or at the times in `sample`): (n, 3, 4, 4)"""
    rb_params = rb_params or robot.PARAMS
    ph = cfg['phys']
    dt = ph['dt']
    mo = Motion(t, joints, gripper)
    model = build(cfg, rb_params, cups_xy, gripper[0])
    data = mujoco.MjData(model)
    bid = lambda n: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, n)
    kin = [(k, 'link%d' % k) for k in LINKS] + [(6, 'hand')]
    adr = [(k, model.jnt_qposadr[model.body_jntadr[bid(n)]], model.jnt_dofadr[model.body_jntadr[bid(n)]]) for k, n in kin]
    cadr = [model.jnt_qposadr[model.body_jntadr[bid('cup%d' % i)]] for i in range(3)]
    fadr = [model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in ('fingA', 'fingB')]

    # kinematic trajectory of every robot body at every step
    nstep = int(round((mo.t1 - mo.t0) / dt))
    ts = mo.t0 + dt * np.arange(nstep + 2)
    qs = mo.q(np.minimum(ts, mo.t1)) if mo.t1 > mo.t0 else np.repeat(joints[:1], len(ts), 0)
    gs = mo.g(np.minimum(ts, mo.t1)) if mo.t1 > mo.t0 else np.repeat(gripper[:1], len(ts))
    pos = np.zeros((len(ts), len(kin), 3))
    mats = np.zeros((len(ts), len(kin), 3, 3))
    for s in range(len(ts)):
        F = robot.frames(qs[s])
        for j, (k, _) in enumerate(kin):
            pos[s, j] = F[k][:3, 3]
            mats[s, j] = F[k][:3, :3]
    quat = np.zeros((len(ts), len(kin), 4))
    vel = np.zeros((len(ts), len(kin), 6))
    for j in range(len(kin)):
        quat[:, j] = Rotation.from_matrix(mats[:, j]).as_quat()[:, [3, 0, 1, 2]]
        vel[:-1, j, :3] = (pos[1:, j] - pos[:-1, j]) / dt
        rel = np.matmul(mats[:-1, j].transpose(0, 2, 1), mats[1:, j])
        vel[:-1, j, 3:] = Rotation.from_matrix(rel).as_rotvec() / dt
    target = np.clip(gs / 2 - ph['squeeze'], 0.0, 0.05)

    for a in fadr:
        data.qpos[a] = gripper[0] / 2
    sample = t if sample is None else sample
    frame_step = np.clip(np.round((sample - mo.t0) / dt).astype(int), 0, nstep)
    out = np.tile(np.eye(4), (len(sample), 3, 1, 1))
    fi = 0
    for s in range(nstep + 1):
        for j, (_, qa, va) in enumerate(adr):
            data.qpos[qa:qa + 3] = pos[s, j]
            data.qpos[qa + 3:qa + 7] = quat[s, j]
            data.qvel[va:va + 6] = vel[s, j]
        while fi < len(sample) and frame_step[fi] <= s:
            for i, a in enumerate(cadr):
                q = data.qpos[a:a + 7]
                w, x, y, z = q[3:7]
                out[fi, i, :3, :3] = Rotation.from_quat([x, y, z, w]).as_matrix()
                out[fi, i, :3, 3] = q[:3]
            if log is not None:
                log.append(dict(finger=[float(data.qpos[a]) for a in fadr], ncon=int(data.ncon)))
            fi += 1
        data.ctrl[:] = target[s]
        mujoco.mj_step(model, data)
    while fi < len(sample):
        out[fi] = out[fi - 1]
        fi += 1
    return out
