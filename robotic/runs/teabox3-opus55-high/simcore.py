"""Core of the tea-box simulator: camera, geometry, MuJoCo model, simulation."""
import numpy as np, json, math
import mujoco

D2R = math.pi / 180


# ---------------------------------------------------------------- camera
def rotx(a):
    c, s = math.cos(a), math.sin(a); return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
def rotz(a):
    c, s = math.cos(a), math.sin(a); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
R0 = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)


class Cam:
    def __init__(s, f, cx, cy, k1, pitch, roll, h, yaw=0.0, C=None, R=None):
        s.f, s.cx, s.cy, s.k1 = f, cx, cy, k1
        s.R = R if R is not None else rotz(roll) @ rotx(pitch) @ R0 @ rotz(-yaw)
        s.C = np.array([0, 0, h], float) if C is None else np.asarray(C, float)

    def tocam(s, P):
        return (np.asarray(P) - s.C) @ s.R.T

    def proj(s, P):
        Q = s.tocam(P); z = np.maximum(Q[..., 2], 1e-6)
        x = Q[..., 0] / z; y = Q[..., 1] / z
        d = 1 + s.k1 * (x * x + y * y)
        return np.stack([s.f * x * d + s.cx, s.f * y * d + s.cy], -1)

    @staticmethod
    def look_at(eye, target, f, W=640, H=480):
        eye = np.asarray(eye, float); t = np.asarray(target, float)
        zc = t - eye; zc /= np.linalg.norm(zc)
        xc = np.cross(zc, [0, 0, 1.0]); xc /= np.linalg.norm(xc)
        yc = np.cross(zc, xc)
        R = np.stack([xc, yc, zc], 0)
        return Cam(f, W / 2, H / 2, 0.0, 0, 0, 0, C=eye, R=R)


# ---------------------------------------------------------------- frames
def box_frame(pose):
    """pose=(bx,by,psi): box origin = bottom near-front corner on the table.
    box axes: ex along the front face, ey = outward normal of the front, ez up."""
    bx, by, psi = pose[:3]
    u = np.array([math.cos(psi), math.sin(psi), 0]); n = np.array([math.sin(psi), -math.cos(psi), 0])
    return np.array([bx, by, 0.0]), np.stack([-u, n, [0, 0, 1.0]], 1)


def mat2quat(M):
    q = np.zeros(4); mujoco.mju_mat2Quat(q, np.ascontiguousarray(M).ravel()); return q


def quat2mat(q):
    M = np.zeros(9); mujoco.mju_quat2Mat(M, np.asarray(q, float)); return M.reshape(3, 3)


# ---------------------------------------------------------------- geometry (box frame)
def box_parts(G):
    Wf, Hb, Db, tw, z0, z1 = G['Wf'], G['Hb'], G['Db'], G['tw'], G['z0'], G['z1']
    def aabb(x0, x1, y0, y1, za, zb):
        return (np.array([-(x0 + x1) / 2, (y0 + y1) / 2, (za + zb) / 2]), np.array([(x1 - x0) / 2, (y1 - y0) / 2, (zb - za) / 2]))
    return {
        'side_near': aabb(0, tw, -Db, 0, 0, Hb), 'side_far': aabb(Wf - tw, Wf, -Db, 0, 0, Hb),
        'bottom': aabb(tw, Wf - tw, -Db, 0, 0, tw), 'top': aabb(tw, Wf - tw, -Db, 0, z1 + 0.002, Hb),
        'back': aabb(tw, Wf - tw, -Db, -Db + tw, tw, Hb), 'shelf': aabb(tw, Wf - tw, -Db, -0.004, z0 - 0.012, z0 - 0.003),
        'drawer': aabb(tw, Wf - tw, -0.012, 0, tw, z0 - 0.012)}


def door_parts(G):
    """door frame: origin on hinge axis at x=0 of the box frame; closed door: y in [-td,0], z in [0,H]"""
    a0, a1, H, td, ts = G['a0'], G['a1'], G['z1'] - G['z0'], G['td'], G['ts']
    parts = {'door_front': (np.array([-(a0 + a1) / 2, -td / 2, H / 2]), np.array([(a1 - a0) / 2, td / 2, H / 2]))}
    return parts


def quarter_disc(R, n=8):
    """polygon (y,z) of a quarter disc centred at hinge, inside the box (y<=0), z>=0"""
    pts = [(0.0, 0.0)] + [(-R * math.sin(t), R * math.cos(t)) for t in np.linspace(0, math.pi / 2, n)]
    return np.array(pts)


# ---------------------------------------------------------------- MuJoCo model
def _f(v):
    return ' '.join('%.6g' % x for x in np.ravel(v))


def build_xml(P, pose):
    G = P['G']; R = P['robot']; Ph = P['phys']
    O, M = box_frame(pose)
    q = mat2quat(M)
    H = G['z1'] - G['z0']
    x = []
    x.append('<mujoco model="teabox">')
    x.append('<compiler angle="radian" autolimits="true" balanceinertia="true"/>')
    x.append('<option timestep="%g" integrator="implicitfast" cone="elliptic" impratio="%g"/>' % (Ph['dt'], Ph.get('impratio', 1)))
    x.append('<default><geom solref="%g 1" solimp="0.9 0.95 0.001"/></default>' % Ph.get('solref', 0.004))
    x.append('<asset>')
    qd = quarter_disc(H - 0.004)
    ts = G['ts']
    verts = []
    for (yy, zz) in qd:
        verts += [(-ts / 2, yy, zz), (ts / 2, yy, zz)]
    x.append('<mesh name="qdisc" vertex="%s"/>' % _f(verts))
    x.append('</asset>')
    x.append('<worldbody>')
    x.append('<geom name="table" type="plane" size="3 3 0.1" friction="%g 0.005 0.0001" contype="1" conaffinity="1"/>' % Ph['mu_table'])
    # ---------------- box
    x.append('<body name="box" pos="%s" quat="%s">' % (_f(O), _f(q)))
    x.append('<freejoint name="boxj"/>')
    x.append('<inertial pos="%s" mass="%g" diaginertia="%s"/>' % (_f([-G['Wf'] / 2, -G['Db'] / 2, Ph['box_comz']]), Ph['m_box'],
             _f(Ph['m_box'] / 12 * np.array([G['Db'] ** 2 + G['Hb'] ** 2, G['Wf'] ** 2 + G['Hb'] ** 2, G['Wf'] ** 2 + G['Db'] ** 2]))))
    for name, (c, h) in box_parts(G).items():
        fr = Ph['mu_table'] if name == 'bottom' else Ph['mu_obj']
        x.append('<geom name="%s" type="box" pos="%s" size="%s" mass="0" friction="%g 0.005 0.0001" contype="1" conaffinity="3"/>' % (name, _f(c), _f(h), fr))
    # ---------------- door
    x.append('<body name="door" pos="%s">' % _f([0, 0, G['z0']]))
    x.append('<joint name="hinge" type="hinge" axis="-1 0 0" range="%g %g" damping="%g" frictionloss="%g" armature="%g" stiffness="%g" springref="%g"/>' % (
        Ph['th_min'], Ph['th_max'], Ph['door_damp'], Ph['door_fric'], Ph.get('door_arm', 0.0), Ph.get('door_k', 0.0), Ph.get('door_kref', 0.0)))
    md = Ph['m_door']
    if 'door_cr' in Ph:
        Ph['door_comy'] = -Ph['door_cr'] * math.sin(Ph['door_ca']); Ph['door_comz'] = Ph['door_cr'] * math.cos(Ph['door_ca'])
    x.append('<inertial pos="%s" mass="%g" diaginertia="%s"/>' % (_f([-(G['a0'] + G['a1']) / 2, Ph['door_comy'], Ph['door_comz']]), md,
             _f(md * np.array([Ph.get('door_rg', 0.045) ** 2, 0.075 ** 2, 0.08 ** 2]))))
    for name, (c, h) in door_parts(G).items():
        x.append('<geom name="%s" type="box" pos="%s" size="%s" mass="0" friction="%g 0.005 0.0001" contype="1" conaffinity="3"/>' % (name, _f(c), _f(h), Ph['mu_obj']))
    for k, xa in (('qd_near', G['a0'] + ts / 2), ('qd_far', G['a1'] - ts / 2)):
        x.append('<geom name="%s" type="mesh" mesh="qdisc" pos="%s" mass="0" contype="1" conaffinity="2" friction="%g 0.005 0.0001"/>' % (k, _f([-xa, 0, 0]), Ph['mu_obj']))
    # rope loop: rigid elongated ring of capsules on a ball joint at the slot (cord can swing / twist)
    rp = P['rope']
    slot = np.array([-rp['a'], 0.0, (rp['z_top'] + rp['z_bot']) / 2 - G['z0']])
    hz = (rp['z_top'] - rp['z_bot']) / 2
    x.append('<body name="rope" pos="%s">' % _f(slot))
    x.append('<joint name="ropej" type="ball" damping="%g" stiffness="%g" armature="1e-5"/>' % (rp['damp'], rp['stiff']))
    x.append('<inertial pos="0 %g 0" mass="%g" diaginertia="1e-6 1e-6 1e-6"/>' % (rp['out'] / 2, rp['mass']))
    o, dr, r = rp['out'], rp['droop'], rp['r']
    pts = [(0, 0.0, hz), (0, o * 0.8, hz * 0.6 - dr), (0, o, -dr), (0, o * 0.8, -hz * 0.6 - dr), (0, 0.0, -hz)]
    for k in range(len(pts) - 1):
        x.append('<geom name="rope%d" type="capsule" fromto="%s" size="%g" mass="0" friction="%g 0.005 0.0001" contype="8" conaffinity="2" condim="6"/>' % (k, _f(list(pts[k]) + list(pts[k + 1])), r, Ph['mu_grip']))
    x.append('</body>')
    x.append('</body>')  # door
    x.append('</body>')  # box
    # ---------------- robot
    sx, sy, sz = R['sx'], R['sy'], R['sz']
    rr = 0.021
    x.append('<geom name="rbase" type="box" pos="%s" size="0.03 0.03 %g" contype="2" conaffinity="0" rgba=".1 .1 .1 1"/>' % (_f([sx, sy, (sz - 0.02) / 2]), (sz - 0.02) / 2))
    x.append('<body name="pan" gravcomp="1" pos="%s">' % _f([sx, sy, 0]))
    x.append('<joint name="j_pan" type="hinge" axis="0 0 1" armature="%g" damping="%g"/>' % (Ph['r_arm'], Ph['r_damp']))
    x.append('<geom type="box" pos="0 %g %g" size="0.025 0.02 0.02" contype="2" conaffinity="0" mass="0.1" rgba=".1 .1 .1 1"/>' % (R['lat'], sz))
    x.append('<body name="upper" gravcomp="1" pos="0 %g %g">' % (R['lat'], sz))
    x.append('<joint name="j_sh" type="hinge" axis="0 1 0" armature="%g" damping="%g"/>' % (Ph['r_arm'], Ph['r_damp']))
    x.append('<geom type="capsule" fromto="0 0 0 0 0 %g" size="%g" contype="2" conaffinity="0" mass="0.15" rgba=".1 .1 .1 1"/>' % (R['L1'], rr))
    x.append('<body name="fore" gravcomp="1" pos="0 0 %g">' % R['L1'])
    x.append('<joint name="j_el" type="hinge" axis="0 1 0" armature="%g" damping="%g"/>' % (Ph['r_arm'], Ph['r_damp']))
    x.append('<geom type="capsule" fromto="0 0 0 0 0 %g" size="%g" contype="2" conaffinity="0" mass="0.15" rgba=".1 .1 .1 1"/>' % (R['L2'], rr))
    x.append('<body name="wrist" gravcomp="1" pos="0 0 %g">' % R['L2'])
    x.append('<joint name="j_wr" type="hinge" axis="0 1 0" armature="%g" damping="%g"/>' % (Ph['r_arm'], Ph['r_damp']))
    x.append('<geom type="box" pos="0 0 0.01" size="0.018 0.02 0.02" contype="2" conaffinity="0" mass="0.05" rgba=".1 .1 .1 1"/>')
    x.append('<body name="hand" gravcomp="1" pos="0 0 0">')
    x.append('<joint name="j_roll" type="hinge" axis="0 0 1" armature="%g" damping="%g"/>' % (Ph['r_arm'], Ph['r_damp']))
    g = P['grip']
    # palm: from z=g.p0 to g.p1 ; two symmetric jaws hinged at x=+-jx at z=p1, length jl
    x.append('<geom name="palm" type="box" pos="0 0 %g" size="%g %g %g" contype="2" conaffinity="0" mass="0.08" friction="%g 0.005 0.0001" rgba="1 .4 .1 1"/>' % (
        (g['p0'] + g['p1']) / 2, g['pw'] / 2, g['pd'] / 2, (g['p1'] - g['p0']) / 2, Ph['mu_grip']))
    for side, sg in (('a', 1), ('b', -1)):
        x.append('<body name="jaw_%s" gravcomp="1" pos="%g %g %g">' % (side, sg * g['jx'], g.get('jdy', 0.0), g['p1'] + g.get('jdz', 0.0)))
        x.append('<joint name="j_grip_%s" type="hinge" axis="0 %d 0" armature="%g" damping="%g" range="-0.06 1.2"/>' % (side, sg, Ph['r_arm'] * 0.2, Ph['r_damp'] * 0.2))
        x.append('<geom name="jaw_%s" type="box" pos="%g 0 %g" size="%g %g %g" contype="2" conaffinity="0" mass="0.02" friction="%g 0.005 0.0001" condim="6" rgba="1 .4 .1 1"/>' % (
            side, -sg * g['jt'] / 2, g['jl'] / 2, g['jt'] / 2, g['jw'] / 2, g['jl'] / 2, Ph['mu_grip']))
        if g.get('lip', 0) > 0:
            x.append('<geom name="lip_%s" type="box" pos="%g 0 %g" size="%g %g %g" contype="2" conaffinity="0" mass="0.002" friction="%g 0.005 0.0001" condim="6" rgba="1 .4 .1 1"/>' % (
                side, -sg * (g['jt'] + g['lip'] / 2), g['jl'] - g['liph'] / 2, g['lip'] / 2, g['jw'] / 2, g['liph'] / 2, Ph['mu_grip']))
        x.append('</body>')
    x.append('</body></body></body></body></body>')
    x.append('</worldbody>')
    if Ph.get('pair_solref', 0) > 0:
        x.append('<contact>')
        for k in range(4):
            for jn in ('jaw_a', 'jaw_b'):
                x.append('<pair geom1="rope%d" geom2="%s" condim="6" friction="%g %g %g 0.001 0.001" solref="%g 1" solimp="%g 0.95 %g"/>' % (
                    k, jn, Ph['mu_grip'], Ph['mu_grip'], Ph.get('pair_tors', 0.01), Ph['pair_solref'], Ph.get('pair_dmin', 0.8), Ph.get('pair_width', 0.002)))
        x.append('</contact>')
    kp, kg = Ph['r_kp'], Ph['g_kp']
    x.append('<actuator>')
    for j in ('j_pan', 'j_sh', 'j_el', 'j_wr', 'j_roll'):
        x.append('<position joint="%s" kp="%g" kv="%g" forcerange="%g %g"/>' % (j, kp, Ph['r_kv'], -Ph['r_tmax'], Ph['r_tmax']))
    for side in 'ab':
        x.append('<position joint="j_grip_%s" kp="%g" kv="%g" forcerange="%g %g"/>' % (side, kg, Ph['g_kv'], -Ph['g_tmax'], Ph['g_tmax']))
    x.append('</actuator>')
    x.append('</mujoco>')
    return '\n'.join(x)


def joint_targets(P, j, g):
    """recorded joints (deg) + gripper -> model joint angles (rad)"""
    R = P['robot']
    pan = R['phi0'] - j[..., 0] * D2R
    a1 = -(j[..., 1] - R['o2']) * D2R
    e = (j[..., 2] - R['o3']) * D2R
    w = (j[..., 3] - R['o4']) * D2R
    roll = P['grip']['roll_s'] * (j[..., 4] - P['grip']['roll_o']) * D2R
    gr = P['grip']['g_scale'] * g * D2R + P['grip']['g_off']
    return np.stack([pan, a1, e, w, roll, gr, gr], -1)


class Sim:
    def __init__(s, P, pose):
        s.P = P
        s.xml = build_xml(P, pose)
        s.m = mujoco.MjModel.from_xml_string(s.xml)
        s.d = mujoco.MjData(s.m)
        s.jn = ['j_pan', 'j_sh', 'j_el', 'j_wr', 'j_roll', 'j_grip_a', 'j_grip_b']
        s.qadr = [s.m.jnt_qposadr[s.m.joint(n).id] for n in s.jn]
        s.vadr = [s.m.jnt_dofadr[s.m.joint(n).id] for n in s.jn]
        s.hinge_q = s.m.jnt_qposadr[s.m.joint('hinge').id]
        s.box_id = s.m.body('box').id; s.door_id = s.m.body('door').id
        s.hinge_v = s.m.jnt_dofadr[s.m.joint('hinge').id]
        s.latch_T = P['phys'].get('latch_T', 0.0); s.latch_th = max(P['phys'].get('latch_th', 0.05), 1e-3)

    def step(s):
        # magnetic catch of the door: closing torque that fades with the opening gap (state-dependent force)
        if s.latch_T > 0:
            th = s.d.qpos[s.hinge_q]
            s.d.qfrc_applied[s.hinge_v] = -s.latch_T * max(0.0, 1.0 - th / s.latch_th)
        mujoco.mj_step(s.m, s.d)

    def run(s, t, J, Gr, settle=0.5, callback=None):
        P = s.P; m, d = s.m, s.d
        tgt = joint_targets(P, J, Gr)
        dt = m.opt.timestep
        # initial robot pose
        for k in range(7):
            d.qpos[s.qadr[k]] = tgt[0, k]
        d.ctrl[:] = tgt[0]
        mujoco.mj_forward(m, d)
        # settle with robot fixed at first pose
        nset = int(settle / dt)
        for _ in range(nset):
            s.step()
        out = []
        T = t - t[0]
        tend = T[-1]
        nsteps = int(round(tend / dt))
        fi = 0
        for i in range(nsteps + 1):
            tt = i * dt
            while fi < len(T) and T[fi] <= tt + 1e-9:
                out.append(s.snapshot()); fi += 1
            if fi >= len(T):
                break
            # target: linear interpolation of recorded joints
            k = min(max(np.searchsorted(T, tt) - 1, 0), len(T) - 2)
            a = (tt - T[k]) / max(T[k + 1] - T[k], 1e-9)
            d.ctrl[:] = tgt[k] * (1 - a) + tgt[k + 1] * a
            s.step()
            if callback: callback(s, tt)
        while len(out) < len(T):
            out.append(s.snapshot())
        return out

    def snapshot(s):
        d = s.d
        st = {'qpos': d.qpos.copy()}
        st['xpos'] = d.xpos.copy(); st['xmat'] = d.xmat.copy()
        st['geom_xpos'] = d.geom_xpos.copy(); st['geom_xmat'] = d.geom_xmat.copy()
        return st
