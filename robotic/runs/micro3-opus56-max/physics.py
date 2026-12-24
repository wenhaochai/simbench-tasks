"""MuJoCo model and time stepping. Only robot.npz drives the robot joints; everything else moves by forces."""
import numpy as np, mujoco
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation as Rot
import model as M
from model import P, SIDES, MECH, quat

DTS = 0.001


def fmt(v):
    return ' '.join(f'{float(x):.6g}' for x in np.ravel(v))


def geom_xml(e, pre, extra=''):
    q = quat(e['R'])
    c = 'contype="1" conaffinity="0"' if e['hit'] else 'contype="0" conaffinity="0"'
    return f'<geom name="{pre}{e["name"]}" type="{e["type"]}" size="{fmt(e["size"])}" pos="{fmt(e["pos"])}" quat="{fmt(q)}" material="{e["mat"]}" {c} group="{4 if e["mat"] == "hidden" else 1}" priority="1" solref="{fmt(M.HAND_SOLREF)}" solimp="0.9 0.95 0.002" friction="0.5 0.005 0.0001" {extra}/>'


def arm_xml(side):
    a = P['arms'][side]
    ax, pt, q0 = np.array(a['axis']), np.array(a['point']), np.array(a['q0'])
    S = M.closest(ax[0], pt[0], ax[1], pt[1])
    E = M.closest(ax[2], pt[2], ax[3], pt[3])
    Wp = M.closest(ax[4], pt[4], ax[5], pt[5])
    a7 = pt[6] + ax[6] * np.dot(Wp - pt[6], ax[6])
    links = {k: [] for k in range(1, 8)}
    for e in M.arm_geoms(S, E, Wp, a7, ax):
        links[e['link']].append(geom_xml(e, side + '_'))
    s = f'<body name="{side}_base" pos="{fmt(a["base_t"])}" quat="{fmt(quat(np.array(a["base_R"])))}">'
    for k in range(7):
        s += f'<body name="{side}_l{k+1}" pos="0 0 0"><inertial pos="0 0 0" mass="0.1" diaginertia="1e-3 1e-3 1e-3"/>'
        s += f'<joint name="{side}_j{k+1}" type="hinge" axis="{fmt(ax[k])}" pos="{fmt(pt[k])}" ref="0" armature="1000"/>'
        s += ''.join(links[k + 1])
    Rh = Rot.from_rotvec(a['hand_r']).as_matrix()
    if side == 'right':
        Rh = Rh @ np.diag([-1., -1., 1.])
    s += f'<body name="{side}_hand" pos="{fmt(a["hand_p"])}" quat="{fmt(quat(Rh))}">'
    s += ''.join(geom_xml(e, side + '_') for e in M.hand_geoms())
    for f, sg in (('a', 1), ('b', -1)):
        s += f'<body name="{side}_f{f}" pos="{fmt([sg*M.FINGER_BASE[0], 0, M.FINGER_BASE[1]])}"><inertial pos="0 0 0" mass="0.05" diaginertia="1e-4 1e-4 1e-4"/>'
        s += f'<joint name="{side}_f{f}" type="hinge" axis="0 {sg} 0" armature="1000"/>'
        s += ''.join(geom_xml(e, f'{side}_{f}_') for e in M.finger_geoms(sg))
        s += f'<body name="{side}_t{f}" pos="0 0 {M.FINGER_LEN}"><inertial pos="0 0 0" mass="0.05" diaginertia="1e-4 1e-4 1e-4"/>'
        s += f'<joint name="{side}_t{f}" type="hinge" axis="0 {sg} 0" armature="1000"/>'
        s += ''.join(geom_xml(e, f'{side}_{f}_') for e in M.tip_geoms(sg)) + '</body></body>'
    return s + '</body>' + '</body>' * 7 + '</body>'


def build_xml(pose, mech=None, visual='', assets='', extra_world='', offscreen=''):
    m = dict(MECH)
    m.update(mech or {})
    W, H, T, a, b = M.DW, M.DH, M.DT, M.HA, M.HB
    lx, hz = m['latch_x'], 0.150                       # latch position
    hy, hr, ov = T + 0.020, m['hook_r'], m['hook_r'] + 0.001   # hook edge: depth, radius ; overlap with the pawl
    ya = hy - hr - 0.0001                                  # ridge of the pawl: steep retaining face, 45 deg entry ramp
    zr = hz + hr - ov
    w = [(ya, zr), (ya + m['face'], zr + .012), (ya + m['face'], zr + .016), (ya - .012, zr + .016), (ya - .012, zr + .012)]
    vert = ' '.join(fmt([x, y - ya, z - zr]) for x in (-.012, .012) for y, z in w)
    kx, kl = m['kick_x'], m['kick_len']
    return f'''<mujoco model="microwave">
<compiler angle="radian" autolimits="true"/>
<option timestep="{DTS}" integrator="implicitfast" cone="elliptic" impratio="5" gravity="0 0 -9.81"/>
{offscreen}
<default><geom solref="0.004 1" solimp="0.95 0.99 0.001" friction="0.6 0.005 0.0001" density="500"/></default>
<asset><mesh name="pawl" vertex="{vert}"/>{M.MATERIALS}{assets}</asset>
<worldbody>{extra_world}
 {arm_xml('left')}{arm_xml('right')}
 <body name="microwave" pos="{fmt([pose[0], pose[1], M.ZB])}" euler="0 0 {pose[2]:.6g}">{visual}
  <body name="door" pos="{fmt([a, b, 0])}">
   <joint name="door" type="hinge" axis="0 0 -1" range="-0.006 1.95" frictionloss="{m['hinge_friction']}" damping="{m['hinge_damping']}" solreflimit="0.0025 1" solimplimit="0.98 0.995 0.0005"/>
   <geom name="door_slab" type="box" pos="{fmt([W/2-a, T/2-b, H/2])}" size="{fmt([W/2, T/2, H/2])}" mass="{m['door_mass']}" contype="0" conaffinity="5" rgba="0 0 0 0" friction="0.35 0.005 0.0001" group="3"/>
   <geom name="hook" type="cylinder" pos="{fmt([lx-a, hy-b, hz])}" euler="0 1.5707963 0" size="{hr} 0.008" mass="0.01" contype="2" conaffinity="0" friction="0.05 0.001 0.0001" group="3" rgba="0 0 0 0"/>
  </body>
  <body name="button" pos="{fmt([m['btn_x'], 0, m['btn_z']])}">
   <joint name="button" type="slide" axis="0 1 0" range="0 {m['btn_travel']}" stiffness="{m['btn_k']}" springref="{-m['btn_pre']/m['btn_k']:.6g}" damping="{m['btn_c']}" armature="1.0" solreflimit="0.004 1"/>
   <geom name="button" type="box" pos="0 .004 0" size="{m['btn_hx']} .004 {m['btn_hz']}" mass="0.03" contype="0" conaffinity="1" rgba="0 0 0 0" group="3"/>
  </body>
  <body name="pawl" pos="{fmt([lx, ya, zr])}">
   <joint name="pawl" type="slide" axis="0 0 1" range="0 0.03" stiffness="{m['latch_k']}" springref="{-m['latch_pre']/m['latch_k']:.6g}" damping="{m['latch_c']}" armature="0.02" solreflimit="0.003 1"/>
   <geom name="pawl" type="mesh" mesh="pawl" mass="0.04" contype="0" conaffinity="2" friction="0.05 0.001 0.0001" group="3" rgba="0 0 0 0"/>
  </body>
  <body name="lever" pos="{fmt([m['btn_x'], ya, m['btn_z'] + .03])}"><inertial pos="0 0 0" mass="0.02" diaginertia="1e-6 1e-6 1e-6"/>
   <joint name="lever" type="slide" axis="0 0 1" range="0 0.03" stiffness="20" springref="-0.01" damping="{m['lever_c']}" armature="0.02" solreflimit="0.003 1"/>
  </body>
  <body name="kicker" pos="{fmt([kx, T, 0.06])}">
   <joint name="kicker" type="slide" axis="0 -1 0" range="0 {kl}" ref="0" stiffness="{m['kick_k']}" springref="{kl + m['kick_pre']/m['kick_k']:.6g}" damping="0.5" solreflimit="0.003 1"/>
   <geom name="kicker" type="sphere" pos="0 .005 0" size="0.005" mass="0.02" contype="4" conaffinity="0" friction="0.05 0.001 0.0001" group="3" rgba="0 0 0 0"/>
  </body>
 </body>
</worldbody>
<tendon>
 <fixed name="pull" stiffness="{m['lever_k']}" springlength="{-m['lift_gain']*m['release']:.6g} 10"><joint joint="lever" coef="1"/><joint joint="button" coef="{-m['lift_gain']}"/></fixed>
 <fixed name="lift" limited="true" range="0 10" solreflimit="0.004 1"><joint joint="pawl" coef="1"/><joint joint="lever" coef="-1"/></fixed>
</tendon>
</mujoco>'''


def refine_joints(robot):
    """The kinematic chain was identified from data (rms 0.7 mm); remove the small rest so that the hand is exactly at
    the recorded pose.  Uses the robot recording only.  Skipped where joints and hand pose disagree by more than 3 cm."""
    out = {}
    for s in SIDES:
        a = P['arms'][s]
        ax, pt, q0 = np.array(a['axis']), np.array(a['point']), np.array(a['q0'])
        p0, R0 = np.array(a['hand_p']), Rot.from_rotvec(a['hand_r'])
        Q = np.array(robot[f'joints_{s}'], float)
        Pt, Rt = np.asarray(robot[f'hand_{s}'], float), Rot.from_rotvec(robot[f'hand_rot_{s}'])
        n = len(Q)
        for it in range(3):
            R, t, W, C = Rot.identity(n), np.zeros((n, 3)), [], []
            for k in range(7):
                W.append(R.apply(ax[k])); C.append(R.apply(pt[k]) + t)
                Rk = Rot.from_rotvec(ax[k][None] * (Q[:, k] - q0[k])[:, None])
                t = t + R.apply(pt[k] - Rk.apply(pt[k])); R = R * Rk
            p, e = R.apply(p0) + t, np.zeros((n, 6))
            e[:, :3] = Pt - p
            e[:, 3:] = (Rt * (R * R0).inv()).as_rotvec() * .1
            if it == 0:
                ok = np.linalg.norm(e[:, :3], axis=1) < .03
            J = np.zeros((n, 6, 7))
            for k in range(7):
                J[:, :3, k] = np.cross(W[k], p - C[k]); J[:, 3:, k] = W[k] * .1
            dq = np.einsum('nij,nj->ni', J.transpose(0, 2, 1) @ np.linalg.inv(J @ J.transpose(0, 2, 1) + 1e-6 * np.eye(6)), e)
            Q += np.clip(dq, -.05, .05) * ok[:, None]
        out[s] = Q
    return out


def simulate(robot, pose, mech=None, xml=None, substeps=None):
    """one forward run; returns the model and the state (qpos) at every video frame"""
    mj = mujoco.MjModel.from_xml_string(xml or build_xml(pose, mech))
    d = mujoco.MjData(mj)
    t = np.asarray(robot['t'], float)
    jid, tgt = [], []
    J = refine_joints(robot)
    for s in SIDES:
        q0 = np.array(P['arms'][s]['q0'])
        for k in range(7):
            jid.append(mj.joint(f'{s}_j{k+1}').id)
            tgt.append(J[s][:, k] - q0[k])
        fa = M.finger_angle(robot[f'gripper_{s}'])
        for f in 'ab':
            jid += [mj.joint(f'{s}_f{f}').id, mj.joint(f'{s}_t{f}').id]
            tgt += [fa, -fa]
    qa, va = mj.jnt_qposadr[jid], mj.jnt_dofadr[jid]
    tgt = np.stack(tgt, 1)
    n = int(round((t[-1] - t[0]) / DTS)) + 1
    ts = t[0] + np.arange(n) * DTS
    if len(t) > 1:
        f = PchipInterpolator(t, tgt, axis=0)
        Q, V = f(np.clip(ts, t[0], t[-1])), f.derivative()(np.clip(ts, t[0], t[-1]))
    else:
        Q, V = np.repeat(tgt, n, 0), np.zeros((n, len(jid)))
    fr = np.round((t - t[0]) / DTS).astype(int)
    out = np.zeros((len(t), mj.nq))
    log = np.zeros((len(t), 4))
    D, B, PW, KI = (mj.joint(k).qposadr[0] for k in ('door', 'button', 'pawl', 'kicker'))
    k = 0
    for i in range(n):
        d.qpos[qa] = Q[i]
        d.qvel[va] = V[i]
        while k < len(t) and fr[k] <= i:
            out[k] = d.qpos
            log[k] = d.qpos[D], d.qpos[B], d.qpos[PW], d.qpos[KI]
            k += 1
        mujoco.mj_step(mj, d)
    return mj, out, log
