"""MuJoCo model of the scene and the rollout.

The robot is driven by the recorded joints (forward kinematics of a model fitted to the videos).
Arm links are mocap bodies; the hand is a free body held to a mocap target by a stiff weld
(a little compliance, like servos) and the moving jaw is a force-limited position servo.
The box is a free body on the table, the door hangs on a hinge with a catch, friction and a stop,
and the cord handle swings on a ball joint.  Nothing but contact, friction, gravity and these
internal forces (catch, hinge, cord stiffness) ever moves the object.
"""
import numpy as np, mujoco
from kin import fk, rod

FPS = 10.0
DT = 0.001


def mat2quat(R):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, float).reshape(9))
    return q


def v2s(v):
    return " ".join(f"{float(a):.6g}" for a in np.ravel(v))


def cord_geometry(geo, P):
    """attach point (box frame) and cord end vector at rest"""
    A = np.array([0.0, P['cord_y'], P['cord_z']])
    b = P['cord_dir']
    e = P['cord_len'] * np.array([np.cos(b), 0.0, -np.sin(b)])
    return A, e


def cord_rest_angle(P):
    """how far the handle hangs below its spring's neutral direction, box level (spring against gravity)"""
    arm = 0.8 * P['cord_len']          # centre of mass of the cord body, as in build_xml
    phi = 0.0
    for _ in range(30):
        phi += 0.5 * (P['cord_mass'] * 9.81 * arm * np.cos(P['cord_dir'] + phi) / P['cord_stiff'] - phi)
    return phi


def build_xml(calib, geo, P, box_q):
    W, H, Dp, t = geo['W'], geo['H'], geo['Dp'], geo['tw']
    R = rod(np.asarray(box_q[:3], float))
    # box geoms (box frame: x out of the front, y from the near side to the far side, z up)
    parts = [((-Dp, 0, 0), (0, t, H)), ((-Dp, W - t, 0), (0, W, H)), ((-Dp, t, 0), (0, W - t, geo['zb'])),
             ((-Dp, t, geo['zs0']), (0, W - t, geo['zs1'])), ((-Dp, t, geo['zt']), (0, W - t, H)),
             ((-Dp, t, geo['zb']), (-Dp + 0.005, W - t, geo['zt'])), ((-0.012, t, geo['zb']), (-0.003, W - t, geo['zs0']))]
    box = ""
    for lo, hi in parts:
        lo, hi = np.array(lo), np.array(hi)
        box += f'<geom class="box" type="box" pos="{v2s((lo+hi)/2)}" size="{v2s((hi-lo)/2)}"/>\n'
    # four feet carry the box on the table; front and back may grip it differently
    rf = 0.004
    for x, mu in ((-rf, P['mu_front']), (-Dp + rf, P['mu_back'])):
        for y in (rf, W - rf):
            box += (f'<geom type="sphere" size="{rf}" pos="{x:.5f} {y:.5f} {rf-0.0006}" contype="2" conaffinity="1" '
                    f'friction="{mu} 0.005 0.0001" priority="3" condim="3" mass="0" solref="{P["table_solref"]} 1" solimp="0.95 0.99 0.001"/>\n')
    mb = P['box_mass']
    ib = mb / 12 * np.array([W**2 + H**2, Dp**2 + H**2, Dp**2 + W**2])
    com = np.array([P['box_xc'], W / 2 + P.get('box_yc', 0.0), P['box_zc']])
    ib = ib * np.array([1.0, 1.0, P.get('box_iz', 1.0)])
    hinge = np.array([geo['hx'], 0, geo['hz']])
    xf, td = geo['xf'], geo['td']
    pc = np.array([xf - td / 2, (geo['y0'] + geo['y1']) / 2, (geo['z0'] + geo['z1']) / 2]) - hinge
    ps = np.array([td / 2, (geo['y1'] - geo['y0']) / 2, (geo['z1'] - geo['z0']) / 2])
    md = P['door_mass']
    a = P['door_balance']
    dcom = np.array([-P['door_r'] * np.sin(a), (geo['y0'] + geo['y1']) / 2, P['door_r'] * np.cos(a)])
    k2 = P['door_k']**2
    A, e = cord_geometry(geo, P)
    hl, rc = P['bar_half'], P['bar_radius']
    cm = P['cord_mass']
    # the pinched strand of the loop: a short rod, tilted in the x-z plane (0 = upright)
    tilt = P.get('bar_tilt', 0.0)
    axis = np.array([np.sin(tilt), 0.0, np.cos(tilt)])
    # jaws in the hand frame (x forward, y pivot axis, z jaw opening direction)
    piv = np.asarray(calib['P'])
    jf = np.array(P['jaw_f'], float)
    jm = np.array(P['jaw_m'], float)
    off = np.array([P['hand_dx'], P['hand_dy'], P['hand_dz']])
    jf = jf + off
    jm = jm + off
    r1, r2 = P['jaw_r_tip'], P['jaw_r_root']

    def jaw(pts, origin, cls):
        tip, mid, root = pts
        tip2 = tip + 0.55 * (mid - tip)
        s = f'<geom class="{cls}" type="capsule" size="{r1}" fromto="{v2s(tip-origin)} {v2s(tip2-origin)}"/>\n'
        s += f'<geom class="{cls}" type="capsule" size="{(r1+r2)/2}" fromto="{v2s(tip2-origin)} {v2s(mid-origin)}"/>\n'
        s += f'<geom class="{cls}" type="capsule" size="{r2}" fromto="{v2s(mid-origin)} {v2s(root-origin)}"/>\n'
        return s

    pv = piv + off
    fixed = jaw(jf, np.zeros(3), "jaw")
    moving = jaw(jm, pv, "jaw")
    hand_box = f'<geom class="jaw" type="box" pos="{v2s(np.array([0.022, 0.012, -0.004])+off)}" size="0.026 0.020 0.026"/>'
    arm = ""
    for nm, L in (("l1", calib['L1']), ("l2", calib['L2']), ("l3", 0.04)):
        arm += f'<body name="{nm}" mocap="true"><geom class="arm" type="capsule" size="0.017 {max(L/2-0.015,0.005):.4f}"/></body>\n'
    xml = f"""<mujoco>
<option timestep="{DT}" integrator="implicitfast" cone="elliptic" impratio="{P['impratio']}" iterations="50"/>
<default>
  <default class="box"><geom contype="2" conaffinity="1" friction="0.5 0.005 0.0001" mass="0"/></default>
  <default class="jaw"><geom contype="16" conaffinity="15" friction="{P['mu_jaw']} 0.01 0.0002" condim="4" mass="0" priority="2" solref="{P['jaw_solref']} 1" solimp="0.95 0.99 0.001"/></default>
  <default class="arm"><geom contype="32" conaffinity="7" friction="0.4 0.005 0.0001"/></default>
</default>
<worldbody>
 <geom name="table" type="plane" size="3 3 0.1" contype="1" conaffinity="0" priority="0" friction="0.4 0.005 0.0001"/>
 <body name="box" pos="{v2s(box_q[3:])}" quat="{v2s(mat2quat(R))}">
  <freejoint name="boxfree"/>
  <inertial pos="{v2s(com)}" mass="{mb}" diaginertia="{v2s(ib)}"/>
  {box}
  <body name="door" pos="{v2s(hinge)}">
   <joint name="hinge" type="hinge" axis="0 1 0" limited="true" range="0 {np.degrees(P['door_stop'])}" damping="{P['hinge_damp']}" frictionloss="{P['hinge_friction']}" armature="1e-5" solreflimit="0.004 1"/>
   <inertial pos="{v2s(dcom)}" mass="{md}" diaginertia="{v2s([md*(k2+0.0035), md*k2, md*0.0035])}"/>
   <geom type="box" pos="{v2s(pc)}" size="{v2s(ps)}" contype="4" conaffinity="0" friction="0.4 0.005 0.0001" mass="0"/>
   <body name="cord" pos="{v2s(A-hinge)}">
    <joint name="cord" type="ball" stiffness="{P['cord_stiff']}" damping="{P['cord_damp']}" armature="2e-6"/>
    <inertial pos="{v2s(e*0.8)}" mass="{cm}" diaginertia="{cm*4e-4} {cm*1e-4} {cm*4e-4}"/>
    <geom name="bar" type="capsule" size="{rc}" fromto="{v2s(e+hl*axis)} {v2s(e-hl*axis)}" contype="8" conaffinity="0" friction="0.8 0.005 0.0001" mass="0"/>
   </body>
  </body>
 </body>
 {arm}
 <body name="target" mocap="true"/>
 <body name="hand">
  <freejoint name="handfree"/>
  <inertial pos="0.04 0.01 0" mass="0.25" diaginertia="3e-4 4e-4 4e-4"/>
  {hand_box}
  {fixed}
  <body name="mjaw" pos="{v2s(pv)}">
   <joint name="grip" type="hinge" axis="0 1 0" damping="{P['grip_damp']}" armature="5e-5"/>
   <inertial pos="0.03 0 -0.01" mass="0.03" diaginertia="2e-5 3e-5 2e-5"/>
   {moving}
  </body>
 </body>
</worldbody>
<equality><weld name="servo" body1="target" body2="hand" solref="{P['weld_tc']} 1" solimp="0.97 0.99 0.001" torquescale="1"/></equality>
<contact><exclude body1="hand" body2="mjaw"/></contact>
<actuator><position name="grip" joint="grip" kp="{P['grip_kp']}" forcelimited="true" forcerange="{-P['grip_torque']} {P['grip_torque']}"/></actuator>
</mujoco>"""
    return xml


def robot_states(calib, traj, times, P):
    """forward kinematics at simulation times; video frame k shows the joints at k + tau"""
    idx = np.arange(len(traj['t']), dtype=float)
    t_rec = np.asarray(traj['t'], float)
    f = np.interp(times, t_rec, idx) if len(t_rec) > 1 else times * FPS
    f = f + calib['tau'] + P['tau_extra']
    J = np.stack([np.interp(f, idx, traj['joints'][:, c]) for c in range(5)], 1)
    g = np.interp(f, idx, traj['gripper'])
    par = {k: (np.array(v) if isinstance(v, list) else v) for k, v in calib.items() if k != 'sg'}
    K = fk(par, calib['sg'], J * par['ks'], g)
    return K, g


def rollout(calib, geo, P, box_q, traj):
    """simulate the whole trajectory; returns per video frame states (dict of arrays)"""
    t_rec = np.asarray(traj['t'], float)
    N = len(t_rec)
    model = mujoco.MjModel.from_xml_string(build_xml(calib, geo, P, box_q))
    data = mujoco.MjData(model)
    steps = int(round((t_rec[-1] - t_rec[0]) / DT))
    times = t_rec[0] + np.arange(steps + 1) * DT
    K, g = robot_states(calib, traj, times, P)
    H = K['H']
    off = np.array([P['hand_dx'], P['hand_dy'], P['hand_dz']])
    O = K['O']
    quat = np.array([mat2quat(h) for h in H])
    # jaw servo target: the recorded opening, a little further closed so that it presses
    sg = calib['sg']['sg']
    grip_t = sg * calib['kg'] * (g - P['squeeze']) + calib['og']
    links = []
    for a, b in ((K['S'], K['E']), (K['E'], K['W']), (K['W'], K['O'])):
        mid = (a + b) / 2
        d = b - a
        d = d / (np.linalg.norm(d, axis=1, keepdims=True) + 1e-12)
        q = np.stack([1 + d[:, 2], -d[:, 1], d[:, 0], np.zeros(len(d))], 1)
        q /= np.linalg.norm(q, axis=1, keepdims=True) + 1e-12
        links.append((mid, q))

    def mid_id(name):
        return model.body_mocapid[model.body(name).id]

    ids = [mid_id(n) for n in ("l1", "l2", "l3")]
    tid = mid_id("target")
    model.body_gravcomp[model.body("hand").id] = 1
    model.body_gravcomp[model.body("mjaw").id] = 1
    hadr = model.joint("handfree").qposadr[0]
    gadr = model.joint("grip").qposadr[0]
    hinge_q = model.joint("hinge").qposadr[0]
    hinge_v = model.joint("hinge").dofadr[0]
    cord_q = model.joint("cord").qposadr[0]
    box_adr = model.joint("boxfree").qposadr[0]
    data.qpos[hadr:hadr + 3] = O[0]
    data.qpos[hadr + 3:hadr + 7] = quat[0]
    data.qpos[gadr] = sg * calib['kg'] * g[0] + calib['og']
    # the cord starts hanging at rest, as the first frame shows it
    data.qpos[cord_q:cord_q + 4] = mat2quat(rod(np.array([0.0, cord_rest_angle(P), 0.0])))
    data.mocap_pos[tid] = O[0]
    data.mocap_quat[tid] = quat[0]
    for (mid, q), i in zip(links, ids):
        data.mocap_pos[i] = mid[0]
        data.mocap_quat[i] = q[0]
    # the weld keeps the hand exactly on the target
    eq = model.equality("servo").id
    model.eq_data[eq, 0:3] = 0
    model.eq_data[eq, 3:6] = 0
    model.eq_data[eq, 6:10] = [1, 0, 0, 0]
    mujoco.mj_forward(model, data)

    frame_steps = np.clip(np.round((t_rec - t_rec[0]) / DT).astype(int), 0, steps)
    out = {k: [] for k in ('box_p', 'box_R', 'theta', 'cord_R', 'frame_step', 'jaw', 'hand_p', 'hand_R')}
    fi = 0
    box_id, hand_id, cord_id = model.body("box").id, model.body("hand").id, model.body("cord").id
    Tc, thc = P['catch_torque'], P['catch_angle']
    for s in range(steps + 1):
        while fi < N and frame_steps[fi] == s:
            mujoco.mj_kinematics(model, data)
            out['box_p'].append(data.xpos[box_id].copy())
            out['box_R'].append(data.xmat[box_id].reshape(3, 3).copy())
            out['theta'].append(data.qpos[hinge_q])
            out['cord_R'].append(rod_q(data.qpos[cord_q:cord_q + 4]))
            out['jaw'].append(data.qpos[gadr])
            out['hand_p'].append(data.xpos[hand_id].copy())
            out['hand_R'].append(data.xmat[hand_id].reshape(3, 3).copy())
            out['frame_step'].append(s)
            fi += 1
        if fi >= N:
            break
        data.mocap_pos[tid] = O[s]
        data.mocap_quat[tid] = quat[s]
        for (mid, q), i in zip(links, ids):
            data.mocap_pos[i] = mid[s]
            data.mocap_quat[i] = q[s]
        data.ctrl[0] = grip_t[s]
        # catch of the door: an internal torque of the hinge, gone once the door has left it
        th = data.qpos[hinge_q]
        x = th / thc
        data.qfrc_applied[hinge_v] = -Tc * np.exp(-x * x)
        mujoco.mj_step(model, data)
        if not np.isfinite(data.qpos).all():
            break
    while fi < N:  # only if the integration blew up
        for k in out:
            out[k].append(out[k][-1])
        fi += 1
    out = {k: np.array(v) for k, v in out.items()}
    out['K'] = {k: v[out['frame_step']] for k, v in K.items() if isinstance(v, np.ndarray) and len(v) == len(times)}
    out['warnings'] = int(sum(w.number for w in data.warning))
    return out


def rod_q(q):
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, q)
    return R.reshape(3, 3)
