"""Builds the MuJoCo model of the scene: table, toy racket, ball and two 12-joint hands."""
import json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
G = json.load(open(os.path.join(HERE, 'geom.json')))
PHYS = json.load(open(os.path.join(HERE, 'phys.json')))


def rot(a, q):
    a = np.asarray(a, float); x, y, z = a / np.linalg.norm(a)
    c, s = np.cos(q), np.sin(q); C = 1 - c
    return np.array([[c + x * x * C, x * y * C - z * s, x * z * C + y * s],
                     [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
                     [z * x * C - y * s, z * y * C + x * s, c + z * z * C]])


def quat(R):
    import mujoco
    q = np.zeros(4); mujoco.mju_mat2Quat(q, np.asarray(R, float).ravel()); return q


def s(v):
    return ' '.join('%.6g' % x for x in np.atleast_1d(v))


# finger bases in the palm frame of the right hand (x: index side, -y: palm side, z: fingers), metres
FINGERS = {'index': ([0.0265, -0.0065, 0.1077], (4, 5)), 'mid': ([0.004, -0.0065, 0.1082], (6, 7)),
           'ring': ([-0.016, -0.0065, 0.1052], (8, 9)), 'pinky': ([-0.036, -0.0065, 0.1022], (10, 11))}
L1, LT = 0.0558, 0.022          # finger link lengths


def hand_xml(side, ph):
    left = side == 'left'
    D = np.diag([-1., 1, 1]) if left else np.eye(3)          # mirror the local x axis for the left hand
    M = np.diag([1., -1, 1]) if left else np.eye(3)
    P = lambda p: s(D @ np.asarray(p, float))
    A = lambda a: s(-(D @ np.asarray(a, float)) if left else np.asarray(a, float))   # axes are pseudo-vectors
    r, p, y = G['rpy']
    B = rot([0, 0, 1], y) @ rot([0, 1, 0], p) @ rot([1, 0, 0], r) @ np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.]])
    side_off = np.array(G['side_left']) * (1 if left else -1)
    o = M @ np.array(G['base']) + side_off
    BL = M @ B @ D
    dp, dr = np.array(ph['d_' + side]), np.array(ph['r_' + side])        # fitted mount correction (right-hand axes)
    o = o + BL @ D @ dp
    BL = BL @ D @ rot([1, 0, 0], dr[0]) @ rot([0, 1, 0], dr[1]) @ rot([0, 0, 1], dr[2]) @ D
    n = side[0]
    gc = 'class="rob"'
    rf = ph['finger_r_' + side]; rth = ph['thumb_r_' + side]; th = G['thumb']; ax0 = np.array(th['a0']) + [*ph['thumb_ax_' + side], 0]
    x = [f'<body name="{n}H" gravcomp="1"><freejoint name="{n}H"/><inertial pos="0 0 0" mass="60" diaginertia="2 2 2"/>',
         f'<body name="{n}palm" pos="{s(o)}" quat="{s(quat(BL))}" gravcomp="1">',
         f'<geom {gc} name="{n}palm" type="box" pos="{P([-0.004, 0.001, 0.050])}" size="0.040 0.0135 0.050"/>']
    for f, (b, _) in FINGERS.items():
        if f == 'index':                                     # the index finger also has a side-swing joint
            b = [0, 0, 0.0178]
            x.append(f'<body name="{n}index0" pos="{P([0.0265, -0.0065, 0.0899])}" gravcomp="1"><inertial pos="0 0 0" mass="0.01" diaginertia="1e-5 1e-5 1e-5"/><joint class="fin" name="{n}index0" axis="{A([0, 1, 0])}"/>')
        x += [f'<body name="{n}{f}1" pos="{P(b)}" gravcomp="1"><joint class="fin" name="{n}{f}1" axis="{A([1, 0, 0])}"/>',
              f'<geom {gc} name="{n}{f}1" type="capsule" fromto="0 0 0.004 0 0 {L1}" size="{rf}"/>',
              f'<body name="{n}{f}2" pos="0 0 {L1}" gravcomp="1"><joint class="fin" name="{n}{f}2" axis="{A([1, 0, 0])}"/>',
              f'<geom {gc} name="{n}{f}2" type="capsule" fromto="0 0 0 0 0 {LT}" size="{rf - 0.0005}"/></body></body>' + ('</body>' if f == 'index' else '')]
    u = np.array(th['u']); u = u / np.linalg.norm(u)
    x += [f'<body name="{n}thumb0" pos="{P(th["p0"])}" gravcomp="1"><joint class="fin" name="{n}thumb0" axis="{A(ax0)}"/>',
          f'<geom {gc} name="{n}thumb0" type="capsule" fromto="0 0 0 {P(th["p1"])}" size="0.012" contype="0"/>',
          f'<body name="{n}thumb1" pos="{P(th["p1"])}" gravcomp="1"><joint class="fin" name="{n}thumb1" axis="{A(th["a1"])}"/>',
          f'<geom {gc} name="{n}thumb1" type="capsule" fromto="0 0 0 {P(u * th["L2"])}" size="{rth}"/>',
          f'<body name="{n}thumb2" pos="{P(u * th["L2"])}" gravcomp="1"><joint class="fin" name="{n}thumb2" axis="{A(th["a1"])}"/>',
          f'<geom {gc} name="{n}thumb2" type="capsule" fromto="0 0 0 {P(u * (th["L3"] - 0.004))}" size="{rth}"/>',
          '</body></body></body></body></body>']
    act = []
    for f in FINGERS:
        for k in (1, 2):
            act.append(f'<position class="fin" name="{n}{f}{k}" joint="{n}{f}{k}"/>')
    act.append(f'<position class="fin" name="{n}index0" joint="{n}index0"/>')
    for k in (0, 1, 2):
        act.append(f'<position class="fin" name="{n}thumb{k}" joint="{n}thumb{k}"/>')
    return '\n'.join(x), '\n'.join(act)


def rim_angles(n=36):
    return np.linspace(0, 2 * np.pi, n, endpoint=False)


def build_xml(ph=PHYS):
    R, rb = G['R'], G['rb']; rt = 0.0088 * R / 0.1
    hx, ax = zip(*(hand_xml(sd, ph) for sd in ('left', 'right')))
    rim = []
    a = rim_angles()
    for i in range(len(a)):
        p, q = a[i], a[(i + 1) % len(a)]
        rim.append(f'<geom class="rac" type="capsule" fromto="{s([R*np.cos(p), R*np.sin(p), 0, R*np.cos(q), R*np.sin(q), 0])}" size="{rt:.5f}" mass="{ph["m_rim"]/len(a):.6f}"/>')
    neck = []
    for sg in (1, -1):
        pts = np.array([[-1.50, .06], [-1.28, .10], [-1.08, .26], [-.88, .50]]) * [1, sg] * R
        for k in range(3):
            neck.append(f'<geom class="rac" type="capsule" fromto="{s([*pts[k], 0, *pts[k+1], 0])}" size="{rt:.5f}" mass="{ph["m_neck"]/6:.6f}"/>')
    rg, gz = ph['grip_r'], ph['grip_z']; y0, y1 = G['edge']
    # flattened grip (0.035 m wide, 2 * grip_r thick): two parallel capsules
    grip = ''.join(f'<geom class="rac" name="{n}" type="capsule" fromto="{-1.62*R:.5f} {sg*(ph["grip_hw"]-rg):.5f} {gz} {-2.40*R:.5f} {sg*(ph["grip_hw"]-rg):.5f} {gz}" size="{rg}" mass="{ph["m_grip"]/2}" condim="6" priority="1" friction="{ph["mu_grip"]} {ph["mu_grip_t"]} {ph["roll_grip"]}" solref="{ph["sr_grip"]} 1" solimp="0.7 0.95 {ph["grip_w"]}"/>'
                   for n, sg in (('grip', 1), ('gripb', -1)))
    return f'''<mujoco model="racket_and_ball">
<compiler angle="radian"/>
<option timestep="{ph['dt']}" integrator="implicitfast" cone="elliptic" impratio="{ph['impratio']}" iterations="{ph['iters']}" tolerance="1e-9" gravity="{s(np.array([ph['gx'], ph['gy'], -1.]) / np.linalg.norm([ph['gx'], ph['gy'], 1.]) * 9.81)}"/>
<size memory="64M"/>
<default>
 <default class="rob"><geom contype="1" conaffinity="0" condim="4" friction="{ph['mu_rob']} {ph['mu_rob_t']} 0.0001" solref="{ph['sr_rob']} 1" solimp="0.8 0.97 0.004" mass="0.02" group="1"/></default>
 <default class="rac"><geom contype="2" conaffinity="5" condim="4" friction="{ph['mu_rac']} 0.005 {ph['roll_rac']}" solref="{ph['sr_rac']} {ph['dr_rac']}" solimp="0.9 0.98 0.002" group="2"/></default>
 <default class="fin"><joint type="hinge" armature="0.0004" damping="0.004"/><position kp="{ph['kp']}" kv="{ph['kv']}" forcerange="-{ph['tau']} {ph['tau']}"/></default>
</default>
<worldbody>
 <geom name="table" type="box" size="0.45 {(y1-y0)/2:.4f} 0.02" pos="0.75 {(y1+y0)/2:.4f} {G['table_z']-0.02}" contype="4" conaffinity="0" condim="6" friction="{ph['mu_table']} 0.005 {ph['roll_table']}" solref="0.008 1" group="3"/>
 <geom name="floor" type="plane" size="3 3 .1" pos="0 0 {G['table_z']-0.75}" contype="4" conaffinity="0" condim="6" friction="0.6 0.005 0.0008" solref="0.008 1" group="3"/>
 <body name="racket" pos="0.6 0.05 {G['table_z'] + 0.02}"><freejoint name="racket"/>
  {''.join(rim)}{''.join(neck)}
  <geom class="rac" name="net" type="cylinder" size="{0.955*R:.5f} 0.0008" pos="0 0 {ph['net_z']}" mass="{ph['m_net']}" condim="6" priority="2" friction="{ph['mu_net']} 0.003 {ph['roll_net']}" solref="{ph['sr_net']} {ph['dr_net']}" solimp="{ph['si_net0']} 0.95 {ph['net_w']}"/>
  {grip}
  <geom class="rac" name="butt" type="sphere" pos="{-2.40*R:.5f} 0 {gz}" size="{rg}" mass="0.004" contype="0" conaffinity="0"/>
 </body>
 <body name="ball" pos="0.6 -0.1 {G['table_z'] + rb}"><freejoint name="ball"/>
  <geom name="ball" type="sphere" size="{rb}" mass="{ph['m_ball']}" contype="0" conaffinity="7" condim="6" friction="{ph['mu_ball']} {ph['mu_ball_t']} {ph['roll_ball']}" solref="{ph['sr_ball']} {ph['dr_ball']}" solimp="0.6 0.95 {ph['ball_w']}" group="4"/>
 </body>
 {hx[0]}
 {hx[1]}
</worldbody>
<actuator>
{ax[0]}
{ax[1]}
</actuator>
</mujoco>'''


def joint_targets(fingers, side, ph=PHYS):
    """recorded 12 finger angles -> targets of our joints in actuator order (index1.. pinky2, index0, thumb0..2)"""
    q = np.asarray(fingers, float)
    cl = ph['squeeze_' + side]; ts = ph['thumb_sq_' + side]
    th = G['thumb']
    cols = []
    g1, g2 = ph['finger_gain_' + side]                              # linear calibration of the recorded angles: gain and offset
    for (f, (_, (a, b))), of in zip(FINGERS.items(), ph['finger_off_' + side]):
        cols += [(1 + g1) * q[..., a] + cl + of, (1 + g2) * q[..., b] + cl + of]
    cols += [q[..., 3], q[..., 0] + th['q0'] + ts[0], q[..., 1] + th['q1'] + ts[1], q[..., 2]]
    return np.stack(cols, -1)
