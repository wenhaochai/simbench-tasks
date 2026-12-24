"""MuJoCo simulation: kinematic gripper (from robot.npz) touching free cubes on a table."""
import numpy as np, mujoco
from scipy.spatial.transform import Rotation as R
from scipy.interpolate import CubicSpline
import scene as S

# fitted on the dev videos (dz: table height; dx, dy, gz, droll, dyaw: small calibration shifts of the gripper path)
PARAMS = dict(mu_cube=0.4, mu_table=0.11658427979840667, mu_jaw=0.3169654283660152, mass=0.00594956144924252,
              squeeze=5.021762481230444, kp=1.3052319414457623, fmax=0.29716944714038834,
              tc_table=0.016251146360538267, dr_table=0.1981787009520267, tc_jaw=0.011624513924495119,
              dr_jaw=1.490972748698417, delay=0.016874329260988155, jaw_dx=-0.0035308564658119686,
              move_dx=0.0038751914280723467, half_z=1.044346230993812, dz=-0.00045809578951115475,
              dx=-0.003417142048832292, dy=-7.738663091964339e-06, gz=0.005422876161406133,
              droll=0.032153312043904314, dyaw=0.01547774329108284, roll_fric=0.00033129538554047)

def build(p, cube_pose, black_pose):
    s = S.SIZE / 2
    meshes, fixed, moving = [], [], []
    def add(name, v, lst, dx):
        v = v * [1, 1, p['half_z']] + [dx, 0, 0]
        meshes.append(f'<mesh name="{name}" vertex="{" ".join(f"{a:.6f}" for a in v.ravel())}"/>')
        lst.append(f'<geom type="mesh" mesh="{name}" class="jaw"/>')
    for i, v in enumerate(S.fixed_parts()): add(f'f{i}', v, fixed, p['jaw_dx'])
    add('yoke', S.yoke(), fixed, 0)
    for i, v in enumerate(S.moving_parts()): add(f'm{i}', v, moving, p['move_dx'])
    def cube(name, pose, group, size):
        s = size / 2
        q = R.from_euler('z', pose[2]).as_quat()
        return f'''<body name="{name}" pos="{pose[0]} {pose[1]} {S.Z0 + p['dz'] + s}" quat="{q[3]} {q[0]} {q[1]} {q[2]}"><freejoint/>
<geom type="box" size="{s} {s} {s}" mass="{p['mass'] * (size / S.SIZE) ** 3}" contype="{group}" conaffinity="7" condim="6" friction="{p['mu_cube']} 0.002 {p['roll_fric']}" solref="{p['tc_table']} {p['dr_table']}"/></body>'''
    xml = f'''<mujoco><option timestep="0.002" cone="elliptic" impratio="10" integrator="implicitfast"/>
<default><default class="jaw"><geom contype="4" conaffinity="0" condim="4" priority="2" friction="{p['mu_jaw']} 0.003 0.0001" solref="{p['tc_jaw']} {p['dr_jaw']}" mass="0.002"/></default></default>
<asset>{"".join(meshes)}</asset><worldbody>
<geom name="table" type="plane" size="2 2 .1" pos="0 0 {S.Z0 + p['dz']}" contype="2" conaffinity="1" priority="1" condim="6" friction="{p['mu_table']} 0.002 {p['roll_fric']}" solref="{p['tc_table']} {p['dr_table']}"/>
<body name="grip" gravcomp="1"><freejoint/><inertial pos="0 0 0" mass="20" diaginertia="1 1 1"/>{"".join(fixed)}
<body name="moving" gravcomp="1" pos="{S.PIVOT[0]} {S.PIVOT[1]} {S.PIVOT[2] * 0}"><joint name="jaw" type="hinge" axis="0 0 1" armature="0.0001" damping="0.03"/>{"".join(moving)}</body></body>
{cube("red", cube_pose, 1, S.SIZE)}{cube("black", black_pose, 1, S.BLACK_SIZE) if black_pose is not None else ""}
</worldbody><actuator><position joint="jaw" kp="{p['kp']}" forcerange="{-p['fmax']} {p['fmax']}"/></actuator></mujoco>'''
    return mujoco.MjModel.from_xml_string(xml)

def run(t, joints, gripper, cube_pose, black_pose=None, params=None):
    """one simulation from the first frame to the last. Returns per-frame poses."""
    p = dict(PARAMS, **(params or {}))
    m = build(p, cube_pose, black_pose); d = mujoco.MjData(m)
    t = np.asarray(t, float) - t[0]; n = len(t)
    J = CubicSpline(t, np.asarray(joints, float)) 
    G = np.asarray(gripper, float)
    dt = m.opt.timestep
    ns = int(np.ceil(t[-1] / dt - 1e-6)) + 2
    # gripper pose at every physics step, from the recorded joints (cubic interpolation)
    tq = np.clip(np.arange(ns + 1) * dt - p['delay'], 0.0, t[-1])
    M = S.fk_many(J(tq))
    P = M[:, :3, 3] + [p['dx'], p['dy'], p['gz']]; RR = M[:, :3, :3] @ R.from_euler('y', p['droll']).as_matrix()
    hand = np.array([0, -0.1, 0.0])                                   # dyaw turns the gripper in its jaw plane, about the hand point
    RY = R.from_euler('z', p['dyaw']).as_matrix()
    P = P + np.einsum('nij,j->ni', RR, hand - RY @ hand)
    RR = RR @ RY
    Q = R.from_matrix(RR).as_quat()[:, [3, 0, 1, 2]]
    V = np.diff(P, axis=0) / dt                                                          # linear velocity: world
    Om = R.from_matrix(np.swapaxes(RR[:-1], 1, 2) @ RR[1:]).as_rotvec() / dt             # angular velocity: body
    g_at = np.interp(tq, t, G)
    jid = m.joint('jaw'); qj, vj = jid.qposadr[0], jid.dofadr[0]
    red = m.body('red').id; black = m.body('black').id if black_pose is not None else None
    d.qpos[qj] = S.jaw_angle(g_at[0])
    out = dict(red=[], black=[], grip=[], jaw=[])
    k = 0; step = 0
    while k < n:
        tt = step * dt
        i = min(step, ns - 1)
        d.qpos[0:3] = P[i]; d.qpos[3:7] = Q[i]
        d.qvel[0:3] = V[i]; d.qvel[3:6] = Om[i]
        # the servo is commanded a little further closed than the recorded (blocked) position
        d.ctrl[0] = S.jaw_angle(g_at[i] - p['squeeze'])
        if tt >= t[k] - 1e-9:
            mujoco.mj_forward(m, d)
            out['red'].append(mat(d, red)); out['grip'].append(S.mat(RR[i], P[i])); out['jaw'].append(float(d.qpos[qj]))
            if black is not None: out['black'].append(mat(d, black))
            k += 1
        mujoco.mj_step(m, d); step += 1
    return out

def mat(d, b): return S.mat(d.xmat[b].reshape(3, 3).copy(), d.xpos[b].copy())
