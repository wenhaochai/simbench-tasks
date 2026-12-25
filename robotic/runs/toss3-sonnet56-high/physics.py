"""Rigid-body simulation (MuJoCo). The gripper is the only prescribed body: at every step its pose and velocity
are set from the recorded joints, and its moving jaw is a torque-limited position servo. The two cubes are free
bodies that move only through MuJoCo's contact, friction and gravity forces."""
import numpy as np
import mujoco
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.spatial.transform import Rotation as R
import scene as S

FPS = 30.0

# fitted physics parameters (see NOTES.md)
DEFAULT = dict(
    cube=0.0304,            # edge of the red cube (m), measured from the dev videos
    black=0.0193,           # edge of the black cube (m), measured
    mass=0.02,              # kg
    chamfer=0.00448095,          # bevel of the red cube's edges (m)
    inertia=0.803048,            # rotational inertia relative to a solid cube
    mu_grip=0.532387, mu_table=0.1, mu_cube=0.5,
    tors_grip=0.000822481, tors_table=0.001, roll_table=0.002,
    tc_grip=0.0028, dr_grip=1.48469,      # contact time constant (s) and damping ratio
    tc_table=0.00750489, dr_table=0.522141,
    squeeze=0.0252543,           # rad the jaw servo is commanded beyond the recorded angle
    jlead=0.0111509,              # frames the jaw command runs ahead of the recorded jaw position (stalled servo)
    kp=8.13151,                 # jaw servo stiffness (Nm/rad)
    sd_table=0.98, sw_table=0.00134259,    # table contact impedance: start value and width (m)
    sw_grip=0.00140585,          # the same width for the jaws
    force=0.408273,              # jaw servo torque limit (Nm)
    impratio=10.0,          # friction-to-normal impedance ratio of the contact solver
    armature=0.0002,        # reflected inertia of the jaw servo (kg m^2)
    nsub=24,                # physics steps per video frame
    lag=-1.04792,
    zt=S.TABLE_Z,
    gx=0.00652126, gy=0.00166527, gz=0.00220033,  # gripper calibration offset in the gripper frame (m)
    roll=0.0975133,               # extra wrist roll calibration (rad)
    fx=0.00468853, mx=0.00473769,         # sideways (pivot-axis) offsets of the two fingers (m)
    fz=0.00231332, ftilt=0.0543381,      # position and slope of the fixed finger's inner face
    wx=0.00900052,  # half width of the fingers (m)
    jaw_off=-0.00696858,            # calibration of the jaw angle (rad)
    tip=0.00397416,                # extra finger length (m)
    tooth=0.00100266,           # height of the ridge near each finger tip (m)
)


def robot_path(t, joints, gripper, P):
    """Gripper pose at every physics step. Video frame k <-> recorded time index k + lag."""
    nsub = int(P['nsub'])
    n = len(t)
    idx = np.arange(n, dtype=float)
    steps = (n - 1) * nsub + 1
    tau = np.clip(np.arange(steps) / nsub + P['lag'], 0, n - 1)
    if n > 2:
        q = CubicSpline(idx, joints, axis=0, bc_type='clamped')(tau)
        g = PchipInterpolator(idx, gripper)(tau)
    else:
        q = np.stack([np.interp(tau, idx, joints[:, j]) for j in range(joints.shape[1])], 1)
        g = np.interp(tau, idx, gripper)
    frames, hand = S.chain(q, S.ROLL0 + P['roll'])
    Rm = frames[4][0]
    pos = hand + Rm @ np.array([P['gx'], P['gy'], P['gz']])
    quat = R.from_matrix(Rm).as_quat()[:, [3, 0, 1, 2]]
    for i in range(1, len(quat)):
        if quat[i] @ quat[i - 1] < 0:
            quat[i] = -quat[i]
    h = 1.0 / FPS / nsub
    vel = np.zeros_like(pos); vel[:-1] = (pos[1:] - pos[:-1]) / h
    rv = R.from_matrix(np.swapaxes(Rm[:-1], 1, 2) @ Rm[1:]).as_rotvec() / h
    angvel = np.zeros_like(pos); angvel[:-1] = rv         # in the body frame, as MuJoCo wants it
    gc = np.interp(np.clip(tau + P['jlead'], 0, n - 1), idx, gripper)
    jaw = S.jaw_angle(g) + P['jaw_off']
    cmd = S.jaw_angle(gc) + P['jaw_off']
    return dict(pos=pos, quat=quat, vel=vel, angvel=angvel, jaw=jaw, cmd=cmd, R=Rm, h=h, nsub=nsub, q=q, g=g)


def finger_boxes(P):
    """Collision boxes of the two jaws as (name, centre, half sizes, tilt about x). Fixed jaw in the gripper
    frame, moving jaw in the frame of its pivot at jaw angle 0."""
    wx, tip, th, fx, mx = P['wx'], P['tip'], P['tooth'], P['fx'], P['mx']
    zf, a = -0.0220 + P['fz'], P['ftilt']     # inner face of the fixed finger at y = 0, and its slope
    ca, sa = np.cos(a), np.sin(a)

    def tilted(y, z):                         # a point given relative to the sloping inner face
        return (fx, y * ca - z * sa, zf + y * sa + z * ca)

    fixed = [
        ('f_base', tilted(-0.0320, -0.0060), (wx + 0.0020, 0.0170, 0.0060), a),
        ('f_tip', tilted((-0.0150 + 0.0190 + tip) / 2, -0.0035), (wx, (0.0190 + tip + 0.0150) / 2, 0.0035), a),
        ('f_tooth', tilted(0.0135 + tip, th / 2 - 0.0008), (wx * 0.8, 0.0030, th / 2 + 0.0008), a),
        ('bridge', (0, -0.0610, -0.0235), (0.0140, 0.0110, 0.0200), 0.0),
    ]
    moving = [
        ('m_base', (mx / 2, 0.0110, 0.0005), (wx + 0.0020, 0.0130, 0.0095), 0.0),
        ('m_finger', (mx, (0.0230 + 0.0810 + tip) / 2, 0.0005), (wx, (0.0810 + tip - 0.0230) / 2, 0.0045), 0.0),
        ('m_tooth', (mx, 0.0775 + tip, -0.0040 - th / 2 + 0.0008), (wx * 0.8, 0.0040, th / 2 + 0.0008), 0.0),
    ]
    return fixed, moving


def build_model(P, with_black, h):
    c = P['cube'] / 2
    fixed, moving = finger_boxes(P)
    m = P['mass']

    def geoms(lst):
        return ''.join(f'<geom name="{n}" type="box" pos="{p[0]} {p[1]} {p[2]}" size="{s[0]} {s[1]} {s[2]}" '
                       f'axisangle="1 0 0 {a * 180 / np.pi}" contype="0" conaffinity="0"/>' for n, p, s, a in lst)

    def pair(a, b, mu, tors, roll, tc, dr, dim, d0=0.95, width=0.001):
        return (f'<pair geom1="{a}" geom2="{b}" condim="{dim}" friction="{mu} {mu} {tors} {roll} {roll}" '
                f'solref="{tc} {dr}" solimp="{d0} 0.99 {width}"/>')

    asset = ''
    I = P['inertia'] * m * (2 * c) ** 2 / 6
    if P['chamfer'] > 1e-4:
        e = c - P['chamfer']
        verts = []
        for sx in (-1, 1):
            for sy in (-1, 1):
                for sz in (-1, 1):
                    verts += [(sx * c, sy * e, sz * e), (sx * e, sy * c, sz * e), (sx * e, sy * e, sz * c)]
        asset = '<asset><mesh name="red" vertex="' + ' '.join(f'{v:.6f}' for p in verts for v in p) + '"/></asset>'
        red_geom = '<geom name="red" type="mesh" mesh="red" contype="0" conaffinity="0"/>'
    else:
        red_geom = f'<geom name="red" type="box" size="{c} {c} {c}" contype="0" conaffinity="0"/>'
    pairs = pair('table', 'red', P['mu_table'], P['tors_table'], P['roll_table'], P['tc_table'], P['dr_table'], 6, P['sd_table'], P['sw_table'])
    for n, _, _, _ in fixed + moving:
        pairs += pair(n, 'red', P['mu_grip'], P['tors_grip'], 0.0001, P['tc_grip'], P['dr_grip'], 4, 0.95, P['sw_grip'])
    black = ''
    if with_black:
        b = P['black'] / 2
        black = (f'<body name="black" pos="0 -0.6 {P["zt"] + b}"><freejoint name="black"/>'
                 f'<geom name="black" type="box" size="{b} {b} {b}" mass="{m * (b / c) ** 3}" contype="0" conaffinity="0"/></body>')
        pairs += pair('table', 'black', P['mu_table'], P['tors_table'], P['roll_table'], P['tc_table'], P['dr_table'], 6, P['sd_table'], P['sw_table'])
        pairs += pair('red', 'black', P['mu_cube'], 0.001, 0.0001, 0.004, 0.8, 4)
        for n, _, _, _ in fixed + moving:
            pairs += pair(n, 'black', P['mu_grip'], 0.001, 0.0001, P['tc_grip'], P['dr_grip'], 4)
    kv = 2.0 * np.sqrt(P['kp'] * P['armature'])         # critically damped jaw servo
    xml = f"""<mujoco>
<option timestep="{h}" integrator="implicitfast" cone="elliptic" impratio="{P['impratio']}" iterations="50" gravity="0 0 -9.81"/>
{asset}
<worldbody>
  <geom name="table" type="plane" pos="0 0 {P['zt']}" size="2 2 0.1" contype="0" conaffinity="0"/>
  <body name="red" pos="0 -0.2 {P['zt'] + c}"><freejoint name="red"/>
    <inertial pos="0 0 0" mass="{m}" diaginertia="{I} {I} {I}"/>{red_geom}</body>
  {black}
  <body name="grip" pos="0 -0.2 0.3" gravcomp="1"><freejoint name="grip"/>
    <inertial pos="0 0 0" mass="200" diaginertia="5 5 5"/>
    {geoms(fixed)}
    <body name="jaw" pos="{S.PIVOT[0]} {S.PIVOT[1]} {S.PIVOT[2]}" gravcomp="1">
      <joint name="jaw" type="hinge" axis="1 0 0" armature="{P['armature']}"/>
      <inertial pos="0 0.03 0" mass="0.02" diaginertia="1e-5 1e-6 1e-5"/>
      {geoms(moving)}
    </body>
  </body>
</worldbody>
<contact>{pairs}</contact>
<actuator><position name="jaw" joint="jaw" kp="{P['kp']}" kv="{kv}" forcerange="-{P['force']} {P['force']}"/></actuator>
</mujoco>"""
    return mujoco.MjModel.from_xml_string(xml)


def quat_yaw(yaw):
    return np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])


def simulate(t, joints, gripper, red_pose, black_pose, P=None, path=None):
    """red_pose / black_pose = (x, y, yaw) of a cube resting on the table at the first frame (black may be None).
    Returns a dict with, per video frame, cube centres and rotation matrices and the gripper state."""
    P = {**DEFAULT, **(P or {})}
    n = len(t)
    if path is None:
        path = robot_path(t, joints, gripper, P)
    nsub, h = path['nsub'], path['h']
    m = build_model(P, black_pose is not None, h)
    d = mujoco.MjData(m)
    half = P['cube'] / 2

    def adr(name):
        j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name)
        return m.jnt_qposadr[j], m.jnt_dofadr[j]

    (gq, gv), (jq, _) = adr('grip'), adr('jaw')
    cubes = {'red': (red_pose, P['cube'])}
    if black_pose is not None:
        cubes['black'] = (black_pose, P['black'])
    for name, (pose, edge) in cubes.items():          # start state: each cube resting on the table
        q0 = adr(name)[0]
        d.qpos[q0:q0 + 3] = pose[0], pose[1], P['zt'] + edge / 2
        d.qpos[q0 + 3:q0 + 7] = quat_yaw(pose[2])
        cubes[name] = (q0, np.zeros((n, 3)), np.zeros((n, 3, 3)))
    ctrl = path['cmd'] - P['squeeze']
    d.qpos[jq] = path['jaw'][0]
    jaw_real = np.zeros(n)

    pos, quat, vel, ang = path['pos'], path['quat'], path['vel'], path['angvel']
    qpos, qvel = d.qpos, d.qvel
    total = (n - 1) * nsub
    for i in range(total + 1):
        # the gripper's pose and velocity are prescribed by the recording; nothing else is ever written
        qpos[gq:gq + 3] = pos[i]; qpos[gq + 3:gq + 7] = quat[i]
        qvel[gv:gv + 3] = vel[i]; qvel[gv + 3:gv + 6] = ang[i]
        d.ctrl[0] = ctrl[i]
        if i % nsub == 0:
            k = i // nsub
            for q0, centres, rots in cubes.values():
                centres[k] = qpos[q0:q0 + 3]
                rots[k] = quat_mat(qpos[q0 + 3:q0 + 7])
            jaw_real[k] = qpos[jq]
        if i < total:
            mujoco.mj_step(m, d)
    out = {name: (centres, rots) for name, (_, centres, rots) in cubes.items()}
    return dict(red=out['red'], black=out.get('black'), jaw=jaw_real, path=path, P=P)


def quat_mat(q):
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
