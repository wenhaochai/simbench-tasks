"""MuJoCo model of the scene and one forward run. World frame: the table top is z = 0, gravity is -z.
The recorded joints drive the robot links only; the cubes are free bodies that feel gravity, contact and friction."""
import numpy as np, mujoco
from scipy.interpolate import PchipInterpolator, CubicSpline
from scipy.optimize import least_squares
from scipy.sparse import csr_matrix
from scipy.spatial.transform import Rotation as Rot
from scene import PAR, LINKS, SIGN, table_from_base, yawR

RED, BLACK = 0.030, 0.020           # cube edges, m


def jaw_boxes():
    """Inner faces of the two jaws as boxes: (name, body, centre, half sizes, angle about z)."""
    P = PAR['phys']; out = []
    x0 = P['fixed_face']
    for k, (a, b, dx, wz) in enumerate(P['fixed_steps']):       # y from a to b, face offset dx, half width wz
        if k == 0: a = P['fixed_tip']                           # where the flat inner face of the fingertip ends
        out.append((f'f{k}', 'fixed', (x0 + dx + .004, (a + b) / 2, 0), (.004, (b - a) / 2, wz), 0.0))
    for k, (x1, y1, x2, y2, wz) in enumerate(P['moving_steps']):  # face from (x1,y1) down to (x2,y2)
        d = np.array([x1 - x2, y1 - y2]); L = np.hypot(*d); d /= L; n = np.array([d[1], -d[0]])   # n points into the jaw (+x)
        c = np.array([x1 + x2, y1 + y2]) / 2 + n * (.003 - P['moving_shift']) + [0, P['moving_dy']]
        out.append((f'm{k}', 'moving', (c[0], c[1], 0), (.003, L / 2, wz), float(np.arctan2(-d[0], d[1]))))
    return out


def jaw_tips():
    """Rounded ends of the fingers: (name, body, x, y, radius, half length)."""
    P = PAR['phys']; a, b = P['fixed_steps'][0], P['moving_steps'][0]; r = P['tip_radius']; sh = P['moving_shift']
    return [('ft', 'fixed', P['fixed_face'] + a[2] + r, P['fixed_tip'], r, a[3] - r / 3), ('mt', 'moving', b[2] + r * .98 - sh, b[3] + P['moving_dy'], r, b[4] - r / 3)]


BODY = [  # rest of the gripper and wrist, so that every part of the hand can push a cube: name, body, centre, half sizes (mm), angle about z
    ('palm', 'fixed', (-3, -21, 0), (30, 17, 15), 0), ('back1', 'fixed', (26, -52, 0), (8, 12, 12), 0), ('back2', 'fixed', (22.5, -78, 0), (4.5, 14, 8), 0),
    ('mback', 'moving', (-16.5, -40, 0), (6.5, 20, 9), -.342), ('mtip', 'moving', (-29.3, -61, 0), (3.3, 7, 5), -.21), ('wristbox', 'wrist', (-3, -41, 1.5), (25, 21, 18.5), 0)]


def build_xml(red, black, visual='', assets='', extra=''):
    P = PAR['phys']; Rt, z0 = table_from_base(); Rb = Rt.T; pb = -Rb @ np.array([0, 0, z0])
    q = Rot.from_matrix(Rb).as_quat(); vis = visual if isinstance(visual, dict) else {}
    s = [f'''<mujoco><compiler angle="radian"/><option timestep="{P['dt']}" gravity="0 0 -9.81" integrator="implicitfast" cone="elliptic" impratio="{P['impratio']}" solver="Newton" iterations="50" tolerance="1e-10"><flag eulerdamp="enable"/></option>
<default><geom contype="0" conaffinity="0"/></default>{extra}<asset>{assets}</asset><worldbody>{vis.get('world', '')}
<geom name="table" type="plane" size="3 3 .1" rgba=".7 .65 .6 {0 if vis else 1}"/>
<body name="base" pos="{pb[0]} {pb[1]} {pb[2]}" quat="{q[3]} {q[0]} {q[1]} {q[2]}">{vis.get('base', '')}''']
    boxes, tips = jaw_boxes(), jaw_tips()
    for name, pos, quat, axis in LINKS:
        arm = P['jaw_inertia'] if name == 'moving' else 30.0
        s.append(f'<body name="{name}" pos="{pos[0]} {pos[1]} {pos[2]}" quat="{quat[0]} {quat[1]} {quat[2]} {quat[3]}" gravcomp="1"><inertial pos="0 0 0" mass=".05" diaginertia="1e-5 1e-5 1e-5"/>'
                 f'<joint name="{name}" type="hinge" axis="{axis[0]} {axis[1]} {axis[2]}" armature="{arm}"/>{vis.get(name, "")}')
        for n, b, c, h, a in boxes:
            if b == name: s.append(f'<geom name="{n}" type="box" pos="{c[0]} {c[1]} {c[2]}" size="{h[0]} {h[1]} {h[2]}" euler="0 0 {a}" rgba="0 1 0 {0 if vis else 1}"/>')
        for n, b, c, h, a in BODY:
            if b == name: s.append(f'<geom name="{n}" type="box" pos="{c[0]/1000} {c[1]/1000} {c[2]/1000}" size="{h[0]/1000} {h[1]/1000} {h[2]/1000}" euler="0 0 {a}" rgba="0 .6 1 {0 if vis else .3}"/>')
        for n, b, x, y, rad, wz in tips:
            if b == name: s.append(f'<geom name="{n}" type="capsule" fromto="{x} {y} {-wz} {x} {y} {wz}" size="{rad}" rgba="0 1 0 {0 if vis else 1}"/>')
    s.append('</body>' * 7)

    def cube(name, p, size, mass, rgba):
        c, si = np.cos(p[2] / 2), np.sin(p[2] / 2); I = mass * size ** 2 / 6 * P['inertia_scale']
        return (f'<body name="{name}" pos="{p[0]} {p[1]} {size / 2}" quat="{c} 0 0 {si}"><freejoint/><inertial pos="0 0 0" mass="{mass}" diaginertia="{I} {I} {I}"/>'
                f'<geom name="{name}" type="box" size="{size / 2} {size / 2} {size / 2}" rgba="{rgba}"/>{vis.get(name, "")}</body>')
    s.append(cube('red', red, RED, P['red_mass'], '.52 .008 .006 1'))
    if black is not None: s.append(cube('black', black, BLACK, P['black_mass'], '.05 .05 .05 1'))
    s.append('</worldbody><contact>')

    def pair(a, b, mu, tc, dr, tor=.003, roll=.0001):
        return f'<pair geom1="{a}" geom2="{b}" condim="{P["condim"]}" friction="{mu} {mu} {tor} {roll} {roll}" solref="{tc} {dr}" solimp="{P["solimp"][0]} {P["solimp"][1]} {P["solimp"][2]}"/>'
    s.append(pair('red', 'table', P['mu_table'], P['table_tc'], P['table_dr'], P['tor_table']))
    for n, *_ in boxes + tips + BODY: s.append(pair('red', n, P['mu_jaw'], P['jaw_tc'], 1.0, P['tor_jaw']))
    if black is not None:
        s.append(pair('black', 'table', P['mu_black'], P['table_tc'], P['table_dr'], P['tor_table'])); s.append(pair('red', 'black', P['mu_cubes'], P['table_tc'], P['table_dr']))
        for n, *_ in boxes + tips + BODY: s.append(pair('black', n, P['mu_jaw'], P['jaw_tc'], 1.0))
    s.append('</contact></mujoco>'); return ''.join(s)


def sample_times(t, q):
    """The robot was read at slightly uneven moments: a late reading makes one step of all joints longer and the next one shorter.
    Finds shifts of a few ms that let the five joints move smoothly together (least jerk)."""
    t = np.asarray(t, float); n = len(t); q = np.degrees(q)
    if n < 6: return t
    def res(tau):
        s = t + tau; d = q
        for k in (1, 2, 3): d = np.diff(d, axis=0) / (s[k:] - s[:-k])[:, None]
        return np.concatenate([(6 * d / 2.0e4).ravel(), tau / .006])
    i = np.repeat(np.arange((n - 3) * 5), 4); j = (np.arange(n - 3)[:, None, None] + np.arange(4)[None, None]).repeat(5, 1).ravel(); r = (n - 3) * 5
    S = csr_matrix((np.ones(len(i) + n), (np.r_[i, r + np.arange(n)], np.r_[j, np.arange(n)])), (r + n, n))
    return t + least_squares(res, np.zeros(n), jac_sparsity=S, bounds=(-.012, .012), x_scale=.005, loss='soft_l1', max_nfev=40).x


class Motion:
    """Recorded robot motion -> smooth joint targets (rad) and velocities."""
    def __init__(self, t, joints, gripper):
        t = np.asarray(t, float)
        if len(t) == 1: t, joints, gripper = np.r_[t, t + 1 / 30], np.repeat(joints, 2, 0), np.repeat(gripper, 2)
        q = np.radians((np.asarray(joints) + PAR['joint_offset']) * SIGN); g = np.radians(PAR['jaw_zero'] + PAR['jaw_gain'] * np.asarray(gripper))
        key = (t.tobytes(), np.asarray(joints, float).tobytes()); self.t = TIMES[key] = TIMES[key] if key in TIMES else sample_times(t, q)
        # arm: smooth velocity between the 30 Hz samples; jaw: no overshoot when it closes on the cube or opens
        self.arm, self.jaw = CubicSpline(self.t, q), PchipInterpolator(self.t, np.asarray(g)[:, None]); self.darm, self.djaw = self.arm.derivative(), self.jaw.derivative()

    def at(self, t):
        """Joint angles and velocities; before the first and after the last sample the robot stands still."""
        t = np.asarray(t, float); c = np.clip(t, self.t[0], self.t[-1]); v = np.concatenate([self.darm(c), self.djaw(c)], -1); v[(t < self.t[0]) | (t > self.t[-1])] = 0
        return np.concatenate([self.arm(c), self.jaw(c)], -1), v


TIMES = {}


def robot_pose(t, joints, gripper):
    """Poses of the robot bodies in the first frame."""
    m = mujoco.MjModel.from_xml_string(build_xml((0, 0, 0), None)); d = mujoco.MjData(m); Q, _ = Motion(t, joints, gripper).at(float(t[0]) + PAR['lag'])
    for l, q in zip(LINKS, Q): d.qpos[m.joint(l[0]).qposadr[0]] = q
    mujoco.mj_kinematics(m, d); return {n: (d.body(n).xpos.copy(), d.body(n).xmat.reshape(3, 3).copy()) for n in ['base'] + [l[0] for l in LINKS]}


def simulate(t, joints, gripper, red, black, t_from=None, t_to=None, xml=None, offsets=(0.0,)):
    """One run. Returns the poses of all bodies at the frame times (and at small offsets around them, in time order)."""
    P = PAR['phys']; m = mujoco.MjModel.from_xml_string(xml or build_xml(red, black)); d = mujoco.MjData(m); h = P['dt']
    mo = Motion(t, joints, gripper); tf = (np.asarray(t)[:, None] + PAR['lag'] + np.asarray(offsets)[None]).ravel()              # the camera shows the robot 'lag' later
    t0 = tf[0] - .05 if t_from is None else t_from; t1 = tf[-1] if t_to is None else t_to
    # the jaw target runs a few ms ahead of the arm (fitted), which makes up for the delay of the jaw motor
    n = int(np.ceil((t1 - t0) / h)) + 2; ts = t0 + h * np.arange(n + 1); Q, V = mo.at(ts); qj, vj = mo.at(ts + P.get('jaw_lag', 0.0)); Q[:, 5], V[:, 5] = qj[:, 5], vj[:, 5]
    j = [m.joint(l[0]).qposadr[0] for l in LINKS]; jv = [m.joint(l[0]).dofadr[0] for l in LINKS]; a, av, gj, gv = np.array(j[:5]), np.array(jv[:5]), j[5], jv[5]
    names = ['base'] + [l[0] for l in LINKS] + ['red'] + (['black'] if black is not None else []); ids = [m.body(x).id for x in names]
    kp, kd, pre, lim = P['jaw_kp'], P['jaw_kd'], np.radians(P['jaw_preload']), P['jaw_max']
    # the jaw motor pulls towards the recorded angle minus a small constant closing angle (motor under load)
    d.qpos[a] = Q[0, :5]; d.qpos[gj] = Q[0, 5]; mujoco.mj_forward(m, d)
    pos = np.zeros((len(tf), len(ids), 3)); mat = np.zeros((len(tf), len(ids), 3, 3)); qq = np.zeros((len(tf), m.nq)); k = 0
    qpos, qvel, frc = d.qpos, d.qvel, d.qfrc_applied
    for i in range(n):
        while k < len(tf) and tf[k] <= ts[i] + h / 2:
            mujoco.mj_kinematics(m, d); pos[k] = d.xpos[ids]; mat[k] = d.xmat[ids].reshape(-1, 3, 3); qq[k] = d.qpos; k += 1
        if k >= len(tf) or (t_to is not None and ts[i] >= t1): break
        # the record acts on the robot only: arm joints are set, the jaw gets a motor torque; nothing is ever written to the cubes
        qpos[a] = Q[i, :5]; qvel[av] = V[i, :5]
        frc[gv] = min(lim, max(-lim, kp * (Q[i, 5] - pre - qpos[gj]) + kd * (V[i, 5] - qvel[gv])))
        mujoco.mj_step(m, d)
    if 0 < k < len(tf): pos[k:] = pos[k - 1]; mat[k:] = mat[k - 1]; qq[k:] = qq[k - 1]
    return dict(names=names, pos=pos, mat=mat, qpos=qq, model=m, data=d, n_seen=k)
