"""MuJoCo model of the scene and the forward simulation.

The robot (hand + two fingers) is the only thing driven by robot.npz. The pot is a free body that is only
ever moved by the solver: contact, friction and gravity. Lengths are converted from scene units to metres.
"""
import mujoco
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation, Slerp

import scene as sc

M = 0.1     # metres per scene unit

# physical parameters (hand tuned on the dev episodes)
PHYS = dict(timestep=0.001, pot_mass=0.10, pot_com=0.24, mu_pot=0.45, mu_finger=0.7, torsion=0.01,
            grip_force=6.0, squeeze=0.030, finger_kp=1500.0, finger_kd=12.0, segments=24, mu_end=0.05,
            arm_kp=20000.0, arm_kd=300.0, arm_force=150.0, foot=0.042,
            contact_time=0.003)


def _v(a):
    return ' '.join(f'{x:.6g}' for x in np.ravel(a))


def _box(name, centre, half, quat=None, extra=''):
    q = f' quat="{_v(quat)}"' if quat is not None else ''
    n = f' name="{name}"' if name else ''
    return f'<geom{n} type="box" pos="{_v(np.asarray(centre) * M)}" size="{_v(np.asarray(half) * M)}"{q} {extra}/>'


def _quat(R):
    q = Rotation.from_matrix(R).as_quat()
    return q[[3, 0, 1, 2]]


def _static_geoms():
    g = [f'<geom type="plane" pos="0 0 {sc.Z_FLOOR * M:.5g}" size="0 0 0.01"/>']        # the room floor
    zc, zs = sc.Z_COUNTER, sc.Z_STOVE
    x0, x1, y0, y1 = sc.COUNTER
    sx0, sx1, sy0, sy1 = sc.SINK
    th = 0.3
    for ax0, ax1, ay0, ay1 in ((x0, sx0, y0, y1), (sx1, x1, y0, y1), (sx0, sx1, y0, sy0), (sx0, sx1, sy1, y1)):
        g.append(_box('', ((ax0 + ax1) / 2, (ay0 + ay1) / 2, zc - th / 2), ((ax1 - ax0) / 2, (ay1 - ay0) / 2, th / 2)))
    a0, a1, b0, b1 = sc.STOVE
    g.append(_box('', ((a0 + a1) / 2, (b0 + b1) / 2, zs - 0.15), ((a1 - a0) / 2, (b1 - b0) / 2, 0.15)))
    # sink: floor and four sloped walls
    D, ins = sc.SINK_DEPTH, sc.SINK_INSET
    zf = zc - D
    g.append(_box('', ((sx0 + sx1) / 2, (sy0 + sy1) / 2, zf - 0.15), ((sx1 - sx0) / 2, (sy1 - sy0) / 2, 0.15)))
    ang, L, t = np.arctan2(ins, D), np.hypot(ins, D), 0.08
    for axis, edge, sign in ((0, sx0, 1), (0, sx1, -1), (1, sy0, 1), (1, sy1, -1)):
        inward = np.zeros(3)
        inward[axis] = sign
        down = inward * np.sin(ang) - np.array([0, 0, 1]) * np.cos(ang)      # along the wall, top -> floor
        normal = inward * np.cos(ang) + np.array([0, 0, 1]) * np.sin(ang)    # into the basin
        along = np.cross(down, normal)
        centre = np.array([(sx0 + sx1) / 2, (sy0 + sy1) / 2, zc])
        centre[axis] = edge
        centre = centre + down * L / 2 - normal * t
        half = ((sy1 - sy0) / 2 if axis == 0 else (sx1 - sx0) / 2, L / 2, t)
        g.append(_box('', centre, half, _quat(np.stack([along, down, normal], 1))))
    fx, fy = sc.FAUCET_XY
    g.append(f'<geom type="cylinder" pos="{_v(np.array([fx, fy, zc + 0.5]) * M)}" size="{0.19 * M:.5g} {0.5 * M:.5g}"/>')
    g.append(f'<geom type="capsule" size="{0.11 * M:.5g}" fromto="{_v(np.array([fx, fy, zc + 0.95, fx, fy, zc + 1.7]) * M)}"/>')
    g.append(f'<geom type="capsule" size="{0.11 * M:.5g}" fromto="{_v(np.array([fx, fy, zc + 1.7, fx - 0.14, fy - 0.68, zc + 1.6]) * M)}"/>')
    px0, px1, py0, py1 = sc.PANEL
    g.append(_box('', ((px0 + px1) / 2, (py0 + py1) / 2, zc + 2.1), ((px1 - px0) / 2, (py1 - py0) / 2, 2.1)))
    g.append(_box('', ((x0 + x1) / 2, sc.WALL_Y + 0.2, zc + 2.0), ((x1 - x0) / 2 + 1, 0.2, 2.5)))
    return '\n'.join(g)


def _pot_body(pos, yaw, params):
    p = sc.POT
    R, Rb, H, w, fl = p['R'], p['Rb'], p['H'], p['wall'], p['floor']
    n = params['segments']
    fr = f'friction="{params["mu_pot"]} 0.005 0.0001"'
    g = []
    half_t = R * np.tan(np.pi / n) * 1.03
    for i in range(n):
        th = 2 * np.pi * i / n
        rad = np.array([np.cos(th), np.sin(th), 0])
        q = (np.cos(th / 2), 0, 0, np.sin(th / 2))
        top = H - w / 2
        g.append(_box(f'wall{i}', rad * (R - w / 2) + (0, 0, (top + 0.14) / 2), (w / 2, half_t, (top - 0.14) / 2), q, fr))
        ends = [(R - w / 2) * np.cos(th + d) for d in (-np.pi / n, np.pi / n)], [(R - w / 2) * np.sin(th + d) for d in (-np.pi / n, np.pi / n)]
        seg = np.array([ends[0][0], ends[1][0], top, ends[0][1], ends[1][1], top]) * M
        g.append(f'<geom name="rim{i}" type="capsule" size="{w / 2 * M:.5g}" fromto="{_v(seg)}" {fr}/>')
        g.append(_box(f'band{i}', rad * (R + (p['band_out'] - w) / 2) + (0, 0, p['band_z']),
                      ((p['band_out'] + w) / 2, half_t * (1 + p['band_out'] / R), p['band_h'] / 2), q, fr))
    rho = 0.07
    for i in range(n):                                        # rounded bottom edge
        th = 2 * np.pi * i / n
        for k, (r, z) in enumerate(((Rb - params['foot'], rho), (R - rho, 0.17))):
            c = np.array([r * np.cos(th), r * np.sin(th), z]) * M
            g.append(f'<geom name="foot{k}_{i}" type="sphere" size="{rho * M:.5g}" pos="{_v(c)}" {fr}/>')
    g.append(f'<geom name="floor" type="cylinder" pos="0 0 {fl / 2 * M + 0.0004:.5g}" size="{(Rb - 0.1) * M:.5g} {fl / 2 * M:.5g}" {fr}/>')
    for s, name in ((1, 'handle0'), (-1, 'handle1')):
        L, hw = p['handle_len'], p['handle_half']
        g.append(_box(name, (s * (R + L / 2), 0, p['band_z']), (L / 2, hw * 0.82, p['band_h'] * 0.45), None, fr))
    mass = params['pot_mass']
    Rm, Hm = R * M, H * M
    iz = 0.8 * mass * Rm ** 2
    ix = mass * (0.42 * Rm ** 2 + Hm ** 2 / 10)
    q = (np.cos(yaw / 2), 0, 0, np.sin(yaw / 2))
    return f'''<body name="pot" pos="{_v(np.asarray(pos) * M)}" quat="{_v(q)}">
<freejoint/>
<inertial pos="0 0 {params['pot_com'] * M:.5g}" mass="{mass}" diaginertia="{ix:.6g} {ix:.6g} {iz:.6g}"/>
{chr(10).join(g)}
</body>'''


def _hand_body(params, turning):
    up, E, N = -sc.A_AXIS, sc.E_AXIS, sc.N_AXIS
    q = _quat(np.stack([E, up, np.cross(E, up)], 1))
    fr = f'friction="{params["mu_finger"]} {params["torsion"]} 0.0002"'
    fingers = []
    for name, side in (('fl', -1), ('fr', 1)):
        r = sc.FINGER_THICK / 2
        end = np.r_[up * r - N * (sc.FINGER_WIDTH / 2 - r), up * r + N * (sc.FINGER_WIDTH / 2 - r)] * M
        geoms = [f'<geom name="{name}_end" type="capsule" size="{r * M:.5g}" fromto="{_v(end)}" priority="1" friction="{params["mu_end"]} 0.002 0.0001"/>',
                 _box(f'{name}_tip', up * (0.15 + r / 2), (r, 0.15 - r / 2, sc.FINGER_WIDTH / 2), q, fr),
                 _box(f'{name}_top', up * 0.45 + E * side * 0.04, (0.055, 0.19, 0.13), q, fr)]
        fingers.append(f'''<body name="{name}" gravcomp="1">
<joint name="{name}" type="slide" axis="{_v(E * side)}"/>
<inertial pos="0 0 0.02" mass="0.08" diaginertia="4e-5 4e-5 4e-5"/>
{chr(10).join(geoms)}
</body>''')
    body = _box('hand', up * 1.16 + N * 0.07, (0.55, 0.54, 0.29), q)
    bar = _box('bar', up * 0.63, (0.45, 0.06, 0.17), q)
    w0, w1 = (N * 0.07 + up * 1.7) * M, (N * 0.07 + up * 3.4) * M
    wrist = f'<geom name="wrist" type="cylinder" size="{0.41 * M:.5g}" fromto="{_v(np.r_[w0, w1])}"/>'
    joints = '\n'.join(f'<joint name="h{a}" type="slide" axis="{_v(np.eye(3)[i])}" />' for i, a in enumerate('xyz'))
    inertial = '<inertial pos="0 0 0.1" mass="1.5" diaginertia="0.008 0.008 0.008"/>'
    parts = chr(10).join([body, bar, wrist] + fingers)
    if turning:     # the recorded orientation changes: everything sits in a body that the simulation turns
        half = inertial.replace('1.5', '0.75').replace('0.008', '0.004')
        inertial, parts = half, f'<body name="turn" gravcomp="1">{half}{parts}</body>'
    return f'''<body name="hand" gravcomp="1">
{joints}
{inertial}
{parts}
</body>'''


def build_model(pot_pos, pot_yaw, params, turning=False):
    act = ''.join(f'<position joint="{n}" kp="{params["finger_kp"]}" kv="{params["finger_kd"]}" '
                  f'forcerange="{-params["grip_force"]} {params["grip_force"]}"/>' for n in ('fl', 'fr'))
    xml = f'''<mujoco>
<option timestep="{params['timestep']}" gravity="0 0 -9.81" integrator="implicitfast" cone="elliptic" impratio="10" noslip_iterations="4"/>
<size memory="16M"/>
<default><geom condim="4" friction="{params['mu_pot']} 0.005 0.0001" solref="{params['contact_time']} 1" solimp="0.95 0.99 0.0005"/></default>
<worldbody>
{_static_geoms()}
{_pot_body(pot_pos, pot_yaw, params)}
{_hand_body(params, turning)}
</worldbody>
<contact><exclude body1="fl" body2="fr"/></contact>
<actuator>{act}</actuator>
</mujoco>'''
    return mujoco.MjModel.from_xml_string(xml)


class Trajectory:
    """smooth interpolation of the recorded robot motion"""

    def __init__(self, t, state):
        t = np.asarray(t, float)
        state = np.asarray(state, float)
        self.t0, self.t1 = t[0], t[-1]
        turn = sc.hand_turn(state)
        self.turning = bool(np.any(turn.magnitude() > 0))
        self.turn = Slerp(t, turn) if len(t) > 1 else None
        self.turn0 = turn[0]
        tip = state[:, :3] + turn.apply(sc.TOOL_OFFSET)          # the offset turns with the hand
        self.tip = PchipInterpolator(t, tip, axis=0) if len(t) > 1 else None
        self.opening = PchipInterpolator(t, state[:, 6]) if len(t) > 1 else None
        self.single = None if len(t) > 1 else (tip[0], state[0, 6])

    def rotation(self, t):
        """turn of the hand away from its usual orientation"""
        return self.turn0 if self.turn is None else self.turn(min(max(t, self.t0), self.t1))

    def __call__(self, t):
        if self.single:
            return self.single[0], np.zeros(3), self.single[1]
        tc = min(max(t, self.t0), self.t1)
        vel = self.tip(tc, 1) if self.t0 < t < self.t1 else np.zeros(3)
        return self.tip(tc), vel, float(self.opening(tc))


def finger_command(opening, params):
    """finger position (m) from the recorded opening.

    The recording shows where the fingers ended up; a gripper that holds something is stopped by it while still
    pushing.  So near the closed end the command goes `squeeze` further in (force limited by the actuator),
    and this offset fades out continuously as the gripper opens."""
    fade = np.clip((1.2 - opening) / 0.9, 0.0, 1.0)
    return max(sc.FINGER_K * opening + sc.FINGER_T - params['squeeze'] * fade, 0.01) * M


def drive_arm(data, hq, hv, ref_pos, ref_vel, params):
    """stiff but force-limited controller: the recorded motion moves the hand, contacts can deflect it a little"""
    mass = 1.5 + 2 * 0.08
    f = params['arm_kp'] * (ref_pos - data.qpos[hq]) + params['arm_kd'] * mass ** 0.5 * (ref_vel - data.qvel[hv])
    limit = params['arm_force']
    data.qfrc_applied[hv] = np.clip(f, -limit, limit)


def simulate(t, state, pot_pos, pot_yaw, params=PHYS, settle=0.25):
    """run once from the first frame to the last; returns pot (position [scene units], rotation matrix) per frame"""
    params = dict(PHYS, **params)
    traj = Trajectory(t, state)
    model = build_model(pot_pos, pot_yaw, params, traj.turning)
    data = mujoco.MjData(model)
    hq = [model.joint(f'h{a}').qposadr[0] for a in 'xyz']
    hv = [model.joint(f'h{a}').dofadr[0] for a in 'xyz']
    fq = [model.joint(n).qposadr[0] for n in ('fl', 'fr')]
    pot_id = model.body('pot').id

    def finger_target(opening):
        return finger_command(opening, params)

    tip, vel, opening = traj(traj.t0)
    data.qpos[hq] = tip * M
    data.qpos[fq] = finger_target(opening)
    h = params['timestep']
    poses = []
    now = traj.t0 - settle
    for tk in np.asarray(t, float):
        target = tk + sc.TIME_LAG
        while now < target - h / 2:
            tip, vel, opening = traj(now + h)
            tip_now, vel_now, _ = traj(now)
            drive_arm(data, hq, hv, tip_now * M, vel_now * M, params)
            data.ctrl[:] = finger_target(opening)
            if traj.turning:
                model.body('turn').quat[:] = traj.rotation(now).as_quat()[[3, 0, 1, 2]]
            mujoco.mj_step(model, data)
            now += h
        mujoco.mj_kinematics(model, data)
        pos = data.xpos[pot_id].copy() / M
        rot = data.xmat[pot_id].reshape(3, 3).copy()
        if not np.all(np.isfinite(pos)):
            raise FloatingPointError('simulation diverged')
        poses.append((pos, rot))
    return poses
