"""MuJoCo scene. The arm bodies follow the recorded motion; the cubes are free rigid
bodies that move only through MuJoCo contact, friction and gravity."""
import numpy as np, mujoco
from scipy.spatial.transform import Rotation
from model import P, arm_parts, body_poses, PIVOT

DRIVEN = ('grip', 'jaw', 'wrist')

def rows_at(robot, frame, ph):
    """Recorded joints and gripper at a (fractional) video frame: cubic interpolation,
    with the fixed camera-to-encoder lag."""
    J, g = robot
    n = len(g)
    s = min(max(frame + ph.get('lag', P['lag']), 0.0), n - 1.0)
    i = min(int(s), n - 2); u = s - i
    X = np.c_[J, g]
    p0, p1, p2, p3 = X[max(i - 1, 0)], X[i], X[i + 1], X[min(i + 2, n - 1)]
    r = p1 + 0.5 * u * (p2 - p0 + u * (2 * p0 - 5 * p1 + 4 * p2 - p3 + u * (3 * (p1 - p2) + p3 - p0)))
    return r[:5], r[5]

def quat(R):
    q = np.zeros(4); mujoco.mju_mat2Quat(q, np.ascontiguousarray(R).ravel()); return q

def build(cubes, size, ph):
    """cubes: list of (x, y, yaw, side), the red one first."""
    parts = [p for p in arm_parts() if p.body in DRIVEN and p.name not in ('collar', 'stripe')]
    assets = ''.join(f'<mesh name="{p.name}" vertex="{" ".join("%.5f" % v for v in p.v.ravel())}"/>' for p in parts)
    tc, td = ph['tc_table'], ph['damp_table']
    bodies = ''
    for b in DRIVEN:
        geoms = ''.join(
            f'<geom type="mesh" mesh="{p.name}" contype="0" conaffinity="1" priority="1" condim="4" '
            f'friction="{ph["mu_grip"]} 0.005 0.0001" solref="{ph["tc_grip"]} 1" solimp="0.95 0.99 0.001"/>'
            for p in parts if p.body == b)
        bodies += (f'<body name="{b}" gravcomp="1"><freejoint/><inertial pos="0 0 0" mass="100" diaginertia="10 10 10"/>'
                   f'{geoms}</body>')
    for i, (x, y, yaw, side) in enumerate(cubes):
        h = side / 2
        bodies += (f'<body name="cube{i}" pos="{x} {y} {h}" euler="0 0 {yaw}"><freejoint/>'
                   f'<geom name="cube{i}" type="box" size="{h} {h} {h}" mass="{ph["mass"] * (side / size) ** 3}" condim="4" '
                   f'friction="{ph["mu_cube"]} {ph["roll_friction"]} 0.0001" solref="{tc} {td}"/></body>')
    xml = f'''<mujoco><compiler angle="radian"/>
<option timestep="{ph['dt']}" cone="elliptic" impratio="8" integrator="implicitfast"><flag multiccd="enable"/></option>
<asset>{assets}</asset><worldbody>
<geom name="table" type="plane" size="3 3 0.1" contype="0" conaffinity="1" priority="1" condim="4"
 friction="{ph['mu_table']} {ph['roll_friction']} 0.0001" solref="{tc} {td}" solimp="0.95 0.99 0.001"/>
{bodies}</worldbody></mujoco>'''
    return mujoco.MjModel.from_xml_string(xml)

def driven_poses(robot, frame, ph):
    J, g = rows_at(robot, frame, ph)
    B = body_poses(J, g + 0.0)
    # fitted small corrections of the gripper geometry
    G = B['grip']
    off = G[:3, :3] @ np.array([ph['off_a'], ph['off_o'], ph['off_t']])
    for k in ('grip', 'jaw'):
        B[k] = B[k].copy(); B[k][:3, 3] += off
    a = -ph['squeeze']                      # extra closing of the moving jaw (servo pressing)
    if a:
        Ra = np.eye(3); Ra[:2, :2] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
        B['jaw'][:3, :3] = B['jaw'][:3, :3] @ Ra
    return [B[k] for k in DRIVEN]

def simulate(robot, nframes, cubes, size, ph, fps=30.0):
    """One run from the first frame to the last. Returns cube poses [frame][cube] as 4x4."""
    m = build(cubes, size, ph); d = mujoco.MjData(m)
    dt = m.opt.timestep
    sub = int(round(1 / fps / dt))
    m.opt.timestep = dt = 1 / fps / sub
    nd = len(DRIVEN)
    cur = driven_poses(robot, 0.0, ph)
    out = []
    for k in range(nframes):
        T = np.tile(np.eye(4), (len(cubes), 1, 1))
        for i in range(len(cubes)):
            q = d.qpos[7 * (nd + i): 7 * (nd + i) + 7]
            R = np.zeros(9); mujoco.mju_quat2Mat(R, q[3:])
            T[i, :3, :3] = R.reshape(3, 3); T[i, :3, 3] = q[:3]
        out.append(T)
        if k == nframes - 1:
            break
        # the arm moves at constant velocity over each half frame
        for half in range(2):
            nxt = driven_poses(robot, k + (half + 1) / 2, ph)
            ns = sub // 2 if half == 0 else sub - sub // 2
            tau = ns * dt
            vel = []
            for A, B in zip(cur, nxt):
                w = Rotation.from_matrix(A[:3, :3].T @ B[:3, :3]).as_rotvec() / tau   # body frame
                vel.append(((B[:3, 3] - A[:3, 3]) / tau, w, quat(A[:3, :3])))
            # set the arm's pose and velocity, then MuJoCo integrates it with the cubes
            for i, (A, (v, w, qa)) in enumerate(zip(cur, vel)):
                d.qpos[7 * i: 7 * i + 3] = A[:3, 3]
                d.qpos[7 * i + 3: 7 * i + 7] = qa
                d.qvel[6 * i: 6 * i + 3] = v
                d.qvel[6 * i + 3: 6 * i + 6] = w
            mujoco.mj_step(m, d, nstep=ns)
            cur = nxt
    return out
