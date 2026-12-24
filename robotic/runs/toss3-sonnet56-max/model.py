"""Scene model: constants fitted on the dev videos, arm kinematics, geometry and the MuJoCo simulation.

Units are metres, seconds, radians unless said otherwise. World frame = base frame of the arm (z up).
"Home" coordinates are the coordinates of a point when all five joints are at 0 degrees."""
import numpy as np
import mujoco
from scipy.interpolate import PchipInterpolator, CubicSpline
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

# ---------------------------------------------------------------- camera (fitted)
CAM_F = 610.87
CAM_C = np.array([316.50, 238.80])
CAM_K1 = -0.01328
CAM_RV = np.array([1.215521, -1.261507, 1.161216])
CAM_TV = np.array([-0.369824, 0.118936, 0.483137])
ROBOT_DELAY = -0.0394        # video frame at time t shows the robot log at t + ROBOT_DELAY
TABLE_Z = 0.00069
RED_SIZE = 0.03114
BLACK_SIZE = 0.01985
W, H = 640, 480

# ---------------------------------------------------------------- arm kinematics (fitted to `hand`, exact)
AXES = np.array([[0, 0, -1.], [-1, 0, 0], [1, 0, 0], [1, 0, 0], [0, -1, 0]])
CENTERS = np.array([[0, -0.0452, 0], [0, -0.0758, 0.1190], [0, -0.188370, 0.091000],
                    [0, -0.323271, 0.096200], [0, 0, 0.096198]])
HAND = np.array([0.0, -0.483371, 0.096198])

# ---------------------------------------------------------------- gripper (fitted)
PIVOT = np.array([-0.0165, -0.4121, 0.1120])    # moving jaw hinge, axis = x
JAW_DEG_PER_UNIT = -1.1608
JAW_DEG_ZERO = 0.49


def rot(axis, th):
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    th = np.asarray(th, float)
    s, c = np.sin(th)[..., None, None], np.cos(th)[..., None, None]
    return np.eye(3) + s * K + (1 - c) * (K @ K)


def fk(q_deg):
    """q_deg (..., 5) -> list of 6 homogeneous transforms (home -> current), index = number of joints applied."""
    q = np.radians(np.asarray(q_deg, float))
    shape = q.shape[:-1]
    T = [np.broadcast_to(np.eye(4), shape + (4, 4)).copy()]
    for i in range(5):
        R = rot(AXES[i], q[..., i])
        M = np.zeros(shape + (4, 4))
        M[..., :3, :3] = R
        M[..., :3, 3] = CENTERS[i] - R @ CENTERS[i]
        M[..., 3, 3] = 1
        T.append(T[-1] @ M)
    return T


def jaw_angle(g):
    return np.radians(JAW_DEG_PER_UNIT * np.asarray(g, float) + JAW_DEG_ZERO)


class Trajectory:
    """Smooth interpolation of the recorded robot motion. Argument = video time."""

    def __init__(self, t, joints, gripper, delay=ROBOT_DELAY, spline=0.0):
        t = np.asarray(t, float)
        self.t0, self.t1, self.delay, self.spline = t[0], t[-1], delay, spline
        self.q = PchipInterpolator(t, np.asarray(joints, float), axis=0)
        self.g = PchipInterpolator(t, np.asarray(gripper, float))
        self.q2 = CubicSpline(t, np.asarray(joints, float), axis=0, bc_type='natural') if spline else None

    def __call__(self, tv):
        x = np.clip(np.asarray(tv, float) + self.delay, self.t0, self.t1)
        q = self.q(x)
        if self.spline:
            q = (1 - self.spline) * q + self.spline * self.q2(x)
        return q, self.g(x)


# ---------------------------------------------------------------- geometry
def prism(profile_mm, x0, x1):
    """Extrude a (y, z) profile given in mm from x0 to x1 (m). Returns home-coordinate vertices."""
    p = np.asarray(profile_mm, float) * 1e-3
    return np.array([[x, y, z] for x in (x0, x1) for y, z in p])


def box(cx, cy, cz, hx, hy, hz):
    return np.array([[cx + sx * hx, cy + sy * hy, cz + sz * hz]
                     for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])


def disc(center, r, x0, x1, n=16):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.array([[x, center[1] + r * np.cos(t), center[2] + r * np.sin(t)] for x in (x0, x1) for t in a])


RED, BLUE, BLACK, SILVER = 'red', 'blue', 'black', 'silver'


def robot_pieces(tip_half=0.0060):
    """Convex pieces (link, vertices, colour). link 0..5 = arm links, 6 = moving jaw."""
    P = []
    # base and shoulder
    P.append((0, box(0.0, -0.040, 0.030, 0.036, 0.040, 0.030), BLUE))
    P.append((0, box(0.0, -0.045, 0.072, 0.024, 0.024, 0.014), RED))
    P.append((1, box(0.0, -0.060, 0.103, 0.022, 0.028, 0.022), RED))
    P.append((1, box(0.0, -0.045, 0.100, 0.0235, 0.016, 0.016), BLACK))
    # upper arm
    P.append((2, prism([(-68, 132), (-112, 112), (-182, 106), (-198, 92), (-188, 76), (-118, 92), (-70, 108)],
                       -0.016, 0.016), RED))
    P.append((2, disc((0, -0.0758, 0.119), 0.018, -0.0215, 0.0215), BLUE))
    # lower arm
    P.append((3, prism([(-190, 108), (-215, 112), (-283, 114), (-283, 79), (-223, 85), (-188, 80)],
                       -0.0150, 0.0140), RED))
    P.append((3, prism([(-190, 108), (-215, 112), (-283, 114), (-283, 110), (-215, 107), (-190, 104)],
                       -0.0155, 0.0150), BLUE))
    P.append((3, prism([(-272, 115), (-285, 115), (-285, 78), (-272, 79)], -0.0180, 0.0170), BLUE))
    P.append((3, prism([(-283, 114), (-317, 111), (-329, 98), (-324, 83), (-304, 76), (-283, 79)],
                       -0.0170, 0.0160), RED))
    P.append((3, disc((0, -0.1884, 0.091), 0.017, -0.022, 0.022), BLACK))
    # wrist link
    P.append((4, disc((0, -0.3228, 0.096), 0.0155, -0.0245, 0.022), RED))
    P.append((4, prism([(-328, 104), (-340, 102), (-340, 83), (-328, 88)], -0.017, 0.016), RED))
    P.append((4, prism([(-340, 74), (-340, 102), (-350, 110), (-378, 117), (-388, 109), (-387, 73)],
                       -0.0180, 0.0140), RED))
    P.append((4, prism([(-348, 77), (-348, 104), (-384, 103), (-384, 76)], -0.0192, -0.0180), BLACK))
    P.append((4, prism([(-328, 96), (-330, 76), (-345, 70), (-385, 70), (-385, 90)], 0.0140, 0.0200), BLUE))
    # gripper body (does not turn with the jaw)
    P.append((5, prism([(-389.8, 70), (-394, 126), (-399, 128), (-421, 119), (-430, 80), (-428, 62)],
                       -0.0120, 0.0180), BLUE))
    P.append((5, prism([(-389.8, 57.5), (-394, 80), (-428, 80), (-427, 57), (-405, 52)],
                       -0.0160, 0.0150), RED))
    P.append((5, prism([(-399, 120), (-401, 101), (-425, 99), (-425, 116)], -0.0150, 0.0185), BLACK))
    # fixed jaw: outer red part, inner blue pad
    P.append((5, prism([(-455, 76), (-488, 76), (-477.7, 69.5), (-461.8, 63.1), (-455, 61)],
                       -tip_half, tip_half), RED))
    P.append((5, prism([(-455, 80.3), (-494.5, 80.5), (-494.5, 78.4), (-489.7, 74), (-485, 72.5), (-455, 72)],
                       -tip_half, tip_half), BLUE))
    P.append((5, prism([(-428, 74), (-455, 74), (-455, 61), (-449.9, 59.3), (-428.9, 52.6), (-418.9, 50.3),
                        (-407.3, 52.2), (-405, 65)], -0.0110, 0.0100), RED))
    P.append((5, prism([(-410, 82), (-428, 80.7), (-455, 80.3), (-455, 73), (-405, 65)], -0.0100, 0.0095), BLUE))
    # moving jaw (closed pose)
    P.append((6, prism([(-475.1, 107.5), (-494.7, 92.7), (-494.8, 90.5), (-474.3, 95.5)], -tip_half, tip_half), RED))
    P.append((6, prism([(-495, 88.4), (-494.8, 90.5), (-484.4, 93), (-485.1, 89.3)], -tip_half, tip_half), BLUE))
    P.append((6, prism([(-474.3, 94.4), (-441.3, 99.5), (-445.9, 115.6), (-475.1, 107.5)], -0.0080, 0.0075), RED))
    P.append((6, prism([(-441.3, 99.5), (-401.8, 104.1), (-395.9, 110.3), (-399.7, 123.7), (-415.4, 123.7),
                        (-445.9, 115.6)], -0.0165, -0.0095), RED))
    P.append((6, prism([(-441.3, 99.5), (-401.8, 104.1), (-399.7, 122), (-445.9, 115.6)], -0.0095, 0.0080), RED))
    for dy, dz in ((-5.6, 5.6), (5.6, 5.6), (-5.6, -5.6), (5.6, -5.6)):
        P.append((6, disc(PIVOT + np.array([0, dy, dz]) * 1e-3, 0.0019, -0.0172, -0.0165, 8), SILVER))
    return P


class Piece:
    def __init__(self, link, verts, colour):
        self.link, self.colour = link, colour
        h = ConvexHull(verts)
        self.v = verts
        eq = h.equations
        _, idx = np.unique(np.round(eq, 6), axis=0, return_index=True)
        self.planes = eq[np.sort(idx)]          # n.x + d <= 0 inside


def pieces(tip_half=0.0060):
    return [Piece(*p) for p in robot_pieces(tip_half)]


def cube_piece(size, colour=RED):
    h = size / 2
    return Piece(7, box(0, 0, 0, h, h, h), colour)


def piece_pose(piece, T, th):
    """Current (R, t) of a robot piece so that x_world = R x_home + t. T = fk(q), th = jaw angle."""
    if piece.link == 6:
        Rj = rot([1, 0, 0], th)
        R = T[5][:3, :3] @ Rj
        t = T[5][:3, :3] @ (PIVOT - Rj @ PIVOT) + T[5][:3, 3]
        return R, t
    return T[piece.link][:3, :3], T[piece.link][:3, 3]


# ---------------------------------------------------------------- physics
DEFAULT = dict(
    dt=0.001,
    jaw_squeeze=3.0,       # deg the jaw servo aims past the recorded angle (gives the grip force)
    jaw_kp=6.0,            # N m / rad
    jaw_tau=0.35,          # N m, torque limit of the jaw servo
    jaw_mu=1.0,            # friction jaw - cube
    jaw_tc=0.006, jaw_zeta=1.0,
    table_mu=0.6, table_tc=0.006, table_zeta=0.5, table_torsion=0.005,
    cube_mass=0.016,
    black_mu=0.5, black_mass=0.005,
    cube_mu=0.6, impratio=8.0, grip_delay=0.0,
    spline=0.0,            # 0 = shape-preserving interpolation of the joint log, 1 = natural cubic spline
    delay=ROBOT_DELAY,
    jaw_dz=0.0,            # shift of the fixed jaw face (m)
    tip_radius=0.0025,     # rounding of the finger tips (m)
    cube_inertia=1.0,      # red cube: 1 = solid, 1.67 = thin shell
    jaw_dang=0.0,          # extra opening angle of the moving jaw (deg)
)


def _fmt(a):
    return ' '.join(f'{v:.7g}' for v in np.ravel(a))


def pad_box(p0, p1, thick, hx, up):
    """Box whose face runs from p0 to p1 (y,z in m); body of the box lies towards `up` (+1 or -1 in z)."""
    p0, p1 = np.asarray(p0), np.asarray(p1)
    d = p1 - p0
    L = np.linalg.norm(d)
    ang = np.arctan2(d[1], d[0])
    n = np.array([-d[1], d[0]]) / L
    if n[1] * up < 0:
        n = -n
    c = (p0 + p1) / 2 + n * thick / 2
    return (np.array([0, c[0], c[1]]), np.array([hx, L / 2, thick / 2]),
            np.array([np.cos(ang / 2), np.sin(ang / 2), 0, 0]))


def build_xml(P, cube0, black0, start):
    dz = P['jaw_dz']
    r = P['tip_radius']                     # the printed finger tips are rounded: a capsule across each tip
    geoms_fixed = [
        pad_box((-0.4945 + r, 0.0803 + dz), (-0.430, 0.0803 + dz), 0.008, 0.0065, -1),
        pad_box((-0.430, 0.0805 + dz), (-0.406, 0.0780 + dz), 0.010, 0.010, -1),
    ]
    geoms_move = [
        pad_box((-0.4950 + r, 0.0884 + 0.222 * r), (-0.4580, 0.0966), 0.008, 0.0065, 1),
        pad_box((-0.4580, 0.0966), (-0.4130, 0.1029), 0.010, 0.0080, 1),
    ]
    tips = [(np.array([0, -0.4945 + r, 0.0803 + dz - r]), r, 0.0065 - r),
            (np.array([0, -0.4950 + r, 0.0884 + 0.222 * r + r]), r, 0.0065 - r)]
    jf = f'friction="{P["jaw_mu"]} 0.008 0.0001" condim="4" priority="2" solref="{P["jaw_tc"]} {P["jaw_zeta"]}" ' \
         f'solimp="0.92 0.98 0.001" contype="2" conaffinity="0"'

    def gbox(g, origin):
        pos, size, quat = g
        return f'<geom type="box" pos="{_fmt(pos - origin)}" size="{_fmt(size)}" quat="{_fmt(quat)}" {jf}/>'

    def gcap(g, origin):
        pos, rad, half = g
        return (f'<geom type="capsule" pos="{_fmt(pos - origin)}" size="{_fmt([rad, half])}" '
                f'quat="0.7071068 0 0.7071068 0" {jf}/>')

    fixed = ''.join(gbox(g, HAND) for g in geoms_fixed) + gcap(tips[0], HAND)
    fixed += gbox((np.array([0, -0.400, 0.095]), np.array([0.015, 0.010, 0.025]), np.array([1., 0, 0, 0])), HAND)
    move = ''.join(gbox(g, PIVOT) for g in geoms_move) + gcap(tips[1], PIVOT)
    s = RED_SIZE / 2
    xml = f'''<mujoco>
<option timestep="{P['dt']}" integrator="implicitfast" cone="elliptic" impratio="{P['impratio']}" iterations="50"/>
<worldbody>
 <geom name="table" type="plane" pos="0 0 {TABLE_Z}" size="2 2 0.1" priority="1" condim="4"
   friction="{P['table_mu']} {P['table_torsion']} 0.0001" solref="{P['table_tc']} {P['table_zeta']}" solimp="0.9 0.96 0.001"/>
 <body name="hand" pos="{_fmt(start['hand'][0])}" quat="{_fmt(start['hand'][1])}" gravcomp="1">
  <freejoint name="hand"/>
  <inertial pos="0 0 0" mass="50" diaginertia="1 1 1"/>
  {fixed}
  <body name="jaw" pos="{_fmt(PIVOT - HAND)}" gravcomp="1">
   <joint name="jaw" type="hinge" axis="1 0 0" armature="0.00015"/>
   <inertial pos="0 -0.03 -0.005" mass="0.012" diaginertia="1e-5 3e-6 1e-5"/>
   {move}
  </body>
 </body>
 <body name="cube" pos="{_fmt(cube0[:3])}" quat="{_fmt(cube0[3:])}">
  <freejoint name="cube"/>
  <inertial pos="0 0 0" mass="{P['cube_mass']}" diaginertia="{_fmt([P['cube_inertia'] * P['cube_mass'] * RED_SIZE ** 2 / 6] * 3)}"/>
  <geom name="cube" type="box" size="{s} {s} {s}" friction="{P['cube_mu']} 0.005 0.0001" contype="1" conaffinity="3"/>
 </body>'''
    if black0 is not None:
        b = BLACK_SIZE / 2
        xml += f'''
 <body name="black" pos="{_fmt(black0[:3])}" quat="{_fmt(black0[3:])}">
  <freejoint name="black"/>
  <geom name="black" type="box" size="{b} {b} {b}" mass="{P['black_mass']}" friction="{P['black_mu']} 0.005 0.0001"
    contype="1" conaffinity="3"/>
 </body>'''
    for name, (_, origin, boxes) in BODIES.items():
        geoms = ''.join(f'<geom type="box" pos="{_fmt(np.subtract(c, origin))}" size="{_fmt(h)}" {jf}/>'
                        for c, h in boxes)
        xml += f'''
 <body name="{name}" pos="{_fmt(start[name][0])}" quat="{_fmt(start[name][1])}" gravcomp="1">
  <freejoint name="{name}"/>
  <inertial pos="0 0 0" mass="50" diaginertia="1 1 1"/>
  {geoms}
 </body>'''
    return xml + '\n</worldbody></mujoco>'


def yaw_pose(x, y, yaw, size):
    return np.array([x, y, TABLE_Z + size / 2, np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])


def _mat2quat(R):
    """(n,3,3) -> (n,4) wxyz, continuous sign."""
    q = Rotation.from_matrix(R).as_quat()[:, [3, 0, 1, 2]]
    flip = np.cumsum(np.r_[0, (q[1:] * q[:-1]).sum(1) < 0]) % 2
    return q * np.where(flip, -1.0, 1.0)[:, None]


# Parts of the robot that can touch something: link -> (body origin in home coordinates, boxes (centre, half size)).
# The gripper link (5) also carries the finger pads and the moving jaw, added in build_xml.
BODIES = {
    'fore': (3, np.array([0, -0.255, 0.096]), [((0, -0.236, 0.097), (0.016, 0.047, 0.017)),
                                               ((0, -0.306, 0.095), (0.017, 0.022, 0.017))]),
    'wrist': (4, np.array([0, -0.364, 0.094]), [((-0.002, -0.364, 0.094), (0.017, 0.024, 0.021))]),
}


class RobotDrive:
    """Pose and velocity of the gripper body and jaw target at every physics step (independent of contact settings)."""

    def __init__(self, t, joints, gripper, dt, delay, spline=0.0):
        traj = Trajectory(t, joints, gripper, delay, spline)
        self.traj = traj
        n = int(np.ceil((t[-1] - t[0]) / dt)) + 1
        self.times = t[0] + dt * np.arange(n)
        h = 0.5 * dt
        q, g = traj(self.times)
        T = fk(q)
        Tm = fk(traj(self.times - h)[0])
        Tp = fk(traj(self.times + h)[0])

        def track(link, origin):
            """pos, quat and free-joint velocity (world linear, body angular) of a point fixed to a link."""
            R, Ra, Rb = T[link][:, :3, :3], Tm[link][:, :3, :3], Tp[link][:, :3, :3]
            pos = R @ origin + T[link][:, :3, 3]
            v = ((Rb @ origin + Tp[link][:, :3, 3]) - (Ra @ origin + Tm[link][:, :3, 3])) / (2 * h)
            dR = np.swapaxes(Ra, 1, 2) @ Rb
            w = np.stack([dR[:, 2, 1] - dR[:, 1, 2], dR[:, 0, 2] - dR[:, 2, 0], dR[:, 1, 0] - dR[:, 0, 1]], 1)
            return pos, _mat2quat(R), np.concatenate([v, w / (4 * h)], 1)

        self.links = {'hand': track(5, HAND)}
        for name, (link, origin, _) in BODIES.items():
            self.links[name] = track(link, origin)
        self.pos, self.quat, self.vel = self.links['hand']
        self.jaw = jaw_angle(g)
        self.jawv = (jaw_angle(traj(self.times + h)[1]) - jaw_angle(traj(self.times - h)[1])) / (2 * h)


def simulate(t, joints, gripper, cube_xyyaw, black_xyyaw=None, params=None, drive=None):
    """One run from the first frame to the last. Returns dict with per-frame cube pose (pos + quat),
    black cube pose and jaw angle."""
    P = dict(DEFAULT)
    if params:
        P.update(params)
    t = np.asarray(t, float)
    dt = P['dt']
    if drive is None:
        drive = RobotDrive(t, joints, gripper, dt, P['delay'], P['spline'])
    cube0 = yaw_pose(*cube_xyyaw, RED_SIZE)
    black0 = None if black_xyyaw is None else yaw_pose(*black_xyyaw, BLACK_SIZE)
    start = {name: (tr[0][0], tr[1][0]) for name, tr in drive.links.items()}
    m = mujoco.MjModel.from_xml_string(build_xml(P, cube0, black0, start))
    d = mujoco.MjData(m)

    def adr(name):
        j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name)
        return m.jnt_qposadr[j], m.jnt_dofadr[j]

    robot = [(*adr(name), *tr) for name, tr in drive.links.items()]
    jq, jv = adr('jaw')
    cq, cv = adr('cube')
    bq = adr('black')[0] if black0 is not None else None
    squeeze = np.radians(P['jaw_squeeze'])
    opening = np.radians(P['jaw_dang'])
    jaw_cmd, jaw_vel = drive.jaw, drive.jawv
    if P['grip_delay']:
        jaw_cmd = np.interp(drive.times - P['grip_delay'], drive.times, drive.jaw)
        jaw_vel = np.interp(drive.times - P['grip_delay'], drive.times, drive.jawv)
    target = jaw_cmd + squeeze - opening
    d.qpos[jq] = drive.jaw[0] - opening
    kp, tau = P['jaw_kp'], P['jaw_tau']
    kd = 2 * np.sqrt(kp * 1.7e-4)
    frame_step = np.clip(np.round((t - t[0]) / dt).astype(int), 0, len(drive.times) - 1)
    cube = np.zeros((len(t), 7))
    black = np.zeros((len(t), 7)) if black0 is not None else None
    jaw = np.zeros(len(t))
    fi = 0
    qpos, qvel, force = d.qpos, d.qvel, d.qfrc_applied
    step = mujoco.mj_step
    for k in range(len(drive.times)):
        for q, v, pos, quat, vel in robot:          # the recorded motion moves the robot, and only the robot
            qpos[q:q + 3] = pos[k]
            qpos[q + 3:q + 7] = quat[k]
            qvel[v:v + 6] = vel[k]
        while fi < len(t) and frame_step[fi] == k:
            cube[fi] = qpos[cq:cq + 7]
            if black is not None:
                black[fi] = qpos[bq:bq + 7]
            jaw[fi] = qpos[jq]
            fi += 1
        u = kp * (target[k] - qpos[jq]) + kd * (jaw_vel[k] - qvel[jv])
        force[jv] = min(tau, max(-tau, u))
        step(m, d)
    while fi < len(t):
        cube[fi] = cube[fi - 1]
        if black is not None:
            black[fi] = black[fi - 1]
        jaw[fi] = jaw[fi - 1]
        fi += 1
    return dict(cube=cube, black=black, jaw=jaw, traj=drive.traj)
