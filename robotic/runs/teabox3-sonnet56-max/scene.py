"""Scene constants (calibrated on the dev videos), robot kinematics, start-state fit and the MuJoCo physics.

World frame: z up, table top at z=0, camera above the origin looking along +y, x to the right.
Box frame: origin at its near-front-bottom corner; x = p (out of the front face, toward the robot),
y = u (along the front face, away from the camera), z up.
"""
import numpy as np
import cv2
import mujoco
from scipy.optimize import minimize

# ---------------------------------------------------------------- calibration (fitted offline, see NOTES.md)
CAM = dict(f=669.7, hc=0.0853, pitch=0.0082, roll=-0.0136)
ROBOT = dict(Rx=0.1242, Ry=0.5316, a0=-58.79, s1=1.007, h2=0.0784, r2=0.0214, L2=0.116, L3=0.1164, e2=0.0511,
             c2=-1.66, c3=-5.24, c4=1.25, s2=-7.58, t2=-1.78, o5=-1.72, s5=-1.0, pu=0.0408, pv=0.0205, pw=0.0238,
             kjaw=1.3185, g0=0.145, lag=0.049, lat=0.0049, lat3=0.0109, lat4=0.0075)
BOX = dict(W=0.2305, H=0.1988, D=0.115, zshelf=0.1028, z0=0.1034, z1=0.1886, u0=0.0107, u1=0.2230, t=0.0103,
           ph=-0.004, zhinge=0.1097, theta_max=60.0)
BOX_POSE0 = np.array([-0.118, 0.352, 0.0])  # initial guess (x, y, yaw) for the first-frame fit

# gripper outlines in the hand frame (u forward, v toward the moving jaw), millimetres, traced on the first frame
JAW_OUTLINE = [(122.2, -6.1), (121.4, -4.3), (107.0, 7.1), (98.3, 13.1), (52.4, 30.6), (23.1, 41.8), (18.8, 35.5),
               (15.3, 36.7), (11.9, 25.9), (15.9, 21.7), (38.8, 15.2), (76.3, 0.8), (87.4, -0.6), (99.3, -0.8),
               (114.2, -7.2), (121.1, -9.7)]
FIXED_OUTLINE = [(123.3, -16.9), (123.3, -14.9), (118.7, -13.3), (110.8, -12.0), (99.4, -13.5), (88.4, -14.8),
                 (76.8, -12.9), (64.9, -11.4), (51.7, -8.5), (43.4, 11.4), (38.5, 14.2), (8.1, 38.3), (3.3, 33.4),
                 (1.3, 17.4), (0.6, -4.5), (6.2, -16.2), (7.9, -25.5), (29.4, -33.2), (51.4, -36.9), (67.5, -38.8),
                 (79.7, -34.4), (101.3, -28.4), (121.9, -19.4)]


def gripper_pieces(tooth=0.0):
    """Convex pieces (u, v, half width w, centre w) in metres for the moving jaw and the fixed finger + housing."""
    t = tooth * 1000
    jaw = [
        ([(121.4, -4.3), (121.1, -9.7 - t), (114.2, -7.2 - t), (107.0, 7.1), (99.3, -0.8)], 6.0, 2.0),
        ([(107.0, 7.1), (99.3, -0.8), (76.3, 0.8), (75.0, 22.0), (98.3, 13.1)], 7.5, 3.0),
        ([(75.0, 22.0), (76.3, 0.8), (38.8, 15.2), (40.0, 35.5), (52.4, 30.6)], 9.0, 5.0),
        ([(40.0, 35.5), (38.8, 15.2), (15.9, 21.7), (11.9, 25.9), (15.3, 36.7), (23.1, 41.8)], 11.0, 9.0),
    ]
    fixed = [
        ([(123.3, -16.9 + t), (123.3, -14.9 + t), (121.9, -19.4), (110.8, -12.0), (101.3, -28.4)], 6.0, 3.0),
        ([(110.8, -12.0), (99.4, -13.5), (88.4, -14.8), (79.7, -34.4), (101.3, -28.4)], 7.5, 3.0),
        ([(88.4, -14.8), (76.8, -12.9), (64.9, -11.4), (67.5, -38.8), (79.7, -34.4)], 9.0, 3.0),
        ([(64.9, -11.4), (51.7, -8.5), (51.4, -36.9), (67.5, -38.8)], 10.0, 3.0),
        ([(51.7, -8.5), (43.4, 11.4), (38.5, 14.2), (8.1, 38.3), (1.3, 17.4), (0.6, -4.5), (7.9, -25.5),
          (29.4, -33.2), (51.4, -36.9)], 19.0, 2.0),
    ]
    conv = lambda L: [(np.array(o) / 1000, hw / 1000, wc / 1000) for o, hw, wc in L]
    return conv(jaw), conv(fixed)


# ---------------------------------------------------------------- camera
def project(P):
    """World points (..., 3) -> pixels (..., 2) and depth (...)."""
    cp, sp = np.cos(CAM['pitch']), np.sin(CAM['pitch'])
    cr, sr = np.cos(CAM['roll']), np.sin(CAM['roll'])
    Q = np.asarray(P, float) - np.array([0, 0, CAM['hc']])
    x = Q[..., 0]
    y = Q[..., 1] * cp - Q[..., 2] * sp
    z = Q[..., 1] * sp + Q[..., 2] * cp
    x, z = x * cr - z * sr, x * sr + z * cr
    return np.stack([320 + CAM['f'] * x / y, 240 - CAM['f'] * z / y], -1), y


def camera_axes():
    """Right, up, forward unit vectors of the recorded camera in the world frame."""
    cp, sp = np.cos(CAM['pitch']), np.sin(CAM['pitch'])
    cr, sr = np.cos(CAM['roll']), np.sin(CAM['roll'])
    ex = np.array([1.0, 0, 0])
    ey = np.array([0, cp, -sp])
    ez = np.array([0, sp, cp])
    return ex * cr - ez * sr, ex * sr + ez * cr, ey


# ---------------------------------------------------------------- robot
def joint_targets(q, g):
    """Recorded joints (deg) and gripper -> MuJoCo joint angles (rad): pan, lift, elbow, wrist, roll, jaw."""
    r = ROBOT
    rad = np.radians
    q = np.asarray(q, float)
    a = rad(r['a0'] + r['s1'] * q[..., 0])
    q2 = q[..., 1] + r['s2'] * np.cos(rad(q[..., 1])) + r['t2'] * np.sin(rad(q[..., 1]))  # gravity sag
    a2 = rad(q2 + r['c2'])
    a3 = rad(q2 - q[..., 2] + r['c2'] + r['c3'])
    a4 = rad(q2 - q[..., 2] - q[..., 3] + r['c2'] + r['c3'] + r['c4'])
    th = rad(r['s5'] * (q[..., 4] - r['o5']))
    jaw = rad(r['kjaw'] * (np.asarray(g, float) - r['g0']))
    return np.stack([-a, a2, a3 - a2, a4 - a3, th, jaw], -1)


JOINTS = ['pan', 'lift', 'elbow', 'wflex', 'roll', 'jaw']


# ---------------------------------------------------------------- start state from the first frame
def box_axes(yaw):
    d = np.array([np.sin(yaw), np.cos(yaw), 0.0])
    n = np.array([np.cos(yaw), -np.sin(yaw), 0.0])
    return d, n


def loop_region(x):
    """Pixels around the cord loop for a box at (x, y, yaw); the loop hides part of the door there."""
    d, n = box_axes(x[2])
    o = np.array([x[0], x[1], 0.0])
    z = np.array([0, 0, 1.0])
    a = project(o + 0.103 * d + 0.185 * z)[0]
    b = project(o + 0.115 * d + 0.022 * n + 0.169 * z)[0]
    ex = np.zeros((480, 640), np.uint8)
    cv2.line(ex, tuple(np.round(a).astype(int)), tuple(np.round(b).astype(int)), 1, 13)
    return ex > 0


def fit_box_pose(mask, verbose=False):
    """(x, y, yaw) of the box that best explains the mask of the closed upper door in the first frame."""
    mask = mask > 0
    z = np.array([0, 0, 1.0])
    B = BOX

    def corners(x):
        d, n = box_axes(x[2])
        o = np.array([x[0], x[1], 0.0])
        return np.array([o + B['u0'] * d + B['z0'] * z, o + B['u1'] * d + B['z0'] * z,
                         o + B['u1'] * d + B['z1'] * z, o + B['u0'] * d + B['z1'] * z])

    keep = ~loop_region(BOX_POSE0)
    m = mask & keep

    from render import raster
    quad = np.array([[0, 1, 2], [0, 2, 3]])

    def cost(x):
        uv, depth = project(corners(x))
        lo = np.maximum(np.floor(uv.min(0)).astype(int), 0)
        hi = np.minimum(np.ceil(uv.max(0)).astype(int) + 1, [640, 480])
        a = np.zeros((480, 640), bool)
        if (hi > lo).all():
            a[lo[1]:hi[1], lo[0]:hi[0]] = raster(uv[quad], 1.0 / depth[quad], (lo[0], lo[1], hi[0], hi[1])) >= 0
        a &= keep
        return -(a & m).sum() / max((a | m).sum(), 1)

    # coarse search on the centroid first, so that a start state far from the dev ones is still found
    best = BOX_POSE0.copy()
    if -cost(best) < 0.9:
        cands = [BOX_POSE0 + np.array([dx, dy, dp]) for dx in np.arange(-0.08, 0.081, 0.016)
                 for dy in np.arange(-0.08, 0.101, 0.02) for dp in np.arange(-0.24, 0.25, 0.08)]
        best = min(cands, key=cost)
    x, step = best, np.array([0.01, 0.02, 0.04])
    for _ in range(3):
        res = minimize(cost, x, method='Nelder-Mead',
                       options={'initial_simplex': [x] + [x + np.eye(3)[i] * step[i] for i in range(3)],
                                'xatol': 1e-5, 'fatol': 1e-7, 'maxiter': 300})
        x, step = res.x, step * 0.5
    if verbose:
        print('box pose', np.round(x, 4), 'first-frame IoU', round(-cost(x), 4))
    return x


def refine_box_pose(P, mask, x0, joints, gripper, verbose=False):
    """Second pass of the start-state fit, with the renderer used for the output masks, so that the edge of the
    door panel and whatever hides part of it (cord loop, box walls) sit where they belong for each candidate."""
    from render import MaskRenderer
    keep = ~loop_region(x0)
    mask = (mask > 0) & keep
    first = simulate(P, x0, np.zeros(1), joints[:1], gripper[:1])
    R = MaskRenderer(P)
    xpos, xmat = first['xpos'][0], first['xmat'][0]
    moving = [BODIES.index(b) for b in ('box', 'door', 'loop')]
    o0 = np.array([x0[0], x0[1], 0.0])

    def cost(x):
        c, s = np.cos(x0[2] - x[2]), np.sin(x0[2] - x[2])
        Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
        p, m = xpos.copy(), xmat.copy()
        p[moving] = (xpos[moving] - o0) @ Rz.T + np.array([x[0], x[1], 0.0])
        m[moving] = Rz @ xmat[moving]
        a = R(p, m) & keep
        return -(a & mask).sum() / max((a | mask).sum(), 1)

    x, step = np.array(x0, float), np.array([0.006, 0.015, 0.03])
    for _ in range(3):
        res = minimize(cost, x, method='Nelder-Mead',
                       options={'initial_simplex': [x] + [x + np.eye(3)[i] * step[i] for i in range(3)],
                                'xatol': 1e-5, 'fatol': 1e-7, 'maxiter': 250})
        x, step = res.x, step * 0.4
    if verbose:
        print('box pose', np.round(x, 4), 'first-frame IoU', round(-cost(x), 4))
    return x


# ---------------------------------------------------------------- MuJoCo model
def _v(a):
    return ' '.join(f'{float(x):.6g}' for x in np.ravel(a))


def loop_points(P):
    """Cord loop centre line in the box frame: from the door face out and back."""
    ua = P['loop_u'] - P['loop_w'] / 2
    ub = P['loop_u'] + P['loop_w'] / 2
    za, po, zo = P['loop_za'], P['loop_p'], P['loop_za'] - P['loop_droop']
    f = lambda s, u: (po * s, u, za + (zo - za) * s)
    return np.array([f(0.0, ua), f(0.65, ua), f(0.95, ua + 0.005), f(1.0, (ua + ub) / 2), f(0.95, ub - 0.005),
                     f(0.65, ub), f(0.0, ub)])


def build_xml(P, pose):
    B, r = BOX, ROBOT
    W, H, D = B['W'], B['H'], B['D']
    t_wall = 0.010
    bx, by, yaw = pose
    jaw_p, fix_p = gripper_pieces(P['tooth'])
    meshes, jaw_geoms, hand_geoms = [], '', ''
    piv = np.array([r['pu'], r['pw'], r['pv']])
    for name, pieces, off in (('jaw', jaw_p, piv), ('fix', fix_p, np.zeros(3))):
        for i, (outline, hw, wc) in enumerate(pieces):
            verts = [(u - off[0], w - off[1], v - off[2]) for u, v in outline for w in (wc - hw, wc + hw)]
            meshes.append(f'<mesh name="{name}{i}" vertex="{_v(verts)}"/>')
            g = (f'<geom name="{name}{i}" type="mesh" mesh="{name}{i}" class="grip"/>\n')
            if name == 'jaw':
                jaw_geoms += g
            else:
                hand_geoms += g

    def wall(name, lo, hi, cls='box', extra=''):
        lo, hi = np.array(lo, float), np.array(hi, float)
        return f'<geom name="{name}" type="box" pos="{_v((lo + hi) / 2)}" size="{_v((hi - lo) / 2)}" class="{cls}" {extra}/>\n'

    # box walls: box frame (p, u, z)
    walls = ''
    walls += wall('near_side', (-D, 0, 0.002), (0, B['u0'] - 0.001, H))
    walls += wall('far_side', (-D, B['u1'] + 0.001, 0.002), (0, W, H))
    walls += wall('bottom', (-D, 0, 0.0), (0, W, 0.014), cls='foot')
    walls += wall('shelf', (-D, B['u0'], B['zshelf'] - 0.008), (-0.013, B['u1'], B['zshelf']))
    walls += wall('top', (-D, B['u0'], H - t_wall), (0, B['u1'], H))
    walls += wall('back', (-D, B['u0'], 0.014), (-D + 0.008, B['u1'], H - t_wall))
    walls += wall('lower_door', (-0.010, B['u0'], 0.014), (0, B['u1'], B['zshelf'] - 0.004))

    ph, zh = B['ph'], B['zhinge']
    # door panel relative to the hinge axis
    panel = wall('panel', (-B['t'] - ph, B['u0'], B['z0'] - zh), (-ph, B['u1'], B['z1'] - zh), cls='door')
    r_com, th0 = P['door_r'], np.radians(P['door_th0'])
    com = (-r_com * np.sin(th0), (B['u0'] + B['u1']) / 2, r_com * np.cos(th0))
    md = P['door_m']
    idoor = md * np.array([0.21 ** 2 + 0.08 ** 2, 0.05 ** 2 + 0.08 ** 2, 0.05 ** 2 + 0.21 ** 2]) / 12

    pts = loop_points(P) - np.array([ph, 0, zh])
    za = P['loop_za'] - zh
    anchor = np.array([-ph, 0.0, za])
    loop = ''
    for i in range(len(pts) - 1):
        a, b = pts[i] - anchor, pts[i + 1] - anchor
        loop += f'<geom name="loop{i}" type="capsule" fromto="{_v(a)} {_v(b)}" size="{P["loop_r"]:.5g}" class="cord"/>\n'

    mb = P['box_m']
    com_box = (-P['box_com_p'], W / 2 + P.get('box_com_u', 0.0), P['box_com_z'])
    ibox = mb * np.array([W ** 2 + H ** 2, D ** 2 + H ** 2, D ** 2 + W ** 2]) / 12

    kp = P['arm_kp']
    act = ''
    for j in JOINTS[:5]:
        kv = 2 * 0.9 * np.sqrt(kp * P['arm_inertia'])
        act += f'<position name="{j}" joint="{j}" kp="{kp:.5g}" kv="{kv:.5g}" forcerange="-4 4"/>\n'
    kpj = P['jaw_kp']
    act += (f'<position name="jaw" joint="jaw" kp="{kpj:.5g}" kv="{2 * np.sqrt(kpj * 0.002):.5g}" '
            f'forcerange="-{P["jaw_tau"]:.5g} {P["jaw_tau"]:.5g}"/>\n')
    arm = P['arm_inertia']

    xml = f"""
<mujoco model="teabox">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="{P['dt']:.5g}" integrator="implicitfast" cone="elliptic" impratio="{P['impratio']:.4g}"/>
  <default>
    <default class="box"><geom contype="1" conaffinity="4" friction="{P['wood_mu']:.4g} 0.005 0.0001" density="0" group="0"/></default>
    <default class="foot"><geom contype="8" conaffinity="4" friction="{P['table_mu']:.4g} 0.005 0.0001" solref="0.004 1" density="0"/></default>
    <default class="door"><geom contype="2" conaffinity="4" friction="{P['wood_mu']:.4g} 0.005 0.0001" density="0"/></default>
    <default class="cord"><geom contype="2" conaffinity="4" condim="4" friction="{P['grip_mu']:.4g} 0.02 0.0001" priority="1" solref="{P['cord_solref']:.4g} 1" solimp="0.9 0.98 0.001" density="0"/></default>
    <default class="grip"><geom contype="4" conaffinity="11" condim="4" friction="{P['grip_mu']:.4g} 0.02 0.0001" solref="{P['cord_solref']:.4g} 1" solimp="0.9 0.98 0.001" density="0"/></default>
  </default>
  <asset>{''.join(meshes)}</asset>
  <worldbody>
    <geom name="table" type="plane" size="2 2 0.1" contype="16" conaffinity="8" friction="{P['table_mu']:.4g} 0.005 0.0001"/>
    <body name="box" pos="{bx:.6g} {by:.6g} 0.0002" euler="0 0 {-yaw:.6g}">
      <freejoint name="box"/>
      <inertial pos="{_v(com_box)}" mass="{mb:.5g}" diaginertia="{_v(ibox)}"/>
      {walls}
      <body name="door" pos="{ph:.6g} 0 {zh:.6g}">
        <joint name="hinge" type="hinge" axis="0 1 0" range="0 {np.radians(B['theta_max']):.6g}" frictionloss="{P['hinge_fric']:.5g}" damping="{P['hinge_damp']:.5g}" armature="{P['hinge_arm']:.5g}" solreflimit="0.008 1" solimplimit="0.95 0.99 0.01"/>
        <inertial pos="{_v(com)}" mass="{md:.5g}" diaginertia="{_v(idoor)}"/>
        {panel}
        <body name="loop" pos="{_v(anchor)}">
          <joint name="loop_slide" type="slide" axis="0 1 0" stiffness="{P['loop_ks']:.5g}" damping="{2 * np.sqrt(P['loop_ks'] * 0.005):.5g}" range="-0.02 0.02" solreflimit="0.008 1"/>
          <joint name="loop" type="hinge" axis="0 1 0" stiffness="{P['loop_k']:.5g}" damping="{P['loop_damp']:.5g}" armature="2e-6" range="-1.9 1.9"/>
          <inertial pos="{_v((pts.mean(0) - anchor) * np.array([1, 0, 1]) + np.array([0, P['loop_u'], 0]))}" mass="0.005" diaginertia="1e-6 4e-7 1e-6"/>
          {loop}
        </body>
      </body>
    </body>
    <body name="turret" pos="{r['Rx']:.6g} {r['Ry']:.6g} 0" euler="0 0 {np.pi:.10g}" gravcomp="1">
      <joint name="pan" type="hinge" axis="0 0 1" armature="{arm:.4g}"/>
      <inertial pos="0 0 0.04" mass="0.1" diaginertia="1e-4 1e-4 1e-4"/>
      <body name="upper" pos="{r['r2']:.6g} 0 {r['h2']:.6g}" gravcomp="1">
        <joint name="lift" type="hinge" axis="0 -1 0" armature="{arm:.4g}"/>
        <inertial pos="{r['L2'] / 2} 0 0" mass="0.1" diaginertia="5e-5 1.5e-4 1.5e-4"/>
        <body name="fore" pos="{r['L2']} 0 0" gravcomp="1">
          <joint name="elbow" type="hinge" axis="0 -1 0" armature="{arm:.4g}"/>
          <inertial pos="{r['L3'] / 2} 0 0" mass="0.1" diaginertia="5e-5 1.5e-4 1.5e-4"/>
          <geom name="forearm" type="capsule" fromto="0.02 0 0 {r['L3'] - 0.02:.4g} 0 0" size="0.016" class="grip"/>
          <body name="wrist" pos="{r['L3']} 0 0" gravcomp="1">
            <joint name="wflex" type="hinge" axis="0 -1 0" armature="{arm:.4g}"/>
            <inertial pos="0 0 0.025" mass="0.07" diaginertia="4e-5 4e-5 4e-5"/>
            <geom name="wristg" type="capsule" fromto="0 0 0.005 -0.005 0 0.04" size="0.015" class="grip"/>
            <body name="hand" pos="0 0 {r['e2']:.6g}" gravcomp="1">
              <joint name="roll" type="hinge" axis="-1 0 0" armature="{arm:.4g}"/>
              <inertial pos="0.04 0 0" mass="0.1" diaginertia="5e-5 8e-5 8e-5"/>
              {hand_geoms}
              <geom name="gservo" type="box" pos="-0.018 0 0.009" size="0.015 0.012 0.012" class="grip"/>
              <body name="jaw" pos="{r['pu']:.6g} {r['pw']:.6g} {r['pv']:.6g}" gravcomp="1">
                <joint name="jaw" type="hinge" axis="0 -1 0" armature="0.002"/>
                <inertial pos="0.03 -0.02 -0.01" mass="0.02" diaginertia="1e-5 1e-5 1e-5"/>
                {jaw_geoms}
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
  <contact>
    <exclude body1="box" body2="loop"/>
    <exclude body1="box" body2="door"/>
  </contact>
  <actuator>
    {act}
  </actuator>
</mujoco>"""
    return xml


BODIES = ['box', 'door', 'loop', 'turret', 'upper', 'fore', 'wrist', 'hand', 'jaw']


_DIVERGED = (mujoco.mjtWarning.mjWARN_BADQPOS, mujoco.mjtWarning.mjWARN_BADQVEL, mujoco.mjtWarning.mjWARN_BADQACC)


def simulate(P, pose, t, joints, gripper, frames=None):
    """Run the physics once from the first frame to the last.

    pose: start (x, y, yaw) of the box; t, joints, gripper: the recorded robot motion.
    Returns per-frame body poses: {'xpos': (n, nbody, 3), 'xmat': (n, nbody, 3, 3), 'theta': (n,)}.
    Frames not listed in `frames` are not stored (the run itself always covers the whole motion).
    """
    t = np.asarray(t, float)
    n = len(t)
    model = mujoco.MjModel.from_xml_string(build_xml(P, pose))
    data = mujoco.MjData(model)
    dt = model.opt.timestep
    qadr = [model.joint(j).qposadr[0] for j in JOINTS]
    vadr = [model.joint(j).dofadr[0] for j in JOINTS]
    aid = [model.actuator(j).id for j in JOINTS]
    hinge_q = model.joint('hinge').qposadr[0]
    hinge_v = model.joint('hinge').dofadr[0]
    bid = [model.body(b).id for b in BODIES]

    # the video lags the joint readings slightly: the robot shown at time s is the recording at s - lag
    T = t - t[0]
    target = joint_targets(joints, gripper)
    sag_t = T + ROBOT['lag']
    nsub = max(1, int(round(0.1 / dt)))

    def at(s):
        return np.array([np.interp(s, sag_t, target[:, i]) for i in range(6)])

    # fine grid of targets and their velocities
    grid = np.arange(0, T[-1] + 2 * dt, dt)
    tg = np.stack([np.interp(grid, sag_t, target[:, i]) for i in range(6)], 1)
    vel = np.gradient(tg, dt, axis=0) if len(grid) > 1 else np.zeros_like(tg)
    k_kv = np.array([model.actuator_biasprm[a, 2] / model.actuator_biasprm[a, 1] for a in aid])  # kv / kp
    ctrl = tg + vel * k_kv  # velocity feed-forward of the servo

    q0 = at(0.0)
    for i in range(6):
        data.qpos[qadr[i]] = q0[i]
        data.ctrl[aid[i]] = q0[i]
    mujoco.mj_forward(model, data)

    store = range(n) if frames is None else frames
    store = set(int(k) for k in store)
    out_x = np.zeros((n, len(bid), 3))
    out_R = np.zeros((n, len(bid), 3, 3))
    theta = np.zeros(n)
    tc, thc = P['catch_tau'], np.radians(P['catch_deg'])

    def step(c):
        th = data.qpos[hinge_q]
        # magnetic catch: a torque that holds the door shut and fades as the magnet leaves its plate
        data.qfrc_applied[hinge_v] = -tc * min(1.0, max(0.0, 1.0 - th / thc))
        data.ctrl[:] = c
        mujoco.mj_step(model, data)

    # let the box and the cord settle with the robot at rest
    for _ in range(int(0.3 / dt)):
        step(q0)

    s = 0  # physics steps taken since the first frame
    for k in range(n):
        while (s + 0.5) * dt < T[k]:
            step(ctrl[min(s, len(grid) - 1)])
            s += 1
        if k in store:
            mujoco.mj_kinematics(model, data)
            out_x[k] = data.xpos[bid]
            out_R[k] = data.xmat[bid].reshape(-1, 3, 3)
            theta[k] = data.qpos[hinge_q]
        # MuJoCo resets a run that blows up and carries on, so look at its warning counters too
        if not np.isfinite(data.qpos).all() or any(data.warning[int(w)].number for w in _DIVERGED):
            raise FloatingPointError('simulation diverged')
    return dict(xpos=out_x, xmat=out_R, theta=theta)
