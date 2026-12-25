"""MuJoCo simulation of the scene. The recorded robot motion drives the gripper (hand pose and finger
opening); the mug is a free rigid body that only feels gravity and contact forces."""
import numpy as np
import mujoco
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation
import meshes
import scene
from camera import DELAY
from perception import pose_matrix

UR5_D = [0.089159, 0, 0, 0.10915, 0.09465, 0.0823]
UR5_A = [0, -0.425, -0.39225, 0, 0, 0]
UR5_AL = [np.pi / 2, 0, 0, np.pi / 2, -np.pi / 2, 0]

# contact and material parameters; those marked * were fitted to the three example videos (see NOTES.md)
PHYS = dict(mass=0.08, mu_finger=0.838, mu_tree=0.166, mu_table=0.7, kp=2500.0, fmax=10.1,  # * mu_finger, mu_tree, fmax
            wall=0.0046, tors=0.00606, peg_r=0.00398, peg_k=2.87,  # * all four
            grip_x=0.00196, grip_y=-0.00109,  # * offset of the collision fingers from the drawn ones
            solref=0.004, peg_zeta=1.0, delay=DELAY, table_z=scene.TABLE_Z)


def fk_all(q):
    """Transforms of the base and the six joint frames of the UR5."""
    T = np.eye(4)
    out = [T]
    for th, d, a, al in zip(q, UR5_D, UR5_A, UR5_AL):
        c, s, ca, sa = np.cos(th), np.sin(th), np.cos(al), np.sin(al)
        T = T @ np.array([[c, -s * ca, s * sa, a * c], [s, c * ca, -c * sa, a * s], [0, sa, ca, d], [0, 0, 0, 1]])
        out.append(T)
    return out


class Motion:
    """Smooth interpolation of the recorded robot motion."""

    def __init__(self, robot):
        t = np.asarray(robot['t'], float)
        t = t - t[0]
        self.t = t
        q = np.unwrap(np.asarray(robot['joints'], float), axis=0)
        g = np.asarray(robot['gripper'], float)
        if len(t) > 1:
            self._q = PchipInterpolator(t, q, axis=0)
        else:
            self._q = lambda x: np.broadcast_to(q[0], np.shape(x) + (6,))
        self._g = lambda x: np.interp(x, t, g)

    def joints(self, x):
        return self._q(np.clip(x, self.t[0], self.t[-1]))

    def opening(self, x):
        return float(self._g(np.clip(x, self.t[0], self.t[-1])))

    def hand(self, x):
        return fk_all(self.joints(x))[-1]


def _fmt(a):
    return ' '.join(f'{v:.6g}' for v in np.ravel(a))


def _quat(R):
    q = Rotation.from_matrix(R).as_quat()
    return np.r_[q[3], q[:3]]


def mug_geoms(p, wall, nseg=32):
    """Collision geoms of the mug, (kind, type, size, position, quaternion): boxes and one disc."""
    H, w, fl = p['H'], wall, p['floor']
    Rt, Rb = p['Rt'], p['Rb']
    out = []
    slope = np.arctan2(Rt - Rb, H)
    z0 = 0.001
    hz = (H - z0) / 2 / np.cos(slope)
    zc = (H + z0) / 2
    rc = meshes.mug_radius(p, zc) - w / 2 / np.cos(slope)
    # inner side of a box is narrower than the outer one; the mean of both keeps gaps small
    hy = (rc + w / 4) * np.tan(np.pi / nseg)
    for k in range(nseg):
        th = 2 * np.pi * k / nseg
        R = Rotation.from_euler('ZY', [th, slope]).as_matrix()
        pos = [rc * np.cos(th), rc * np.sin(th), zc]
        out.append(('wall', 'box', [w / 2, hy, hz], pos, _quat(R)))
    out.append(('floor', 'cylinder', [Rb - 0.0025, fl / 2], [0, 0, fl / 2], [1, 0, 0, 0]))
    for i, P in enumerate(meshes.handle_segments(p)):
        c = P.mean(0)
        # corner order: (a+n, y-), (a+n, y+), (a-n, y-), (a-n, y+), (b+n ...), ...
        n = P[0] - P[2]
        d = P[4] - P[0]
        L, t = np.linalg.norm(d), np.linalg.norm(n)
        ex = d / L
        ey = np.array([0, 1.0, 0])
        ez = np.cross(ex, ey)
        R = np.stack([ex, ey, ez], 1)
        out.append(('handle', 'box', [L / 2, p['wh'] / 2, t / 2], c, _quat(R)))
    return out


def build_xml(tree_pose, mug_pose, phys, mug, tree, dt=0.001, g0=0.11):
    table_z = phys['table_z']
    solref = f"{phys['solref']} 1"
    env = f'contype="2" conaffinity="1" solref="{solref}" solimp="0.95 0.99 0.001" condim="4"'
    assets, geoms_hand, fingers = [], [], {1: [], -1: []}

    def mesh_geom(name, V, extra):
        assets.append(f'<mesh name="{name}" vertex="{_fmt(V)}"/>')
        return f'<geom type="mesh" mesh="{name}" {extra}/>'

    fric_f = f'friction="{phys["mu_finger"]} {phys["tors"]} 0.0001" {env}'
    grip = np.array([phys['grip_x'], phys['grip_y'], 0.0])
    for i, (name, (V, F)) in enumerate(meshes.gripper_body_parts()):
        geoms_hand.append(mesh_geom(f'body{i}', V, fric_f))
    for s in (1, -1):
        link, fin = meshes.finger_parts(s)
        for i, (V, F) in enumerate(link):
            fingers[s].append(mesh_geom(f'link{i}{"ab"[s < 0]}', V + grip, fric_f))
        # flat inner gripping face as a box (gives several contact points), the rest as a mesh
        fingers[s].append(f'<geom type="box" size="0.003 0.0110 0.0585" pos="{_fmt(grip + [s * 0.003, 0.0003, 0.1735])}" {fric_f}/>')
        V = meshes.prism_xz([(s * x, z) for x, z in [(0.004, 0.116), (0.0475, 0.112), (0.0205, 0.217), (0.004, 0.226)]],
                            -0.0109, 0.0115)[0]
        fingers[s].append(mesh_geom(f'fin{"ab"[s < 0]}', V + grip, fric_f))

    tx, ty, tyaw = tree_pose
    fric_t = f'friction="{phys["mu_tree"]} 0.003 0.0001" {env}'
    s, th, a = tree['plate'] / 2, tree['thick'], tree['post'] / 2
    tree_geoms = [f'<geom type="box" size="{s} {s} {th / 2}" pos="0 0 {th / 2}" {fric_t}/>',
                  f'<geom type="box" size="{a} {a} {tree["height"] / 2}" pos="0 0 {th + tree["height"] / 2}" {fric_t}/>']
    # each peg is an elastic stick: two hinges at its root (the videos show the pegs giving way by ~1 cm
    # while the handle is put on them and sagging ~3 mm under the weight of the mug)
    pegs = []
    for k, (a0, a1) in enumerate(meshes.tree_pegs(tree)):
        d = (a1 - a0) / np.linalg.norm(a1 - a0)
        end = a1 - d * phys['peg_r']
        side = np.cross(d, [0, 0, 1.0])
        side /= np.linalg.norm(side)
        up = np.cross(side, d)
        damp = 2 * np.sqrt(phys['peg_k'] * 2e-4) * phys['peg_zeta']
        joints = ''.join(f'<joint name="peg{k}{n}" type="hinge" pos="{_fmt(a0)}" axis="{_fmt(ax)}" stiffness="{phys["peg_k"]}" '
                         f'damping="{damp:.5g}" armature="2e-4"/>' for n, ax in (('a', side), ('b', up)))
        pegs.append(f'<body name="peg{k}" gravcomp="1">{joints}'
                    f'<geom type="capsule" size="{phys["peg_r"]}" fromto="{_fmt(a0)} {_fmt(end)}" mass="0.004" {fric_t}/></body>')

    geoms = mug_geoms(mug, phys['wall'])
    vols = [8 * np.prod(sz) if ty_ == 'box' else 2 * np.pi * sz[0] ** 2 * sz[1] for _, ty_, sz, _, _ in geoms]
    dens = phys['mass'] / sum(vols)
    mug_xml = []
    for (_, ty_, sz, pos, quat), v in zip(geoms, vols):
        mug_xml.append(f'<geom name="m{len(mug_xml)}" type="{ty_}" size="{_fmt(sz)}" pos="{_fmt(pos)}" quat="{_fmt(quat)}" '
                       f'mass="{v * dens:.6g}" contype="1" conaffinity="2" condim="4" friction="0.05 0.001 0.0001" '
                       f'solref="{solref}" solimp="0.95 0.99 0.001"/>')

    Tm = pose_matrix(*mug_pose, z=table_z + 0.0002)
    Tt = pose_matrix(*tree_pose, z=table_z)
    return f'''<mujoco>
<option timestep="{dt}" integrator="implicitfast" cone="elliptic" impratio="10" iterations="60" noslip_iterations="3"/>
<asset>{''.join(assets)}</asset>
<worldbody>
  <geom type="plane" size="3 3 0.1" pos="0 0 {table_z}" friction="{phys['mu_table']} 0.003 0.0001" {env} priority="1"/>
  <body name="tree" pos="{_fmt(Tt[:3, 3])}" quat="{_fmt(_quat(Tt[:3, :3]))}">{''.join(tree_geoms)}{''.join(pegs)}</body>
  <body name="hand" gravcomp="1">
    <freejoint name="hand"/>
    <inertial pos="0 0 0.08" mass="30" diaginertia="0.5 0.5 0.5"/>
    {''.join(geoms_hand)}
    <body name="fa" gravcomp="1"><joint name="fa" type="slide" axis="1 0 0" damping="8" armature="0.05"/>
      <inertial pos="0.01 0 0.15" mass="0.08" diaginertia="1e-4 1e-4 1e-4"/>{''.join(fingers[1])}</body>
    <body name="fb" gravcomp="1"><joint name="fb" type="slide" axis="-1 0 0" damping="8" armature="0.05"/>
      <inertial pos="-0.01 0 0.15" mass="0.08" diaginertia="1e-4 1e-4 1e-4"/>{''.join(fingers[-1])}</body>
  </body>
  <body name="mug" pos="{_fmt(Tm[:3, 3])}" quat="{_fmt(_quat(Tm[:3, :3]))}">
    <freejoint name="mug"/>{''.join(mug_xml)}</body>
</worldbody>
<equality><joint joint1="fa" joint2="fb" solref="0.002 1"/></equality>
<actuator>
  <position joint="fa" kp="{phys['kp']}" forcelimited="true" forcerange="-{phys['fmax']} {phys['fmax']}"/>
  <position joint="fb" kp="{phys['kp']}" forcelimited="true" forcerange="-{phys['fmax']} {phys['fmax']}"/>
</actuator>
</mujoco>'''


def simulate(robot, tree_pose, mug_pose, phys=None, mug=None, tree=None, dt=0.001, times=None):
    """Run the whole motion once. Returns mug poses (n,4,4), finger openings (n,) and the hand poses (n,4,4)
    at the video frame times (and the deflection angles of the pegs, (n,4,2)). tree_pose, mug_pose, mug and tree describe the scene at height phys['table_z']."""
    ph = dict(PHYS)
    ph.update(phys or {})
    mug = scene.mug_dims(ph['table_z'], meshes.MUG_CONTACT) if mug is None else mug
    tree = scene.tree_dims(ph['table_z']) if tree is None else tree
    mot = Motion(robot)
    times = mot.t if times is None else times
    delay = ph['delay']
    g0 = mot.opening(0)
    model = mujoco.MjModel.from_xml_string(build_xml(tree_pose, mug_pose, ph, mug, tree, dt, g0))
    # if the solver ever diverged, MuJoCo would silently put everything back to the start; never do that
    model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_AUTORESET
    data = mujoco.MjData(model)
    jid = lambda n: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)
    hq, hv = model.jnt_qposadr[jid('hand')], model.jnt_dofadr[jid('hand')]
    fa, fb = model.jnt_qposadr[jid('fa')], model.jnt_qposadr[jid('fb')]
    mq = model.jnt_qposadr[jid('mug')]

    nstep = int(np.ceil(times[-1] / dt)) + 1
    ts = np.arange(nstep + 1) * dt - delay
    Q = mot.joints(np.clip(ts, mot.t[0], mot.t[-1]))
    pos = np.empty((nstep + 1, 3))
    quat = np.empty((nstep + 1, 4))
    Rs = np.empty((nstep + 1, 3, 3))
    for i in range(nstep + 1):
        T = fk_all(Q[i])[-1]
        pos[i] = T[:3, 3]
        Rs[i] = T[:3, :3]
    q = Rotation.from_matrix(Rs).as_quat()
    quat[:, 0], quat[:, 1:] = q[:, 3], q[:, :3]
    vel = (pos[1:] - pos[:-1]) / dt
    # angular velocity in the body frame
    r = Rotation.from_matrix(Rs)
    omega = (r[:-1].inv() * r[1:]).as_rotvec() / dt
    opening = np.interp(ts, mot.t, np.asarray(robot['gripper'], float))

    frame_step = np.minimum(np.round(times / dt).astype(int), nstep - 1)
    want = {}
    for i, s in enumerate(frame_step):
        want.setdefault(int(s), []).append(i)
    mug_T = np.zeros((len(times), 4, 4))
    hand_T = np.zeros((len(times), 4, 4))
    fingers = np.zeros(len(times))
    pegq = np.zeros((len(times), 4, 2))
    pq = [[model.jnt_qposadr[jid(f'peg{k}{n}')] for n in 'ab'] for k in range(4)]

    data.qpos[fa] = data.qpos[fb] = g0 / 2
    for step in range(nstep):
        data.qpos[hq:hq + 3] = pos[step]
        data.qpos[hq + 3:hq + 7] = quat[step]
        data.qvel[hv:hv + 3] = vel[step]
        data.qvel[hv + 3:hv + 6] = omega[step]
        data.ctrl[:] = opening[step] / 2
        if step in want:
            T = np.eye(4)
            qm = data.qpos[mq + 3:mq + 7]
            T[:3, :3] = Rotation.from_quat([qm[1], qm[2], qm[3], qm[0]]).as_matrix()
            T[:3, 3] = data.qpos[mq:mq + 3]
            H = np.eye(4)
            H[:3, :3] = Rs[step]
            H[:3, 3] = pos[step]
            for i in want[step]:
                mug_T[i] = T
                hand_T[i] = H
                fingers[i] = data.qpos[fa] + data.qpos[fb]
                pegq[i] = data.qpos[pq]
        mujoco.mj_step(model, data)
    return mug_T, fingers, hand_T, pegq
