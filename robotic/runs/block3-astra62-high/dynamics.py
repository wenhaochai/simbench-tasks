"""Rigid body contact between a driven parallel gripper and a free prism."""
import mujoco as mj
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from geometry import GROUND, prism

# Decimetres relative to the tracked landmark on the lower white housing.
TOOL_OFFSET = np.array([-.014, .158, -.688])
PAD_DEPTH = .281
PAD_WIDTH = .079
PAD_HEIGHT = .40
GAP_SLOPE = .09262
GAP_ZERO = .001
TABLE_FRICTION = .195
PAD_FRICTION = 1.2


def hand_pose(row):
    orientation = Rotation.from_euler('xyz', row[3:6] * 100, degrees=True)
    reference = Rotation.from_euler('xyz', [180, 0, 90], degrees=True)
    return row[:3] + TOOL_OFFSET, (orientation * reference.inv()).as_matrix()


def finger_local(opening, sign):
    gap = max(0, GAP_SLOPE * opening + GAP_ZERO)
    extension = .0191 * (opening - 3.4)
    return np.array([sign * (gap + PAD_WIDTH) * .5, 0, extension + PAD_HEIGHT / 2])


def hand_samples(state, t):
    """Align the sampled tool trajectory with the exposure times."""
    samples = state.astype(float).copy()
    samples[:, 3:6] = np.unwrap(samples[:, 3:6] * (np.pi / 1.8), axis=0) * (1.8 / np.pi)
    if len(t) < 2:
        return samples
    smoothed = gaussian_filter1d(samples, .51, axis=0, mode='nearest')
    delayed = np.column_stack([np.interp(t - .018, t, col) for col in smoothed.T])
    delayed[0] = samples[0]
    return delayed


def robot_bodies(row):
    pos, rot = hand_pose(row)
    centers = np.array([finger_local(row[6], -1), finger_local(row[6], 1), [0, 0, .86]])
    return pos + centers @ rot.T, rot


def make_model(vertices, ground, timestep):
    """Build in SI units. Only the three pieces of the hand have drives."""
    vertex_string = ' '.join(f'{x:.9g}' for x in (.1 * vertices).ravel())
    finger_size = np.array([PAD_WIDTH, PAD_DEPTH, PAD_HEIGHT]) / 2
    sizes = dict(left=finger_size, right=finger_size, palm=[.50, .27, .22])
    bodies = []
    drives = []
    for name, half_size in sizes.items():
        box = ' '.join(str(.1 * float(a)) for a in half_size)
        if name == 'palm':
            shell = """
                <geom class="hand_detail" type="box" pos=".002 .005 -.024" size=".044 .020 .005"/>
                <geom class="hand_detail" type="box" pos=".002 .005 .047" size=".047 .021 .032"/>
                <geom class="hand_detail" type="cylinder" pos=".001 .010 .150" size=".035 .073"/>"""
        else:
            outward = -.0034 if name == 'left' else .0034
            shell = f'<geom class="hand_detail" type="box" pos="{outward} 0 .031" size=".009 .012 .012"/>'
        bodies.append(f'''
            <body name="target_{name}" mocap="true"/>
            <body name="{name}" gravcomp="1">
                <freejoint/>
                <geom type="box" size="{box}" mass=".08" contype="2" conaffinity="1"
                      solref=".005 1" solimp=".91 .975 .0015" friction="{PAD_FRICTION} .0002 .0001" priority="2"/>
                {shell}
            </body>''')
        drives.append(f'''<weld body1="{name}" body2="target_{name}" torquescale=".06"
                               solref=".008 1" solimp=".85 .93 .002"/>''')

    xml = f'''<mujoco>
        <compiler angle="radian"/>
        <option timestep="{timestep}" integrator="implicitfast" cone="elliptic"
                iterations="60" noslip_iterations="5" tolerance="1e-10" gravity="0 0 -9.81"/>
        <default>
            <geom condim="4" solref=".003 1" solimp=".98 .999 .0006"/>
            <default class="hand_detail"><geom mass="0" contype="2" conaffinity="1" priority="2"/></default>
        </default>
        <asset><mesh name="prism" vertex="{vertex_string}"/></asset>
        <worldbody>
            <geom name="table" type="plane" pos="0 0 {ground * .1}" size="2 2 .05"
                  contype="2" conaffinity="1" priority="2" friction="{TABLE_FRICTION} .0003 .0001"/>
            <body name="block">
                <freejoint/>
                <geom type="mesh" mesh="prism" mass=".03" contype="1" conaffinity="2"/>
            </body>
            {''.join(bodies)}
        </worldbody>
        <equality>{''.join(drives)}</equality>
    </mujoco>'''
    return mj.MjModel.from_xml_string(xml)


def simulate(params, t, state, ground=GROUND):
    x, y, theta, radius, height = params
    poses = hand_samples(state, t)
    step = .0015
    model = make_model(prism(radius, height), ground, step)
    data = mj.MjData(model)
    data.qpos[:3] = np.array([x, y, ground + height / 2]) * .1
    data.qpos[3:7] = Rotation.from_euler('z', theta).as_quat(scalar_first=True)

    centers, orientations = [], []
    for row in poses:
        center, rotation = robot_bodies(row)
        centers.append(center * .1)
        orientations.append(Rotation.from_matrix(rotation).as_quat(scalar_first=True))
    centers = np.array(centers)
    orientations = np.array(orientations)
    robot_q = data.qpos[7:].reshape(-1, 7)
    robot_q[:, :3] = centers[0]
    robot_q[:, 3:] = orientations[0]

    interpolator = PchipInterpolator(t, centers, axis=0) if len(t) > 1 else None
    path, hands = [], []
    for i in range(len(t)):
        if i > 0 and t[i] > t[i - 1]:
            elapsed = t[i] - t[i - 1]
            count = max(1, int(np.ceil(elapsed / step)))
            model.opt.timestep = elapsed / count
            q0, q1 = orientations[i - 1], orientations[i]
            if q0 @ q1 < 0:
                q1 = -q1
            targets = interpolator(np.linspace(t[i-1], t[i], count + 1)[1:])
            for k in range(count):
                a = (k + 1) / count
                data.mocap_pos[:] = targets[k]
                q = (1-a) * q0 + a * q1
                data.mocap_quat[:] = q / np.linalg.norm(q)
                mj.mj_step(model, data)
        block_rot = Rotation.from_quat(data.qpos[3:7], scalar_first=True).as_matrix()
        finger_rots = Rotation.from_quat(robot_q[:, 3:], scalar_first=True).as_matrix()
        path.append((data.qpos[:3].copy() * 10, block_rot))
        hands.append((robot_q[:, :3].copy() * 10, finger_rots))
    return path, poses, hands
