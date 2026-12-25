"""One free rigid body and a parallel gripper. MuJoCo uses SI units."""
from typing import NamedTuple

import mujoco as mj
import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.spatial.transform import Rotation

from scene import vertices, PAD_DEPTH, PAD_THICKNESS


class Frame(NamedTuple):
    # Output positions and lengths are in the units of the input tracker.
    block_center: np.ndarray
    block_rotation: np.ndarray
    fingertip_origin: np.ndarray
    hand_rotation: np.ndarray
    jaw_distances: np.ndarray  # positive distances from centerline to inner faces


def model(dt, mu, tor):
    half_x = PAD_THICKNESS * .05
    half_y = PAD_DEPTH * .05
    jaw_bodies = ''
    for side in (-1, 1):
        jaw_bodies += f'''
        <body name="finger{side}" gravcomp="1">
          <joint name="slide{side}" type="slide" axis="{side} 0 0"
                 damping="12" stiffness="2600"/>
          <geom type="box" size="{half_x} {half_y} .018"
                pos="{side*half_x} 0 .018" mass=".04"/>
          <geom type="box" size=".008 .012 .013"
                pos="{side*.011} 0 .048" mass=".03"/>
        </body>'''
    mesh = ' '.join(map(str, (vertices() * .1).ravel()))
    # Large reflected inertia for the driven carrier. The two actual jaw joints
    # respond to contact. Their equality models a synchronized transmission.
    xml = f'''
    <mujoco>
      <option timestep="{dt}" cone="elliptic" impratio="75" solver="Newton"
              iterations="60" tolerance="1e-11" integrator="implicitfast"/>
      <default>
        <geom solref=".005 1" solimp=".93 .98 .001"
              friction="{mu} {tor} .0001" condim="4"/>
      </default>
      <asset><mesh name="hex" vertex="{mesh}"/></asset>
      <worldbody>
        <geom type="plane" size="1 1 .01" priority="1"
              friction=".34 .0005 .00005" condim="3"/>
        <body name="block">
          <freejoint/>
          <geom type="mesh" mesh="hex" mass=".021"/>
        </body>
        <body name="tool" gravcomp="1">
          <freejoint/>
          <geom type="box" size=".05 .032 .042" pos="0 0 .106" mass="100"/>
          {jaw_bodies}
        </body>
      </worldbody>
      <equality>
        <joint joint1="slide-1" joint2="slide1" solref=".002 1"/>
      </equality>
    </mujoco>'''
    return mj.MjModel.from_xml_string(xml)


def tool_rotation(angles):
    # Tracker frame relative to the downward-facing home orientation.
    return (Rotation.from_euler('xyz', angles + [0., 0., np.pi/2])
            * Rotation.from_euler('z', -np.pi/2))


def drive(t, robot, dt):
    intervals = np.maximum(1, np.round(np.diff(t)/dt).astype(int))
    idx = np.r_[0, np.cumsum(intervals)]
    q = robot
    if len(t) > 1:
        steps = np.arange(idx[-1] + 1)
        q = CubicSpline(idx, robot, axis=0)(steps)
        # Keep aperture changes monotonic between measurement times.
        q[:, 6] = PchipInterpolator(idx, robot[:, 6])(steps)
    rot = tool_rotation(q[:, 3:6])
    opening = q[:, 6]
    # Approximate the short arc of the finger linkage as the gripper opens.
    bottom = .025 + .102 * ((opening - .33)/.47)**2
    delta = rot.apply(np.c_[opening*0, opening*0, bottom])
    p = (q[:, :3] + delta) * .1
    pose = np.c_[p, rot.as_quat(scalar_first=True)]
    velocity = np.zeros((len(p), 6))
    if len(p) > 1:
        velocity[:-1, :3] = np.diff(p, axis=0) / dt
        velocity[:-1, 3:] = (rot[:-1].inv()*rot[1:]).as_rotvec() / dt
    # Rest displacements of the two springs, including a pad thickness bias.
    target = np.maximum(0, opening - .009) * .05
    return idx, pose, velocity, target, rot


def run(t, robot, center, yaw, dt=.00025, mu=.84, tor=.002):
    m = model(dt, mu, tor)
    d = mj.MjData(m)
    idx, pose, velocity, target, rot = drive(t, robot, dt)

    # The free block is initialized here. Only the physics engine subsequently
    # writes its state. qpos[7:14] is the tool and [14:16] are the slides.
    d.qpos[:3] = center * .1
    d.qpos[3:7] = Rotation.from_euler('z', yaw).as_quat(scalar_first=True)
    d.qpos[14:16] = target[0]
    out = []
    start = 0
    for end in idx:
        for i in range(start, end):
            d.qpos[7:14] = pose[i]
            d.qvel[6:12] = velocity[i]
            m.qpos_spring[14:16] = target[i]
            mj.mj_step(m, d)
        block_rot = Rotation.from_quat(d.qpos[3:7], scalar_first=True)
        out.append(Frame(d.qpos[:3]*10, block_rot.as_matrix(), pose[end, :3]*10,
                         rot[end].as_matrix(), d.qpos[14:16]*10))
        start = end
    return out
