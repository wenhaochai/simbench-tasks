"""MuJoCo dynamics. All positions inside the engine are SI, unlike the logs."""
from dataclasses import dataclass
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.spatial.transform import Rotation
import mujoco as mj

from scene import BLOCK, PAD_WIDTH, PAD_DEPTH, PAD_HEIGHT


@dataclass
class Frame:
    block: np.ndarray
    rotation: np.ndarray
    wrist: np.ndarray
    basis: np.ndarray
    pads: np.ndarray
    # pads are local to wrist, given at their bottom center


def command(t, state, step):
    """Reconstruct the continuous robot signal on the integration grid.

    Logs appear to be point samples of a faster, non-synchronous stream. A
    short anti-jitter filter and subframe latencies fitted to robot landmarks
    help especially on fast diagonal sweeps. No filtering of object motion.
    """
    t = t - t[0]
    indices = np.rint(t/step).astype(int)
    x = np.arange(indices[-1]+1) * step
    euler = state[:,3:6] * (np.pi/1.8) - [np.pi, 0, np.pi/2]
    euler = np.unwrap(euler, axis=0)
    if len(state) == 1:
        pos, angles, gape = state[:,:3], euler, state[:,6]
    else:
        points = np.column_stack([state[:,:3], euler])
        filtered = gaussian_filter1d(points, .69, axis=0, mode='nearest')
        filtered[0] = points[0]
        filtered[-1] = points[-1]
        arm = CubicSpline(t, filtered)(np.clip(x-.028, 0, t[-1]))
        pos, angles = arm[:,:3], arm[:,3:]
        gape = PchipInterpolator(t, state[:,6])(np.clip(x-.040, 0, t[-1]))
    # For recorded extrinsic XYZ angles the nominal pose is Rx(pi) then
    # Rz(pi/2). Express the relative rotation in the world-aligned jaw
    # frame: R_world_tool @ R_nominal.T. The offsets above were removed
    # before unwrapping to avoid interpolating across the roll discontinuity.
    turn = Rotation.from_rotvec(np.array([0.,0.,np.pi/2]))
    rot = turn * Rotation.from_euler('xyz', angles) * turn.inv()
    # Geometry of the parallel linkage: tips retract slightly as it opens.
    d = gape-3.4
    height = .017 + .0108*d + .0021*d*d
    gap = np.maximum(0., .10*gape - .005)
    return indices, pos, rot, height, gap


def model(dt):
    """Free hex prism, table and a driven palm carrying two sliding fingers."""
    vs = ' '.join('%.10g'%v for v in (.1*BLOCK).ravel())
    fingers = ''
    for sign, name in [(-1, 'left'), (1, 'right')]:
        fingers += f'''
        <body name="{name}">
          <joint name="{name}" type="slide" axis="{sign} 0 0" />
          <geom type="box" size="{PAD_WIDTH*.05} {PAD_DEPTH*.05} {PAD_HEIGHT*.05}"
                mass=".065" pos="0 0 {PAD_HEIGHT*.05}" />
          <geom type="box" size=".0075 .011 .005" mass=".02"
                pos="{sign*.004} 0 {PAD_HEIGHT*.1+.005}" />
        </body>'''
    xml = f'''<mujoco>
      <option timestep="{dt}" integrator="implicitfast" solver="Newton" iterations="35"
              cone="elliptic" impratio="20" tolerance="1e-10" />
      <asset><mesh name="prism" vertex="{vs}"/></asset>
      <default><geom contype="2" conaffinity="1" priority="1" condim="4"
                 friction="1.0 .002 .0001" solref=".006 1" solimp=".65 .65 .003"/></default>
      <worldbody>
        <geom name="table" type="plane" size="1 1 .01" condim="3"
              friction=".34 .0004 .0001" solref=".004 1" solimp=".94 .96 .0002" />
        <body name="object">
          <freejoint/>
          <geom type="mesh" mesh="prism" mass=".025" priority="0" contype="1" conaffinity="2"/>
        </body>
        <body name="carriage" gravcomp="1">
          <freejoint/>
          <inertial pos="0 0 .05" mass="15" diaginertia=".12 .12 .12"/>
          <geom type="box" size=".046 .017 .045" pos="0 0 .098"/>
          {fingers}
        </body>
      </worldbody>
    </mujoco>'''
    return mj.MjModel.from_xml_string(xml)


def simulate(t, state, origin, yaw):
    """One rollout, never changing the object's qpos/qvel after initialization."""
    dt = .001
    idx, pos, rot, height, gap = command(t, state, dt)
    # The wrist pose here refers to the center between tips at nominal z=0.
    base = .1*(pos + rot.apply(np.column_stack((np.zeros(len(gap)),
                                              np.full(len(gap), -.004), height))))
    base_q = rot.as_quat()[:,[3,0,1,2]]
    base_v = np.diff(base,axis=0)/dt
    omega = (rot[:-1].inv()*rot[1:]).as_rotvec()/dt if len(gap)>1 else []
    aim = (gap + PAD_WIDTH)*.05
    aim_v = np.diff(aim)/dt

    m = model(dt)
    d = mj.MjData(m)
    d.qpos[:3] = .1*origin
    d.qpos[3:7] = [np.cos(yaw/2), 0, 0, np.sin(yaw/2)]
    d.qpos[14:] = aim[0]
    frames = []
    for i in range(len(gap)):
        # Kinematic boundary with velocity (essential for friction against a
        # moving surface). Only the carriage is prescribed at every substep.
        d.qpos[7:10] = base[i]
        d.qpos[10:14] = base_q[i]
        while len(frames) < len(idx) and i == idx[len(frames)]:
            pads = np.array([[-d.qpos[14]*10, -.004, height[i]],
                             [ d.qpos[15]*10, -.004, height[i]]])
            frames.append(Frame(10*d.qpos[:3], Rotation.from_quat(d.qpos[[4,5,6,3]]).as_matrix(),
                                pos[i], rot[i].as_matrix(), pads))
        if i == len(gap)-1:
            break
        d.qvel[6:9] = base_v[i]
        d.qvel[9:12] = omega[i]
        # A finite-stiffness position drive on each jaw gives compliance even
        # for incompatible trajectories. The drive never acts on the block.
        drive = 18000*(aim[i]-d.qpos[14:]) + 58*(aim_v[i]-d.qvel[12:])
        d.qfrc_applied[12:] = np.clip(drive, -12., 12.)
        mj.mj_step(m,d)
    return frames
