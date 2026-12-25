import ctypes as ct
from pathlib import Path

import mujoco
import numpy as np
from scipy.interpolate import CubicHermiteSpline
from scipy.spatial.transform import Rotation, RotationSpline

from arm import OFFSETS, ALIGN, registered_joints
from model import create_model
from scene import fit_box


CONFIG = {
    # Carton mass, inertia and center of mass (SI units).
    'mass': 0.05082, 'shell_fraction': 0.85683, 'com_long': 0.002568, 'com_short': -0.001271,
    'com_z': -0.00377,
    # Contact parameters. Rebound is the MuJoCo normal damping ratio.
    'table': 0.120376, 'table_mu': 0.101294, 'tape_mu': 0.724783, 'rebound': 0.974649,
    'roll_mu': 0.0003, 'friction': 1.133932, 'plastic_mu': 0.619041, 'pad_time': 0.014175,
    # Relative drag on side and end panels, and relative lid/bottom damping.
    'side_drag': 0.87, 'end_drag': 1.2, 'lid_damping': 1.07,
    # Motor gains, torque limits, damping and encoder timing.
    'kp': 2.680591, 'force': 0.437031, 'damping': 0.044021, 'link_density': 957.696096,
    'joint_drag': 0.004253, 'thumb_strength': 1.08895, 'dip_strength': 0.632424,
    'finger_delay': 0.105, 'thumb_delay': 0.081331,
    # Joint calibration and flange registration.
    'reach': 0.002819, 'finger_y': 0.003915, 'finger_z': 0.002227, 'flex': 0.686422,
    'pip': 0.493356, 'coupling': 0.060937, 'distal': 0.933226, 'splay': 0.410167,
    'splay_max': 1.013513, 'mcp_max': 1.487896, 'pip_low': -1.068139, 'bend_max': 2.205778,
    'thumb_bias': -0.072145, 'tip_bias': 0.076882, 'thumb_bend': 1.89193,
}
CAMERA_LAG = .082
STEP = .0025


def bracket(times, when):
    if len(times) == 1:
        return np.zeros(len(when), int), np.zeros(len(when), int), np.zeros(len(when))
    when = np.clip(when, times[0], times[-1])
    left = np.clip(np.searchsorted(times, when, side='right') - 1, 0, len(times)-2)
    right = left+1
    return left, right, (when-times[left])/(times[right]-times[left])


def interpolate(values, interval):
    left, right, w = interval
    w = w.reshape((-1,) + (1,)*(values.ndim-1))
    return values[left] + w*(values[right]-values[left])


def quaternions(matrices):
    q = Rotation.from_matrix(matrices).as_quat(scalar_first=True)
    q[1:] *= np.cumprod(np.where((q[:-1]*q[1:]).sum(-1) < 0, -1., 1.))[:,None]
    return q


class Motion:
    def __init__(self, robot, exposure=False):
        self.robot = robot
        self.times = t = np.asarray(robot['t'],dtype=np.float64)
        counts = np.maximum(1, np.rint(np.diff(t)/STEP).astype(int))
        self.sample = np.r_[0, counts.cumsum()]
        times = [np.linspace(a, b, n, endpoint=False) for a,b,n in zip(t, t[1:], counts)]
        self.clock = np.concatenate(times+[t[-1:]])
        self.dt = np.ascontiguousarray(np.diff(self.clock))
        self.capture = np.full(len(self.clock),-1,np.int32)
        self.exposure = None
        recorded = self.sample
        if exposure:
            # Capture physical solver steps inside the shutter interval, including
            # any impacts. Recording more poses leaves the integration grid intact.
            before = np.r_[0.,np.minimum(.017,np.diff(t)*.33)]
            after = np.r_[np.minimum(.017,np.diff(t)*.33),0.]
            phases = np.linspace(-1.,1.,9)
            shutter = t[:,None]+np.where(phases<0,before[:,None],after[:,None])*phases
            right = np.searchsorted(self.clock,shutter).clip(0,len(self.clock)-1)
            left = np.maximum(0,right-1)
            nearest = np.where(shutter-self.clock[left]<self.clock[right]-shutter,left,right)
            recorded,inverse = np.unique(nearest,return_inverse=True)
            self.exposure = inverse.reshape(shutter.shape)
        self.recorded = recorded
        self.capture[recorded] = np.arange(len(recorded))
        self.when = when = np.clip(self.clock-CAMERA_LAG, t[0], t[-1])
        interval = bracket(t, when)
        joint_samples = registered_joints(robot)
        arm_angles = interpolate(joint_samples,interval)
        self.joints = arm_angles[self.recorded]
        self.wrist = np.empty((len(when),7))
        self.velocity = np.zeros((len(when),6))
        if len(t) > 1:
            # Continuous angular and translational velocities through the 10 Hz samples.
            trajectory = CubicHermiteSpline(t, robot['hand'], np.gradient(robot['hand'], t, axis=0))
            attitude = RotationSpline(t, Rotation.from_matrix(robot['hand_rot']))
            self.wrist[:,:3] = trajectory(when)
            self.wrist[:,3:] = attitude(when).as_quat(scalar_first=True)
            self.velocity[:,:3] = trajectory(when, 1)
            self.velocity[:,3:] = attitude(when, 1)
            self.velocity[self.clock < t[0]+CAMERA_LAG] = 0
        else:
            self.wrist[:,:3] = robot['hand'][0]
            self.wrist[:,3:] = quaternions(robot['hand_rot'])
        # Each intermediate pose uses the same forward kinematic chain as the
        # image, so a moving link imparts its measured surface velocity on contact.
        self.arm = np.empty((len(when),6,7))
        position = np.broadcast_to([0.,0.,.12],(len(when),3)).copy()
        rotation = np.broadcast_to(np.eye(3),(len(when),3,3)).copy()
        for i in range(6):
            position += rotation @ OFFSETS[i]
            turn = Rotation.from_euler('z',arm_angles[:,i,None]).as_matrix()
            rotation = rotation @ ALIGN[i] @ turn
            self.arm[:,i,:3] = position
            self.arm[:,i,3:] = Rotation.from_matrix(rotation).as_quat(scalar_first=True)

        # Moving link surfaces have both normal and tangential velocity during contact.
        self.arm_velocity = np.zeros((len(when),6,6))
        if len(self.dt):
            self.arm_velocity[:-1,:,:3] = np.diff(self.arm[:,:,:3],axis=0)/self.dt[:,None,None]
            for j in range(6):
                attitude = Rotation.from_quat(self.arm[:,j,3:],scalar_first=True)
                delta = attitude[:-1].inv()*attitude[1:]
                self.arm_velocity[:-1,j,3:] = delta.as_rotvec()/self.dt[:,None]
            self.arm_velocity[-1] = self.arm_velocity[-2]

    def controls(self, targets, delay):
        return interpolate(targets, bracket(self.times, self.clock-CAMERA_LAG-delay))


def run_solver(motion, cfg, initial):
    center, rotation, half = initial
    model, target_angles, visual = create_model(half, motion.robot, cfg)
    data = mujoco.MjData(model)
    finger = motion.controls(target_angles[:,:12], cfg['finger_delay'])
    thumb = motion.controls(target_angles[:,12:], cfg['thumb_delay'])
    control = np.ascontiguousarray(np.column_stack([finger,thumb]),dtype=np.float64)
    data.qpos[:3] = center
    data.qpos[3:7] = Rotation.from_matrix(rotation).as_quat(scalar_first=True)
    data.qpos[14:14+model.nu] = control[0]
    ids = np.array([model.geom(name).id for name, *_ in visual], np.int32)
    frames = len(motion.recorded)
    box = np.empty((frames,7))
    pos = np.empty((frames,len(ids),3))
    rot = np.empty((frames,len(ids),3,3))
    arrays = [motion.dt, motion.wrist, motion.velocity, motion.arm, motion.arm_velocity, control, motion.capture]
    panel = np.ascontiguousarray([cfg['side_drag'],cfg['end_drag'],cfg['lid_damping']],np.float64)
    native = ct.CDLL(str(Path(__file__).with_name('drive.so'))).advance
    native.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_int] + [ct.c_void_p]*7 + [ct.c_int] + [ct.c_void_p]*5
    native.restype = None
    native(model._address, data._address, len(motion.dt), *[v.ctypes.data for v in arrays],
           len(ids), ids.ctypes.data, box.ctypes.data, pos.ctypes.data, rot.ctypes.data,panel.ctypes.data)
    geoms = [(name, kind, size, pos[:,j], rot[:,j], mat) for j,(name,kind,size,mat) in enumerate(visual)]
    return box[:,:3], Rotation.from_quat(box[:,3:], scalar_first=True).as_matrix(), half, geoms, motion.joints


def simulate(robot, mask, config=CONFIG, first=None, exposure=False):
    motion = Motion(robot,exposure)
    state = run_solver(motion,config,fit_box(mask,config['table'],first))
    return (state,motion.exposure) if exposure else state
