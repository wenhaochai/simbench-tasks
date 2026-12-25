"""Piper kinematics and interface to the compliant contact solver."""
import ctypes as ct
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.interpolate import CubicSpline, PchipInterpolator

# In the field order of Params in contact.cpp. Millimeters, seconds, mass
# unit equal to one cup. Contact stiffnesses refer to one surface sample.
params = dict(
    table=-13.761590, height=108.941081, rim=44.323470, top=30.366624,
    com=54., transverse=2120., axial=1320.,
    x=-2.8, y=-6.8, tip=139., half=14., depth=51., inset=2.1,
    k=1800., mu=1.3, shear=1., damping=.0028, curve=8.25,
    floor_k=5000., floor_mu=.36, cup_k=10000., cup_mu=.28,
)
mount = 5.525

# Joint zero corrections in radians, estimated with the overhead camera
# from the wrist camera's mounting screws and the cup/hand geometry.
zero = np.array([1.2e-05, -0.019374, 0.012466, 0.003719, -0.024976, 0.002506])


def forward(joints):
    """Evaluate the modified DH chain over the trajectory."""
    p = np.zeros((len(joints), 3))
    r = np.eye(3)[None]
    twists = (0, -90, 0, 90, -90, 90)
    lengths = (0, 0, 285.03, -21.98, 0, 0)
    offsets = (0, -172.22, -102.78, 0, 0, 0)
    axial = (123, 0, 0, 250.75, 0, 91)
    for alpha, length, theta, d, angle in zip(twists, lengths, offsets, axial, joints.T):
        r = r @ Rotation.from_euler('x', np.radians(alpha)).as_matrix()
        p += r[:, :, 0] * length + r[:, :, 2] * d
        r = r @ Rotation.from_euler('z', (np.radians(theta) + angle)[:, None]).as_matrix()
    return p, r


def motion(data, sub):
    """Robot position, three local axes and jaw opening at every substep."""
    times = data['t']
    # Preserve the supplied cartesian trajectory, adding the change in
    # forward kinematics due to the small zero offsets at the joints.
    p0, r0 = forward(data['joints'])
    p1, r1 = forward(data['joints'] + zero)
    p = data['hand'] * 1000 + p1 - p0
    ori = Rotation.from_euler('xyz', data['hand_rot']).as_matrix()
    rot = Rotation.from_matrix(r1 @ r0.transpose(0, 2, 1) @ ori).as_quat()
    gap = data['gripper'] * 1000
    if len(times) > 1:
        ts = np.linspace(times[0], times[-1], (len(times) - 1) * sub + 1)
        # Keep adjacent quaternions on the same hemisphere for interpolation.
        dot = (rot[1:] * rot[:-1]).sum(1)
        rot *= np.cumprod(np.r_[1., np.where(dot < 0, -1., 1.)])[:, None]
        rot = CubicSpline(times, rot)(ts)
        p = CubicSpline(times, p)(ts)
        gap = PchipInterpolator(times, gap)(ts)
    axes = Rotation.from_quat(rot).as_matrix().transpose(0, 2, 1).reshape(len(p), 9)
    return np.ascontiguousarray(np.c_[p, axes, gap], dtype=np.float64)


def simulate(xy, hands, sub, samples=1, **settings):
    """Integrate all three free bodies once. Return COM and axes at each sample."""
    m = params.copy()
    m.update(settings)
    init = np.ascontiguousarray(np.c_[xy, np.full(3, m['table'] + m['com'])], dtype=float)
    stride = sub // samples
    result = np.empty(((len(hands) - 1) // stride + 1, 3, 4, 3))
    par = np.array(list(m.values()), dtype=float)
    engine = ct.CDLL(str(Path(__file__).with_name('contact.so')))
    engine.simulate.restype = None
    engine.simulate.argtypes = [ct.c_void_p] * 3 + [ct.c_double, ct.c_int, ct.c_int, ct.c_void_p]
    engine.simulate(par.ctypes.data, init.ctypes.data, hands.ctypes.data,
                    .1 / sub, len(result), stride, result.ctypes.data)
    return result
