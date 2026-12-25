import os
os.environ.setdefault('MUJOCO_GL', 'egl')
import numpy as np
import mujoco as mj
from xml.etree import ElementTree as ET
from scipy.spatial.transform import Rotation
from scene import TABLE, HEAD, RADIUS, EYE, CAM, FOCAL, REST_PITCH
from hands import hand_links
# Kinetic-to-static rolling resistance ratio, transition speed and elastic rotation.
ROLL = np.array([
    0.6866005975225193, 3.280090469040985, 0.04441600862447569,
])
# Sphere mass, inertia divided by mass times radius squared, and finger moment arms.
BALL = np.array([
    0.005279126148761928, 0.45808735045782406, 0.00501907504212991,
    0.004931200141799359,
])
# Rim and grip damping ratios against the table.
IMPACT = np.array([
    0.4607526738975913, 0.8549363237235407,
])
# Table friction, contact time and damping ratio, racket mass scale and balance point.
SUPPORT = np.array([
    0.9921230740435448, 0.009906710713574228, 0.7244253026927264,
    0.6400676145583607, -0.06742316879139136,
])
# Normal stiffness (N/m), damping (N s/m) and friction for the handle and the ball.
MAT = np.array([
    205.85282662025122, 0.1783120129831817, 0.2535794690571262,
    166.7428904543695, 0.058737639477119866, 1.123409181138501,
])
# Rim rolling moment arm, torsion moment arm, and aperture relief scale.
PATCH = np.array([
    0.0027211029501176677, 0.00313766415874277, 0.4480080234535517,
])
# Unloaded sag, bed and rim stiffness, normal damping and bed rolling moment arm.
NET = np.array([
    0.00235313156773299, 98.36452963957272, 291.07777034967967,
    0.2325458470871195, 0.00032959229069133426,
])

def attr(v):
    return ' '.join((f'{x:.8g}' for x in np.ravel(v))) if not isinstance(v, str) else v

def el(parent, tag, **kw):
    return ET.SubElement(parent, tag, {k: attr(v) for k, v in kw.items()})

def build(robot, ball, rb, racket, yaw, visual=None, items=(), links=None):
    root = ET.Element('mujoco')
    el(root, 'compiler', angle='radian')
    el(
        root, 'option', timestep=0.0008, integrator='implicitfast', cone='elliptic', iterations=35,
        tolerance=1e-09
    )
    el(root, 'statistic', center=[0.54, 0.02, 1.08], extent=0.8)
    vis = el(root, 'visual')
    el(vis, 'global', offwidth=640, offheight=480)
    el(vis, 'map', znear=0.008, zfar=6, shadowscale=0.75)
    el(vis, 'quality', shadowsize=2048, offsamples=2)
    el(vis, 'headlight', ambient=[0.4] * 3, diffuse=[0.34] * 3, specular=[0.15] * 3)
    default = el(root, 'default')
    el(
        default, 'geom', friction=[1.3, 0.002, 0.0003], solref=[0.006, 1], solimp=[0.92, 0.985, 0.0007],
        condim=4
    )
    asset = el(root, 'asset')
    w = el(root, 'worldbody')
    el(
        w, 'light', pos=[0.8, 0.35, 1.9], dir=[-0.4, -0.32, -1], directional='true',
        diffuse=[0.62, 0.6, 0.56], ambient=[0.12, 0.12, 0.14], specular=[0.22] * 3
    )
    cam_y = -CAM[1]
    cam_x = CAM[0]
    el(
        w, 'camera', name='main', pos=EYE, xyaxes=np.r_[cam_x, cam_y],
        fovy=np.rad2deg(2 * np.arctan(240 / FOCAL))
    )
    novel = np.array([.996, -.455, 1.39])
    target = np.array([.485, .015, 1.101])
    forward = target - novel
    forward /= np.linalg.norm(forward)
    cx = np.cross(forward, [0, 0, 1])
    cx /= np.linalg.norm(cx)
    cy = np.cross(cx, forward)
    el(w, 'camera', name='novel', pos=novel, xyaxes=np.r_[cx, cy], fovy=48)
    el(
        w, 'geom', name='table', type='box', pos=[0.541, 0.021, TABLE - 0.019], size=[0.222, 0.206, 0.019],
        euler=[0, 0, 0.027], contype=1, conaffinity=0, group=4, rgba=[0.43, 0.45, 0.47, 1],
        friction=[SUPPORT[0], 0.003, 0.00045], solref=SUPPORT[1:3], solmix=.34
    )
    for kind, xy, rad, height, _, _ in items:
        el(
            w, 'geom', type='cylinder', pos=[*xy, TABLE + height * 0.5],
            size=[rad * (0.84 if kind in ('brick', 'triangle', 'cake') else 1), height * 0.5], group=4,
            contype=1, conaffinity=0
        )
    el(
        w, 'geom', type='plane', pos=[0, 0, TABLE - 0.42], size=[2, 2, 0.05], contype=1, conaffinity=0,
        group=3
    )
    ballbody = el(w, 'body', name='ball', pos=ball)
    el(ballbody, 'freejoint')
    el(ballbody,'inertial',pos=[0,0,0],mass=BALL[0],diaginertia=np.full(3,BALL[0]*BALL[1]*rb**2))
    el(
        ballbody, 'geom', name='sphere', type='sphere', size=rb, mass=BALL[0], contype=2, conaffinity=37,
        rgba=[0.99, 0.7, 0.025, 1], condim=6, friction=[0.85, 0.0008, 0.00035], solref=[0.007, 0.62]
    )
    rest_pitch = REST_PITCH
    rest_pose = (Rotation.from_euler('z', yaw) * Rotation.from_euler('y', rest_pitch)).as_quat()[[3, 0, 1, 2]]
    rack = el(w, 'body', name='racket', pos=racket + [0, 0, HEAD * np.sin(rest_pitch)], quat=rest_pose)
    el(rack, 'freejoint')
    el(rack, 'inertial', pos=[SUPPORT[4], 0, 0], mass=0.066*SUPPORT[3], diaginertia=np.array([0.000138, 0.000388, 0.000506])*SUPPORT[3])

    def collider(typ, **kw):
        grip = kw.get('name')=='rubbergrip'
        kw['solref'] = [.009 if grip else .0055, IMPACT[1] if grip else IMPACT[0]]
        friction = list(kw.pop('friction',[1.3,.002,.0003]))
        friction[0] = SUPPORT[0]
        el(
            rack, 'geom', type=typ, contype=4 if kw.get('name') == 'rubbergrip' else 16,
            conaffinity=9 if kw.get('name') == 'rubbergrip' else 41, friction=friction, group=3, rgba=[0.21, 0.42, 0.68, 1],
            **kw
        )
    # A slightly recessed net bed, rounded raised rim, and flat-sided foam grip.
    collider(
        'cylinder', name='strings', size=[HEAD - 0.004, 0.0014], pos=[0, 0, -0.0028],
        friction=[0.82, 0.001, 0.00055], condim=6
    )
    count = 32
    angles = np.arange(count + 1) * np.pi * 2 / count
    ring = (HEAD - 0.0045) * np.c_[np.cos(angles), np.sin(angles)]
    for a, b in zip(ring[:-1], ring[1:]):
        collider('capsule', fromto=np.r_[a, 0, b, 0], size=0.0051, friction=[1, 0.002, 0.00045], condim=6)
    # Rounded foam against the table. A beveled cross-section allows the
    # handle to roll about its long axis as the head touches down.
    angles = np.arange(18)*2*np.pi/18
    cross = np.sign(np.c_[np.cos(angles),np.sin(angles)])*np.abs(np.c_[np.cos(angles),np.sin(angles)])**.73
    contour = [(-.223,.20),(-.221,.69),(-.216,.95),(-.210,1.0),(-.165,1.),
               (-.146,1.075),(-.142,1.02),(-.140,.76)]
    points = np.vstack([np.c_[np.full(len(angles),x),cross*[.0128,.0105]*w] for x,w in contour])
    el(asset,'mesh',name='gripHull',vertex=points)
    collider('mesh',name='rubbergrip',mesh='gripHull',pos=[0,0,.0015])
    for sign in (-1, 1):
        collider('capsule', fromto=[-1.52 * RADIUS, 0, 0, -0.85 * RADIUS, sign * 0.05, 0], size=0.0058)
    if links is None:
        links = hand_links(robot)
    for name, pos, rot, shapes in links:
        body = el(w, 'body', name=name, pos=pos[0])
        el(body, 'freejoint')
        el(body, 'inertial', pos=[0, 0, 0], mass=0.75, diaginertia=[0.0015] * 3)
        for typ, offset, size, rgb, col in shapes:
            pieces = [(np.array(offset), list(size), [0, 0, 0])]
            if typ == 'box' and name.startswith('right'):
                # Two adjoining faces approximate the curved rubber contact patch.
                pieces = []
                for sgn in [-1, 1]:
                    half = size[2] / 2
                    pieces.append((
                        np.array(offset) + [0, -0.0018, sgn * half],
                        [size[0], size[1], half + 0.0004], [sgn * 0.25, 0, 0]
                    ))
            for where, dims, angle in pieces:
                el(
                    body, 'geom', type=typ, pos=where, size=dims, euler=angle, rgba=[*rgb, 1],
                    group=3 if typ == 'box' else 0,
                    contype=(32 if name.startswith('left') else 8) if col else 0,
                    conaffinity=(0 if typ == 'box' else 2) if col else 0, priority=1,
                    friction=[1.15, 0.002, 0.0003], solref=[0.045, 1], solimp=[0.86, 0.955, 0.004],
                    condim=6
                )
    assets = {}
    if visual is not None:
        visual(root, asset, w, rack, assets)
    return (mj.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'), assets), links)

def simulate(model, links, t):
    data = mj.MjData(model)
    h = model.opt.timestep
    n = len(t)
    pos = np.stack([l[1] for l in links], axis=1)
    mat = np.stack([l[2] for l in links], axis=1)
    L = len(links)
    quat = Rotation.from_matrix(mat.reshape(-1, 3, 3)).as_quat().reshape(n, L, 4)[:, :, [3, 0, 1, 2]]
    states = []
    # The actuated links have prescribed kinematics and transmit contact forces to the two free bodies.
    q = data.qpos.reshape(-1, 7)
    q[2:, :3] = pos[0]
    q[2:, 3:] = quat[0]
    mj.mj_forward(model, data)
    states.append(data.qpos.copy())
    if n == 1:
        return np.array(states)
    # Choose the continuous quaternion representatives before interpolating.
    sign = np.where(np.sum(quat[1:]*quat[:-1],axis=-1)<0,-1.,1.)
    quat[1:] *= np.cumprod(sign,axis=0)[:,:,None]
    knots = np.r_[0.,np.cumsum(np.where(np.diff(t)>0,np.diff(t),h))]
    from scipy.interpolate import PchipInterpolator
    curve = PchipInterpolator(knots, np.concatenate([pos,quat],axis=-1), axis=0)
    import ctypes
    from pathlib import Path
    native = ctypes.CDLL(str(Path(__file__).with_name('contact.so')))
    ptr = ctypes.c_void_p
    integer = ctypes.c_int
    real = ctypes.c_double
    native.advance_curve.argtypes = [
        ptr, ptr, integer, real, ptr, ptr, ptr, integer, integer, real, real, ptr, ptr
    ]
    native.advance_curve.restype = None
    left = []
    right = []
    for j in range(model.ngeom):
        name = model.body(model.geom_bodyid[j]).name
        if model.geom_type[j] != mj.mjtGeom.mjGEOM_BOX:
            continue
        if name.startswith('leftgrippad'):
            left.append(j)
        if name.startswith('right') and model.geom_contype[j]:
            right.append(j)
    ids = np.array(left + right, dtype=np.int32)
    rb = model.geom('sphere').size[0]
    materials = np.ascontiguousarray(np.r_[MAT, NET, PATCH, BALL[2:], ROLL], dtype=float)
    history = np.zeros((4 + len(right) + 156 * len(left), 3))
    for i in range(1, n):
        steps = max(1, round((t[i] - t[i - 1]) / h))
        model.opt.timestep = (t[i] - t[i - 1]) / steps if t[i] > t[i - 1] else h
        dt = model.opt.timestep
        sample_times = knots[i-1] + np.arange(steps)*dt
        poses = curve(sample_times)
        derivatives = curve(sample_times,1)
        qraw = poses[:,:,3:]
        norm = np.linalg.norm(qraw,axis=-1,keepdims=True)
        qraw /= norm
        w, v = qraw[:,:,:1], qraw[:,:,1:]
        dw, dv = derivatives[:,:,3:4], derivatives[:,:,4:]
        # Local angular velocity is 2*imag(conjugate(q)*dq/dt).
        angular = 2*(w*dv-dw*v-np.cross(v,dv))/norm
        velocities = np.ascontiguousarray(np.concatenate([derivatives[:,:,:3],angular],axis=-1))
        poses = np.ascontiguousarray(poses)
        native.advance_curve(
            model._address, data._address, steps, dt, poses.ctypes.data, velocities.ctypes.data,
            ids.ctypes.data, len(left), len(right), rb, RADIUS, materials.ctypes.data, history.ctypes.data
        )
        q[2:, :3] = pos[i]
        q[2:, 3:] = quat[i]
        states.append(data.qpos.copy())
    return np.array(states)
