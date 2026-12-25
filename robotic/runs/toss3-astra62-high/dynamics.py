"""Six-degree-of-freedom cube dynamics with compliant contact surfaces."""
import ctypes
from pathlib import Path
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
from scene import SIZE, sample_joints
from colliders import arm_colliders, carriage_pose
from geometry import flexarm, GEOMETRY

# Sections in the plane of jaw rotation, in mm relative to the tip and hinge.
FIXED = [(-97,-27),(-99,-10),(-66,-.7),(-11,2.4),(-3,4),(0,2.1),(-.3,-.2),
         (-10.5,-5.7),(-55,-24.5),(-60,-26.4)]
MOVING = [(-9,-5),(-9.5,4.3),(0,10.7),(13.4,8.8),(57.6,-3.7),(72,-15.1),
          (77.8,-19.4),(79,-22.4),(77,-24.8),(68,-23.4),(62,-20.5),(22.6,-11.8),
          (18,-14.7),(5.6,-12.3)]

mujoco_lib = next(Path(mujoco.__file__).parent.glob('libmujoco.so*'))
step = ctypes.CDLL(str(mujoco_lib)).mj_step
integrate = ctypes.CDLL(str(Path(__file__).with_name('contact.so'))).integrate
integrate.argtypes = [ctypes.c_void_p]*3 + [ctypes.c_int] + [ctypes.c_void_p]*4 + [ctypes.c_double]*2
integrate.restype = None


def numbers(a):
    return ' '.join(f'{value:.9g}' for value in np.ravel(a))


def finger_core(index, profile, settings):
    name = f'finger{index}'
    end = 0 if index == 0 else 79
    width, taper = settings['width'], settings['taper']
    vertices = [[u,v,h*(1-taper*max(0,1-abs(end-u)/30))]
                for h in (-width/2,width/2) for u,v in profile]
    lateral_offset = settings['lateral']*.001
    mesh = f'<mesh name="{name}" vertex="{numbers(np.asarray(vertices)*.001)}"/>'
    depth = (settings['pad']-settings['core_depth'])*(1 if index==0 else -1)*.001
    geom = (f'<geom name="{name}" type="mesh" mesh="{name}" pos="0 {depth} {lateral_offset}" '
            f'contype="2" conaffinity="1" priority="2" friction="{settings["padmu"]} .00015 .00005" '
            f'solref="{settings["soft"]} 1" solimp=".7 .95 .006"/>')
    return mesh, geom


def block_body(name, pose, side, mass, bevel, settings):
    center = [pose[0]*.001, pose[1]*.001, (settings['floor']+side/2)*.001]
    half = side*.0005
    core = half-bevel*.001
    vertices = []
    for axis in range(3):
        for signs in np.array(np.meshgrid(*[[-1,1]]*3)).T.reshape(-1,3):
            p = np.full(3,core)
            p[axis] = half
            vertices.append(p*signs)
    mesh = f'<mesh name="{name}" vertex="{numbers(vertices)}"/>'
    moment = mass*(side*.001)**2/6*settings['inertia']
    body = (f'<body name="{name}" pos="{numbers(center)}" euler="0 0 {pose[2]}"><freejoint/>'
            f'<inertial pos="0 0 0" mass="{mass}" diaginertia="{moment} {moment} {moment}"/>'
            f'<geom name="{name}" type="mesh" mesh="{name}" mass="{mass}"/></body>')
    return mesh, body


def make_model(red, black, dt, settings):
    assets, bodies = [], []
    extra_assets, palm, limbs, base = arm_colliders()
    for index, profile in enumerate((FIXED,MOVING)):
        mesh, geom = finger_core(index,profile,settings)
        assets.append(mesh)
        bodies.append(f'<body name="finger{index}" gravcomp="1"><freejoint/>'
                      f'<inertial pos="0 0 0" mass="30" diaginertia=".2 .2 .2"/>'
                      f'{geom}{palm if index==0 else ""}</body>')
    assets.extend(extra_assets)
    objects = [('cube',red,SIZE,.023,settings['edge'])]
    if black is not None:
        mass = settings['black_density']*(black[3]*.001)**3
        objects.append(('obstacle',black,black[3],mass,.35))
    for obj in objects:
        mesh, body = block_body(*obj,settings)
        assets.append(mesh)
        bodies.append(body)
    # The table forces are evaluated in contact.c. MuJoCo resolves the rigid
    # mesh interactions between blocks and between the blocks and robot cores.
    xml = f'''<mujoco><compiler angle="radian"/>
    <option timestep="{dt}" integrator="implicitfast" iterations="50" cone="elliptic"
            impratio="10" noslip_iterations="6"/>
    <asset>{''.join(assets)}</asset>
    <default><geom condim="4" contype="1" conaffinity="3" friction="{settings['mu']} .00012 .00004"
                   solref=".008 .45" solimp=".91 .97 .0015"/></default>
    <worldbody><geom name="table" type="plane" pos="0 0 {settings['floor']*.001}" size="2 2 .05"
                     conaffinity="0" contype="0"/>{''.join(bodies)}{limbs}{base}</worldbody></mujoco>'''
    model = mujoco.MjModel.from_xml_string(xml)
    gravity = np.array([np.tan(np.deg2rad(settings['tilt_x'])),np.tan(np.deg2rad(settings['tilt_y'])),-1.])
    model.opt.gravity[:] = gravity * (9.81/np.linalg.norm(gravity))
    return model


def drive_motion(origin, basis, dt):
    rotations = Rotation.from_matrix(basis)
    quaternions = rotations.as_quat(scalar_first=True)
    angular = (rotations[:-1].inv()*rotations[1:]).as_rotvec()/dt
    return (np.column_stack((origin*.001, quaternions)),
            np.column_stack((np.diff(origin*.001,axis=0)/dt, angular)))


def simulate(robot, red, black, settings, observation_times=None):
    dt = 1/(30*settings['step'])
    model = make_model(red,black,dt,settings)
    data = mujoco.MjData(model)
    t = np.asarray(robot['t'])
    frames = np.rint((t-t[0])/dt).astype(int)
    times = t[0] + np.arange(frames[-1]+2)*dt
    joints = sample_joints(robot,times,settings['lag'],settings['smooth'])
    joints[:,5] = sample_joints(robot,times,settings['jaw_lag'],settings['smooth'])[:,5]
    links = flexarm(joints,GEOMETRY*settings['flex'])
    driven = [*links[3:], *links[:3], carriage_pose(links[0][1])]
    motion = [drive_motion(p,basis,dt) for p,basis in driven]
    positions = np.hstack([p for p,_ in motion])
    velocities = np.hstack([v for _,v in motion])
    states = np.empty((len(times)-1,model.nq-42))
    # The order matches the material constants at the start of contact.c.
    material = np.array([settings['floor']*.001, settings['edge']*.001, settings['stiff'],
                         settings['damp'], settings['mu'], settings['pad']*.001,
                         settings['lateral']*.001, settings['width']*.001, settings['pad_k'],
                         settings['pad_c'], settings['padmu'], settings['taper'],
                         settings['staticmu'], settings['transition'],
                         settings['black_mu'], settings['black_static']])
    integrate(model._address, data._address, step, len(states), positions.ctypes.data,
              velocities.ctypes.data, states.ctypes.data, material.ctypes.data, SIZE*.001,
              black[3]*.001 if black is not None else 0.)
    if observation_times is not None:
        frames = np.rint((np.clip(observation_times,t[0],t[-1])-t[0])/dt).astype(int)
    poses = [(p[frames],basis[frames]) for p,basis in links]
    def observed_block(offset):
        pose = states[frames,offset:offset+7]
        return pose[:,:3]*1000, Rotation.from_quat(pose[:,3:],scalar_first=True).as_matrix()
    return poses, observed_block(0), observed_block(7) if black is not None else None
