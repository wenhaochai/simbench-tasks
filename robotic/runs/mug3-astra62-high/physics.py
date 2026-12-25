"""Contact simulation of the mug, work surface, stand and driven UR5."""
from xml.etree.ElementTree import Element, SubElement, tostring

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from kinematics import fk
from scene import (BASE_H, FLOOR, MUG_SHAPE, PEG_R, POST_H, POST_HALF, TREE_SIZE,
                   branch_axes, handle_parts, ring, yawrot)

# Unloaded fin profile in the closing plane. Distances are flange-relative.
FINGER = np.array([[-.0015,.107], [.027,.108], [.035,.14], [.032,.16],
                   [.023,.184], [.006,.219], [0,.222], [-.002,.220]])
FINGER_WIDTH = .026
FINGER_Y = .002
PAD_RAKE = -.16
PAD_OFFSET = -.003
PIVOT_Z = .115
TIMESTAMP_OFFSET = .20
TIMESTEP = .0015


def fmt(v):
    return ' '.join(f'{a:.9g}' for a in np.ravel(v))


def quat(rot):
    return np.roll(Rotation.from_matrix(rot).as_quat(), 1)


def geom(parent, **kwargs):
    attrs = {k: v if isinstance(v,str) else fmt(v) for k,v in kwargs.items()}
    return SubElement(parent, 'geom', attrs)


def mesh(asset, body, name, points, **properties):
    SubElement(asset, 'mesh', name=name, vertex=fmt(points))
    return geom(body, type='mesh', mesh=name, **properties)


def finger_outline(sign):
    shape = FINGER.copy()
    shape[:,0] = sign*shape[:,0] + PAD_RAKE*(.16-shape[:,1]) + PAD_OFFSET
    return shape


def holder_sections(sign):
    cheek = np.array([[-.001,.066],[.032,.067],[.039,.1],[.037,.142],
                      [.031,.146],[.026,.143],[-.001,.105]])
    block = np.array([[-.0005,.07],[.029,.07],[.034,.1],[.028,.112],[.004,.11]])
    cheek[:,0] *= sign
    block[:,0] *= sign
    return [(cheek,.005,-.016), (cheek,.005,.017), (block,.028,0.)]


def add_environment(world, tree):
    fixed = dict(contype='1', conaffinity='2')
    geom(world, type='plane', size=[3,3,.05], pos=[0,0,-.81], **fixed)
    geom(world, type='box', size=[.955,.553,.022], pos=[-.595,-.068,-.024], **fixed)
    geom(world, type='box', size=[.721,.478,.005], pos=[-.825,-.135,FLOOR-.005], **fixed)
    origin, angle = tree
    stand = SubElement(world, 'body', pos=fmt(origin), quat=fmt(quat(yawrot(angle))))
    wood = dict(friction=[.16,.0004,.00005],priority='1',**fixed)
    geom(stand, type='box', pos=[0,0,BASE_H/2], size=[TREE_SIZE/2,TREE_SIZE/2,BASE_H/2], **wood)
    geom(stand, type='box', pos=[0,0,(BASE_H+POST_H)/2], size=[POST_HALF,POST_HALF,(POST_H-BASE_H)/2], **wood)
    for start,end in branch_axes():
        axis = end-start
        tip = end - PEG_R*.68*axis/np.linalg.norm(axis)
        geom(stand, type='capsule', fromto=np.r_[start,tip], size=[PEG_R],
             friction=[.18,.0004,.00005], priority='1', solref=[.009,1],
             solimp=[.88,.98,.002], **fixed)


def add_mug(world, asset, mug):
    pos, angle = mug
    cup = SubElement(world, 'body', name='cup', pos=fmt(pos), quat=fmt(quat(yawrot(angle))))
    SubElement(cup, 'freejoint', name='object')
    rb, rt, h = MUG_SHAPE[:3]
    SubElement(cup, 'inertial', pos=fmt([.004,0,h*.46]), mass='.085',
               diaginertia=fmt([.000125,.00014,.00012]))
    plastic = dict(contype='2', conaffinity='5')
    # Each trapezoid spans both sides of the thin wall. A single convex
    # collision hull of the vessel would fill in the mouth and the handle.
    count, wall = 24, .0023
    profile = [(rb,.001), (rt,h), (rt-wall,h), (rb-wall,.001)]
    shell = np.array([ring(rad,z,count) for rad,z in profile])
    for i in range(count):
        section = shell[:,[i,(i+1)%count],:].reshape(-1,3)
        mesh(asset,cup,f'wall{i}',section,**plastic)
    geom(cup,type='cylinder',pos=[0,0,.002],size=[rb-.0008,.002],**plastic)
    for i,part in enumerate(handle_parts(MUG_SHAPE)):
        mesh(asset,cup,f'handle{i}',part,**plastic)


def add_gripper(world, asset, act):
    carriage = SubElement(world, 'body', name='carriage', gravcomp='1')
    SubElement(carriage,'freejoint',name='flange')
    SubElement(carriage,'inertial',pos='0 0 0',mass='150',diaginertia='5 5 5')
    geom(carriage, type='box', pos=[0,0,.037], size=[.088,.024,.029], contype='4', conaffinity='2')
    for j,sign in enumerate([1,-1]):
        pad = SubElement(carriage,'body',name=f'pad{j}')
        SubElement(pad,'joint',name=f'slide{j}',type='slide',axis=fmt([sign,0,0]),damping='7')
        SubElement(pad,'inertial',pos='0 0 .15',mass='.06',diaginertia='.0001 .0001 .0001')
        for k,(outline,width,center) in enumerate(holder_sections(sign)):
            points = np.vstack([np.c_[outline[:,0],np.full(len(outline),y),outline[:,1]]
                                for y in [center-width/2,center+width/2]])
            mesh(asset,pad,f'cheek{j}_{k}',points,contype='4',conaffinity='3')
        fin = SubElement(pad,'body',name=f'fin{j}',pos=fmt([0,0,PIVOT_Z]))
        SubElement(fin,'joint',name=f'flex{j}',type='hinge',axis='0 1 0',
                   stiffness='20',damping='.025',range='-.65 .65',limited='true')
        SubElement(fin,'inertial',pos='0 0 .054',mass='.016',diaginertia='.000025 .000025 .000005')
        poly = finger_outline(sign)
        points = np.vstack([np.c_[poly[:,0], np.full(len(poly),y), poly[:,1]-PIVOT_Z]
                            for y in [FINGER_Y-FINGER_WIDTH/2,FINGER_Y+FINGER_WIDTH/2]])
        mesh(asset,fin,f'finger{j}',points,contype='4',conaffinity='3',priority='1',
             friction=[1.25,.006,.0002],solref=[.007,1],condim='6')
        SubElement(act,'position',joint=f'slide{j}',kp='1300',forcerange='-24 24')


def add_arm(world):
    # Capsule chains in the DH frames approximate the shoulder, two arm links
    # and wrist housings. Their poses are prescribed by the six logged joints.
    links = [([0,-.070,0],[0,0,.132],.064),
             ([.42,0,.132],[0,0,.132],.047),
             ([.39225,0,.018],[.014,0,.018],.040),
             ([0,0,-.026],[0,0,.069],.043),
             ([0,0,-.037],[0,0,.050],.039)]
    for j,(a,b,r) in enumerate(links,1):
        body = SubElement(world,'body',name=f'arm{j}',mocap='true')
        geom(body,type='capsule',fromto=np.r_[a,b],size=[r],contype='4',conaffinity='2')


def build_model(mug, tree):
    root = Element('mujoco')
    SubElement(root,'compiler',angle='radian')
    SubElement(root,'option',timestep=str(TIMESTEP),integrator='implicitfast',cone='elliptic',
               iterations='35',tolerance='1e-9',impratio='10',noslip_iterations='5')
    default = SubElement(root,'default')
    geom(default,solref=[.005,1],solimp=[.92,.985,.0012],friction=[.55,.0015,.0001],condim='4')
    asset = SubElement(root,'asset')
    world = SubElement(root,'worldbody')
    act = SubElement(root,'actuator')
    add_environment(world,tree)
    add_mug(world,asset,mug)
    add_gripper(world,asset,act)
    add_arm(world)
    return mj.MjModel.from_xml_string(tostring(root,encoding='unicode'))


def simulate(log, mug, tree):
    model = build_model(mug,tree)
    data = mj.MjData(model)
    times = log['t']
    # Align the clock of the robot driver to the exposures before integration.
    ts = np.clip(times-TIMESTAMP_OFFSET,times[0],times[-1])
    positions = np.column_stack([np.interp(ts,times,dim) for dim in log['hand'].T])
    orientations = Rotation.from_matrix(log['hand_rot'])
    if len(ts)>1:
        orientations = Slerp(times,orientations)(ts)
    joints = np.column_stack([np.interp(ts,times,angle) for angle in np.unwrap(log['joints'],axis=0).T])
    openings = np.interp(ts,times,np.maximum(log['gripper'],0))
    frames = np.array([fk(j)[1:6] for j in joints])
    flange = model.joint('flange').id
    q = model.jnt_qposadr[flange]
    v = model.jnt_dofadr[flange]
    pads = [model.jnt_qposadr[model.joint(name).id] for name in ('slide0','slide1','flex0','flex1')]
    data.qpos[pads[:2]] = openings[0]/2

    def record(i):
        rot = Rotation.from_quat(np.roll(data.qpos[3:7],-1)).as_matrix()
        return (data.qpos[:3].copy(),rot,data.qpos[pads].copy(),
                positions[i],orientations[i].as_matrix(),joints[i])

    states = [record(0)]
    for i,interval in enumerate(np.diff(times)):
        n = max(1,round(interval/TIMESTEP))
        model.opt.timestep = interval/n
        f = np.arange(n)/n
        delta = positions[i+1]-positions[i]
        omega = (orientations[i].inv()*orientations[i+1]).as_rotvec()
        velocity = np.r_[delta,omega]/interval
        p = positions[i]+f[:,None]*delta
        rotations = orientations[i]*Rotation.from_rotvec(f[:,None]*omega)
        quats = np.roll(rotations.as_quat(),1,axis=1)
        # Springs push toward the actuator target. Opposing contact forces can
        # stop the slides short of it and can also deflect the distal fingers.
        targets = (openings[i]+f*(openings[i+1]-openings[i]))*.5-.002
        arm_p = frames[i,:,:3,3] + f[:,None,None]*(frames[i+1,:,:3,3]-frames[i,:,:3,3])
        arm_q0 = Rotation.from_matrix(frames[i,:,:3,:3]).as_quat()
        arm_q1 = Rotation.from_matrix(frames[i+1,:,:3,:3]).as_quat()
        arm_q1 *= np.where(np.sum(arm_q0*arm_q1,axis=1)<0,-1,1)[:,None]
        arm_q = arm_q0 + f[:,None,None]*(arm_q1-arm_q0)
        arm_q /= np.linalg.norm(arm_q,axis=2,keepdims=True)
        arm_q = np.roll(arm_q,1,axis=2)
        for step in range(n):
            data.mocap_pos[:] = arm_p[step]
            data.mocap_quat[:] = arm_q[step]
            data.qpos[q:q+3] = p[step]
            data.qpos[q+3:q+7] = quats[step]
            data.qvel[v:v+6] = velocity
            data.ctrl[:] = targets[step]
            mj.mj_step(model,data)
        states.append(record(i+1))
    return states
