"""Elastic rod, threaded nut and prescribed rigid jaw motion in MuJoCo."""
import json
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from cord import cumulative, linear
from scene import FLOOR, unit

FIT = json.loads(Path(__file__).with_name('material.json').read_text())


def numbers(a):
    return ' '.join(f'{x:.8g}' for x in np.asarray(a).ravel())


def add(parent, tag, **attributes):
    return ET.SubElement(parent, tag, {k: str(v) for k, v in attributes.items()})


def pad_vertices(jaw):
    # Sections perpendicular to the fingers, measured in mm with respect to
    # the visible pad landmarks. The two convex hulls narrow at the tips.
    if jaw == 0:
        sections = [(-52,-22,1,4,13), (-38,-17,3,4,12), (-7,-5,7,4,11),
                    (3,-1.5,7.9,4,10), (8,2,6.4,5,7.5)]
    else:
        sections = [(-54,5,25,5,12), (-38,3.8,21,5,12), (-7,-6.3,8.5,6,11),
                    (3,-7.4,2.2,6,10), (8,-6.8,-3.6,6,7.5)]
    vertices = []
    for d, low, high, center, width in sections:
        low -= .0022 if jaw else 0
        high += 0 if jaw else .0022
        center -= .0008
        width += .001
        for u in (low, high):
            for w in (center-width, center+width):
                vertices.append([d+.001, u, w])
    points = .001*np.array(vertices)
    points[:,0] += FIT['pad_extension']
    points[:,1] += FIT['pad_inset'] * (-1 if jaw else 1)
    points[:,2] += np.sign(points[:,2]-.004)*FIT['pad_extra_width']
    return points


def make_model(initial_state):
    xyz, radius, bead_index, bead_radius = initial_state
    distance = cumulative(xyz)
    bead_s = np.interp(bead_index, np.arange(len(xyz)), distance)
    span = np.linspace(0.,distance[-1],29)
    nodes = linear(span, distance, xyz)
    radii = np.interp(span,distance,radius)
    segments = np.diff(nodes,axis=0)
    lengths = np.linalg.norm(segments,axis=1)
    center = linear([bead_s],distance,xyz)[0]
    limits = np.clip([bead_s-.008,bead_s+.008],0,distance[-1])
    axis = unit(np.diff(linear(limits,distance,xyz),axis=0)[0])
    normal = unit(np.cross(axis,[0,0,1] if abs(axis[2])<.99 else [0,1,0]))
    ring_axes = np.stack([normal,unit(np.cross(axis,normal)),axis],axis=1)
    quat = Rotation.from_matrix(ring_axes).as_quat(scalar_first=True)

    root = ET.Element('mujoco')
    add(root,'compiler',angle='radian')
    add(root,'option', gravity='0 0 -9.81', integrator='implicitfast',
        timestep=FIT['timestep'], iterations=35, tolerance='1e-8', cone='elliptic', impratio=4)
    add(root,'size',memory='12M')
    add(add(root,'default'),'geom',friction='.4 .0003 .00005',
        solref='.005 1',solimp='.90 .98 .0008')
    assets = add(root,'asset')
    for j in range(2):
        add(assets,'mesh',name=f'pad{j}',vertex=numbers(pad_vertices(j)*[1,1,-1]))

    # Ten convex sectors leave a physical aperture. Each sector contacts the
    # core, the stoppers, the jaws and the table independently.
    sectors = 10
    sector = []
    for height in [-.0046,.0046]:
        for angle in [0,2*np.pi/sectors]:
            for rad in [.0054/np.cos(np.pi/sectors),bead_radius]:
                sector.append([rad*np.cos(angle),rad*np.sin(angle),height])
    add(assets,'mesh',name='sector',vertex=numbers(sector))
    world = add(root,'worldbody')
    add(world,'geom',name='table',type='plane',size='2 2 .1',pos=f'0 0 {FLOOR:g}',
        priority=2,condim=6,friction=f"{FIT['table_friction']:g} .0007 .00055",contype=2,conaffinity=5)
    for j in range(2):
        body = add(world,'body',name=f'pad{j}',gravcomp=1)
        add(body,'freejoint')
        add(body,'inertial',pos='0 0 0',mass=2,diaginertia='.004 .004 .004')
        add(body,'geom',type='mesh',mesh=f'pad{j}',priority=3,condim=6,
            friction=f"{FIT['pad_friction']:g} .0045 .0025",solref='.004 1',
            solimp='.88 .97 .002',contype=8,conaffinity=5)

        # Housing and wrist above the pads can also strike a loose end.
        if j==0:
            for pos,size in [((-.076,.002,-.004),(.029,.019,.015)),
                             ((-.131,.008,-.005),(.031,.015,.014))]:
                add(body,'geom',type='box',pos=numbers(pos),size=numbers(size),priority=3,
                    condim=4,friction='.5 .001 .00025',contype=8,conaffinity=5)

    ring = add(world,'body',name='nut',pos=numbers(center),quat=numbers(quat))
    add(ring,'freejoint')
    mass = FIT['bead_mass']
    add(ring,'inertial',pos='0 0 0',mass=f'{mass:g}',
        diaginertia=numbers(mass*np.array([.000045,.000045,.000079])))
    for j in range(sectors):
        add(ring,'geom',type='mesh',mesh='sector',euler=f'0 0 {2*np.pi*j/sectors:g}',
            contype=4,conaffinity=11,priority=1,friction=f"{FIT['bore_friction']:g} .00005 .00002")

    # The undeformed link frames are parallel in the initial pose. Relative
    # frame rotations thereafter measure both bending and twisting strain.
    parent = world
    for i,(delta,length) in enumerate(zip(segments,lengths)):
        body = add(parent,'body',name=f'l{i}',pos=numbers(nodes[0] if i==0 else segments[i-1]))
        if i==0:
            add(body,'freejoint')
        else:
            stiffness = FIT['flexural_rigidity']/length
            if min(span[i],span[-1]-span[i]) < .050:
                stiffness *= FIT['end_stiffness']
            add(body,'joint',type='ball',stiffness=f'{stiffness:g}',
                damping=f"{stiffness*FIT['bend_damping_time']:g}",armature='1e-9')
        add(body,'geom',type='capsule',fromto='0 0 0 '+numbers(delta),size='.00315',
            mass=f'{length*.020:g}',contype=1,conaffinity=15)
        if radii[i]>.0043:
            add(body,'geom',type='sphere',size=f'{radii[i]:g}',
                mass=f'{.00016*(radii[i]/.007)**3:g}',contype=1,conaffinity=15)
        parent = body
    add(parent,'site',name='end',pos=numbers(segments[-1]))
    # Consecutive capsules deliberately overlap. Distant pieces of the same
    # strand collide when it folds or doubles back on itself.
    exclusions=add(root,'contact')
    for i in range(len(segments)):
        for j in range(i+1,min(len(segments),i+4)):
            add(exclusions,'exclude',body1=f'l{i}',body2=f'l{j}')
    model = mj.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'))
    return model, distance, span, nodes


def runmj(t, jaw_positions, jaw_axes, initial_state):
    model, distance, span, nodes = make_model(initial_state)
    data = mj.MjData(model)
    # Convert the calibration frame to a right-handed frame for MuJoCo.
    matrices = (jaw_axes*[1,1,-1]).reshape(-1,3,3)
    quats = Rotation.from_matrix(matrices).as_quat(scalar_first=True).reshape(len(t),2,4)
    links = [model.body(f'l{i}').id for i in range(len(nodes)-1)]
    nut = model.body('nut').id
    initial_tangent = unit(np.diff(nodes,axis=0))
    material_axis = unit(np.cross(initial_tangent,[0.,0.,1.]))
    states, ring_rotation, fiber_rotation = [], [], []
    for frame in range(len(t)):
        if frame==0:
            data.qpos[:14] = np.c_[jaw_positions[0],quats[0]].ravel()
            mj.mj_forward(model,data)
        else:
            duration = t[frame]-t[frame-1]
            count = max(1,round(duration/FIT['timestep']))
            model.opt.timestep = duration/count
            fraction = np.linspace(0.,1.,count+1)[1:,None,None]
            start = jaw_positions[frame-1]
            travel = jaw_positions[frame]-start
            pos = start+fraction*travel
            qa,qb = quats[frame-1:frame+1]
            qb = np.where((qa*qb).sum(1,keepdims=True)<0,-qb,qb)
            orientation = unit(qa+fraction*(qb-qa))
            poses = np.concatenate([pos,orientation],axis=2).reshape(count,14)
            change = Rotation.from_quat(qa,scalar_first=True).inv()*Rotation.from_quat(qb,scalar_first=True)
            velocity = np.c_[travel/duration,change.as_rotvec()/duration].ravel()
            # Only the robot degrees of freedom are prescribed. The contact
            # solver receives the jaw surface velocities as well as their poses.
            for pose in poses:
                data.qpos[:14] = pose
                data.qvel[:12] = velocity
                mj.mj_step(model,data)
        rope = np.vstack([data.xpos[links],data.site('end').xpos])
        x = linear(distance,span,rope)
        center = data.xpos[nut]
        states.append(np.vstack([x,center]))
        ring_rotation.append(data.xmat[nut].reshape(3,3).copy())
        axes = (data.xmat[links].reshape(-1,3,3)@material_axis[:,:,None])[:,:,0]
        fiber_rotation.append(linear(distance,span,np.vstack([axes,axes[-1]])))
    return np.array(states),np.array(ring_rotation),np.array(fiber_rotation)
