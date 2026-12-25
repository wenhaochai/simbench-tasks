"""One continuous rigid-body simulation of the cups and driven robot."""
import numpy as np
import mujoco
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation, Slerp
from geometry import links
from scene import CAM, BASE_TO_TABLE, table_points

TABLE = -.019
JAW_OFFSET = np.array([-.0016, -.0032, 0.])
MOUNT_OFFSET = np.array([.00198, -.00307, .00322])
MOUNT_ROT = Rotation.from_rotvec([.00336, .00623, .00058]).as_matrix()
EXPOSURE_DELAY = .006

def dim(z):
    # The common dimension ratios come from the stationary silhouettes.
    return np.array([.02915,.04248,.10682])*(1-z/CAM.eye[2])

def numbers(values):
    return ' '.join('%.9g'%x for x in np.ravel(values))

def build(z,rt,rb,h,dt,friction=1.4,jaw_kp=180.,ground_friction=.48,pad_stiffness=.045,rear=.0165,front=.014):
    assets=[]
    bodies=[]
    def mesh(name,points):
        assets.append(f'<mesh name="{name}" vertex="{numbers(points)}"/>')

    # The shell sectors have an open underside, a rolled rim, and a bevel
    # leading to the recessed closed end. Neighboring sectors share edges.
    sectors=16
    a=np.linspace(0,2*np.pi/sectors,4)
    arc=np.column_stack((np.cos(a),np.sin(a)))
    profile=[(rb-.0007,0),(rb,.0009),(rb-.00065,.0029),
             (rb-.0014,.0006),(rt,h-.00035),(rt-.00055,h),
             (rt-.0012,h),(rt-.0059,h-.0053),(rt-.0059,h-.0062)]
    mesh('shell',np.vstack([np.c_[r*arc,np.full(len(a),level)] for r,level in profile]))
    walls=''.join(f'<geom type="mesh" mesh="shell" contype="1" conaffinity="5" euler="0 0 {j*360/sectors}"/>' for j in range(sectors))
    # Coarser hollow sectors give the rubber pads a continuous bearing surface
    # around the convex wall, including when a patch straddles a fine rim facet.
    pad_sectors=4
    aa=np.linspace(0,2*np.pi/pad_sectors,13)
    curve=np.c_[np.cos(aa),np.sin(aa)]
    mesh('bearing',np.vstack([np.c_[r*curve,np.full(len(aa),height)] for r,height in [(rb,.0007),(rb-.00055,.003),(rt,h-.00035),(rt-.0005,h)]]))
    bearing=''.join(f'<geom type="mesh" mesh="bearing" contype="8" conaffinity="2" euler="0 0 {j*360/pad_sectors}"/>' for j in range(pad_sectors))
    for i in range(3):
        bodies.append(f'''<body name="cup{i}"><freejoint/>
            <inertial pos="0 0 {h*.545}" mass=".011" diaginertia=".000019 .000019 .000014"/>
            {walls}{bearing}<geom contype="9" conaffinity="7" type="cylinder" pos="0 0 {h-.00565}" size="{rt-.00545} .00043"/>
        </body>''')

    jaws=[]
    for side,name in [(-1,'left'),(1,'right')]:
        profile=[(.0035,.134),(.006,.134),(.010,.111),(.022,.084),(.022,.077),(.0035,.077)]
        points=[]
        for y,zz in profile:
            flare=np.clip((.134-zz)/.052,0,1)
            for x in (-.013+(.013-front)*flare,.009+(rear-.009)*flare):
                points.append([x,side*y,zz])
        mesh(name,points)
        jaws.append(f'''<body name="{name}" gravcomp="1" pos="{numbers(JAW_OFFSET + [-.0034, -.0041 if side<0 else -.0012, -.0012 if side<0 else .0002])}">
            <joint name="{name}" type="slide" range="0 .055" axis="0 {side} 0" damping="2.3"/>
            <inertial pos="0 0 .086" mass=".030" diaginertia=".00003 .00003 .00002"/>
            <geom class="robot" type="mesh" mesh="{name}"/>
            <body name="{name}_pad" gravcomp="1">
            <joint name="{name}_twist" type="hinge" axis="0 1 0" pos="-.002 0 .114" range="-11 11" stiffness="{pad_stiffness}" damping=".00055" armature=".000002"/>
            <inertial pos="-.002 {side*.0017} .111" mass=".0008" diaginertia=".00000030 .00000032 .00000005"/>
            <geom class="robot" type="box" pos="-.002 {side*.0017} .107" size=".011 .0017 .027" priority="1" condim="6" friction="{friction} .0017 .0003"/>
            </body>
            <geom class="robot" type="box" pos="{(rear-front)/2} {side*.010} .068" size="{(rear+front)/2} .012 .009"/>
        </body>''')
    bodies.append(f'''<body name="palm" gravcomp="1"><freejoint/>
        <inertial pos="0 0 0" mass="20" diaginertia=".25 .25 .25"/>
        <geom class="robot" type="box" pos="0 0 .045" size=".014 .079 .011"/>
        <geom class="robot" type="box" pos="0 0 .020" size=".025 .032 .019"/>
        <geom class="robot" type="cylinder" pos="0 0 -.038" size=".030 .045"/>
        <geom class="robot" type="box" pos="-.080 -.034 .017" size=".0137 .043 .009"/>
        <geom class="robot" type="box" pos="-.047 -.002 .016" size=".041 .025 .004"/>
        {''.join(jaws)}</body>''')
    # These links are normally above the cups. They are also collision bodies.
    for name,ends,r in [('upper','-.008 0 0 -.276 0 0',.033),('fore','-.014 -.003 0 -.022 -.246 0',.030)]:
        bodies.append(f'''<body name="{name}" gravcomp="1"><freejoint/>
            <inertial pos="0 0 0" mass="20" diaginertia=".25 .25 .25"/>
            <geom class="robot" type="capsule" fromto="{ends}" size="{r}"/></body>''')
    drives=''.join(f'<position joint="{name}" kp="{jaw_kp}" forcerange="-6 6"/>' for name in ['left','right'])
    xml=f'''<mujoco>
        <option gravity="{numbers(BASE_TO_TABLE @ [0,0,-9.81])}" timestep="{dt}" impratio="22" noslip_iterations="4" iterations="30" tolerance="1e-8" cone="elliptic" integrator="implicitfast"/>
        <default><geom condim="3" friction=".42 .001 .0002" solref=".011 1" solimp=".65 .94 .0025"/>
        <default class="robot"><geom contype="2" conaffinity="8" friction=".8 .001 .0002"/></default></default>
        <asset>{''.join(assets)}</asset><worldbody>
        <geom type="plane" size="2 2 .02" pos="0 0 {z}" solref=".007 1" solimp=".85 .98 .0015" priority="1" contype="4" conaffinity="1" friction="{ground_friction} .001 .0002"/>
        {''.join(bodies)}</worldbody><equality><joint joint1="left" joint2="right" solref=".005 1"/></equality><actuator>{drives}</actuator></mujoco>'''
    return mujoco.MjModel.from_xml_string(xml)


def sampled(times,values,query):
    if len(times)==1:
        return np.repeat(values[:1],len(query),axis=0)
    return PchipInterpolator(times,values,axis=0)(query)

def sampled_rot(times,rot,query):
    if len(times)==1:
        return Rotation.from_quat(np.repeat(rot.as_quat()[:1],len(query),axis=0))
    return Slerp(times,rot)(query)

def camera_times(times):
    return np.maximum(times[0],times-EXPOSURE_DELAY)

def robot_at_exposure(robot, exposure=None):
    times=robot['t']
    if exposure is None:
        exposure=camera_times(times)
    rot=Rotation.from_matrix(BASE_TO_TABLE)*sampled_rot(times,Rotation.from_euler('xyz',robot['hand_rot']),exposure)
    return (sampled(times,robot['joints'],exposure),table_points(sampled(times,robot['hand'],exposure)),rot.as_euler('xyz'))

def body_motion(origins,rot,dt):
    """World translation and local angular velocity for a free joint."""
    poses=np.column_stack([origins,np.roll(rot.as_quat(),1,axis=1)])
    velocities=np.zeros((len(dt),6))
    if len(dt):
        velocities[:,:3]=np.diff(origins,axis=0)/dt[:,None]
        velocities[:,3:]=(rot[:-1].inv()*rot[1:]).as_rotvec()/dt[:,None]
    return poses,velocities

def simulate(robot,init,z=TABLE,squeeze=.0024,friction=1.4,step=.002,return_jaws=False,jaw_kp=180.,ground_friction=.48,pad_stiffness=.045,rear=.0165,front=.014,shutter_offsets=None):
    times=robot['t']
    exposure, sample_index=np.unique(camera_times(times),return_inverse=True)
    counts=np.maximum(1,np.ceil(np.diff(exposure)/step-1e-8).astype(int))
    frames=np.r_[0,np.cumsum(counts)]
    query=np.interp(np.arange(frames[-1]+1),frames,exposure)
    dt=np.diff(query)
    flange=Rotation.from_matrix(BASE_TO_TABLE)*sampled_rot(times,Rotation.from_euler('xyz',robot['hand_rot']),query)
    wrist=flange*Rotation.from_matrix(MOUNT_ROT)
    xyz=table_points(sampled(times,robot['hand'],query))+flange.apply(MOUNT_OFFSET)
    motions=[body_motion(xyz,wrist,dt)]
    transforms=np.array([links(q)[1:3] for q in robot['joints']])
    for link in transforms.transpose(1,0,2,3):
        rot=sampled_rot(times,Rotation.from_matrix(link[:,:3,:3]),query)
        motions.append(body_motion(sampled(times,link[:,:3,3],query),rot,dt))
    target=np.maximum(0,.49095*sampled(times,robot['gripper'],query)-squeeze)

    model=build(z,*dim(z),step,friction,jaw_kp,ground_friction,pad_stiffness,rear,front)
    data=mujoco.MjData(model)
    cup_q=data.qpos[:21].reshape(3,7)
    cup_q[:,:3]=init
    cup_q[:,2]+=.00004
    cup_q[:,3]=1
    robot_states=[]
    for name in ('palm','upper','fore'):
        joint=model.body(name).jntadr[0]
        p=model.jnt_qposadr[joint]
        v=model.jnt_dofadr[joint]
        robot_states.append((data.qpos[p:p+7],data.qvel[v:v+6]))
    sliders=[model.jnt_qposadr[model.joint(s).id] for s in ('left','right')]
    data.qpos[sliders]=target[0]
    # Retain the integrated states so both cameras can sample the shutter
    # interval without changing the time steps or rerunning any contact.
    cups=np.empty((len(query),3,7))
    jaws=np.empty((len(query),2))
    cups[0]=cup_q
    jaws[0]=data.qpos[sliders]
    for i,interval in enumerate(dt):
        # Prescribe the robot links with their surface velocities. Every cup
        # degree of freedom is integrated exclusively by the contact solver.
        model.opt.timestep=interval
        for (p,v),(poses,velocities) in zip(robot_states,motions):
            p[:]=poses[i]
            v[:]=velocities[i]
        data.ctrl[:]=target[i]
        mujoco.mj_step(model,data)
        cups[i+1]=cup_q
        jaws[i+1]=data.qpos[sliders]
    frame_indices=frames[sample_index]
    if shutter_offsets is None:
        return (cups[frame_indices],jaws[frame_indices]) if return_jaws else cups[frame_indices]
    requested=query[frame_indices,None]+np.asarray(shutter_offsets)[None,:]
    upper=np.clip(np.searchsorted(query,requested),0,len(query)-1)
    lower=np.maximum(0,upper-1)
    indices=np.where(np.abs(query[upper]-requested)<np.abs(query[lower]-requested),upper,lower)
    return query[indices],cups[indices],jaws[indices]
