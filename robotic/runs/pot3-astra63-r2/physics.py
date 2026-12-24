"""Prescribed carriages, compliant fingers, free hollow vessel. Units: dm, kg, s."""
import numpy as np
import mujoco as mj
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation
from scene import (KITCHEN, STOVE, STOVE_SIZE, SINK, SINK_SIZE, DEPTH, COUNTER, BURNER,
                   HALF_H, RADIUS, HANDLE_R, HANDLE_W, hand, rz)


def vec(v):
    return ' '.join('%.9g'%x for x in v)


def quat(rot):
    return np.roll(Rotation.from_matrix(rot).as_quat(), 1, axis=-1)


def box(pos, halves, R=np.eye(3), extra=''):
    return f'<geom type="box" size="{vec(halves)}" pos="{vec(pos)}" quat="{vec(quat(R))}" {extra}/>'


def kitchen(depth=DEPTH):
    parts = []
    def slab(lo,hi):
        lo,hi=np.array(lo),np.array(hi)
        parts.append(box(KITCHEN@((hi+lo)/2), (hi-lo)/2, KITCHEN))
    # counter sections either side of the sink
    x,y,_ = SINK @ KITCHEN
    dx,dy=SINK_SIZE/2
    slab([.23,1.,-.23],[x-dx,4.79,COUNTER])
    slab([x+dx,1.,-.23],[6.88,4.79,COUNTER])
    slab([x-dx,1.,-.23],[x+dx,y-dy,COUNTER])
    slab([x-dx,y+dy,-.23],[x+dx,4.79,COUNTER])
    slab([.23,3.1,0],[.36,4.79,4.8])
    parts.append(box(STOVE-[0,0,BURNER/2], [*list(STOVE_SIZE/2),BURNER/2], KITCHEN))
    # wash basin
    slab([x-dx,y-dy,-depth-.1],[x+dx,y+dy,-depth])
    for a in [0.,np.pi/2,np.pi,np.pi*1.5]:
        r=KITCHEN@rz(a);w,d=np.abs(rz(a)[:2,:2].T@np.array([dx,dy]))
        parts.append(box(SINK+r@np.array([w+.045,0,-depth/2]), [.08,d+.03,depth/2],r@Rotation.from_euler('y',.19).as_matrix()))
    slab([-30,-30,-5.1],[30,30,-5.])
    return '\n'.join(parts)


def shell(n, wall):
    # Approximate the thin wall by adjoining tangent boxes. Keep the
    # whole mouth open: an inner jaw can descend almost to the base.
    parts=[]
    radius = RADIUS-wall/2
    lo,hi = -.2, HALF_H
    size = [wall/2, radius*np.tan(np.pi/n)*1.01, (hi-lo)/2]
    for a in np.arange(n)*2*np.pi/n:
        r=rz(a)
        parts.append(box(r@[radius,0,(hi+lo)/2], size, r))
    # central disk and foot
    parts.append('<geom type="cylinder" size=".536 .042" pos="0 0 -.228"/>')
    for side in [-1.,1.]:
        parts.append(box([side*(HANDLE_R+.58)/2,0,.196],[(HANDLE_R-.58)/2,HANDLE_W/2,.049]))
    return '\n'.join(parts)


def make_model(step=.001, n=60, wall=.044, grip=.85, friction=.135, tau=.0025,
               imp=.9, iratio=100., roll=.006, spin=.030, depth=DEPTH, stiff=2250,
               damp=19, lateral=3260, vertical=1200, tipfric=.30, rounding=.041, back=.02):
    # Each finger comprises an effectively kinematic carriage and a small
    # compliant shoe. Its three slides let the shoe yield under load.
    # Position servos with constant zero target implement the saturating
    # springs F = clip(-k * displacement, -limit, limit). Limits in 0.1 N.
    # Rubber inside faces use a 6D friction cone; the rounded ends and
    # outer faces are smoother than the rubber.
    fingers=''
    actuators=''
    for i in range(2):
        for axis,k,f in zip('xyz',(stiff,lateral,vertical),(85,90,110)):
            actuators+=f'<position joint="flex{i}{axis}" kp="{k}" forcerange="{-f} {f}"/>'
        side=i*2-1
        wh=hand.width*.5
        sh=hand.span*.5
        lh=hand.length*.5
        z=-lh+rounding
        fingers+=f'''<body name="pad{i}" gravcomp="1">
        <freejoint/>
        <inertial mass="2000" diaginertia="500 500 500" pos="0 0 0"/>
        <body gravcomp="1">
        <joint type="slide" axis="1 0 0" name="flex{i}x" damping="{damp}"/>
        <joint type="slide" axis="0 1 0" name="flex{i}y" damping="25"/>
        <joint type="slide" axis="0 0 1" name="flex{i}z" damping="25"/>
        <inertial mass=".045" diaginertia=".001 .001 .001" pos="0 0 0"/>
        <geom name="tip{i}" type="capsule" size="{rounding}" fromto="0 {-sh+rounding} {z} 0 {sh-rounding} {z}"
          priority="2" condim="3" friction="{tipfric} .001 .001" solref=".003 1" solimp=".80 .8 .02"/>
        <geom name="rear{i}" type="box" size="{wh-back/2} {sh*.96} {lh-rounding*.6}" pos="{side*back/2} 0 {rounding*.6}"
          priority="2" condim="3" friction="{tipfric} .001 .001" solref=".003 1" solimp=".80 .8 .02"/>
        <geom name="finger{i}" type="box" size="{back/2} {sh*.96} {lh-rounding*.66}" pos="{-side*(wh-back/2)} 0 {rounding*.66}"

          priority="2" condim="6" friction="{grip} {spin} {roll}" solref="{tau} 1" solimp="{imp} {imp} .02"/>
        </body></body>'''
    xml=f'''<mujoco>
    <compiler angle="radian" inertiafromgeom="false"/>
    <option timestep="{step}" gravity="0 0 -98.1" cone="elliptic" impratio="{iratio}" integrator="implicitfast" iterations="35" tolerance="1e-10"/>
    <default><geom contype="1" conaffinity="2" friction="{friction} .002 .001" solref=".0045 1" solimp=".86 .94 .01"/></default>
    <worldbody>
      {kitchen(depth)}
      {fingers}
      <body name="pot">
       <freejoint/>
       <inertial mass=".075" diaginertia=".0145 .0155 .023" pos="0 0 -.028"/>
       {shell(n,wall)}
      </body>
    </worldbody>
    <actuator>{actuators}</actuator>
    </mujoco>'''
    m=mj.MjModel.from_xml_string(xml)
    # Pot can contact both environment and shoes. The measured arm path
    # is prescribed, so we don't solve arm vs. static scenery or self pairs.
    ids=m.geom_bodyid==m.body('pot').id
    m.geom_contype[ids]=2
    m.geom_conaffinity[ids]=1
    m.body_contype[m.body('pot').id]=2
    m.body_conaffinity[m.body('pot').id]=1
    return m


def drive(t,states,step):
    # Interpolate in SE(3) without crossing a roll wrap at +/-180 deg.
    s=np.array(states,dtype=float)
    s[:,3:6]=np.unwrap(s[:,3:6],axis=0,period=3.6)
    index=np.rint((t-t[0])/step).astype(int)
    tt=np.minimum(t[0]+np.arange(index[-1]+1)*step,t[-1])
    st=PchipInterpolator(t,s)(tt) if len(t)>1 else s
    centers,rot=hand.centers(st)
    rot_q=quat(rot)
    q=np.empty((len(tt),2,7));q[:,:,:3]=centers;q[:,:,3:]=rot_q[:,None,:]
    v=np.zeros((len(tt),2,6));v[:-1,:,:3]=np.diff(centers,axis=0)/step
    if len(tt)>1:
        dr=Rotation.from_matrix(rot[:-1].transpose(0,2,1)@rot[1:]).as_rotvec()/step
        v[:-1,:,3:]=dr[:,None,:]
    return index, q.reshape(-1,14),v.reshape(-1,12),st[index]


def simulate(t, states, initial):
    m=make_model()
    d=mj.MjData(m)
    # qpos blocks: carriage free joint (7), local flex (3), repeated
    # for the second jaw, then the free pot (7). Initialize it only here.
    pos,angle=initial
    d.qpos[20:23]=pos
    d.qpos[23:27]=quat(rz(angle))
    ix,q,v,robot=drive(t,states,m.opt.timestep)
    poses=[d.qpos[20:].copy()]
    deflections=[np.zeros(6)]
    for beg,end in zip(ix[:-1],ix[1:]):
        for k in range(beg,end):
            # High-inertia kinematic driver. Velocity as well as pose is
            # supplied so the friction problem sees the moving pad surfaces.
            d.qpos[:7]=q[k,:7]
            d.qpos[10:17]=q[k,7:]
            d.qvel[:6]=v[k,:6]
            d.qvel[9:15]=v[k,6:]
            mj.mj_step(m,d)
        poses.append(d.qpos[20:].copy())
        deflections.append(np.r_[d.qpos[7:10], d.qpos[17:20]])
    poses=np.array(poses)
    robot=np.column_stack((robot,deflections))
    return poses[:,:3],Rotation.from_quat(np.roll(poses[:,3:],-1,axis=1)).as_matrix(),robot
