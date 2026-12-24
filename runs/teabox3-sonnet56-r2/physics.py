"""MuJoCo model of table, box, door, cord handle and robot; runs one episode."""
import numpy as np, mujoco
from scipy.spatial.transform import Rotation as Rot
import scene
from scene import p, D,W,H,HB
DT=0.0015
ROBOT=('hand','jawa','jawb')
THMAX=1.05

def trajectory(t,joints,grip,off):
    """robot body poses and velocities at every physics step (robot.npz only)"""
    n=int(round((t[-1]-t[0])/DT))+2; tau=t[0]+DT*np.arange(n+1)
    # frame k of the video shows the joints at index k+dt_frames
    tq=tau+scene.DT_FRAMES*0.1
    J=np.stack([np.interp(tq,t,joints[:,m]) for m in range(5)],1); g=np.interp(tq,t,grip)
    pos=np.zeros((n+1,3,3)); R=np.zeros((n+1,3,3,3))
    for i in range(n+1):
        f=scene.fk(J[i],g[i])
        for k,b in enumerate(ROBOT): pos[i,k],R[i,k]=f[b]
    pos+=off
    v=(pos[1:]-pos[:-1])/DT
    q=np.zeros((n,3,4)); om=np.zeros((n,3,3))
    for k in range(3):
        r=Rot.from_matrix(R[:,k]); q[:,k]=r[:-1].as_quat()[:,[3,0,1,2]]
        om[:,k]=(r[:-1].inv()*r[1:]).as_rotvec()/DT
    return tau[:n],pos[:n],q,v,om,J,g

def geom(q,extra):
    if q['kind']=='box':
        c,h=q['c'],q['h']; return f'<geom type="box" pos="{c[0]} {c[1]} {c[2]}" size="{h[0]} {h[1]} {h[2]}" {extra}/>'
    a,b=q['a'],q['b']; return f'<geom type="capsule" fromto="{a[0]} {a[1]} {a[2]} {b[0]} {b[1]} {b[2]}" size="{q["r"]}" {extra}/>'

def build(P,x0):
    parts=scene.box_parts(P['hz'],P['he'],P['hw'])
    G={k:'' for k in ('box','door','handle')}
    for q in parts:
        if not q['col']: continue
        b=q['body']
        if b=='box': e=f'contype="0" conaffinity="5" friction="{P["mu_t"]} 0.005 0.0001" priority="1" solref="0.004 1" mass="0"'
        elif b=='door': e='contype="0" conaffinity="1" friction="0.4 0.005 0.0001" mass="0"'
        else: e=f'contype="0" conaffinity="1" friction="{P["mu_g"]} 0.02 0.001" condim="4" priority="2" solref="{P["tc"]} 1" solimp="0.9 0.99 0.001" mass="0.0015"'
        G[b]+=geom(q,e)
    rob=''
    for b in ROBOT:
        gs=''.join(geom(q,'contype="1" conaffinity="0" friction="1 0.005 0.0001" mass="0"') for q in scene.robot_parts() if q['body']==b and q['col'])
        rob+=f'<body name="{b}" gravcomp="1"><freejoint/><inertial pos="0 0 0" mass="10000" diaginertia="100 100 100"/>{gs}</body>'
    x,y,yaw=x0; m=P['mass']; hz=P['hz']
    I=[m*(W*W+H*H)/12,m*(D*D+H*H)/12,m*(D*D+W*W)/12]
    md=P['door_mass']; hd=scene.HT-HB
    xml=f'''<mujoco><compiler angle="radian"/><option timestep="{DT}" integrator="implicitfast" cone="elliptic" impratio="5"/>
<worldbody><geom name="table" type="plane" size="2 2 .1" contype="4" conaffinity="0"/>
<body name="box" pos="{x} {y} 0.0002" euler="0 0 {yaw}"><freejoint/>
<inertial pos="{-D*P['com_x']} {W/2} {H*0.47}" mass="{m}" diaginertia="{I[0]} {I[1]} {I[2]}"/>{G['box']}
<body name="door" pos="-0.004 0 {HB}"><joint name="hinge" axis="0 1 0" range="0 {THMAX}" damping="{P['damp']}" frictionloss="{P['floss']}" solreflimit="0.006 1"/>
<inertial pos="{-P['door_com']} {W/2} {hd*0.45}" mass="{md}" diaginertia="{md*(W*W+hd*hd)/12} {md*hd*hd/6} {md*W*W/12}"/>
<body name="handle" pos="0.004 {W/2} {hz-HB}">
<joint name="hp" axis="0 1 0" stiffness="{P['kh']}" damping="{P['kh']*0.05}" armature="2e-6" range="-1.2 1.5"/>
<joint name="hy" axis="0 0 1" stiffness="{P['kh']*2}" damping="{P['kh']*0.1}" armature="2e-6" range="-0.8 0.8"/>
<body pos="0 {-W/2} {-hz}">{G['handle']}</body></body></body></body>
{rob}</worldbody></mujoco>'''
    xml=xml.replace('contype="1" conaffinity="0" friction="1 ','contype="1" conaffinity="0" friction="0.8 ')
    return mujoco.MjModel.from_xml_string(xml)

def simulate(P,x0,traj,t):
    """-> per video frame: (box pos, box rot, door angle, handle pos, handle rot)"""
    tau,pos,quat,vel,om,_,_=traj
    m=build(P,x0); d=mujoco.MjData(m)
    adr=[(m.jnt_qposadr[m.body_jntadr[b]],m.jnt_dofadr[m.body_jntadr[b]]) for b in (mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,n) for n in ROBOT)]
    hinge=m.joint('hinge'); hq,hd=hinge.qposadr[0],hinge.dofadr[0]
    ids=[m.body(n).id for n in ('box','door','handle')]
    hb=ids[2]
    def place(i):
        for k,(qa,da) in enumerate(adr):
            d.qpos[qa:qa+3]=pos[i,k]; d.qpos[qa+3:qa+7]=quat[i,k]; d.qvel[da:da+3]=vel[i,k]; d.qvel[da+3:da+6]=om[i,k]
    out=[]; fi=0; n=len(tau)
    tc,thc=P['catch'],P['catch_w']
    for i in range(n):
        place(i)
        th=d.qpos[hq]
        d.qfrc_applied[hd]=-tc*min(1.0,max(0.0,(thc-th)/(0.5*thc)))
        if fi<len(t) and tau[i]>=t[fi]-1e-9:
            mujoco.mj_kinematics(m,d)
            st={}
            for name,b in zip(('box','door'),ids[:2]): st[name]=(d.xpos[b].copy(),d.xmat[b].reshape(3,3).copy())
            # handle geoms are given in box coordinates
            hR=d.xmat[hb].reshape(3,3).copy(); b3=hb+1
            st['handle']=(d.xpos[b3].copy(),d.xmat[b3].reshape(3,3).copy())
            st['theta']=float(th)
            # box-coordinate origin of the door part
            bp,bR=st['box']; dp,dR=st['door']
            st['door']=(dp-dR@np.array([-0.004,0,HB]),dR)
            out.append(st); fi+=1
        if fi>=len(t): break
        mujoco.mj_step(m,d)
        if not np.isfinite(d.qpos).all() or d.warning[mujoco.mjtWarning.mjWARN_BADQACC].number: break
    while len(out)<len(t): out.append(out[-1])
    return out
