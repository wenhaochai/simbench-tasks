"""MuJoCo model: the recorded joints move the arm bodies; the cubes are free bodies that feel only gravity and contact."""
import numpy as np, mujoco
from scipy.interpolate import PchipInterpolator
from robot import PAR, BASE, SH, L1, L2, hinge_angles, jaw_angle
def quat_z(a): return f'{np.cos(a/2):.6f} 0 0 {np.sin(a/2):.6f}'
def pad(name,a,b,x0,x1,th,side):
    """box whose inner face runs from a to b, both (y,z); its body lies on side*y"""
    a,b=np.array(a),np.array(b);d=b-a;l=np.linalg.norm(d);d/=l;n=np.array([-d[1],d[0]]);n=n*np.sign(n[0]*side);c=(a+b)/2+n*th/2
    ang=np.arctan2(-d[0],d[1])              # rotation about x that turns z into d
    return f'<geom name="{name}" class="pad" type="box" size="{(x1-x0)/2:.5f} {th/2:.5f} {l/2:.5f}" pos="{(x0+x1)/2:.5f} {c[0]:.5f} {c[1]:.5f}" quat="{np.cos(ang/2):.6f} {np.sin(ang/2):.6f} 0 0"/>'
def build(red,black,P):
    """red, black: (x,y,yaw) on the table (black may be None)"""
    S=PAR['side']/2;z=PAR['z0'];pv=PAR['pivot'];x0,x1=P['finger_x']-P['finger_w'],P['finger_x']+P['finger_w'];y0,y1=P['jaw_x']-P['finger_w'],P['jaw_x']+P['finger_w']
    cube=lambda n,q,m,mu,s:f'<body name="{n}" pos="{q[0]:.5f} {q[1]:.5f} {z+s:.5f}" quat="{quat_z(q[2])}"><freejoint/><geom name="{n}" type="box" size="{s:.5f} {s:.5f} {s:.5f}" mass="{m}" friction="{mu} .0002 .00002" solref="{P["tc"]} {P["zeta"]}" solimp=".9 .98 {P["imp"]}" condim="6"/></body>'
    arm='friction="0.4 .001 .0001"'
    xml=f'''<mujoco><option timestep="0.001" cone="elliptic" impratio="10" integrator="implicitfast" gravity="0 0 -9.81" iterations="60"/>
<compiler angle="radian" autolimits="true"/>
<default><default class="pad"><geom friction="{P['mu_f']} .002 .0002" solref="{P['tc_f']} 1" solimp=".9 .98 .0008" condim="6" priority="1" mass=".01"/></default></default>
<worldbody><geom name="table" type="plane" size="3 3 .1" pos="0 0 {z}" friction="{P['mu_t']} {P['tors']} {P['roll']}" solref="{P['tc']} {P['zeta']}" solimp=".9 .98 {P['imp']}" condim="6" priority="1"/>
<body name="shoulder" pos="{BASE[0]} {BASE[1]} {BASE[2]}"><joint name="j0" axis="0 0 1" armature="10"/><geom type="box" size=".028 .032 .03" pos="0 -.02 .098" mass=".1" {arm} contype="0" conaffinity="0"/>
<body pos="{SH[0]} {SH[1]} {SH[2]}"><joint name="j1" axis="1 0 0" armature="10"/><geom type="box" size=".02 .017 .055" pos="0 -.005 .06" mass=".1" {arm}/>
<body pos="0 0 {L1}"><joint name="j2" axis="1 0 0" armature="10"/><geom type="box" size=".022 .015 .062" pos="0 -.003 .065" mass=".1" {arm}/>
<body pos="0 0 {L2}"><joint name="j3" axis="1 0 0" armature="10"/><geom type="box" size=".018 .017 .024" pos="-.003 0 -.038" mass=".05" {arm}/>
<body name="grip"><joint name="j4" axis="0 0 1" armature="10"/><geom type="box" size=".013 .027 .016" pos="0 -.006 -.082" mass=".05" {arm}/>
{pad('fix',(P['fix_y'],-.099),(P['fix_y']+P['fix_t'],-.166),x0,x1,.008,1)}
<body name="jaw" pos="{pv[0]:.5f} {pv[1]:.5f} {pv[2]:.5f}"><joint name="jj" axis="1 0 0" armature="{P['jaw_I']}" damping="{P['jaw_d']}"/>
<geom type="box" size=".009 .008 .012" pos=".016 -.008 -.008" mass=".02" {arm}/>
{pad('mov',(-.0008+P['mov_y'],-.0231),(-.0065+P['mov_y']+P['mov_t'],-.078),y0-pv[0],y1-pv[0],.009,-1)}
</body></body></body></body></body></body>
{cube('red',red,P['m'],P['mu_t'],S)}
{cube('black',black,P['m']*P['m_black'],P['mu_t'],PAR['side_black']/2) if black is not None else ''}
</worldbody>
<contact><exclude body1="grip" body2="jaw"/></contact>
<actuator><position joint="jj" kp="{P['jaw_kp']}" forcerange="{-P['jaw_F']} {P['jaw_F']}"/></actuator></mujoco>'''
    return mujoco.MjModel.from_xml_string(xml)
def simulate(t,joints,gripper,red,black,P):
    """one run from the first to the last frame -> per frame dict of arrays: hinges, jaw, red (R,p), black (R,p)"""
    m=build(red,black,P);d=mujoco.MjData(m);h=m.opt.timestep
    # robot state at video time s is the record at s+lag; before the first sample the arm rests
    tk=np.r_[t[0]-1,t,t[-1]+1];ha=hinge_angles(joints);ha=np.vstack([ha[:1],ha,ha[-1:]]);g=np.r_[gripper[0],gripper,gripper[-1]]
    qi=PchipInterpolator(tk,ha);vi=qi.derivative();gi=PchipInterpolator(tk,g)
    n=int(round((t[-1]-t[0])/h))+1;ts=t[0]+np.arange(n+1)*h+P['lag'];Q=qi(ts);V=vi(ts);J=jaw_angle(gi(t[0]+np.arange(n+1)*h+P['lag_g'])-P['bias'])
    ids=[mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,k) for k in('red','black')]
    d.qpos[:5]=Q[0];d.qpos[5]=J[0];fr=np.round((t-t[0])/h).astype(int);want={}
    for k,f in enumerate(fr):                 # save at each frame time, and 6 and 12 ms before it (suffix _a, _b: motion blur only)
        for suf,b in (('',0),('_a',6),('_b',12)): want.setdefault(max(0,f-b),[]).append((k,suf))
    N=len(t);out={k+s:np.zeros((N,)+sh) for s in('','_a','_b') for k,sh in(('hinge',(5,)),('jaw',()),('red_R',(3,3)),('red_p',(3,)),('black_R',(3,3)),('black_p',(3,)))}
    for i in range(fr[-1]+1):
        d.qpos[:5]=Q[i];d.qvel[:5]=V[i];d.ctrl[0]=J[i]     # the arm follows the record; the jaw is a servo with limited torque
        if i in want:
            mujoco.mj_kinematics(m,d)
            for k,s in want[i]:
                out['hinge'+s][k]=d.qpos[:5];out['jaw'+s][k]=d.qpos[5]
                for nme,b in zip(('red','black'),ids):
                    if b>=0: out[nme+'_R'+s][k]=d.xmat[b].reshape(3,3);out[nme+'_p'+s][k]=d.xpos[b]
        mujoco.mj_step(m,d)
    return out
