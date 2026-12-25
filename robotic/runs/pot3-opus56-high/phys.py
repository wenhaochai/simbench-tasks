"""Rigid-body model (MuJoCo) of the pot, the kitchen top, the sink and the gripper.
Lengths in metres, kitchen frame: x right, y away from the camera, z up, z=0 near the stove top.
The pot is a free body: only gravity and contact forces act on it. The gripper follows robot.npz."""
import numpy as np, mujoco
from scipy.spatial.transform import Rotation as Ro
U=.1  # one robot unit in metres
TOOL=Ro.from_euler('xyz',[180,-20,90],degrees=True).as_matrix()  # default tool orientation

DEF=dict(mass=.15, wall=.0025, mu_pad=1.0, mu_fing=.25, hn=.001, hf=.007, xm=.3, padh=.036, kz=5000., kx=5000., cz=.3, mu_floor=.35, mu_pot=.01, mu_sink=.3, mu_stove=.3, squeeze=.0015, kp=20000., fmax=30., dt=.001,
         pad_w=.011, pad_t=.012, tip=.0585, dx=0., dy=0., dz=0., nseg=48, solref=.004, tors=.003, psol=.004, pwid=.0005)

def half_gap(p):
    """xArm gripper linkage: recorded opening (100 pulses) -> distance of a pad from the centre plane [m], finger z shift."""
    t=.85-np.clip(np.asarray(p,float),-1,8.5)/10
    return .035+.035465*np.cos(t)-.042039*np.sin(t)-.0268, .059098+.035465*np.sin(t)+.042039*np.cos(t)

def quat(R): 
    q=Ro.from_matrix(R).as_quat(); return np.r_[q[3],q[:3]]
def s(v): return ' '.join('%.6g'%a for a in np.ravel(v))

def pot_geoms(P,D):
    q=P['pot']; R,H,Rb,cr=[q[k]*U for k in ('R','H','Rb','cr')]; t=D['wall']; n=D['nseg']; o=[]
    def ringbox(r0,z0,r1,z1,name):
        L=np.hypot(r1-r0,z1-z0); al=np.arctan2(r1-r0,z1-z0); rm=(r0+r1)/2; zm=(z0+z1)/2
        for i in range(n):
            a=2*np.pi*i/n; ca,sa=np.cos(a),np.sin(a)
            ex=np.array([np.cos(al)*ca,np.cos(al)*sa,-np.sin(al)]); ey=np.array([-sa,ca,0]); ez=np.cross(ex,ey)
            c=np.array([rm*ca,rm*sa,zm])-ex*t/2
            o.append(f'<geom class="pot" name="{name}{i}" type="box" size="{s([t/2,rm*np.tan(np.pi/n)*1.02,L/2])}" pos="{s(c)}" quat="{s(quat(np.c_[ex,ey,ez]))}"/>')
    ringbox(Rb,cr,R,H,'w')                      # side wall
    ringbox(Rb-.7*cr,.0*cr+.0005,Rb,cr,'c')     # rounded bottom edge
    o.append(f'<geom class="pot" name="bottom" type="cylinder" size="{s([Rb-.7*cr,.0015])}" pos="0 0 .0015"/>')
    rb,z1,z2=[v*U for v in q['band']]; Lh,w1,w2=[v*U for v in q['handle']]
    for k,sg in enumerate((1,-1)):
        o.append(f'<geom class="pot" name="h{k}" type="mesh" mesh="mh{k}"/>')
    return '\n'.join(o)

def handle_assets(P):
    q=P['pot']; rb=q['band'][0]*U; z1,z2=[v*U for v in q['hz']]; Lh,w1,w2=[v*U for v in q['handle']]; o=''
    for k,sg in enumerate((1,-1)):
        v=[[sg*r,b*w,z] for r,w in ((rb-.002,w1),(rb+Lh,w2)) for b in (-1,1) for z in (z1,z2)]; o+=f'<mesh name="mh{k}" vertex="{s(v)}"/>'
    return o

def finger_assets(D):
    """hard finger body. Its tip is a wedge: lowest near the camera side (-x of the tool), rising to the far side,
    and bevelled on the outer side."""
    w,t,tip=D['pad_w'],D['pad_t'],D['tip']; xm=-w+D['xm']*w; o=''
    for k,sg in enumerate((-1,1)):
        v=[[x,sg*y,tip-.052] for x in (-w,w) for y in (.0004,t)]
        for x,h in ((-w,D['hn']),(xm,0.),(w,D['hf'])): v+=[[x,sg*.0004,tip-h],[x,sg*t*.6,tip-h],[x,sg*t,tip-h-.006]]
        o+=f'<mesh name="fm{k}" vertex="{s(v)}"/>'
    return o

def static_geoms(P,D):
    zs,zc,zk=[P['z'][k]*U for k in ('stove','counter','sink')]; o=[]
    x0,x1,y0,y1=.408,.637,.220,.429            # sink opening
    X0,X1,Y0,Y1=.0,.75,.138,.527                # top
    d=.012; zm=(zc+zk-.01)/2; hz=(zc-zk+.01)/2
    def box(n,a,b,c,e,z,h,cl='top'): o.append(f'<geom class="{cl}" name="{n}" type="box" pos="{s([(a+b)/2,(c+e)/2,z])}" size="{s([(b-a)/2,(e-c)/2,h])}"/>')
    box('topL',X0,x0,Y0,Y1,zm,hz); box('topR',x1,X1,Y0,Y1,zm,hz); box('topF',x0,x1,Y0,y0,zm,hz); box('topB',x0,x1,y1,Y1,zm,hz)
    box('sinkfloor',x0,x1,y0,y1,zk-.01,.01,'sink')
    r=.035                                      # rounded corners of the sink
    for i,(cx,cy) in enumerate(((x0,y0),(x1,y0),(x0,y1),(x1,y1))):
        o.append(f'<geom class="top" name="cor{i}" type="box" pos="{s([cx,cy,zm])}" size="{s([r*.62,r*.62,hz])}" euler="0 0 45"/>')
    box('stove',.064,.280,.198,.480,(zs+zc)/2-.004,(zs-zc)/2+.004,'stv')
    box('back',-.1,X1,Y1,Y1+.02,.15,.25); box('post',-.0,.012,.38,Y1,.2,.24)
    o.append(f'<geom class="top" name="faucet" type="cylinder" pos=".545 .475 {zc+.06}" size=".014 .06"/>')
    return '\n'.join(o)

def build(P,D):
    w,t,tip=D['pad_w'],D['pad_t'],D['tip']; m=D['mass']; H=P['pot']['H']*U; R=P['pot']['R']*U
    Ixy=m*(R*R*.42+H*H*.1); Iz=m*R*R*.8
    fing=lambda k,sg: f'''<body name="f{k}"><joint name="j{k}" type="slide" axis="0 {sg} 0" range="-.002 .05" limited="false" damping="20" armature=".05"/><joint name="x{k}" type="slide" axis="1 0 0" stiffness="{D['kx']}" damping="{D['cz']*2*(D['kx']*.07)**.5}" armature=".02"/><joint name="z{k}" type="slide" axis="0 0 1" stiffness="{D['kz']}" damping="{D['cz']*2*(D['kz']*.07)**.5}" armature=".02"/>
      <geom class="fing" name="fing{k}" type="mesh" mesh="fm{k}"/>
      <geom class="pad" name="pad{k}" type="box" size="{s([w*.92,.0015,D['padh']/2])}" pos="{s([0,sg*.0013,tip-D['padh']/2-.008])}"/>
      <geom class="fing" name="kn{k}" type="box" size="{s([w,.010,.014])}" pos="{s([0,sg*.016,.004])}"/></body>'''
    return f'''<mujoco><compiler angle="degree" inertiafromgeom="false"/>
<option timestep="{D['dt']}" gravity="0 0 -9.81" cone="elliptic" impratio="10" integrator="implicitfast" iterations="60" noslip_iterations="4"/>
<size memory="64M"/>
<default><geom condim="4" solref="{D['solref']} 1" solimp=".95 .99 .0005"/>
<default class="pot"><geom contype="1" conaffinity="6" friction="{D['mu_pot']} {D['tors']} .0001" rgba=".4 .6 .65 1"/></default>
<default class="top"><geom contype="2" conaffinity="1" friction="{D['mu_floor']} {D['tors']} .0001"/></default>
<default class="sink"><geom contype="2" conaffinity="1" friction="{D['mu_sink']} {D['tors']} .0001"/></default>
<default class="stv"><geom contype="2" conaffinity="1" friction="{D['mu_stove']} {D['tors']} .0001"/></default>
<default class="fing"><geom contype="4" conaffinity="1" friction="{D['mu_fing']} {D['tors']} .0001"/></default>
<default class="pad"><geom contype="4" conaffinity="1" priority="1" solref="{D['psol']} 1" solimp=".5 .99 {D['pwid']}" friction="{D['mu_pad']} {D['tors']} .0001" rgba=".1 .1 .1 1"/></default></default>
<asset>{handle_assets(P)}{finger_assets(D)}</asset>
<worldbody>{static_geoms(P,D)}
<body name="arm" gravcomp="1" pos="0 0 0"><inertial pos="0 0 0" mass="1000" diaginertia="100 100 100"/>
 <joint name="ax" type="slide" axis="1 0 0"/><joint name="ay" type="slide" axis="0 1 0"/><joint name="az" type="slide" axis="0 0 1"/>
 <joint name="ar" type="ball"/>
 <body name="tool" gravcomp="1"><inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
 <geom class="fing" name="shell" type="box" size=".034 .052 .045" pos="0 0 .055"/>
 {{F}}</body></body>
<body name="pot"><freejoint name="pot"/><inertial pos="0 0 {H*.42}" mass="{m}" diaginertia="{s([Ixy,Ixy,Iz])}"/>
{pot_geoms(P,D)}</body></worldbody>
<equality><joint joint1="j0" joint2="j1" solref=".002 1"/></equality>
<actuator><position name="grip" joint="j0" kp="{D['kp']}" kv="{2.2*(D['kp']*.2)**.5}" forcerange="-{D['fmax']} 600"/></actuator>
</mujoco>'''.replace('{F}',(fing(0,-1)+fing(1,1)).replace('<body name="f','<body gravcomp="1" pos="0 0 .1130" name="f').replace('/><geom','/><inertial pos="0 0 0" mass=".05" diaginertia="1e-4 1e-4 1e-4"/><geom',2).replace('armature=".05"/>','armature=".05"/><inertial pos="0 0 0" mass=".05" diaginertia="1e-4 1e-4 1e-4"/>'))

def tool_path(P,state,D):
    """recorded state -> tool position [m] and rotation in the kitchen frame"""
    R=np.array(P['rob']['R']); t=np.array(P['rob']['t'])
    X=(state[:,:3]@R.T+t)*U+[D.get('dx',0),D['dy'],D['dz']]
    A=[R@Ro.from_euler('xyz',np.array(e)*100,degrees=True).as_matrix() for e in state[:,3:6]]
    return X,Ro.from_matrix(np.array(A))

def simulate(P,D,state,t,pose0,tout=None,log=None,model=None):
    """One run. pose0=(x,y,yaw[,floor level]) of the resting pot [m,m,rad,0.1 m]. Returns pot poses (pos, 3x3) and pad half gaps at tout."""
    D={**DEF,**D}; m=model or mujoco.MjModel.from_xml_string(build(P,D)); d=mujoco.MjData(m)
    from scipy.interpolate import PchipInterpolator
    from scipy.spatial.transform import Slerp
    X,A=tool_path(P,state,D); fx=PchipInterpolator(t,X); fA=Slerp(t,A); fv=fx.derivative()
    g=half_gap(state[:,6])[0]; tout=t if tout is None else tout
    fz=pose0[3]*U if len(pose0)>3 else (P['z']['stove']*U if pose0[0]<.281+.04 and pose0[1]>.17 else P['z']['counter']*U)
    ap=m.jnt('ax').qposadr[0]; av=m.jnt('ax').dofadr[0]; q=m.jnt('ar').qposadr[0]; qv=m.jnt('ar').dofadr[0]
    pp=m.jnt('pot').qposadr[0]; j=[m.jnt(n).qposadr[0] for n in ('j0','j1')]
    d.qpos[pp:pp+7]=[pose0[0],pose0[1],fz+.0002,np.cos(pose0[2]/2),0,0,np.sin(pose0[2]/2)]
    d.qpos[j]=g[0]; dt=m.opt.timestep; T0=t[0]-.1; n=int(round((max(t[-1],tout[-1])-T0)/dt))+1
    rot_const=np.ptp(A.as_matrix(),axis=0).max()<1e-3; q0=A[0].as_quat(); q0=np.r_[q0[3],q0[:3]]
    ts=T0+np.arange(n)*dt; tc=np.clip(ts,t[0],t[-1]); PX=fx(tc); PV=np.where(((ts>t[0])&(ts<t[-1]))[:,None],fv(tc),0); G=np.interp(tc,t,g)
    if not rot_const: QQ=fA(tc).as_quat()[:,[3,0,1,2]]
    out=[]; k=0
    for i in range(n):
        while k<len(tout) and ts[i]>=tout[k]-dt/2:
            out.append((d.qpos[pp:pp+3].copy(),Ro.from_quat(d.qpos[pp+3:pp+7][[1,2,3,0]]).as_matrix(),float(d.qpos[j].mean()))); k+=1
        # the arm is moved by the recording; the pot is touched only through contacts
        d.qpos[ap:ap+3]=PX[i]; d.qvel[av:av+3]=PV[i]; d.qpos[q:q+4]=q0 if rot_const else QQ[i]; d.qvel[qv:qv+3]=0
        d.ctrl[0]=G[i]-D['squeeze']
        mujoco.mj_step(m,d)
        if log is not None and i%20==0: log(ts[i],m,d)
    while k<len(tout): out.append(out[-1]); k+=1
    return out
