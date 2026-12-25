"""Geometry, kinematics and physics of the scene (xArm7 + LEAP hand + cardboard box on a table)."""
import numpy as np, mujoco, json, os
from scipy.spatial.transform import Rotation as R
HERE=os.path.dirname(os.path.abspath(__file__))
H=np.pi/2
rpy=lambda *a:R.from_euler('xyz',a).as_matrix()
ARM_OFF=[([0,0,.267],0),([0,0,0],-1),([0,-.293,0],1),([.0525,0,0],1),([.0775,-.3425,0],1),([0,0,0],1),([.076,.097,0],-1)]
BASE_Z=.12   # the recorded flange positions are 0.12 m above the public model with its base at z=0
def Rx(s): return np.array([[1,0,0],[0,0,-s],[0,s,0]],float)
def arm_fk(q):
    """link frames (R,p) of the arm, index 0 = base, 7 = flange"""
    A=np.eye(3);p=np.array([0,0,BASE_Z]);out=[(A,p)]
    for j,(o,s) in enumerate(ARM_OFF):
        p=p+A@np.array(o,float)
        if s:A=A@Rx(s)
        c,n=np.cos(q[j]),np.sin(q[j]);A=A@np.array([[c,-n,0],[n,c,0],[0,0,1.]]);out.append((A,p))
    return out
# LEAP hand (public kinematics): (offset, rotation) of each joint frame; all joint axes are -z
MCP_Y=(.0230579,-.0223779,-.0678)
FINGER=lambda y:[((-.0070952,y,-.0187224),rpy(H,H,0)),((-.0122095,.0381,.0145),rpy(-H,0,H)),((.015,.0143,-.013),rpy(H,-H,0)),((0,-.0361,.0002),np.eye(3))]
THUMB=[((-.0693952,-.0012422,-.0216224),rpy(0,H,0)),((0,.0143,-.013),rpy(H,-H,0)),((0,.0145,-.017),rpy(-H,0,0)),((0,.0466,.0002),rpy(0,0,np.pi))]
LO=np.array([-1.047,-.314,-.506,-.366]*3+[-.349,-.349,-.47,-1.34]);HI=np.array([1.047,2.23,1.885,2.042]*3+[2.094,2.094,2.443,1.88])
ORDER=[1,0,2,3]   # recorded order: side, forward, pip, dip; kinematic order: forward, side, pip, dip
def limits(P):
    """joint limits; those of the thumb are shifted with its fitted zero angles"""
    e=P['ext'];return np.r_[LO[:12]-e,LO[12:]+P['thumb0']-.4],np.r_[HI[:12]+e,HI[12:]+P['thumb0']+.4]
def load(path=None): return json.load(open(path or os.path.join(HERE,'params.json')))
fmt=lambda v:' '.join(f'{x:.6g}' for x in np.ravel(v))
quat=lambda M:(lambda q:np.array([q[3],q[0],q[1],q[2]]))(R.from_matrix(M).as_quat())
def hand_xml(P):
    """fingers as a nested body tree; the geoms are laid out in the palm frame at zero angles"""
    r=P['tip_r'];out=[]
    for n in range(4):
        ch=FINGER(MCP_Y[n]) if n<3 else list(THUMB)
        if n==3: ch[0]=(np.array(ch[0][0])+P['thumb_shift'],R.from_rotvec(P['thumb_rot']).as_matrix()@ch[0][1])
        A,p=np.eye(3),np.zeros(3);Z=[]
        for o,M in ch: p=p+A@np.array(o);A=A@M;Z.append((A,p))
        if n<3:
            yc=MCP_Y[n]-.0145;zc=-.0195+P['link_dz'];x1=.0817;w=P['link_w'];wy,zo,wo=P['link_wy'],zc+P['link_out'],w+P['link_out']   # motor blocks: wider, and thicker towards the back of the hand
            G=[[('box',(.005,yc,-.0187),(.022,.0135,.0125))],[('box',(.040,yc,zo),(.012,w,wo))],[('box',(.066,yc,zo),(.019,wy,wo))],
               [('box',(x1+.002,yc,zo),(.011,wy,wo)),('capsule',(x1+P['tip0'],yc,-.0195),(x1+P['tip'],yc,-.0195))]]
        else:
            # same layout as at zero angles of the unrotated thumb, expressed in the joint frames
            A,p=np.eye(3),np.zeros(3);Z=[]
            for o,M in THUMB: p=p+A@np.array(o);A=A@M;Z.append((A,p))
            y1=.0774;v=lambda *q:np.array(q)
            G=[[('box',v(-.075,.004,-.0216),(.012,.012,.013))],[('box',v(-.082,.020,-.0216),(.0125,.010,.0125))],[('box',v(-.082,.052,-.0216),(.0125,.022,.0125))],
               [('box',v(-.082,y1+.003,-.0216),(.0125,.010,.0115)),('capsule',v(-.082,y1+P['ttip0'],-.0216),v(-.082,y1+P['ttip'],-.0216))]]
        x=''
        for k,((o,M),(A,p)) in enumerate(zip(ch,Z)):
            nm=f'{"imrt"[n]}{k}';j=4*n+(ORDER[k] if n<3 else k)
            lo,hi=(q[j] for q in limits(P))
            x+=f'<body name="{nm}" pos="{fmt(o)}" quat="{fmt(quat(M))}"><joint name="J{j}" axis="0 0 -1" range="{lo:.4f} {hi:.4f}" limited="true" armature="0.0008" damping="{P["kd"]}"/>'
            for g in G[k]:
                if g[0]=='box': x+=f'<geom class="link" type="box" pos="{fmt(A.T@(np.array(g[1])-p))}" quat="{fmt(quat(A.T))}" size="{fmt(g[2])}" mass=".02"/>'
                else: x+=f'<geom class="tip" type="capsule" fromto="{fmt(np.r_[A.T@(np.array(g[1])-p),A.T@(np.array(g[2])-p)])}" size="{r}" mass=".012"/>'
        out.append(x+'</body>'*4)
    return ''.join(out)
def build(P,box_pos,box_quat,extra=''):
    d=np.array(P['dims'])/2;m=P['mass'];I=m/3*np.array([d[1]**2+d[2]**2,d[0]**2+d[2]**2,d[0]**2+d[1]**2])*P['inert']  # hollow box: mass sits in the walls
    act=''.join(f'<position joint="J{j}" kp="{P["kp"]}" forcerange="-{P["flim"]} {P["flim"]}"/>' for j in range(16))
    s=P['soft'];pz=P['palm_z']
    X=f'''<mujoco><option timestep="{P['dt']}" integrator="implicitfast" cone="elliptic" impratio="10" iterations="30"/>
<compiler angle="radian"/><default><default class="link"><geom friction="{P['mu_link']} {P['tors']} {P['roll']}" condim="4" solref="{s} 1" contype="2" conaffinity="1" priority="1"/></default>
<default class="tip"><geom friction="{P['mu_tip']} {P['tors']} {P['roll']}" condim="4" solref="{s} 1" contype="2" conaffinity="1" priority="1"/></default></default>
<worldbody><geom name="table" type="box" pos=".35 -.03 {P['zt']-.05}" size=".75 .9 .05" friction="{P['mu_table']} .003 .0002" condim="4" solref="{s} {P['zeta']}" contype="1" conaffinity="1"/>
<body name="target" mocap="true"/>
<body name="palm" gravcomp="1"><freejoint/><geom class="link" type="box" pos="-.055 -.03 {(pz+.02)/2}" size=".045 .055 {(.02-pz)/2}" mass="2"/>{hand_xml(P).replace('<body name','<body gravcomp="1" name')}</body>
<body name="box" pos="{fmt(box_pos)}" quat="{fmt(box_quat)}"><freejoint name="boxj"/><inertial pos="{fmt(P['com'])}" mass="{m}" diaginertia="{fmt(I)}"/><geom name="box" type="box" size="{fmt(d)}" friction=".3 .003 .0002" condim="4" contype="1" conaffinity="3" solref="{s} {P['zeta']}"/></body>{extra}
</worldbody><equality><weld body1="target" body2="palm" solref="{2*P['dt']} 1" solimp=".99 .999 .001"/></equality><actuator>{act}</actuator></mujoco>'''
    return mujoco.MjModel.from_xml_string(X)
def clean_joints(q):
    """drop stale rows at the start: identical rows followed by an impossible jump (>1.5 rad/s) are replaced by the first live row"""
    q=q.copy();k=0
    while k+1<len(q) and np.abs(q[k+1]-q[0]).max()<1e-6:k+=1
    if 0<k<len(q)-1 and np.abs(q[k+1]-q[k]).max()>.15:q[:k+1]=q[k+1]
    return q
def arm_fk_all(Q):
    """flange rotation and position for many joint vectors"""
    A=np.repeat(np.eye(3)[None],len(Q),0);p=np.zeros((len(Q),3));p[:,2]=BASE_Z
    for j,(o,s) in enumerate(ARM_OFF):
        p=p+A@np.array(o,float)
        if s:A=A@Rx(s)
        c,n=np.cos(Q[:,j]),np.sin(Q[:,j]);Z=np.zeros((len(Q),3,3));Z[:,0,0]=c;Z[:,0,1]=-n;Z[:,1,0]=n;Z[:,1,1]=c;Z[:,2,2]=1;A=A@Z
    return A,p
class Robot:
    def __init__(s,npz,P):
        s.P=P;s.q=clean_joints(np.asarray(npz['joints'],float))+P['joint0'];s.f=np.asarray(npz['fingers'],float);s.n=len(s.q)
        s.Rm=R.from_rotvec(P['mount_rot']).as_matrix();s.pm=np.array(P['mount_pos'])
        off=np.zeros(16);off[:12]+=np.tile([P['side0'],P['mcp0'],P['pip0'],P['dip0']],3);off[12:]+=P['thumb0'];s.cmd=np.clip(s.f+off,*limits(P))
    def at(s,A,t):  # t in frames of the video; the video lags the log
        t=np.clip(np.atleast_1d(t)+s.P['lag'],0,s.n-1.000001);a=t.astype(int);w=(t-a)[:,None];return A[a]*(1-w)+A[a+1]*w
    def palm(s,t):
        A,p=arm_fk_all(s.at(s.q,t));return A@s.Rm,p+A@s.pm
    def fingers(s,t): return s.at(s.cmd,np.atleast_1d(t)+s.P['flag'])   # own delay of the finger motors
def simulate(P,npz,box_pos,box_R,every=None):
    """one run from the first frame to the last; returns poses of box, palm and all finger bodies per video frame"""
    rb=Robot(npz,P);T=rb.n;fps=.1;m=build(P,box_pos,quat(box_R));d=mujoco.MjData(m)
    jp=[m.joint(f'J{j}').qposadr[0] for j in range(16)];n=int(round(fps/P['dt']));ts=np.arange((T-1)*n+1)/n;AA,pp=rb.palm(ts);qq=R.from_matrix(AA).as_quat()[:,[3,0,1,2]];ff=rb.fingers(ts);p=pp[0];bi=m.body('box').id;pi=m.body('palm').id
    d.qpos[:3]=p;d.qpos[3:7]=qq[0];d.qpos[jp]=np.clip(ff[0],m.jnt_range[1:17,0],m.jnt_range[1:17,1]);d.mocap_pos[0]=p;d.mocap_quat[0]=qq[0];mujoco.mj_forward(m,d)
    xp=np.zeros((T,m.nbody,3));xm=np.zeros((T,m.nbody,3,3));con=[]
    for k in range(T):
        mujoco.mj_kinematics(m,d);xp[k]=d.xpos;xm[k]=d.xmat.reshape(-1,3,3)
        g=[(m.geom_bodyid[c.geom1],m.geom_bodyid[c.geom2]) for c in d.contact[:d.ncon]];con.append(sorted({m.body(a if b==bi else b).name for a,b in g if bi in(a,b)}))
        if k==T-1:break
        for i in range(n):
            a=k*n+i+1;d.mocap_pos[0]=pp[a];d.mocap_quat[0]=qq[a];d.ctrl[:]=ff[a];mujoco.mj_step(m,d)
    return m,xp,xm,con
def hand_prims(m,x,X):
    """world primitives of the geoms of the hand for body poses x,X"""
    out=[]
    for g in range(m.ngeom):
        b=m.geom_bodyid[g]
        if b==0 or m.body(b).name in('box','target'):continue
        p=x[b]+X[b]@m.geom_pos[g];q=m.geom_quat[g];A=X[b]@R.from_quat([q[1],q[2],q[3],q[0]]).as_matrix()
        if m.geom_type[g]==mujoco.mjtGeom.mjGEOM_BOX: out.append(('box',p,A,m.geom_size[g].copy()))
        else: a=A[:,2]*m.geom_size[g][1];out.append(('cap',p-a,p+a,float(m.geom_size[g][0])))
    return out
