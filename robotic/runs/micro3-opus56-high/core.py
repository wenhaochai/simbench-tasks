"""Scene geometry, start state from the first frame, and the physics (MuJoCo)."""
import os,json,numpy as np,cv2,mujoco
from scipy.optimize import least_squares
from scipy.interpolate import PchipInterpolator
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation as R
import robot_parts as rp
HERE=os.path.dirname(os.path.abspath(__file__));CAL=json.load(open(os.path.join(HERE,'calib.json')))
P=np.array(CAL['cam']);M=np.array(CAL['oven']);FK=[np.array(CAL['fk_right']),np.array(CAL['fk_left'])];LAG=CAL['lag']*.1
SIDE=('right','left')
# ---- frames: W = torso (x forward, y left, z up), S = table (z up, origin on the table), oven frame: x right, y depth, z up
TILT=R.from_euler('xy',M[:2]).as_matrix();S0=np.array([.5,0,M[2]])
w2s=lambda X:(X-S0)@TILT
s2w=lambda X:X@TILT.T+S0
B0=np.array([[0,1,0],[-1,0,0],[0,0,1.]])
BASE=[R.from_rotvec(P[11:14]).as_matrix()@np.array([[0,-1,0],[0,0,-1],[1,0,0.]]),np.array([[0,1,0],[0,0,1],[1,0,0.]])]
BPOS=[P[14:17]+[0,-.002,0],np.zeros(3)]
F,CX,CY=P[0]*500,P[1]*100+320,P[2]*100+240
CAMR=R.from_rotvec(P[5:8]).as_matrix()@TILT;CAMC=w2s(P[8:11][None])[0]      # camera in S (rows of CAMR: right, down, forward)
def project(X,sh=(0,0)): q=(X-CAMC)@CAMR.T;return q[...,:2]/q[...,2:]*F+[CX+sh[0],CY+sh[1]]
W,H,D,WD,TH,HX,HY=M[3:10];ZB=M[18]
WD,TH,HX,HY=[CAL['door'][i] for i in (1,9,10,11)]
OPEN_STOP=np.radians(66.4)
def oven_pose(v):  # v: x,y,yaw of the front-left-bottom corner -> R,t in S
    return R.from_euler('z',v[2]).as_matrix()@B0,np.array([v[0]-.5,v[1],0.])
def rotz(a): c,s=np.cos(a),np.sin(a);return np.array([[c,-s,0],[s,c,0],[0,0,1.]])
def expm(w,v,q):
    Rm=R.from_rotvec(w/np.linalg.norm(w)*q).as_matrix();T=np.eye(4);T[:3,:3]=Rm;T[:3,3]=v-Rm@v;return T
def hand0(s): T=np.eye(4);T[:3,:3]=R.from_rotvec(FK[s][42:45]).as_matrix();T[:3,3]=FK[s][45:48];return T
def links(s,q):
    """poses of the link frames (after joint 1..7) in S"""
    T=np.eye(4);T[:3,:3]=TILT.T@BASE[s];T[:3,3]=w2s(BPOS[s][None])[0];L=[]
    for i in range(7): T=T@expm(FK[s][6*i:6*i+3],FK[s][6*i+3:6*i+6],q[i]);L.append(T)
    return L
SLIM=('palm','palmtop','tube','rootp','rootn')
MIR=[np.array([1,-1,1.]),np.ones(3)]
# ---- shapes
def hull(P):
    h=ConvexHull(P);V=P[h.vertices];return V
def sphere_pts(n=26):
    i=np.arange(n)+.5;ph=np.arccos(1-2*i/n);th=np.pi*(1+5**.5)*i;return np.stack([np.cos(th)*np.sin(ph),np.sin(th)*np.sin(ph),np.cos(ph)],1)
def rbox(lo,hi,r,n=26):
    lo,hi=np.array(lo)+r,np.array(hi)-r;c=np.array([[x,y,z] for x in (lo[0],hi[0]) for y in (lo[1],hi[1]) for z in (lo[2],hi[2])]);return (c[:,None]+r*sphere_pts(n)[None]).reshape(-1,3)
def arcs(x0,x1,z0,z1,rc):
    P=[]
    for (cx,sx),(cz,sz),r in (((x0,1),(z0,1),rc[0]),((x1,-1),(z0,1),rc[1]),((x1,-1),(z1,-1),rc[2]),((x0,1),(z1,-1),rc[3])):
        for t in np.linspace(0,np.pi/2,6): P.append((cx+sx*r*(1-np.cos(t)),cz+sz*r*(1-np.sin(t))))
    return np.array(P)
def door_shape(q):
    """slab with rounded corners (x-z) and a bevelled front rim"""
    XL,XR,Z0,Z1,aL,aR,aT,aB,b,th=q[:10];rBL,rBR,rT=np.abs(q[12:15]);P=[]
    for y,l,rr,t,bo in ((0,aL,aR,aT,aB),(b*.3,aL*.4,aR*.4,aT*.4,aB*.4),(b,0,0,0,0),(th,0,0,0,0)):
        xz=arcs(XL+l,XR-rr,Z0+bo,Z1-t,(rBL,rBR,rT,rT));P.append(np.c_[xz[:,0],np.full(len(xz),y),xz[:,1]])
    return np.concatenate(P)
DOOR=door_shape(np.array(CAL['door']))
def door_pts(theta,X=DOOR): h=np.array([HX,HY,0]);return (X-h)@rotz(-theta).T+h
# ---- start state from the first frame
def quad(mask,tol=16):
    c,_=cv2.findContours(mask.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE);c=max(c,key=cv2.contourArea);h=cv2.convexHull(c)
    m=np.zeros_like(mask,np.uint8);cv2.fillPoly(m,[h],1);c,_=cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE);p=c[0][:,0].astype(float)
    s,d=p.sum(1),p[:,0]-p[:,1];C=np.array([p[s.argmin()],p[d.argmax()],p[s.argmax()],p[d.argmin()]]);L=[]
    for i in range(4):
        a,b=C[i],C[(i+1)%4];u=(b-a)/np.linalg.norm(b-a);n=np.array([-u[1],u[0]]);t=(p-a)@u/np.linalg.norm(b-a);q=p[(t>.2)&(t<.8)&(np.abs((p-a)@n)<tol)]
        for _ in range(3): mu=q.mean(0);nn=np.linalg.eigh(np.cov((q-mu).T))[1][:,0];r=(q-mu)@nn;q=q[np.abs(r)<max(1.,2*r.std())]
        L.append(np.r_[nn,nn@mu])
    return np.array([np.linalg.solve([L[i-1][:2],L[i][:2]],[L[i-1][2],L[i][2]]) for i in range(4)])
def rect(x0,x1,z0,z1,y=0.): return np.array([[x0,y,z1],[x1,y,z1],[x1,y,z0],[x0,y,z0]])
WINDOW,DISPLAY=rect(*M[10:14]),rect(*M[14:18])
def poly_dist(poly,Q):
    b=np.roll(poly,-1,0);d=b-poly;w=Q[:,None]-poly[None];t=np.clip((w*d).sum(-1)/np.maximum((d*d).sum(-1),1e-9),0,1);return np.linalg.norm(w-t[...,None]*d,axis=-1).min(1)
hull2=lambda q:cv2.convexHull(q.astype(np.float32))[:,0].astype(float)
def locate_oven(img,door):
    """pose (x,y,yaw) of the oven on the table from the first frame: door outline, window and display"""
    ys,xs=np.where(door);x0,x1,y0,y1=xs.min(),xs.max(),ys.min(),ys.max();obs=[]
    def reg(a,b,c,d,th):
        g=cv2.resize(cv2.cvtColor(img[c:d,a:b],cv2.COLOR_BGR2GRAY),None,fx=4,fy=4,interpolation=cv2.INTER_CUBIC);n,l,st,_=cv2.connectedComponentsWithStats((g<th).astype(np.uint8));return quad(l==1+st[1:,4].argmax())/4+[a,c]-.375
    for f,X in ((lambda:reg(x0+25,x1-15,y0+20,y1-15,80),WINDOW),(lambda:reg(x1-5,min(x1+85,639),y0,y0+60,70),DISPLAY)):
        try: obs.append((f(),X))
        except Exception as e: print('feature missed',e)
    c,_=cv2.findContours(door.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE);c=max(c,key=cv2.contourArea)[:,0].astype(float);c=c[np.linspace(0,len(c)-1,70).astype(int)]
    def res(v):
        A,t=oven_pose(v);to=lambda X:project(X@A.T+t);d=poly_dist(hull2(to(DOOR)),c);o=[.3*d/np.sqrt(1+(d/2)**2)]
        for q,X in obs: e=(to(X)-q).ravel();o.append(e/np.sqrt(1+(e/4)**2))
        return np.concatenate(o)
    r=min((least_squares(res,np.array(CAL['v0'])+[dx,0,0],x_scale=[.01,.01,.03]) for dx in (0,.03,-.03)),key=lambda r:r.cost)
    if r.cost>15: r=min([r]+[least_squares(res,np.array(CAL['v0'])+[dx,dy,dw],x_scale=[.01,.01,.03]) for dx in (-.08,.08) for dy in (-.12,0,.12) for dw in (-.25,.25)],key=lambda r:r.cost)      # oven far from its usual place
    return r.x,r.cost
# ---- physics
PAR=dict(mass_door=1.9,d_damp=.0282,d_fric=.045,ej_k=134.,ej_pre=.025,ej_travel=.025,btn_y0=-.002,btn_k=250.,btn_pre=2.,btn_damp=6.,btn_max=.032,rel=.0175,catch_k=60.,catch_pre=4.5,hand_k=5000.,hand_b=200.,torso_k=9000.,torso_b=230.,mu=.5,mu_table=.7,oven_mass=10.5,hook=.0035,latch_gap=-.002)
BTN=(.401,.049);HOOK_Z=.18
def fmt(a): return ' '.join('%.6g'%v for v in np.ravel(a))
def mat2quat(A): q=R.from_matrix(A).as_quat();return np.r_[q[3],q[:3]]
def build(v,par,visual=None):
    """MJCF of the whole scene. All bodies of the arms are hinged; the hinges are driven by the recording."""
    p=dict(PAR,**(par or {}));A,t=oven_pose(v);assets=[];bodies=[];names=[]
    def mesh(name,X): assets.append(f'<mesh name="{name}" vertex="{fmt(hull(X))}"/>')
    for s in (0,1):
        S=SIDE[s];H0=hand0(s);to0=lambda X:(X*MIR[s])@H0[:3,:3].T+H0[:3,3]
        by={}
        for n,c,l,X in rp.arm(): by.setdefault(l,[]).append((n,c,X))
        for n,c,X in rp.hand(): by.setdefault(6,[]).append((n,c,X))
        T=np.eye(4);T[:3,:3]=TILT.T@BASE[s];T[:3,3]=w2s(BPOS[s][None])[0]
        x=f'<body name="base_{S}" pos="{fmt(T[:3,3])}" quat="{fmt(mat2quat(T[:3,:3]))}">'
        # the torso gives way a little under load: horizontal spring-damper between the recorded base and the world
        x+=f'<inertial pos="0 0 0" mass="1.5" diaginertia=".01 .01 .01"/>'+''.join(f'<joint name="{S}_sway{a}" type="slide" axis="{fmt(T[:3,:3].T@np.eye(3)[a])}" stiffness="{p["torso_k"]}" damping="{p["torso_b"]}"/>' for a in (0,1))
        for i in range(7):
            x+=f'<body name="{S}{i}" gravcomp="1"><inertial pos="0 0 0" mass=".05" diaginertia=".001 .001 .001"/><joint name="{S}_j{i}" class="drv" axis="{fmt(FK[s][6*i:6*i+3])}" pos="{fmt(FK[s][6*i+3:6*i+6])}"/>'
            for n,c,X in by.get(i,[]):
                mesh(f'{S}_{n}',to0(X));x+=f'<geom name="{S}_{n}" class="{"robv" if n in SLIM else "rob"}" mesh="{S}_{n}" material="{c}"/>'
        # slimmer collision core of palm and knuckles (the few mm by which the torso gives way are not in the recording)
        mesh(f'{S}_core',to0(rp.box((-18,22),(-13,14),(0,112),4)*rp.mm));x+=f'<geom name="{S}_core" class="rob" mesh="{S}_core" rgba="0 0 0 0" group="4"/>'
        ax=H0[:3,:3]@np.array([0,1.,0])
        for sd in (-1,1):
            f=f'{S}_f{"p" if sd>0 else "n"}';F=rp.finger(sd);k=rp.pivot(sd)*rp.mm;K=lambda X:to0(X)
            for n,o in (('bar1',0),('bar2',1)):
                piv=k+np.array([sd*6,0,-3])*rp.mm*o;mesh(f'{f}_{n}',to0(F[n]*rp.mm+piv))
                x+=f'<body name="{f}_{n}"><inertial pos="0 0 0" mass=".01" diaginertia=".0001 .0001 .0001"/><joint name="{f}_{n}" class="drv" axis="{fmt(ax*sd)}" pos="{fmt(to0(piv[None])[0])}"/><geom name="{f}_{n}" class="robv" mesh="{f}_{n}" material="black"/>'
                if n=='bar1':
                    j=k+np.array([0,0,rp.L1])*rp.mm;mesh(f'{f}_tip',to0(F['tip']*rp.mm+j))
                    mesh(f'{f}_dist',to0(rp.cap([0,0,24],[0,0,rp.L1],4.5)*rp.mm+piv));x+=f'<geom name="{f}_dist" class="rob" mesh="{f}_dist" rgba="0 0 0 0" group="4"/>'
                    x+=f'<body name="{f}_tip"><inertial pos="0 0 0" mass=".01" diaginertia=".0001 .0001 .0001"/><joint name="{f}_tip" class="drv" axis="{fmt(ax*sd)}" pos="{fmt(to0(j[None])[0])}"/><geom name="{f}_tip" class="rob" mesh="{f}_tip" material="pad"/></body>'
                x+='</body>'
            mesh(f'{f}_knuckle',to0(F['knuckle']*rp.mm+k));x+=f'<geom name="{f}_knuckle" class="robv" mesh="{f}_knuckle" material="black"/>'
        bodies.append(x+'</body>'*8)
    mesh('door',DOOR-[HX,HY,0])
    q=lambda lo,hi:f'pos="{fmt((np.array(lo)+hi)/2)}" size="{fmt((np.array(hi)-lo)/2)}"'
    wt=.012;ox=WD+.003;hk=np.array([WD-.012,TH+.030,HOOK_Z])-[HX,HY,0];r=p['hook'];yb=hk[1]+HY+.003-.0055+p['latch_gap']
    # oven: free body on the table (its walls, the panel, four feet)
    # catch: a sprung ridge. The hook climbs the front slope when the door closes; the steep back slope pulls it in and holds it
    g1,g2,Lr=np.radians(42),np.radians(60),.011;up=-p['latch_gap']*np.tan(g2);C=np.array([0,0,.0005+up]);d1,d2=np.array([0,-np.cos(g1),-np.sin(g1)]),np.array([0,np.cos(g2),-np.sin(g2)])
    ridge=f'<geom name="crest" class="latch" type="capsule" size=".001" fromto="{fmt([-.008,0,C[2],.008,0,C[2]])}" mass=".01"/>'+''.join(f'<geom name="slope{i}" class="latch" type="box" size=".008 {Lr/2} .001" pos="{fmt(C+Lr/2*d)}" euler="{e:.5f} 0 0" mass=".005"/>' for i,(d,e) in enumerate(((d1,g1),(d2,-g2))))
    oven=f'''<body name="oven" pos="{fmt(t)}" quat="{fmt(mat2quat(A))}"><freejoint name="oven"/><inertial pos="{fmt([W*.58,D*.55,H*.45])}" mass="{p['oven_mass']}" diaginertia=".12 .22 .26"/>
<geom name="top" class="ov" type="box" {q([0,TH+.004,H-wt],[W,D,H])}/><geom name="bottom" class="ov" type="box" {q([0,TH+.004,ZB],[W,D,ZB+wt])}/><geom name="left" class="ov" type="box" {q([0,TH+.004,ZB+wt],[wt,D,H-wt])}/>
<geom name="back" class="ov" type="box" {q([wt,D-wt,ZB+wt],[W-wt,D,H-wt])}/><geom name="ctrl" class="ov" type="box" {q([ox+.02,TH+.03,ZB+wt],[W,D-wt,H-wt])}/>
<geom name="panel_t" class="ov" type="box" {q([ox,0,.108],[W,.012,H])}/><geom name="panel_b" class="ov" type="box" {q([ox,.030,ZB],[W,.036,.112])}/>
'''+''.join(f'<geom name="foot{i}" class="foot" type="box" {q([x-.012,y-.012,0],[x+.012,y+.012,ZB+.002])}/>' for i,(x,y) in enumerate([(.04,.04),(W-.04,.04),(.04,D-.04),(W-.04,D-.04)]))+f'''
<body name="door" pos="{fmt([HX,HY,0])}"><joint name="door" type="hinge" axis="0 0 -1" limited="true" range="-.004 {OPEN_STOP:.5f}" solreflimit=".04 1.6" damping="{p['d_damp']}" frictionloss="{p['d_fric']}"/>
 <geom name="door" type="mesh" mesh="door" class="obj" mass="{p['mass_door']}" material="door"/>
 <geom name="hook_neck" class="vis" type="capsule" size=".003" fromto="{fmt([hk[0],TH-HY,hk[2]+.004,hk[0],hk[1],hk[2]+.004])}" material="pad"/><geom name="hook" type="box" size=".006 .002 {r}" pos="{fmt(hk)}" class="vis" material="pad"/><geom name="nose" type="sphere" size=".003" pos="{fmt(hk+[0,.003,-r+.003])}" class="hook" material="pad"/>
 <geom name="hook2_neck" class="vis" type="capsule" size=".003" fromto="{fmt([hk[0],TH-HY,.099,hk[0],hk[1],.099])}" material="pad"/><geom name="hook2" type="sphere" size="{r}" pos="{fmt([hk[0],hk[1],.095])}" class="vis" material="pad"/></body>
<body name="button" pos="{fmt([BTN[0],p['btn_y0'],BTN[1]])}"><joint name="button" type="slide" armature=".15" solreflimit=".005 1" axis="0 1 0" limited="true" range="0 {p['btn_max']}" stiffness="{p['btn_k']}" springref="{-p['btn_pre']/p['btn_k']}" damping="{p['btn_damp']}"/>
 <geom name="button" class="obj" type="box" size=".028 .006 .013" pos="0 .006 0" mass=".03" material="button"/></body>
<body name="catch" pos="{fmt([WD-.012,yb,HOOK_Z])}"><joint name="catch" type="slide" armature=".05" solreflimit=".004 1" axis="0 0 1" limited="true" range="-.03 0" stiffness="{p['catch_k']}" springref="{p['catch_pre']/p['catch_k']}" damping=".6"/>
 {ridge}</body>
<body name="ejector" pos="{fmt([WD-.03,TH-p['ej_travel'],.2])}"><joint name="ejector" type="slide" solreflimit=".004 1" axis="0 -1 0" limited="true" range="{-p['ej_travel']} 0" stiffness="{p['ej_k']}" springref="{p['ej_pre']}" damping=".3" armature=".03"/>
 <geom name="ejector" class="ej" type="sphere" size=".004" pos="0 .004 0" mass=".01"/></body>
</body>'''
    vis=visual or {}
    xml=f'''<mujoco><compiler angle="radian" autolimits="false"/><option timestep=".001" integrator="implicitfast" cone="elliptic" impratio="5" iterations="30"/><size memory="40M"/>
<visual><global offwidth="1280" offheight="960"/>{vis.get('visual','')}</visual>
<default><joint armature="0"/><default class="drv"><joint type="hinge" armature="1000"/></default>
<default class="rob"><geom type="mesh" contype="1" conaffinity="0" solref="{-p['hand_k']} {-p['hand_b']}" friction="{p['mu']} .003 .0001" priority="1"/></default>
<default class="robv"><geom type="mesh" contype="0" conaffinity="0"/></default><default class="obj"><geom contype="0" conaffinity="1"/></default><default class="ov"><geom contype="0" conaffinity="1" material="body"/></default><default class="vis"><geom contype="0" conaffinity="0" mass="0"/></default>
<default class="foot"><geom contype="4" conaffinity="0" friction="{p['mu_table']} .005 .0001"/></default>
<default class="hook"><geom contype="8" conaffinity="0" mass=".02" friction=".05 .001 .0001" solref="-50000 -60"/></default><default class="latch"><geom contype="0" conaffinity="8" friction=".05 .001 .0001" solref="-50000 -60" group="4"/></default>
<default class="ej"><geom contype="16" conaffinity="0" friction=".05 .001 .0001" solref="-60000 -80" group="4"/></default></default>
<asset>{''.join(assets)}{vis.get('assets','')}<material name="black" rgba=".05 .055 .055 1" specular=".25" shininess=".3"/><material name="pad" rgba=".035 .035 .035 1" specular=".1"/><material name="silver" rgba=".60 .62 .64 1" specular=".6" shininess=".5"/><material name="silver2" rgba=".70 .72 .74 1" specular=".6"/><material name="brown" rgba=".15 .07 .055 1" specular=".5" shininess=".6"/><material name="gold" rgba=".56 .46 .30 1" specular=".5"/>{vis.get('materials','<material name="door" rgba=".8 .75 .7 1"/><material name="body" rgba=".7 .7 .65 1"/><material name="button" rgba=".78 .73 .69 1"/>')}</asset>
<worldbody>{vis.get('world','')}<geom name="table" type="box" size="1.2 1.2 .01" pos=".4 0 -.01" contype="0" conaffinity="5" friction="{p['mu_table']} .005 .0001" {vis.get('table','')}/>{''.join(bodies)}{oven}</worldbody>
<contact><exclude body1="oven" body2="door"/></contact>
<tendon><fixed name="release" limited="true" range="-1 0" solreflimit=".006 1"><joint joint="catch" coef="1"/><joint joint="button" coef="{(.005+up)/p['rel']}"/></fixed></tendon></mujoco>'''
    return xml.replace('<geom name="door" type="mesh" mesh="door" class="obj"','<geom name="door" type="mesh" mesh="door" class="obj" contype="0" conaffinity="17"')
def sway(rob):
    """image shift (px) of the static world: the torso that carries the camera leans a little when the arms reach forward"""
    o=[]
    for s in (0,1): q=np.asarray(rob['joints_'+SIDE[s]],float);x=np.array([(links(s,a)[6]@hand0(s))[0,3] for a in q]);o.append(x-x[0])
    return np.stack(o,1)@np.array(CAL['sway'])
class Drive:
    """joint angles and speeds of all robot hinges as smooth functions of time (from robot.npz only)"""
    def __init__(s,rob,m):
        t=np.asarray(rob['t'],float);t=t-t[0];s.t=t;cols,adr,dof=[],[],[];J=lambda n:m.joint(n)
        for S in SIDE:
            q=np.unwrap(np.asarray(rob['joints_'+S],float),axis=0);g=np.clip(np.asarray(rob['gripper_'+S],float)/1000,0,1);a,b=rp.fpose(g)
            for i in range(7): cols.append(q[:,i]);adr.append(J(f'{S}_j{i}').qposadr[0]);dof.append(J(f'{S}_j{i}').dofadr[0])
            for f in 'pn':
                for n,c in (('bar1',a),('bar2',a),('tip',b-a)): cols.append(c);jj=J(f'{S}_f{f}_{n}');adr.append(jj.qposadr[0]);dof.append(jj.dofadr[0])
        s.f=PchipInterpolator(t,np.stack(cols,1),axis=0);s.df=s.f.derivative();s.q,s.v=np.array(adr),np.array(dof)
    def table(s,T): T=np.clip(T,0,s.t[-1]);return s.f(T),s.df(T)
def simulate(rob,v,par=None,log=False,model=None):
    """one run; returns per-frame state (qpos at the frame times)"""
    m=model or mujoco.MjModel.from_xml_string(build(v,par));d=mujoco.MjData(m);dr=Drive(rob,m);dt=m.opt.timestep;t=dr.t;n=len(t)
    settle=300;steps=int(round(t[-1]/dt))+1;Tt=np.arange(steps)*dt+LAG;Q,V=dr.table(Tt);d.qpos[dr.q]=Q[0];je=m.joint('ejector');d.qpos[je.qposadr[0]]=je.range[0];mujoco.mj_forward(m,d)  # door shut: ejector compressed
    for _ in range(settle): d.qpos[dr.q]=Q[0];d.qvel[dr.v]=0;mujoco.mj_step(m,d)
    fr=np.minimum(np.round(t/dt).astype(int),steps-1);out=np.zeros((n,m.nq));k=0;L=[]
    jd,jb,jc=[m.joint(a).qposadr[0] for a in ('door','button','catch')]
    for i in range(steps):
        d.qpos[dr.q]=Q[i];d.qvel[dr.v]=V[i]
        while k<n and fr[k]==i: out[k]=d.qpos;k+=1
        if log and i%20==0: L.append((i*dt,np.degrees(d.qpos[jd]),d.qpos[jb]*1000,d.qpos[jc]*1000,d.ncon))
        mujoco.mj_step(m,d)
    out[k:]=d.qpos;return (m,out,np.array(L)) if log else (m,out)
