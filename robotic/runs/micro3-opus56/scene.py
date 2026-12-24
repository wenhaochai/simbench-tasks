"""Scene model: geometry (metres), MuJoCo model, latch/spring laws of the microwave, first-frame fit."""
import os,json,numpy as np,cv2,mujoco
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Ro
P=json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'params.json')))
CAM=np.array(P['cam']);DO=P['door'];Wd,Hd,Td,HD,HS,Wt=[DO[k] for k in('Wd','Hd','t','hd','hs','Wt')]
BASE=np.array([[0,-1,0],[0,0,-1],[1,0,0.]]);ARMS=('left','right')
SW={'left':np.array([[0,1,0],[0,0,1],[1,0,0.]]),'right':np.array([[0,-1,0],[0,0,-1],[1,0,0.]])}
def cam_Rt(c=CAM): return Ro.from_rotvec(c[3:6]).as_matrix()@BASE,np.array(c[6:9])
def project(X,c=CAM):
    R,p=cam_Rt(c);Y=(X-p)@R.T;return np.stack([c[0]*Y[...,0]/Y[...,2]+c[1],c[0]*Y[...,1]/Y[...,2]+c[2]],-1),Y[...,2]
def frame(pose):
    """microwave frame: origin = closed door's front-left-bottom corner; axes: right, outward (to the robot), up"""
    x,y,yaw,dz=pose;a=[np.sin(yaw),-np.cos(yaw),0];n=[-np.cos(yaw),-np.sin(yaw),0]
    return np.array([x,y,P['z']+dz]),Ro.from_euler('yx',P['tilt']).as_matrix()@np.stack([a,n,[0,0,1]],1)
def door_pts(bevel=True):
    """door corners in the MuJoCo frame of the door body (right, inward, up; origin on the hinge); bevel: with chamfered front edges"""
    c=DO.get('bev',0.) if bevel else 0.
    if c==0:X=[[u,v,z] for u in(0,Wd) for v in(0,Td) for z in(0,Hd)]
    else:X=[[u,v,z] for u in(0,Wd) for v in(c,Td) for z in(0,Hd)]+[[u,0,z] for u in(c,Wd-c) for z in(c*.5,Hd-c)]
    return np.array(X)-[HS,HD,0]
def door_outline():
    """the door as convex slices between stations along its width; its front is hollow (recessed window), so the lower front edge steps back"""
    a,b,ia,ib,rc=DO.get('hollow',[.1,.25,0,0,0]);st=[(0,0,rc),(a,ia,0),(b,ib,0),(Wd,0,rc)];o=[]
    for (u0,i0,r0),(u1,i1,r1) in zip(st[:-1],st[1:]):
        o.append(np.array([q for u,i,r in((u0,i0,r0),(u1,i1,r1)) for q in((u,r,Hd-r),(u,r,Hd),(u,Td,Hd),(u,Td,0),(u,i+r,0),(u,0,Hd*.5))]+[(u0+(r0),0,Hd-r0),(u1-r1,0,Hd-r1)])-[HS,HD,0])
    return o
def closed_corners(pose):
    O,F=frame(pose);return O+(np.vstack(door_outline())+[HS,HD,0])*[1,-1,1]@F.T
def fit_start(mask):
    """place the microwave on the table so that its closed door covers the given first-frame door mask"""
    cs,_=cv2.findContours(mask.astype(np.uint8),0,cv2.CHAIN_APPROX_NONE);c=cv2.convexHull(max(cs,key=len))[:,0].astype(float)
    d=np.roll(c,-1,0)-c;L=np.hypot(*d.T);T=np.r_[0,np.cumsum(L)];t=np.linspace(0,T[-1],160,endpoint=False);j=np.searchsorted(T,t,'right')-1
    pts=c[j]+d[j]*((t-T[j])/np.maximum(L[j],1e-9))[:,None];p0=np.r_[P['pose0'],0]
    def f(x):
        q=project(closed_corners(x))[0];A=q[cv2.convexHull(q.astype(np.float32),returnPoints=False)[:,0]];D=np.roll(A,-1,0)-A
        s=np.clip(((pts[:,None]-A)*D).sum(2)/((D**2).sum(1)+1e-9),0,1);r=pts[:,None]-(A+s[...,None]*D);e=np.sqrt((r**2).sum(2)+1e-12);k=e.argmin(1)
        return np.r_[e[np.arange(len(pts)),k]*np.sign(D[k,0]*(pts-A[k])[:,1]-D[k,1]*(pts-A[k])[:,0]),(x-p0)/np.array([.03,.03,.003,.00002])]
    return least_squares(f,p0,loss='soft_l1',x_scale=[.01,.01,.01,.001]).x
# ---- robot parts. Each: (name, body, kind, material, data). Coordinates in the link frames of the recorded arm (fingers point to -x),
# written for the left arm; the right arm is the mirror image in y.
ZC=P.get('zc',.0145);YH=P.get('yh',.004)
G=dict(cyl_y=.006,cyl_z=.002,cyl_r=.031,tip=[-.262,0,0]);G.update(P.get('hand',{}))
def hull_pts(sections):
    """sections: list of (x, y0, y1, z0, z1, bevel)"""
    o=[]
    for x,y0,y1,z0,z1,b in sections:
        for y,z in((y0,z0+b),(y0,z1-b),(y1,z0+b),(y1,z1-b),(y0+b,z0),(y0+b,z1),(y1-b,z0),(y1-b,z1)):o.append((x,y,z))
    return np.array(o)
def cyl(a,b,ra,rb=None,n=40):
    a,b=np.array(a,float),np.array(b,float);rb=ra if rb is None else rb;d=(b-a)/np.linalg.norm(b-a);u=np.cross(d,[.3,.5,.8]);u/=np.linalg.norm(u);v=np.cross(d,u);t=np.arange(n)*2*np.pi/n
    c=np.cos(t)[:,None]*u+np.sin(t)[:,None]*v;return np.vstack([a+ra*c,b+rb*c])
KN=np.array([-.203,0,.040]);LK=.045  # knuckle, finger link length, link angle open/closed, tip tilt when open
TIP=dict(L=.0275,y0=-.0095,y1=.0105,z=.0055);TIP.update(P.get('tip',{}))
GRP={a:dict(hand=[0,0,0,0,0,1,1],cam=[0,0,0,0,0,1,1],barrel=[0,0,0,0,0,1,1]) for a in('left','right')}
for a_ in P.get('grp',{}):GRP[a_].update(P['grp'][a_])
OPEN=dict(pho=12.,phc=-50.,tilt=25.);OPEN.update(P.get('open',{}))
CAMP=('foot','plate','arm','ears','camera','tongue');BARP=('cone','flange','barrel','groove','rim','led','plug')
def adjust(L,arm):
    """fitted corrections of the hand-measured part groups: shift (mm), rotation about y and z (deg), length and width scale"""
    o=[]
    for n,b,k,m,V in L:
        g='cam' if n in CAMP else 'barrel' if n in BARP else 'hand' if (b==6 or isinstance(b,str)) else None
        if g and isinstance(b,int):
            q=GRP[arm][g];c=np.array(dict(cam=[-.075,.044,ZC],barrel=[-.05,.002,-.002],hand=[-.13,YH,ZC])[g])
            V=(((V-c)*np.array([q[5],q[6],q[6]]))@Ro.from_euler('yz',q[3:5],degrees=True).as_matrix().T)+c+np.array(q[:3])*1e-3
        elif g:V=V*np.array([1,GRP[arm]['hand'][6],GRP[arm]['hand'][6]])
        o.append((n,b,k,m,V))
    return o
def hand_tf(v,arm):
    """the finger hinges move with the palm"""
    q=GRP[arm]['hand'];c=np.array([-.13,YH,ZC]);R=Ro.from_euler('yz',q[3:5],degrees=True).as_matrix();return R@((np.array(v)-c)*np.array([q[5],q[6],q[6]]))+c+np.array(q[:3])*1e-3,R
def robot_parts(arm):
    yh,zc=YH,ZC;c0=np.array([-.040,.001,-.003]);c1=np.array([-.132,G['cyl_y'],G['cyl_z']]);ax=(c1-c0)/np.linalg.norm(c1-c0);cy=lambda x:c0+ax*((x-c0[0])/ax[0]);r=G['cyl_r']
    L=[]
    add=lambda *a:L.append(a)
    # visual only: body 2 / 4 sit half-way along the upper arm / forearm, body 3 is the elbow, body 5 the wrist
    add('upperarm',2,'cyl','brown',cyl([.146,0,0],[-.146,0,0],.050,.046))
    add('elbow',3,'cyl','brown',cyl([0,0,-.052],[0,0,.052],.047))
    add('elbowcapA',3,'cyl','gold',cyl([0,0,.052],[0,0,.055],.046,.044));add('elbowcapB',3,'cyl','gold',cyl([0,0,-.052],[0,0,-.055],.046,.044))
    add('forearm',4,'cyl','brown',cyl([.150,0,0],[-.085,0,0],.044,.041));add('forearm2',4,'cyl','brown',cyl([-.085,0,0],[-.150,0,0],.041,.031))
    add('wrist',5,'cyl','brown',cyl([-.009,-.050,0],[-.009,.044,0],.0290));add('capA',5,'cyl','gold',cyl([-.009,.044,0],[-.009,.0465,0],.0285,.0275));add('capB',5,'cyl','gold',cyl([-.009,-.050,0],[-.009,-.0525,0],.0285,.0275))
    add('cone',6,'cyl','brown',cyl(cy(-.005),cy(-.048),.026,.0325))
    add('flange',6,'cyl','silver',cyl(cy(-.048),cy(-.058),.0285));add('barrel',6,'cyl','silver',cyl(cy(-.058),cy(-.119),r))
    add('groove',6,'cyl','dark',cyl(cy(-.119),cy(-.120),r-.0008));add('rim',6,'cyl','silver',cyl(cy(-.120),cy(-.132),r,r-.001))
    e=cy(-.100);w=np.array([0,-.72,-.69]);add('led',6,'cyl','led',cyl(e+w*(r-.004),e+w*(r+.0015),.0065,n=20))
    e=cy(-.085);add('plug',6,'cyl','silver',cyl(e+w*r,e+w*(r+.018),.006,n=20))
    # camera bracket + camera housing
    z0,z1=zc-.0165,zc+.0155
    sl=lambda a,b,w0,w1,t:np.array([[p[0]+s*n[0]*t,p[1]+s*n[1]*t,z] for n in [np.array([-(b[1]-a[1]),b[0]-a[0]])/np.hypot(b[0]-a[0],b[1]-a[1])] for p in(a,b) for s in(0,1) for z in(w0,w1)])
    add('foot',6,'hull','silver',hull_pts([(-.058,.026,.044,z0,z1,.002),(-.085,.026,.050,z0,z1,.002)]))
    add('plate',6,'hull','bright',sl((-.070,.0435),(-.0975,.0595),z0,z1,-.012))
    add('arm',6,'hull','silver',sl((-.0960,.0590),(-.1125,.1000),z0+.001,z1-.001,-.014))
    add('ears',6,'hull','silver',sl((-.1105,.0960),(-.1150,.1060),z0-.002,z1+.002,-.012))
    d=np.array([-.24,.97])/np.hypot(.24,.97);nn=np.array([-.97,-.24]);box=[]
    for u0,u1,k0,k1,zz in((0,.041,.004,.026,0),(.004,.037,0,.030,0),(.004,.037,.004,.026,.004)):
        for u in(u0,u1):
            for k in(k0,k1):
                q=np.array([-.1125,.1025])+d*u+nn*k
                for s in(-1,1):box.append((q[0],q[1],zc-.001+s*(.0185+zz)))
    add('camera',6,'hull','bright',np.array(box));q=np.array([-.1125,.1025]);add('tongue',6,'hull','bright',sl(tuple(q),tuple(q+d*.034),zc-.007,zc+.009,.003))
    # gripper: neck + palm
    add('neck',6,'hull','black',hull_pts([(-.130,yh-.016,yh+.017,zc-.030,zc+.014,.004),(-.172,yh-.016,yh+.017,zc-.024,zc+.020,.004)]))
    add('palm',6,'hull','black',hull_pts([(-.168,yh-.016,yh+.017,zc-.024,zc+.022,.004),(-.192,yh-.014,yh+.016,zc-.044,zc+.044,.003),(-.212,yh-.013,yh+.015,zc-.044,zc+.044,.003),(-.223,yh-.012,yh+.014,zc-.022,zc+.022,.003)]))
    for s,n in((1,'P'),(-1,'N')):
        z=lambda q:zc+s*q
        add('knuckle'+n,6,'cyl','black',cyl([-.198,yh-.015,z(.039)],[-.198,yh+.017,z(.039)],.0085,n=24))
        for k,(xx,zz) in enumerate(((-.203,.042),(-.206,.031))): add(f'screw{n}{k}',6,'cyl','screw',cyl([xx,yh+.014,z(zz)],[xx,yh+.0185,z(zz)],.0021,n=12))
        # finger link (body 'link'), tip (body 'tip'), in frames at the hinge axes
        add('link'+n,'link'+n,'hull','black',np.array([[x,y+yh,s*zz] for y in(-.010,.012) for x,zz in((.004,-.005),(.004,.005),(-LK-.004,-.005),(-LK-.004,.005))]))
        for k in(0,1):add(f'lscrew{n}{k}','link'+n,'cyl','screw',cyl([-LK+.012*k,yh+.011,0],[-LK+.012*k,yh+.0142,0],.0021,n=12))
        l,y0,y1,w=TIP['L'],TIP['y0'],TIP['y1'],TIP['z'];ym=(y0+y1)/2;yq=(y1-y0)/4
        add('tip'+n,'tip'+n,'hull','black',np.array([[.004,y+yh,s*zz] for y in(y0,y1) for zz in(-w,w)]+[[-l*.62,y+yh,s*zz] for y in(y0,y1) for zz in(-w,w)]+[[-l,y+yh,s*zz] for y in(ym-yq,ym+yq) for zz in(-w,w)]))
    return adjust(L,arm)
def f3(v):return ' '.join('%.7g'%q for q in np.ravel(v))
def quat(R):q=Ro.from_matrix(R).as_quat();return f3([q[3],*q[:3]])
MECH=dict(pad_k=270.,pad_b=35.,m_door=1.1,fric=.0514,damp=.0148,stop=66.6,k_open=1.72,th_open=5.53,d_rel=.0110,k_btn=350.,th_latch=1.2,tau_latch=.25,btn_u=.400,btn_z=.031,btn_y=0.);MECH.update(P.get('mech',{}))
def build(pose):
    O,F=frame(pose);parts={a:robot_parts(a) for a in ARMS};meshes={};X=[];S=[]
    up=F[:,2];X.append(f'<mujoco><compiler angle="radian" autolimits="true" inertiafromgeom="false"/><option timestep="0.001" gravity="{f3(-9.81*up)}" integrator="implicitfast" cone="elliptic"/><size njmax="400" nconmax="100"/>')
    X.append('<default><geom friction="0.35 0.005 0.0001" solref="0.004 1" solimp="0.95 0.99 0.0005"/></default><asset>')
    def body_geoms(arm,bid):
        o=''
        for n,b,k,m,V in parts[arm]:
            if b!=bid:continue
            V=V*np.array([1,1 if arm=='left' else -1,1]);meshes[arm+'_'+n]=(arm+'_'+str(bid),k,m,V)
            if n[:4] in('uppe','fore','elbo','scre','lscr','led','groo','capA','capB'):continue
            X.append(f'<mesh name="{arm}_{n}" vertex="{f3(V)}"/>');o+=f'<geom name="{arm}_{n}" type="mesh" mesh="{arm}_{n}" contype="1" conaffinity="2" mass="0"'+(f' priority="1" solref="{-MECH["pad_k"] if arm=="left" else -3000} {-MECH["pad_b"] if arm=="left" else -110}" solimp="0.9 0.9 0.001"' if n[:3]=='tip' else '')+'/>'
        return o
    I='<inertial pos="0 0 0" mass="0.01" diaginertia="1e-5 1e-5 1e-5"/>'
    for a in ARMS:
        K=P['kin'][a];l=np.array(K['l']);B=Ro.from_rotvec(P['dr'][a]).as_matrix()@SW[a];off=np.array([0,P['h'] if a=='left' else -P['h'],0])
        s=f'<body name="{a}_base" pos="{f3(off+B@l[0])}" quat="{quat(B)}">'
        for i in range(7):
            s+=f'<body name="{a}_{i}" pos="{f3([0,0,0] if i==0 else l[i])}">{I}<joint name="{a}_j{i}" axis="{f3(K["w"][i])}" armature="1e5"/>'+body_geoms(a,i)
        ym=1 if a=='left' else -1
        for sg,n in((1,'P'),(-1,'N')):
            v,RH=hand_tf([KN[0],YH,ZC+sg*KN[2]],a);v=v-RH@[0,YH,0];mir=np.array([1,ym,1]);RH=mir[:,None]*RH*mir
            s+=f'<body name="{a}_link{n}" pos="{f3(v*mir)}" quat="{quat(RH)}">{I}<joint name="{a}_f{n}" axis="0 1 0" armature="1e5"/>'+body_geoms(a,'link'+n)
            s+=f'<body name="{a}_tip{n}" pos="{f3([-LK,0,0])}">{I}<joint name="{a}_t{n}" axis="0 1 0" armature="1e5"/>'+body_geoms(a,'tip'+n)+'</body></body>'
        S.append(s+'</body>'*8)
    M=MECH;m=M['m_door'];t=Td;ix,iy,iz=m*(Hd**2+t**2)/12,m*(Wd**2+Hd**2)/12,m*(Wd**2+t**2)/12
    H=np.array([HS,HD,0]);c='contype="2" conaffinity="1"'
    bx=lambda n,u0,u1,v0,v1,z0,z1,o=(0,0,0):f'<geom name="{n}" type="box" {c} pos="{f3(np.array([(u0+u1)/2,-(v0+v1)/2,(z0+z1)/2])-o)}" size="{f3([(u1-u0)/2,(v1-v0)/2,(z1-z0)/2])}"/>'
    bu,bz=M['btn_u'],M['btn_z'];hw,hh=.030,.020
    s=f'<body name="oven" pos="{f3(O)}" quat="{quat(F*np.array([1,-1,1]))}">'+bx('shell',0,Wt,-.33,-.075,0,Hd)
    s+=bx('panel',Wd+.002,Wt,-.075,0,bz+hh+.012,Hd)+bx('panelL',Wd+.002,bu-hw-.004,-.075,0,0,bz+hh+.012)
    s+=f'<body name="button" pos="{f3([bu,0,bz])}"><inertial pos="0 0 0" mass="0.02" diaginertia="1e-5 1e-5 1e-5"/><joint name="button" type="slide" axis="0 1 0" range="0 0.03" stiffness="{M["k_btn"]}" springref="-0.002" damping="2.0"/><geom name="button" type="box" {c} pos="0 {f3([.004-M["btn_y"]])} 0" size="{hw} 0.004 {hh}"/></body>'
    s+=f'<body name="door" pos="{f3(H)}"><inertial pos="{f3(np.array([Wd/2,t/2,Hd/2])-H)}" mass="{m}" diaginertia="{f3([ix,iy,iz])}"/><joint name="door" axis="0 0 -1" range="0 {np.radians(M["stop"])}" solreflimit="0.02 1" frictionloss="{M["fric"]}" damping="{M["damp"]}"/>'+bx('door',0,Wd,-t,0,0,Hd,H)+'</body></body>'
    # body frame of the oven in MuJoCo: right, inward, up (right-handed)
    X.append('</asset><worldbody>'+''.join(S)+s+'</worldbody></mujoco>')
    return mujoco.MjModel.from_xml_string(''.join(X)),meshes
class Latch:
    """Inner forces of the microwave: opener spring (pushes the shut door the first few degrees) and a sprung hook.
    The hook holds while it is caught; pressing the button deeper than d_rel lifts it; it catches again when the door is pushed home."""
    def __init__(s):s.caught=True
    def torque(s,th,om,press):
        M=MECH;d=np.degrees(th)
        if press>M['d_rel']:s.caught=False
        elif not s.caught and d<M['th_latch'] and press<.5*M['d_rel']:s.caught=True
        tau=M['k_open']*max(0.,1-d/M['th_open'])
        if s.caught:tau-=M['k_open']+60*max(th,0)+.5*om  # hook pulls against the spring
        elif press<.5*M['d_rel'] and d<2*M['th_latch']:tau+=M['tau_latch']  # riding over the hook's ramp
        return tau
def qmap(m,rob):
    adr=lambda j:m.jnt_qposadr[mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_JOINT,j)]
    cols=[];Q=[];PHO,PHC,TILT=[np.radians(OPEN[q]) for q in('pho','phc','tilt')]
    for a in ARMS:
        J=rob['joints_'+a]
        for i in range(7):cols.append(adr(f'{a}_j{i}'));Q.append(J[:,i])
        ph=PHC+(PHO-PHC)*np.clip(rob['gripper_'+a]/1001.,0,1);ti=TILT*(ph-PHC)/(PHO-PHC)
        for sg,k in((1,'P'),(-1,'N')):cols+=[adr(f'{a}_f{k}'),adr(f'{a}_t{k}')];Q+=[sg*ph,-sg*(ph+ti)]
    return np.array(cols),np.array(Q).T,adr('door'),adr('button')
def simulate(m,rob,log=None):
    """robot.npz only sets joint positions of the robot; the door and the button move by contact and the forces above."""
    d=mujoco.MjData(m);t=rob['t'];n=len(t);dt=m.opt.timestep
    cols,Q,aD,aB=qmap(m,rob);L=Latch();out=[]
    for f in range(n):
        k=0 if f==0 else max(1,int(round((t[f]-t[f-1])/dt)));q0=Q[max(f-1,0)];v=(Q[f]-q0)/max(k*dt,1e-9)
        for i in range(k):
            d.qpos[cols]=q0+v*(i*dt);d.qvel[cols]=v
            d.qfrc_applied[aD]=L.torque(d.qpos[aD],d.qvel[aD],d.qpos[aB]);mujoco.mj_step(m,d)
        d.qpos[cols]=Q[f];mujoco.mj_forward(m,d)
        out.append(dict(xpos=d.xpos.copy(),xmat=d.xmat.reshape(-1,3,3).copy(),door=float(d.qpos[aD]),button=float(d.qpos[aB]),caught=L.caught,ncon=d.ncon,pairs=sorted({(m.geom(c.geom1).name,m.geom(c.geom2).name) for c in d.contact[:d.ncon]})))
    return out
