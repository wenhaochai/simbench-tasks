"""Geometry, start state from the first frame, and the MuJoCo physics."""
import json,os
import numpy as np,cv2,mujoco
from scipy.interpolate import CubicSpline,PchipInterpolator
from scipy.ndimage import map_coordinates
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation as R, RotationSpline
HERE=os.path.dirname(os.path.abspath(__file__))
P=json.load(open(os.path.join(HERE,'params.json')))
CAM=(P['f'],R.from_rotvec(P['rv']),np.array(P['C']))
ZT,RB,RR,RING,L=P['zt'],P['rb'],P['rr'],P['ring_R'],P['L']
RH=.014; HL=.078                      # handle radius, handle length
RV,OV=.0115,.0045                     # oval section of the handle: two parallel capsules
NECK=[(-.077,.0450),(-.085,.0315),(-.097,.0165),(-.116,.0078),(-L,.0040)]
# ---------------------------------------------------------------- camera
def project(X,cam=CAM):
    f,r,C=cam; q=r.apply(np.reshape(X,(-1,3))-C); return np.stack([320+f*q[:,0]/q[:,2],240+f*q[:,1]/q[:,2]],1),q[:,2]
def ray(u,v,z,cam=CAM):
    f,r,C=cam; d=r.inv().apply([(u-320)/f,(v-240)/f,1.]); return C+d*(z-C[2])/d[2]
# ---------------------------------------------------------------- start state from the first frame
def blue(img):
    h=cv2.cvtColor(cv2.GaussianBlur(img,(0,0),1.2),cv2.COLOR_BGR2HSV).astype(float); ok=(h[...,0]>92)&(h[...,0]<120)
    return np.where(ok,np.clip(h[...,1],30,95),30.)
def samp(S,uv):
    v=map_coordinates(S,[uv[:,1],uv[:,0]],order=1,mode='constant',cval=np.nan); return v
def find_ball(mask):
    ys,xs=np.where(mask>0); u,v=xs.mean(),ys.mean()
    def err(p):
        c=np.array([p[0],p[1],ZT+RB]); uv,z=project(c); return (uv[0]-[u,v])
    x=ray(u,v,ZT+RB)[:2]; return np.array([x[0],x[1],ZT+RB])
def find_racket(img):
    """pose (x,y,yaw) of the racket lying flat: the blue ring and neck must cover the blue pixels"""
    S=blue(img); th=np.linspace(0,2*np.pi,90,endpoint=False)
    def pts(x,y,yaw,r,z): return np.c_[x+r*np.cos(th+yaw),y+r*np.sin(th+yaw),0*th+z]
    neck=np.array([[a,s*b] for s in (1,-1) for a,b in NECK]); 
    nk=np.concatenate([np.stack([np.interp(np.linspace(0,4,12),range(5),neck[5*i:5*i+5,k]) for k in (0,1)],1) for i in (0,1)]); hd=np.c_[np.linspace(-L-.01,-L-.05,10),np.zeros(10)]
    def place(q,x,y,yaw,z): c,s=np.cos(yaw),np.sin(yaw); return np.c_[x+c*q[:,0]-s*q[:,1],y+s*q[:,0]+c*q[:,1],0*q[:,0]+z]
    def ringcost(p,g=1.):
        z=ZT+RR; m=lambda r:np.nan_to_num(samp(S,project(pts(p[0],p[1],0,r,z))[0]),nan=30.).mean()
        return -(1.0*m(RING)+.5*m(RING+.004)+.5*m(RING-.004)-1.0*m(RING-.018*g)-.7*m(RING+.017*g))
    def neckcost(yaw,x,y):
        a=samp(S,project(place(nk,x,y,yaw,ZT+.012))[0]); b=samp(S,project(place(hd,x,y,yaw,ZT+.013))[0]); v=np.r_[a,b]
        gap=samp(S,project(place(np.array([[-.099,0],[-.101,.002],[-.101,-.002],[-.10,.034],[-.10,-.034],[-.115,.025],[-.115,-.025],[-.13,.022],[-.13,-.022]]),x,y,yaw,ZT+.012))[0])
        return -(np.nanmean(np.r_[v,30]))+.7*np.nanmean(np.r_[gap,30])+12*((yaw+1.48)/.35)**2
    best=min(((ringcost((x,y)),x,y) for x in np.arange(.47,.68,.008) for y in np.arange(.06,.26,.008)))
    o=minimize(ringcost,best[1:],method='Nelder-Mead',options=dict(initial_simplex=np.array(best[1:])+np.array([[0,0],[.005,0],[0,.005]]),xatol=1e-4,fatol=1e-3)); x,y=o.x
    ys=np.deg2rad(np.arange(-150,-30,1.)); c=[neckcost(a,x,y) for a in ys]; yaw=ys[int(np.argmin(c))]-np.deg2rad(3.5)  # constant bias of this detector on the example videos
    return np.array([x,y,yaw])
# ---------------------------------------------------------------- hand model (XHand-like: 12 joints), frame (p palm normal, t thumb side, f fingers)
FB=[(.0265,.1077),(.004,.1082),(-.016,.1052),(-.036,.1022)]
RF=.009
def hand_def(side):
    z=np.array(P[side]); Rm=R.from_rotvec(z[3:6]).as_matrix(); S=np.diag([1,-1,1.]) if side=='left' else np.eye(3); M=S@Rm; off=S@z[:3]; s=np.linalg.det(S)
    pt=lambda c:M@np.array(c,float)+off; ax=lambda a:s*(M@np.array(a,float))
    return z,M,pt,ax
def joints(side,fing):
    """recorded 12 finger angles -> the 11 joints used here (index side-swing is left out)"""
    q=np.array(fing)[...,[0,1,2,4,5,6,7,8,9,10,11]].copy(); q[...,1]+=P[side][8]; return q
def hand_links(side,p=None):
    p=p or DEF; rt,rf=(p['rt'],p['rf']) if side=='right' else (.0105,RF)
    """links: name,parent,anchor,axis,list of capsules (a,b,r); all at zero angles in the wrist frame"""
    z,M,pt,ax=hand_def(side); Lt,Lf,ro,pb=z[6:]; B=np.array([pb,.0228,.0305]); J1=B+[0,.0286,0]; J2=J1+[0,.0553,0]; T=J2+[0,Lt,0]
    o=[('tb',None,pt(B),ax([0,0,-1]),[(pt(B),pt(J1),.010)]),('t1','tb',pt(J1),ax([1,0,0]),[(pt(J1),pt(J2),rt)]),('t2','t1',pt(J2),ax([1,0,0]),[(pt(J2),pt(T-[0,.009,0]),rt-.001)])]
    for i,(t,f) in enumerate(FB):
        A=np.array([0,t,f]); A2=A+[0,0,.0558]; A3=A2+[0,0,Lf-RF]
        o+=[(f'f{i}a',None,pt(A),ax([0,1,0]),[(pt(A),pt(A2),rf)]),(f'f{i}b',f'f{i}a',pt(A2),ax([0,1,0]),[(pt(A2),pt(A3),rf-.0005)])]
    return o
PALM=dict(h=(.013,.040,.047))
def palm_geoms(side,p):
    """palm box (tilted by the mount) and two soft pads (thumb base, finger base): boxes/capsules in the wrist frame"""
    z,M,pt,ax=hand_def(side); Q=R.from_euler('yx',[p['ptilt'],p['proll']]).as_matrix() if side=='left' else np.eye(3)
    c=np.array([p['ps'] if side=='left' else .009,-.004,.055]); n=Q[:,0]; cen=c-n*PALM['h'][0]; box=(pt(cen),M@Q)
    caps=[]
    if side=='left' and p['rh']>0:
        a=p['phi']; u=Q@np.array([0,np.cos(a),np.sin(a)]); w=Q@np.array([0,-np.sin(a),np.cos(a)]); g0=c+Q@np.array([0,0,p['gf']-.055]); r=.012
        for s_ in (1,-1): m=g0+s_*w*(p['gap']+r)+n*(p['rh']-r); caps.append((pt(m-u*.022),pt(m+u*.022),r))
    return box,caps
def quat(M): q=R.from_matrix(M).as_quat(); return q[[3,0,1,2]]
st=lambda v:' '.join(f'{x:.6g}' for x in np.ravel(v))
DEF=dict(ss=.02,sz=-.001,noslip=0,impr=10,closem=0.,thumb=0.,tb=0.,rt=.0105,rf=.009,hands=('left','right'),nf=10**9,ptilt=0.,proll=0.,ps=.009,rh=0.,phi=.78,gf=.07,gap=.013,kp=3.,kv=.06,flim=.6,close=.12,mu_h=1.2,mu_b=1.2,mball=.02,mrack=.09,mu_br=.6,roll=.0004,mu_t=.6,ball_damp=0.,dt=.0,h=.002,sr=.01,sh=.008)
side_par=lambda p,s,n:p.get(n+'_'+s[0],p[n])
DEF.update(P.get('sim',{}))   # fitted values
def build(p,ball0,rack0):
    X=[f'''<mujoco><compiler angle="radian" autolimits="true"/><option timestep="{p['h']}" cone="elliptic" impratio="{p['impr']}" integrator="implicitfast" iterations="60" noslip_iterations="{p['noslip']}"/>
<default><geom solref="{p['sr']} 1" solimp=".9 .98 .001"/></default><worldbody>
<geom name="table" type="box" pos=".65 0 {ZT-.05}" size=".6 .8 .05" friction="{p['mu_t']} .005 .0005" condim="4" contype="1" conaffinity="6"/>''']
    X.append(f'<body name="ball" pos="{st(ball0)}"><freejoint/><geom name="ball" type="sphere" size="{RB}" mass="{p["mball"]}" friction="{p["mu_br"]} .003 {p["roll"]}" condim="6" contype="2" conaffinity="13"/></body>')
    c=[]; n=40; th=np.arange(n+1)*2*np.pi/n
    g=lambda a,b,r,m,extra='':c.append(f'<geom type="capsule" fromto="{st(np.r_[a,b])}" size="{r}" mass="{m}" contype="4" conaffinity="11" condim="4" friction="{p["mu_br"]} .003 .0002" {extra}/>')
    for i in range(n): g([RING*np.cos(th[i]),RING*np.sin(th[i]),0],[RING*np.cos(th[i+1]),RING*np.sin(th[i+1]),0],RR,p['mrack']*.45/n)
    c.append(f'<geom type="cylinder" size="{RING-.002} .0016" mass="{p["mrack"]*.08}" contype="4" conaffinity="10" condim="6" priority="1" solref="{p["ss"]} 1" pos="0 0 {p["sz"]}" friction="{p["mu_br"]} .003 {p["roll"]}"/>')
    for s in (1,-1):
        for a,b in zip(NECK[:-1],NECK[1:]): g([a[0],s*a[1],.001],[b[0],s*b[1],.001],.0075,p['mrack']*.17/8)
    for y in (1,-1): g([-L,y*OV,.003],[-L-HL,y*OV,.003],RV,p['mrack']*.15)
    q=quat(R.from_euler('z',rack0[2]).as_matrix()); X.append(f'<body name="racket" pos="{rack0[0]} {rack0[1]} {ZT+max(RR,RH-.003)}" quat="{st(q)}"><freejoint/>'+''.join(c)+'</body>')
    act=[]
    for side in p['hands']:
        z,M,pt,ax=hand_def(side); (pc,Mb),caps=palm_geoms(side,p); Mb=Mb.copy()
        if np.linalg.det(Mb)<0: Mb[:,1]*=-1
        mu=p['mu_h'] if side=='left' else p['mu_b']; gm=f'contype="8" conaffinity="6" condim="6" priority="1" friction="{mu} .02 {.004 if side=='right' else .001}" solref="{p["sh"]} 1"'
        X.append(f'<body name="{side}" gravcomp="1"><freejoint/><inertial pos="0 0 0" mass="50" diaginertia="1 1 1"/><geom type="box" pos="{st(pc)}" quat="{st(quat(Mb))}" size="{st(PALM["h"])}" {gm} mass="0"/>')
        for (u,v,r) in caps: X.append(f'<geom type="capsule" fromto="{st(np.r_[u,v])}" size="{r}" {gm} mass="0"/>')
        ln=hand_links(side,p); ch={}
        for l in ln: ch.setdefault(l[1],[]).append(l)
        def emit(par,pa):
            for (nm,_,an,a,cs) in ch.get(par,[]):
                X.append(f'<body name="{side}_{nm}" pos="{st(an-pa)}" gravcomp="1"><joint name="{side}_{nm}" axis="{st(a)}" armature=".0004" damping=".01"/>')
                for (u,v,r) in cs: X.append(f'<geom type="capsule" fromto="{st(np.r_[u-an,v-an])}" size="{r}" mass=".02" {gm}/>')
                emit(nm,an); X.append('</body>')
        emit(None,np.zeros(3)); X.append('</body>')
        act+=[f'<position joint="{side}_{l[0]}" kp="{side_par(p,side,'kp')}" kv="{p["kv"]}" forcerange="{-side_par(p,side,'flim')} {side_par(p,side,'flim')}"/>' for l in ln]
    return ''.join(X)+'</worldbody><actuator>'+''.join(act)+'</actuator></mujoco>'
CLOSE=np.array([0,0,0,1,1,1,1,1,1,1,1.])
def simulate(rob,ball0,rack0,**kw):
    """one run from the first frame to the last. returns poses per frame."""
    p={**DEF,**kw}; m=mujoco.MjModel.from_xml_string(build(p,ball0,rack0)); d=mujoco.MjData(m); t=np.asarray(rob['t'],float); T=min(len(t),p['nf'])
    B={}
    for s in p['hands']:
        a=R.from_euler('xyz',rob['hand_rot_'+s]); j=m.joint(m.body(s).jntadr[0]); q=joints(s,rob['fingers_'+s])
        B[s]=(CubicSpline(t,rob['hand_'+s]),RotationSpline(t,a),PchipInterpolator(t,q),j.qposadr[0],j.dofadr[0],[m.joint(f'{s}_{l[0]}').qposadr[0] for l in hand_links(s)],[m.actuator(i).id for i in range(m.nu) if m.joint(m.actuator(i).trnid[0]).name.startswith(s)])
    sq={}
    for s in p['hands']: v=CLOSE*side_par(p,s,'close'); v[0]=side_par(p,s,'tb'); v[1]=side_par(p,s,'thumb'); v[2]=.5*v[1]; v[5:]+=side_par(p,s,'closem'); sq[s]=v   # constant extra closing angle = finger squeeze
    # recorded wrist motion and finger angles, interpolated once for every step (robot bodies only)
    h=p['h']; N=int(np.ceil((t[T-1]-t[0]+p['dt'])/h))+3; tt=np.clip(t[0]+np.arange(N)*h,t[0],t[-1]); mv=((t[0]+np.arange(N)*h)<t[-1])[:,None].astype(float); TR={}
    for s,(c,r,f,qa,va,fa,ac) in B.items():
        M=r(tt); TR[s]=(np.c_[c(tt),M.as_quat()[:,[3,0,1,2]]],np.c_[c(tt,1)*mv,M.inv().apply(r(tt,1))*mv],f(tt),f(tt)+sq[s])
    def drive(i,first=False):
        i=min(i,N-1)
        for s,(c,r,f,qa,va,fa,ac) in B.items():
            x=TR[s]; d.qpos[qa:qa+7]=x[0][i]; d.qvel[va:va+6]=x[1][i]
            if first: d.qpos[fa]=x[2][i]
            d.ctrl[ac]=x[3][i]
    drive(0,True); mujoco.mj_forward(m,d); out=dict(ball=[],racket=[],left=[],right=[]); k=0; bid=[m.body(n).id for n in ('ball','racket')]
    lk={s:[m.body(f'{s}_{l[0]}').id for l in hand_links(s)] for s in p['hands']}
    for i in range(T):
        while d.time<t[i]-t[0]+p['dt']-h/2: drive(k); mujoco.mj_step(m,d); k+=1
        drive(k); mujoco.mj_kinematics(m,d)
        pose=lambda b:(d.xpos[b].copy(),d.xmat[b].reshape(3,3).copy())
        out['ball'].append(pose(bid[0])); out['racket'].append(pose(bid[1]))
        for s in lk: out[s].append([pose(m.body(s).id)]+[pose(b) for b in lk[s]])
    return out
