"""Scene geometry: Piper arm kinematics, camera model, simple convex robot/brush model."""
import numpy as np, cv2, json, os
HERE=os.path.dirname(os.path.abspath(__file__))
PAR=json.load(open(os.path.join(HERE,'params.json')))

# ---- Piper forward kinematics (modified DH); reproduces the recorded hand pose to <1 mm
DH_A=[0,0,0.28503,-0.02198,0,0]; DH_AL=[0,-np.pi/2,0,np.pi/2,-np.pi/2,np.pi/2]
DH_TH=[0,np.radians(-172.22),np.radians(-102.78),0,0,0]; DH_D=[0.123,0,0,0.25075,0,0.091]
def fk_batch(Q):
    """Q (T,6) -> list of 6 arrays (T,4,4): link frames in the arm base frame."""
    Q=np.atleast_2d(Q); T=np.tile(np.eye(4),(len(Q),1,1)); out=[]
    for i in range(6):
        th=Q[:,i]+DH_TH[i]; ca,sa=np.cos(DH_AL[i]),np.sin(DH_AL[i]); ct,st=np.cos(th),np.sin(th)
        M=np.zeros((len(Q),4,4)); d=DH_D[i]
        M[:,0,0]=ct; M[:,0,1]=-st; M[:,0,3]=DH_A[i]
        M[:,1,0]=st*ca; M[:,1,1]=ct*ca; M[:,1,2]=-sa; M[:,1,3]=-sa*d
        M[:,2,0]=st*sa; M[:,2,1]=ct*sa; M[:,2,2]=ca; M[:,2,3]=ca*d
        M[:,3,3]=1
        T=T@M; out.append(T.copy())
    return out
def Rz(a): c,s=np.cos(a),np.sin(a); return np.array([[c,-s,0],[s,c,0],[0,0,1.]])
def Rx(a): c,s=np.cos(a),np.sin(a); return np.array([[1,0,0],[0,c,-s],[0,s,c]])
def Ry(a): c,s=np.cos(a),np.sin(a); return np.array([[c,0,s],[0,1,0],[-s,0,c]])
def base_T(arm,P=PAR):
    """pose of the arm base in the world frame (= right arm base frame)"""
    T=np.eye(4)
    if arm=='left':
        T[:3,:3]=Ry(P['lpitch'])@Rx(P['lroll'])@Rz(P['lyaw'])
        T[0,3]=P['lx']; T[1,3]=P['ly']; T[2,3]=P['lz']
    return T
def bp(arm,name,P=PAR):
    """brush/handle grasp parameter for one arm"""
    if arm=='left' and ('L_'+name) in P: return P['L_'+name]
    return P[name]

def rodrigues(rv):
    th=np.linalg.norm(rv)
    if th<1e-12: return np.eye(3)
    k=rv/th; K=np.array([[0,-k[2],k[1]],[k[2],0,-k[0]],[-k[1],k[0],0]])
    return np.eye(3)+np.sin(th)*K+(1-np.cos(th))*K@K

class Camera:
    def __init__(s,R,t,f,cx,cy,k1=0.0,W=224,H=224):
        s.R=np.asarray(R,float); s.t=np.asarray(t,float); s.f=f; s.cx=cx; s.cy=cy; s.k1=k1; s.W=W; s.H=H
    @staticmethod
    def from_params(P=PAR):
        return Camera(rodrigues(np.array([P['rv0'],P['rv1'],P['rv2']])),[P['tv0'],P['tv1'],P['tv2']],P['f'],P['cx'],P['cy'],P['k1'])
    @property
    def center(s): return -s.R.T@s.t
    def tocam(s,X): return np.asarray(X)@s.R.T+s.t
    def proj_c(s,Xc):
        x=Xc[...,0]/Xc[...,2]; y=Xc[...,1]/Xc[...,2]; d=1+s.k1*(x*x+y*y)
        return np.stack([s.f*x*d+s.cx,s.f*y*d+s.cy],-1)
    def project(s,X): return s.proj_c(s.tocam(X))
    def rays(s,uv):
        x0=(uv[:,0]-s.cx)/s.f; y0=(uv[:,1]-s.cy)/s.f; x,y=x0.copy(),y0.copy()
        for _ in range(10):
            d=1+s.k1*(x*x+y*y); x=x0/d; y=y0/d
        dw=np.stack([x,y,np.ones_like(x)],1)@s.R
        return s.center,dw
    def to_plane(s,uv,z):
        o,d=s.rays(uv); k=(z-o[2])/d[:,2]; return o+k[:,None]*d
    @staticmethod
    def look_at(eye,target,up,f,cx,cy,W=224,H=224):
        eye=np.asarray(eye,float); z=np.asarray(target,float)-eye; z/=np.linalg.norm(z)
        x=np.cross(z,up); x/=np.linalg.norm(x); y=np.cross(z,x)
        R=np.stack([x,y,z]); return Camera(R,-R@eye,f,cx,cy,0.0,W,H)

# ---- convex part model of each arm (cylinders and boxes), all sizes fitted to silhouettes
NR=14
_ang=np.linspace(0,2*np.pi,NR,endpoint=False); _CS=np.stack([np.cos(_ang),np.sin(_ang)],1)
def cyl_pts(a,b,r):
    d=b-a; L=np.linalg.norm(d)+1e-12; d=d/L
    u=np.cross(d,[0,0,1.])
    if np.linalg.norm(u)<1e-3: u=np.cross(d,[1.,0,0])
    u/=np.linalg.norm(u); v=np.cross(d,u)
    ring=_CS[:,:1]*u+_CS[:,1:]*v
    return np.concatenate([a+r*ring,b+r*ring])
_BOXS=np.array([[i,j,k] for i in (-1,1) for j in (-1,1) for k in (-1,1)],float)
def box_pts(T,c,h): return (_BOXS*h+c)@T[:3,:3].T+T[:3,3]
def brush_frame(T6,arm,P=PAR):
    """pose (4x4) of the brush head box; box half sizes"""
    Tb=T6.copy(); Tb[:3,:3]=T6[:3,:3]@Rz(bp(arm,'bth'))
    c=T6@np.r_[bp(arm,'bdx'),bp(arm,'bdy'),bp(arm,'bz'),1]; Tb[:3,3]=c[:3]
    return Tb,np.array([P['bw'],P['bt'],P['bl']])
def arm_parts(frames,arm,P=PAR):
    """frames: list of 6 (4,4) world link frames for one time. returns list of (name,kind,data)"""
    o=[T[:3,3] for T in frames]; T6=frames[5]
    parts=[('upper','cyl',(o[1],o[2],P['ru'])),('fore','cyl',(o[2],o[3],P['rf'])),('wrist','cyl',(o[3],o[5],P['rw']))]
    parts.append(('grip','box',box_pts(T6,np.array([0,0,P['gz']]),np.array([P['gx'],P['gy'],P['gh']]))))
    a=T6@np.r_[bp(arm,'hdx'),bp(arm,'hdy'),P['h0'],1]; b=T6@np.r_[bp(arm,'hdx'),bp(arm,'hdy'),P['h1'],1]
    parts.append(('handle','cyl',(a[:3],b[:3],P['rh'])))
    Tb,h=brush_frame(T6,arm,P)
    parts.append(('head','box',box_pts(Tb,np.zeros(3),h)))
    return parts
def part_poly(cam,kind,data,znear=0.03,S=1.0):
    """convex polygon (image px * S) of a convex part, or None"""
    if kind=='cyl':
        a,b,r=data; ac,bc=cam.tocam(np.array([a,b]))
        za,zb=ac[2]-znear-r,bc[2]-znear-r
        if za<0 and zb<0: return None
        if za<0: ac=ac+(bc-ac)*(za/(za-zb))
        elif zb<0: bc=bc+(ac-bc)*(zb/(zb-za))
        Xc=cyl_pts(ac,bc,r)
    else:
        Xc=cam.tocam(data)
        if (Xc[:,2]<znear).any(): return None
    uv=np.clip(cam.proj_c(Xc)*S,-8*cam.W*S,8*cam.W*S)
    return cv2.convexHull(uv.astype(np.float32))[:,0,:]
def robot_mask(cam,frames_by_arm,S=1,P=PAR):
    """frames_by_arm: [left frames, right frames]"""
    m=np.zeros((cam.H*S,cam.W*S),np.uint8)
    for arm,frames in zip(('left','right'),frames_by_arm):
        for name,kind,data in arm_parts(frames,arm,P):
            poly=part_poly(cam,kind,data,S=S)
            if poly is not None:
                cv2.fillConvexPoly(m,np.round(poly*16).astype(np.int32),1,lineType=cv2.LINE_8,shift=4)
    return m
