"""Scene description: camera, platform, pegs and the SO-101 arm (public kinematics, simple solids for the shapes)."""
import json,os
import numpy as np
HERE=os.path.dirname(os.path.abspath(__file__)); CAL=json.load(open(os.path.join(HERE,'calib.json')))
P=np.pi
def rpy(r,p,y):
    cr,sr,cp,sp,cy,sy=np.cos(r),np.sin(r),np.cos(p),np.sin(p),np.cos(y),np.sin(y)
    return np.array([[cy*cp,cy*sp*sr-sy*cr,cy*sp*cr+sy*sr],[sy*cp,sy*sp*sr+cy*cr,sy*sp*cr-cy*sr],[-sp,cp*sr,cp*cr]])
def T(xyz,R):
    M=np.eye(4); M[:3,:3]=R; M[:3,3]=xyz; return M
JO=[T([0.0388353,0,0.0624],rpy(P,0,-P)),T([-0.0303992,-0.0182778,-0.0542],rpy(-P/2,-P/2,0)),T([-0.11257,-0.028,0],rpy(0,0,P/2)),T([-0.1349,0.0052,0],rpy(0,0,-P/2)),T([0,-0.0611,0.0181],rpy(P/2,0.0486795,P))]
def rz(a):
    a=np.asarray(a,float); M=np.zeros(a.shape+(4,4)); c,s=np.cos(a),np.sin(a); M[...,0,0]=c;M[...,0,1]=-s;M[...,1,0]=s;M[...,1,1]=c;M[...,2,2]=1;M[...,3,3]=1; return M
_tx,_ty=np.radians(CAL.get('tool',[0,0])); TOOL=T([0,0,0],rpy(_tx,_ty,0))
JZ=CAL['feat']['T'][2]+.1005; _h=(np.array(CAL['feat']['H1'])+np.array(CAL['feat']['H2']))/2   # tip height and jaw axis from the calibration
JAW=dict(pivot=[_h[0],0,_h[2]],a0=-10.,span=110.)   # moving jaw axis (gripper frame), angle at 0 % and range in degrees
def jaw_angle(g): return np.radians(JAW['a0']+JAW['span']*np.asarray(g)/100.)
def joint_model(q,cal=CAL):
    """recorded angle -> real angle: zero offsets and small load dependent deflections (all fitted once on the dev videos)"""
    q=np.array(q,float); x=cal.get('sag',[0]*7); c1=np.radians(q[:,1]); c2=c1+np.radians(q[:,2]); c3=c2+np.radians(q[:,3]); o=q+np.array(cal['joint_offset']); o[:,0]+=x[6]*q[:,0]
    o[:,1]+=x[0]*np.cos(c1)+x[1]*np.sin(c1); o[:,2]+=x[2]*np.cos(c2)+x[3]*np.sin(c2); o[:,3]+=x[4]*np.cos(c3)+x[5]*np.sin(c3); return o+(q/40.)@np.array(cal.get('cross',np.zeros((5,5)))).T
def arm(joints,gripper,cal=CAL):
    """link poses in the platform frame: (n, 7, 4, 4) = base, shoulder, upper arm, lower arm, wrist, gripper, moving jaw"""
    q=np.radians(joint_model(joints,cal)); B=np.eye(4); B[:3,:3]=cal['base_R']; F=[np.broadcast_to(B,(len(q),4,4))]
    for k in range(5): F.append(F[-1]@JO[k]@rz(q[:,k]))
    F[-1]=F[-1]@TOOL; F.append(F[-1]@T(JAW['pivot'],rpy(P/2,0,0))@rz(jaw_angle(gripper))); return np.stack(F,1)
TIPS=None
def yield_to_table(F,depth):
    """the arm is compliant: when the recorded motion would press the finger tips deeper than depth into the table, wrist, gripper and jaw give way upwards"""
    global TIPS
    if TIPS is None: TIPS=(blade(FIX_TIP,WTAB),to_jaw(blade(moving_profile(),WTAB)))
    lo=np.minimum(*[(np.einsum('nj,kj->nk',F[:,l,2,:3],V)+F[:,l,2,3:4]).min(1) for l,V in((5,TIPS[0]),(6,TIPS[1]))]); F=F.copy(); F[:,4:,2,3]+=np.maximum(0,CAL['zt']-depth-lo)[:,None]; return F
def poses_at(t,joints,gripper,tq,depth=None,shift=(0,0,0)):
    """recorded motion interpolated in time (monotone cubic), shifted by the fitted camera lag"""
    from scipy.interpolate import PchipInterpolator
    tq=np.clip(tq,t[0],t[-1]); F=arm(PchipInterpolator(t,joints)(tq),PchipInterpolator(t,gripper)(tq)).copy(); F[...,:3,3]+=np.array(shift); return F if depth is None else yield_to_table(F,depth)
class Camera:
    def __init__(s,pos=None,R=None,f=None,k=None,c=None,size=(640,480)):
        s.p=np.array(CAL['cam_pos'] if pos is None else pos,float); s.R=np.array(CAL['cam_R'] if R is None else R,float); s.f=f or CAL['f']; s.k=(CAL['k1'],CAL['k2']) if k is None else k; s.c=(CAL['cx'],CAL['cy']) if c is None else c; s.size=size
    def __call__(s,X):
        q=(np.asarray(X,float)-s.p)@s.R.T; z=q[...,2:]; zz=np.where(np.abs(z)<1e-6,1e-6,z); x=q[...,:2]/zz; r2=np.minimum((x**2).sum(-1,keepdims=True),.55)
        return np.concatenate([s.f*x*(1+s.k[0]*r2+s.k[1]*r2*r2)+np.array(s.c),z],-1)
    def scaled(s,m): return Camera(s.p,s.R,s.f*m,s.k,((s.c[0]+.5)*m-.5,(s.c[1]+.5)*m-.5),(s.size[0]*m,s.size[1]*m))
def look(pos,target,f,size,up=(0,0,1)):
    pos=np.array(pos,float); z=np.array(target,float)-pos; z/=np.linalg.norm(z); x=np.cross(z,up); x/=np.linalg.norm(x); y=np.cross(z,x); return Camera(pos,np.stack([x,y,z]),f,(0,0),((size[0]-1)/2,(size[1]-1)/2),size)
# ---- solids: (vertices, triangles, face plane list) ----
def hull(V):
    from scipy.spatial import ConvexHull
    V=np.asarray(V,float); h=ConvexHull(V); c=V.mean(0); t=h.simplices.copy()
    for k,(a,b,d) in enumerate(t):
        if np.dot(np.cross(V[b]-V[a],V[d]-V[a]),V[a]-c)<0: t[k]=[a,d,b]
    E=np.unique(np.round(h.equations,6),axis=0); return V,t,np.c_[E[:,:3],-E[:,3]]
def box(c,s,R=None):
    q=np.array([[i,j,k] for i in(-.5,.5) for j in(-.5,.5) for k in(-.5,.5)])*np.array(s,float)
    if R is not None: q=q@np.asarray(R).T
    return hull(q+np.array(c,float))
def cyl(a,b,r,n=20,r2=None):
    a,b=np.array(a,float),np.array(b,float); z=(b-a)/np.linalg.norm(b-a); x=np.cross(z,[1,0,0] if abs(z[0])<.8 else [0,1,0]); x/=np.linalg.norm(x); y=np.cross(z,x); t=np.arange(n)*2*P/n
    ring=np.cos(t)[:,None]*x+np.sin(t)[:,None]*y; return hull(np.r_[a+r*ring,b+(r if r2 is None else r2)*ring])
def frame(z,x):
    z=np.array(z,float);z/=np.linalg.norm(z);x=np.array(x,float);x-=z*(x@z);x/=np.linalg.norm(x);return np.stack([x,np.cross(z,x),z],1)
# ---- arm solids.  Jaw profiles (x,z in the gripper frame, jaw closed) were traced in the dev images by back projection. ----
YC=-.004; G_CLOSED=1.3
def blade(prof,w,yc=YC):
    """prism from an x-z profile; half width w(z) given as (z, w) table"""
    prof=np.array(prof,float)+[0,JZ]; z=np.array(w)[:,0]+JZ; h=np.array(w)[:,1]; o=np.argsort(z); hw=np.interp(prof[:,1],z[o],h[o])
    return np.r_[np.c_[prof[:,0],yc-hw,prof[:,1]],np.c_[prof[:,0],yc+hw,prof[:,1]]]
WTAB=[(-.040,.0165),(-.060,.0125),(-.085,.0088),(-.0985,.0055)]
FIX_TIP=[(-.0110,-.060),(-.0078,-.084),(-.00655,-.0992),(-.0088,-.1010),(-.0135,-.094),(-.0280,-.056)]
FIX_TOP=[(-.0110,-.060),(-.0280,-.056),(-.0400,-.030),(-.0150,-.030)]
def moving_profile(gap=-.0002,wedge=0.):
    """moving jaw profile in the gripper frame at G_CLOSED; closed jaws meet at the tips (distance gap) and leave a V shaped slot above them (gap + wedge at the upper end of the pad)"""
    a,b=np.array([-.0078,-.084]),np.array([-.00655,-.0992]); d=b-a; n=np.array([-d[1],d[0]]); n/=np.linalg.norm(n); n*=np.sign(n[0])
    p=[a+n*(gap+wedge),b+n*gap]; return [tuple(p[0]),tuple(p[1]),(p[1][0]+.0023,-.1010),(p[1][0]+.0070,-.0965),(.0065,-.088),(.0140,-.0775),(.0200,-.060),(.0055,-.056)]
def to_jaw(V):
    M=T(JAW['pivot'],rpy(P/2,0,0))@rz(jaw_angle(G_CLOSED)); return (np.asarray(V)-M[:3,3])@M[:3,:3]
def arm_solids(gap=-.0002,wedge=0.):
    """list of (link, solid, bgr colour, touches the band)"""
    PU=(238,82,92); BK=(38,34,30); S=[]
    a=lambda l,s,c=PU,t=False: S.append((l,s,c,t))
    a(5,hull(blade(FIX_TIP,WTAB)),PU,True); a(5,hull(blade(FIX_TOP,WTAB)),PU,True)
    a(6,hull(to_jaw(blade(moving_profile(gap,wedge),WTAB))),PU,True); a(6,hull(to_jaw(blade([(.0055,-.056),(.0200,-.060),(.0330,-.040),(.0150,-.036)],WTAB))),PU,True)
    # moving jaw bracket around the servo
    a(6,hull(to_jaw(np.array([[x,y,z] for x,z in((.012,-.040),(.036,-.040),(.040,-.010),(.016,-.006)) for y in(.0165,.0215)]))))
    a(6,hull(to_jaw(np.array([[x,y,z] for x,z in((.012,-.040),(.036,-.040),(.040,-.010),(.016,-.006)) for y in(-.0215,-.0170)]))))
    a(6,hull(to_jaw(np.array([[x,y,z] for x,z in((.010,-.046),(.034,-.046),(.036,-.037),(.012,-.035)) for y in(-.0215,.0215)]))))
    a(5,box([.0268,0,-.0120],[.0245,.034,.044]),BK)
    a(5,box([-.0120,0,-.0130],[.050,.046,.034]))          # gripper body
    a(5,hull(np.array([[x,y,z] for x,z in((-.040,-.030),(-.012,-.030),(-.012,-.040),(-.036,-.044)) for y in(-.018,.018)])))
    B=[np.array(CAL['feat'][k]) for k in('B1','B2','B3','B4')]; c=sum(B)/4; ex=B[1]-B[0]; L1=np.linalg.norm(ex); ez=B[3]-B[0]; ez=ez-ex*(ez@ex)/L1**2; L2=np.linalg.norm(ez); n=np.cross(ex/L1,ez/L2); n*=np.sign(n[1]); R=np.stack([ex/L1,ez/L2,n],1)
    a(5,box(c-n*.012,[L1,L2,.003],R))                     # camera tray: floor and rim
    for s in(-1,1): a(5,box(c+R[:,0]*s*(L1/2-.001)-n*.0065,[.002,L2,.013],R)); a(5,box(c+R[:,1]*s*(L2/2-.001)-n*.0065,[L1,.002,.013],R))
    for k in('K1','K2'): k=np.array(CAL['feat'][k]); k=k-n*((k-c)@n); a(5,box(k-n*.007,[.006,.011,.008],R),(250,120,125))
    a(5,box(np.array(CAL['feat']['C'])*0+c-R[:,1]*(L2/2-.0085)-n*.008,[.012,.006,.006],R),(225,230,230))
    a(5,cyl(c-n*.012,c-n*.030,.0075,16),BK)
    p=(B[0]+B[1])/2; a(5,hull(np.array([[x,y,z] for x in(B[1][0]+.004,B[0][0]-.004) for y,z in((.022,-.006),(.026,-.006),(p[1]-.002,p[2]-.006),(p[1]-.004,p[2]-.012),(.022,-.026))])))  # bracket
    # wrist, lower arm, upper arm, shoulder, base
    a(4,box([0,-.026,.018],[.046,.050,.052])); a(4,cyl([0,0,-.012],[0,0,.044],.017)); a(4,box([.0,-.004,.0165],[.026,.044,.036]),BK)
    a(3,box([-.060,.0,.0165],[.100,.040,.046])); a(3,cyl([0,0,-.010],[0,0,.044],.019)); a(3,box([-.1200,.0052,.0165],[.046,.026,.036]),BK); a(3,box([-.112,.0052,-.008],[.066,.030,.005])); a(3,box([-.112,.0052,.0415],[.066,.030,.005]))
    a(2,box([-.060,-.014,.0165],[.110,.036,.046])); a(2,cyl([0,0,-.012],[0,0,.044],.022)); a(2,cyl([-.11257,-.028,-.012],[-.11257,-.028,.044],.020),BK)
    a(1,box([-.030,0,-.028],[.050,.052,.060])); a(0,box([.020,0,.030],[.110,.080,.060]))
    return S
def static_shapes():
    C=CAL; return dict(zt=C['zt'],xw=C['xw'],r=C['r'],Rc=C['Rc'],xc=C['xc'],th=C['th'],pegs=C['pegs'],yl=C['yl'],yr=C['yr'],ym=C['ym'],xm=C['xm'])
