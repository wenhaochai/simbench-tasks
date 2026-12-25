"""Kinematics of the YAM arm (recovered from joints -> hand in robot.npz), camera and scene calibration."""
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial import ConvexHull
# --- fitted on the dev videos by bundle adjustment of tracked points on the arms -------------------
FX,FY,CX,CY,K1,K2=390.08,389.49,326.37,234.22,-.0363,.0258
CAM_R=np.array([-2.4233,2.4586,-.7148]);CAM_T=np.array([.0159,-.2666,.4955])
BASE_T=np.array([-.0140,-.5653,-.0010]);BASE_R=np.array([-.0089,.0072,-.0167])  # right base in left base
LAG=-.2956                                                                       # frames, video vs. log
DQ=dict(left=np.array([0,-.0035,.0029,.0021,.0123,.0644]),right=np.array([0,.0049,-.0067,-.0168,.0058,.0650]))  # joint zero offsets
DZ=-.0030     # height offset of the arms (fitted to their silhouettes)
SQUEEZE=-.0006 # the table stops the fingers this much above the middle surface of a towel that lies on it
PRESS=.0045   # the collision bodies sit this much lower than the drawn arms: covers height errors of the calibration (some mm), so that a jaw that rests on the real towel also touches the simulated one
TABLE_Z=-.0300
# --- kinematics: product of exponentials, zero configuration, base frame ---------------------------
W=np.array([[0,0,1],[0,1,0],[0,-1,0],[0,-1,0],[0,0,-1],[1,0,0]],float)
Pj=np.array([[0,0,0],[.02,0,.104],[-.244,0,.104],[.001,0,.164],[.075,0,.164],[.1,0,.164]])
def rod(w,q=None):
    w=np.asarray(w,float)
    if q is None:
        q=np.linalg.norm(w);w=w/(q+1e-300)
    K=np.array([[0,-w[2],w[1]],[w[2],0,-w[0]],[-w[1],w[0],0]]);q=np.asarray(q)[...,None,None]
    return np.eye(3)+np.sin(q)*K+(1-np.cos(q))*(K@K)
CR=rod(CAM_R);BR=rod(BASE_R)
def fk(J,arm):
    """(n,6) joints -> R (n,7,3,3), t (n,7,3): world pose of link 0..6 acting on zero-configuration coordinates"""
    J=J+DQ[arm];n=len(J);R=np.zeros((n,7,3,3));t=np.zeros((n,7,3));R[:,0]=np.eye(3)
    for i in range(6):
        Ri=rod(W[i],J[:,i]);R[:,i+1]=R[:,i]@Ri;t[:,i+1]=np.einsum('nij,nj->ni',R[:,i],Pj[i]-Ri@Pj[i])+t[:,i]
    if arm=='right':R=BR@R;t=t@BR.T+BASE_T
    t[...,2]+=DZ
    return R,t
def project(x,R=CR,T=CAM_T):
    y=(np.asarray(x)-T)@R.T;z=np.maximum(y[...,2],.02);u=y[...,0]/z;v=y[...,1]/z;r=np.minimum(u*u+v*v,2.);g=1+K1*r+K2*r*r
    return np.stack([FX*u*g+CX,FY*v*g+CY],-1),z
def unproject(uv,z):
    """pixels -> points on the horizontal plane at height z"""
    uv=np.asarray(uv,float).reshape(-1,2);u0=(uv[:,0]-CX)/FX;v0=(uv[:,1]-CY)/FY;u,v=u0,v0
    for _ in range(25):
        r=u*u+v*v;g=1+K1*r+K2*r*r;u,v=u0/g,v0/g
    d=np.stack([u,v,np.ones_like(u)],1)@CR;return CAM_T+d*((z-CAM_T[2])/d[:,2])[:,None]
class Motion:
    """recorded motion as a function of time (s), time axis of the video"""
    def __init__(s,npz):
        d=np.load(npz);s.t=d['t'];s.n=len(s.t);dt=np.median(np.diff(s.t));tt=s.t-LAG*dt
        s.J={a:PchipInterpolator(tt,d['joints_'+a]) for a in('left','right')};s.G={a:PchipInterpolator(tt,d['gripper_'+a]) for a in('left','right')};s.lo,s.hi=tt[0],tt[-1]
    def at(s,t):
        t=np.clip(t,s.lo,s.hi);return {a:(fk(s.J[a](t),a),np.clip(s.G[a](t),0,1)) for a in('left','right')}
# --- collision bodies --------------------------------------------------------------------------------
PAD=.0480   # half stroke of the jaws
GAP=.0001      # half distance of the pads at gripper = 1 (compressed cloth between them)
def jaw_vertices(sg,p):
    """tapered jaw, hand frame (zero configuration, z relative to the wrist axis); sg=+1/-1 the two jaws, pad plane y=0"""
    L,tu,td,bu,bd,wt,wb=[p[k] for k in('tip','tu','td','bu','bd','wt','wb')]
    v=[(.187,0,bu),(.187,0,-bd),(.187,wb,bu),(.187,wb,-bd),(L,0,tu),(L,0,-td),(L-.002,wt,tu),(L-.002,wt,-td)]
    return np.array(v)*[1,sg,1]+[0,0,.164]
def hull_planes(v):
    h=ConvexHull(v);e=h.equations;_,i=np.unique(e.round(6),axis=0,return_index=True);e=e[i];return np.c_[e[:,:3],-e[:,3]]
JAW=dict(tip=.2555,tu=.005,td=.011,bu=.031,bd=.040,wt=.009,wb=.021)  # length, half heights up/down at tip and base, widths; from the silhouettes
def box(x0,x1,y0,y1,z0,z1):return np.array([(x,y,z+.164) for x in(x0,x1) for y in(y0,y1) for z in(z0,z1)])
def bodies(jaw=JAW):
    """list of (name, arm, link, jaw sign or 0, vertices)"""
    o=[]
    for a in('left','right'):
        for sg in(1,-1):
            o.append((f'jaw{sg:+d}',a,6,sg,jaw_vertices(sg,jaw)))
            o.append((f'mount{sg:+d}',a,6,sg,box(.150,.189,0 if sg>0 else -.024,.024 if sg>0 else 0,-.034,.006)))
        o.append(('palm',a,6,0,box(.10,.147,-.052,.052,-.034,.034)))
    return o
def jaw_y(g,sg,pad=PAD,gap=GAP):
    return sg*(gap+pad*(1-g))
def edge_points(v,n=26e-3,h=3.5e-3):
    """points on the edges of the end of a jaw (vertices from jaw_vertices): around the tip face and up the four long edges, with the outward direction there"""
    e=hull_planes(v);on=np.abs(v@e[:,:3].T-e[:,3])<1e-6;o=[]
    def add(p,f):m=e[f,:3].sum(0);o.append(np.r_[p,m/np.linalg.norm(m)])
    for a in(4,5,6,7):add(v[a],on[a])
    for a,b,L in[(4,5,9),(5,7,9),(7,6,9),(6,4,9),(4,0,n),(5,1,n),(6,2,n),(7,3,n)]:
        d=np.linalg.norm(v[b]-v[a]);L=min(L,d) if L==n else d;k=int(np.ceil(L/h))
        for u in np.linspace(0,L,k+1)[1:-1 if L==d else None]:add(v[a]+(v[b]-v[a])/d*u,on[a]&on[b])
    return np.array(o)
def body_poses(B,m,t,pad=PAD,gap=GAP,thick=.003):
    """key poses (nk, nb, 12): rotation and origin; origin = centroid of the body"""
    K=m.at(t);P=np.zeros((len(t),len(B),12));pl=[];st=[0];rad=[];ep=[np.zeros((0,6))];es=[0];low={a:np.full(len(t),9.) for a in K}
    for b,(nm,a,l,sg,v) in enumerate(B):
        (R,T),g=K[a];c=v.mean(0);off=np.zeros((len(t),3));off[:,1]=jaw_y(g,sg,pad,gap) if sg else 0
        P[:,b,:9]=R[:,l].reshape(-1,9);P[:,b,9:]=np.einsum('nij,nj->ni',R[:,l],c+off)+T[:,l]-[0,0,PRESS];low[a]=np.minimum(low[a],(np.einsum('nj,kj->nk',R[:,l,2],v-c)+P[:,b,11:]).min(1))
        e=hull_planes(v-c);pl.append(e);st.append(st[-1]+len(e));rad.append(np.linalg.norm(v-c,axis=1).max());ep.append(edge_points(v-c) if nm.startswith('jaw') else ep[0]);es.append(es[-1]+len(ep[-1]))
    for b,(nm,a,l,sg,v) in enumerate(B):P[:,b,11]+=np.maximum(0,TABLE_Z+thick/2+SQUEEZE-low[a])  # the table (with the squeezed towel on it) stops the hand
    return P,np.vstack(pl),np.array(st,np.int32),np.array(rad),np.array(es,np.int32),np.vstack(ep)
