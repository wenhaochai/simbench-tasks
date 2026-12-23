#!/usr/bin/env python
"""python sim.py IN OUT [--render]   (rope + SO-100 simulator; see NOTES.md)"""
import os,sys,json,ctypes,subprocess,tempfile
import numpy as np,cv2
cv2.setNumThreads(1)
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

HERE=os.path.dirname(os.path.abspath(__file__))
CAL=json.load(open(os.path.join(HERE,'calib.json')))
PARAMS=json.load(open(os.path.join(HERE,'params.json')))
N=40

# ---------------- camera ----------------
def rodrigues(r): return cv2.Rodrigues(np.asarray(r,float))[0]
class Cam:
    def __init__(self,R,t,f,k1=0.,k2=0.,cx=320.,cy=240.): self.R,self.t,self.f,self.k1,self.k2,self.c=R,t,f,k1,k2,np.array([cx,cy])
    def project(self,X):
        Xc=X@self.R.T+self.t; z=np.maximum(Xc[...,2],.02); u=Xc[...,:2]/z[...,None]
        r2=np.minimum((u**2).sum(-1,keepdims=True),1.2)
        return self.f*u*(1+self.k1*r2+self.k2*r2*r2)+self.c, Xc[...,2]
    def rays(self,q):
        """world-space ray directions (camera depth 1) through pixels q (n,2)"""
        xy=(q-self.c)/self.f; u=xy.copy()
        for _ in range(20):
            r2=np.minimum((u**2).sum(1,keepdims=True),1.2); u=.5*u+.5*xy/(1+self.k1*r2+self.k2*r2*r2)
        return np.c_[u,np.ones(len(u))]@self.R
    @property
    def pos(self): return -self.R.T@self.t
    def on_plane(self,q,z):
        d=self.rays(q); o=self.pos; return o+((z-o[2])/d[:,2])[:,None]*d
def recorded_camera():
    c=CAL['c']; e=CAL['e']
    return Cam(rodrigues(c[:3]),np.array(c[3:6]),c[6]*100,c[7],e[2],320+e[0]*100,240+e[1]*100)

# ---------------- robot kinematics ----------------
def interp(a,k):
    k=np.clip(k,0,len(a)-1); i=np.minimum(k.astype(int),len(a)-2); w=k-i
    if a.ndim>1: w=w[:,None]
    return a[i]*(1-w)+a[i+1]*w
def kinematics(J,G,P):
    """tool frame and joint points from joint angles (deg), with calibrated offsets"""
    ox,oy,z0,r0,s1,o1,L1,a1,s2,L2,a2,s3,L3,a3,s4,s5,o5,ex,ey=CAL['fk']
    q=np.radians(J+np.array(CAL['dq']))
    pan=s1*q[:,0]+o1
    t1=a1+s2*q[:,1]; t2=a2+s2*q[:,1]+s3*q[:,2]; t3=a3+s2*q[:,1]+s3*q[:,2]+s4*q[:,3]
    roll=CAL['sr']*q[:,4]+CAL['x'][0]+np.radians(P.get('droll',0.))
    t4=t3+np.radians(P.get('dpitch',0.))    # small correction of the gripper's pitch
    c,s,O=np.cos(pan),np.sin(pan),0*pan
    off=np.array([P['dx'],P['dy'],P['dz']])
    def at(r,z): return np.c_[ox+r*c,oy+r*s,z+O]+off
    r1=r0+O; z1=z0+O
    r2=r1+L1*np.cos(t1); z2=z1+L1*np.sin(t1)
    r3=r2+L2*np.cos(t2); z3=z2+L2*np.sin(t2)
    H=at(r3+L3*np.cos(t3),z3+L3*np.sin(t3))
    d=np.c_[np.cos(t4)*c,np.cos(t4)*s,np.sin(t4)]
    up=np.c_[-np.sin(t4)*c,-np.sin(t4)*s,np.cos(t4)]
    lat=np.c_[-s,c,O]
    l=np.cos(roll)[:,None]*lat+np.sin(roll)[:,None]*up
    return dict(H=H,d=d,l=l,n=np.cross(d,l),base=at(0*pan,0*pan+.02),sh=at(r1,z1),el=at(r2,z2),wr=at(r3,z3),lat=lat,G=G)

def jaw_points(G,P):
    """finger tips and bases in the tool frame: fixed jaw, moving jaw"""
    x=CAL['x']; ft=np.array(x[1:4]); fb=np.array(x[4:7]); piv=np.array(x[7:9]); th0,k=x[9],x[10]/100
    vt=np.array(x[11:13]); vb=np.array(x[13:15]); zz=x[15]
    th=th0+k*G; c,s=np.cos(th),np.sin(th); n=len(G)
    def mv(v): return np.c_[piv[0]+c*v[0]-s*v[1], piv[1]+s*v[0]+c*v[1]+P['close'], np.full(n,zz)]
    ux=(vt-vb)/np.linalg.norm(vt-vb)
    fd=(ft-fb)/np.linalg.norm(ft-fb)
    return (np.tile(ft+P['ext']*fd,(n,1)),np.tile(fb,(n,1)),mv(vt+P['ext']*ux),mv(vb),
            np.tile([piv[0],piv[1]+.004,zz],(n,1)),np.tile([-.075,fb[1]+.004,fb[2]],(n,1)))

def gripper_capsules(K,P):
    ft,fb,mt,mb,piv,fbk=jaw_points(K['G'],P); rf=P['rf']; n=len(K['G'])
    def W(q): return K['H']+q[:,:1]*K['d']+q[:,1:2]*K['l']+q[:,2:]*K['n']
    body=lambda v:np.tile(v,(n,1))
    rt=rf*P['rtip']; fy=np.array([0,P['fy'],0]); ft=ft+fy; fb=fb+fy
    caps=[(ft,fb,rt,rf+.0035),(fb,fbk,rf+.0035,.010),(mt,mb,rt,rf+.0035),(mb,piv,rf+.0035,.010),
          (body([-.078,.006,-.006]),body([-.115,.006,-.006]),.022,.022)]
    A=np.stack([np.stack([W(a),W(b)],1) for a,b,_,_ in caps],1)  # n,ncap,2,3
    return A,np.array([[ra,rb] for _,_,ra,rb in caps])

# ---------------- initial rope from the first frame ----------------
def centerline(mask):
    m=(mask>0).astype(np.uint8)
    for k in range(3,60,2):
        mm=cv2.morphologyEx(cv2.copyMakeBorder(m,60,60,60,60,0),cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(k,k)))[60:-60,60:-60]
        n,l,s,_=cv2.connectedComponentsWithStats(mm)
        big=1+np.argmax(s[1:,4])
        if s[big,4]>0.95*s[1:,4].sum(): break
    mm=(l==big)
    dt=cv2.distanceTransform(mm.astype(np.uint8),cv2.DIST_L2,5)
    pix=np.argwhere(mm); M=len(pix); idx=-np.ones(mm.shape,int); idx[tuple(pix.T)]=np.arange(M)
    I=[];J=[];L=[];W=[]
    for dy,dx in ((0,1),(1,0),(1,1),(1,-1)):
        q=pix+[dy,dx]; ok=(q[:,0]>=0)&(q[:,0]<mm.shape[0])&(q[:,1]>=0)&(q[:,1]<mm.shape[1])
        j=-np.ones(M,int); j[ok]=idx[q[ok,0],q[ok,1]]; a=np.where(j>=0)[0]; b=j[a]
        d=np.hypot(dy,dx); I+=list(a); J+=list(b); L+=[d]*len(a)
        W+=list(d/(np.minimum(dt[tuple(pix[a].T)],dt[tuple(pix[b].T)])**2+.2))
    G=csr_matrix((L,(I,J)),(M,M)); Gw=csr_matrix((W,(I,J)),(M,M))
    d0=dijkstra(G,False,0); a=np.argmax(np.where(np.isfinite(d0),d0,-1))
    da=dijkstra(G,False,a); b=np.argmax(np.where(np.isfinite(da),da,-1))
    _,pred=dijkstra(Gw,False,a,return_predecessors=True)
    path=[b]
    while path[-1]!=a and pred[path[-1]]>=0: path.append(pred[path[-1]])
    return pix[path][:,::-1].astype(float)

def init_rope(img,mask,P,cam):
    ztab=CAL['zp']+P['dzt']
    path=centerline(mask)
    path=cv2.GaussianBlur(path,(1,11),2.5,borderType=cv2.BORDER_REPLICATE).reshape(-1,2)
    X=cam.on_plane(path,ztab+P['r_rope']+.0008)
    seg=np.linalg.norm(np.diff(X,axis=0),axis=1); a=np.r_[0,np.cumsum(seg)]
    hsv=cv2.cvtColor(img,cv2.COLOR_BGR2HSV)
    dark=np.argwhere((mask>0)&(hsv[...,2]<95))[:,::-1]
    sb=a[np.argmin(np.linalg.norm(path-np.median(dark,axis=0),axis=1))] if len(dark)>15 else .3*a[-1]
    border=lambda q: q[0]<7 or q[0]>632 or q[1]<7 or q[1]>472
    if sb>a[-1]/2 and not border(path[0]):
        path,X,a,sb=path[::-1],X[::-1],(a[-1]-a)[::-1],a[-1]-sb
    elif sb>a[-1]/2:
        path,X,a,sb=path[::-1],X[::-1],(a[-1]-a)[::-1],a[-1]-sb
    cut=[border(path[0]),border(path[-1])]
    # the geodesic path runs to the outermost pixels: trim the end caps
    a0=0 if cut[0] else P['trim']; a1=a[-1]-(0 if cut[1] else P['trim'])
    dtm=cv2.distanceTransform(cv2.morphologyEx((mask>0).astype(np.uint8),cv2.MORPH_CLOSE,np.ones((3,3),np.uint8)),cv2.DIST_L2,5)
    q=np.round(path).astype(int); dmax=cv2.dilate(dtm,np.ones((3,3),np.uint8))
    width=dmax[q[:,1].clip(0,479),q[:,0].clip(0,639)]*cam.project(X)[1]/cam.f
    keep=(a>=a0)&(a<=a1); a_full,X_full=a,X
    X=np.stack([np.interp(np.r_[a0,a[keep],a1],a,X[:,k]) for k in range(3)],1)
    width=np.interp(np.r_[a0,a[keep],a1],a,width); a=np.r_[a0,a[keep],a1]-a0; sb=sb-a0
    Lv=a[-1]
    if any(cut): L=max(P['L'],Lv)
    else: L=float(np.clip(Lv+P['lext'],.24,.33))
    ext=L-Lv
    s0=ext if cut[0] and not cut[1] else (0 if cut[1] else ext/2)
    s=np.linspace(0,L,N)-s0      # arc length on the visible path
    Y=np.stack([np.interp(s,a,X[:,k]) for k in range(3)],1)
    for end,sel in ((0,s<0),(-1,s>Lv)):
        j=np.searchsorted(a,.03) if end==0 else np.searchsorted(a,Lv-.03)
        tg=X[end]-X[min(j,len(X)-1)]; tg[2]=0; tg/=np.linalg.norm(tg)+1e-9
        over=-s[sel] if end==0 else s[sel]-Lv
        Y[sel]=X[end]+over[:,None]*tg
    # physical profile: end tassels, knots and the bead
    sp=np.linspace(0,L,N); sbead=float(np.clip(sb+s0,.06,.14))
    rad=np.full(N,P['r_rope']); mass=np.ones(N)
    for c,half,r,m in ((.008,.009,P['r_knot'],P['m_knot']),(P['s_knot1'],.006,P['r_knot'],P['m_knot']),
                       (L-.075,.006,P['r_knot'],P['m_knot']),(L-.012,.009,P['r_knot'],P['m_knot']),
                       (sbead,.006,P['r_bead'],P['m_bead'])):
        sel=np.abs(sp-c)<=half; rad[sel]=r; mass[sel]=m
    bead=np.abs(sp-sbead)<=.0065
    Y[:,2]=ztab+rad
    # drawn radius: measured in the first frame where the rope is seen there, else the physical one
    seen=(s>=0)&(s<=Lv)
    vr=np.where(seen,np.clip(np.interp(s,a,width),.0028,.012),rad)
    vr=(1-P['wmeas'])*rad+P['wmeas']*vr
    return Y,rad,1/mass,np.linalg.norm(np.diff(Y,axis=0),axis=1).clip(.5*L/(N-1),1.2*L/(N-1)),bead,vr

# ---------------- physics ----------------
def load_engine():
    so=os.path.join(HERE,'engine.so')
    try: lib=ctypes.CDLL(so)
    except OSError:
        so=os.path.join(tempfile.mkdtemp(),'engine.so')
        subprocess.check_call(['g++','-O3','-ffast-math','-shared','-fPIC',os.path.join(HERE,'engine.cpp'),'-o',so])
        lib=ctypes.CDLL(so)
    return lib
def ptr(a): return a.ctypes.data_as(ctypes.c_void_p)
def simulate(img,mask,rob,P,cam):
    X0,rad,invm,rest,bead,vr=init_rope(img,mask,P,cam)
    T=len(rob['t']); every=int(P['every']); dtf=float(np.median(np.diff(rob['t']))) if T>1 else .1
    n=(T-1)*every+1
    k=np.arange(n)/every+CAL['lag']+P['lag']
    K=kinematics(interp(rob['joints'].astype(float),k),interp(rob['gripper'].astype(float),k),P)
    caps,crad=gripper_capsules(K,P)
    caps=np.ascontiguousarray(caps); crad=np.ascontiguousarray(crad)
    out=np.zeros((T,N,3)); x=np.ascontiguousarray(X0.copy())
    d=ctypes.c_double
    load_engine().simulate(N,ptr(x),ptr(rad),ptr(invm),ptr(rest),n,d(dtf/every),caps.shape[1],ptr(caps),ptr(crad),
        d(CAL['zp']+P['dzt']),d(P['mu_t']),d(P['mu_f']),d(P['bend']),d(P['damp']),d(P['soft']),int(P['iters']),every,ptr(out))
    return out,rad,bead,vr

# ---------------- visible silhouette ----------------
def spheres(A,B,ra,rb,step=.0025):
    n=max(2,int(np.linalg.norm(B-A)/step)+1); w=np.linspace(0,1,n)[:,None]
    return A+(B-A)*w, ra+(rb-ra)*w[:,0]
def rope_mask(X,rad,cam,caps,crad,vis):
    pts=[];rr=[];lab=[]
    for i in range(len(X)-1):
        p,r=spheres(X[i],X[i+1],rad[i]*vis,rad[i+1]*vis); pts.append(p);rr.append(r);lab+=[1]*len(r)
    for c in range(len(crad)):
        p,r=spheres(caps[c,0],caps[c,1],crad[c,0],crad[c,1]); pts.append(p);rr.append(r);lab+=[0]*len(r)
    pts=np.concatenate(pts);rr=np.concatenate(rr);lab=np.array(lab)
    q,z=cam.project(pts)
    pr=cam.f*rr/np.maximum(z,.02)
    order=np.argsort(-z)
    img=np.zeros((480,640),np.uint8)
    q8=np.round(np.clip(q,-3000,3000)*8).astype(int); pr8=np.round(np.clip(pr,0,400)*8).astype(int)
    for i in order:
        if z[i]>.04: cv2.circle(img,(int(q8[i,0]),int(q8[i,1])),int(pr8[i]),int(lab[i]),-1,8,3)
    return img.astype(bool)

def run(IN,P=PARAMS,frames=None):
    img=cv2.imread(os.path.join(IN,'first.png'))
    mask=cv2.imread(os.path.join(IN,'mask_rope.png'),0)
    rob=dict(np.load(os.path.join(IN,'robot.npz')))
    cam=recorded_camera()
    X,rad,bead,vr=simulate(img,mask,rob,P,cam)
    T=len(X)
    K=kinematics(interp(rob['joints'].astype(float),np.arange(T)+CAL['lag']+P['lag']),
                 interp(rob['gripper'].astype(float),np.arange(T)+CAL['lag']+P['lag']),P)
    caps,crad=gripper_capsules(K,P)
    idx=range(T) if frames is None else frames
    M=np.stack([rope_mask(X[i],vr,cam,caps[i],crad,P['vis']) for i in idx])
    return dict(img=img,mask=mask,X=X,rad=rad,vr=vr,bead=bead,K=K,caps=caps,crad=crad,M=M,cam=cam)

if __name__=='__main__':
    IN,OUT=sys.argv[1],sys.argv[2]; os.makedirs(OUT,exist_ok=True)
    res=run(IN)
    np.savez_compressed(os.path.join(OUT,'masks.npz'),rope=res['M'])
    if '--render' in sys.argv:
        sys.path.insert(0,HERE)
        import render
        render.render(res,OUT,PARAMS)
