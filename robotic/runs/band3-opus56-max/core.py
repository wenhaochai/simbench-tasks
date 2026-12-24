"""One run of the band simulation: start state -> forces -> node positions per frame, and the visible mask of the band."""
import numpy as np,cv2,time
from scene import *
import engine
from start import start_state
PRM=dict(N=84,M=3,w=.0145,th=.0014,rho=.006,EA=9.,Ecross=1.5,Eshear=.5,EI=4e-6,GJ=4e-6,plast=1.,zeta=.12,drag=3.,mu_table=.45,mu_peg=.35,mu_jaw=.36,kn=500.,kn_jaw=1200.,gap=-.0002,dt=5.e-5,keys=10,sleep=.004,rest=1.0,lag=0.,dx=0.,dy=0.,dz=-.004,press=.006,knot=1.0,jaw_k=1000.,jaw_f=6.,jaw_c=.0008,wedge=.003)
def robot_cover(im):
    hsv=cv2.cvtColor(im,cv2.COLOR_BGR2HSV); c=(hsv[...,0]>110)&(hsv[...,0]<135)&(hsv[...,1]>90)&(hsv[...,2]>60); return cv2.morphologyEx(c.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((15,15)))>0
def shapes(p,solids):
    C=CAL; S=[dict(type=0,body=-1,data=[0,0,1,C['zt']],mu=p['mu_table'],kn=p['kn']),dict(type=0,body=-1,data=[-1,0,0,-C['xw']],mu=p['mu_table'],kn=p['kn'])]
    for y,z in C['pegs']:
        S.append(dict(type=1,body=-1,data=[(C['xc']+C['th']+C['xw'])/2+.02,y,z,(C['xw']-C['xc']-C['th'])/2+.02,C['r']],mu=p['mu_peg'],kn=p['kn']))
        S.append(dict(type=1,body=-1,data=[C['xc']+C['th']/2,y,z,C['th']/2,C['Rc']],mu=p['mu_peg'],kn=p['kn']))
    for l,(V,t,pl),_,touch in solids:
        if not touch: continue
        c=(V.max(0)+V.min(0))/2; S.append(dict(type=2,body=l,data=np.r_[c,np.linalg.norm(V-c,axis=1).max(),pl.ravel()],mu=p['mu_jaw'],kn=p['kn_jaw']))
    return S
def run(first,mask,rob,p=None,solids=None,X=None):
    p={**PRM,**(p or {})}; cam=Camera(); N,M,w=p['N'],p['M'],p['w']; solids=solids or arm_solids(p['gap'],p['wedge'])
    if X is None: X,ex,q,info=start_state(first,mask,cam,N,M,w,p['th'],robot_cover(first))
    else: X,ex=X
    ds=np.linalg.norm(np.roll(X,-1,1)-X,axis=-1); mid=ds.mean(0); s=mid.sum()/N; dw=w/(M-1); lw=np.ones(M); lw[0]=lw[-1]=.5; lw/=lw.sum()      # line weights
    l0=np.zeros((4,M,N)); ks=np.zeros((4,M,N)); k2=p['knot']*np.clip(ex/.003,0,1)
    q=p['plast']; l0[0]=(q*ds+(1-q)*mid)*p['rest']; ks[0]=p['EA']*lw[:,None]/s*(1+2*k2); l0[1,:-1]=dw; ks[1,:-1]=p['Ecross']*p['EA']*s/w/dw*.5
    d1=np.hypot(mid,dw); l0[2,:-1]=q*np.linalg.norm(np.roll(X,-1,1)[1:]-X[:-1],axis=-1)+(1-q)*d1; l0[3,:-1]=q*np.linalg.norm(np.roll(X,1,1)[1:]-X[:-1],axis=-1)+(1-q)*np.roll(d1,1); ks[2,:-1]=ks[3,:-1]=p['Eshear']*p['EA']/s*.5*lw[:-1,None]
    b=np.roll(X,1,1)-2*X+np.roll(X,-1,1); tn=np.roll(X,-1,1)-np.roll(X,1,1); wd=np.broadcast_to(X[-1]-X[0],X.shape); nn=np.cross(tn,wd); nn/=np.linalg.norm(nn,axis=-1,keepdims=True); k0=p['plast']*(b*nn).sum(-1); wu=wd/np.linalg.norm(wd,axis=-1,keepdims=True); k1=p['plast']*(b*wu).sum(-1)
    bk=np.repeat((p['EI']*lw[:,None]/s**3),N,1)*(1+3*k2); W2=X[-1]-X[0]; dW=np.roll(W2,-1,0)-W2; tm=np.roll(X[-1]+X[0],-1,0)-X[-1]-X[0]; nt=np.cross(tm,W2+np.roll(W2,-1,0)); nt/=np.linalg.norm(nt,axis=1)[:,None]; t0=p['plast']*(dW*nt).sum(1); kt=p['GJ']/w**2/s*(1+3*k2)
    mg=np.repeat(p['rho']*s*lw[:,None],N,1)*(1+k2); mi=np.maximum(mg,p.get('mscale',1.)*mg); rc=np.full((M,N),p['th']/2)
    dt=p['dt']; keys=p['keys']; nf=len(rob['t']); tf=float(np.median(np.diff(rob['t']))) if nf>1 else .1; tq=np.interp(np.arange((nf-1)*keys+1)/keys,np.arange(nf),rob['t']); A=poses_at(rob['t'],rob['joints'],rob['gripper'],tq+(CAL['lag']+p['lag'])*.1,p['press'],(p['dx'],p['dy'],p['dz']))
    kk=ks[0].max(); par=[dt,2*p['zeta']*np.sqrt(kk*mi.min()),2*.05*np.sqrt(bk.max()*mi.min()),9.81,p['drag'],p['EI']*s/dw**3*.3,p['kn'],.3,.25,.6,2*.05*np.sqrt(kt.max()*mg.min()),p['sleep'],p['jaw_k'],.03,2*np.sqrt(max(p['jaw_k'],1.)*.03),p['jaw_f'],6,5]
    js=np.clip(np.radians(JAW['span']/100*(np.interp(tq,rob['t'],rob['gripper'])-G_CLOSED))*.075,0,p['jaw_c'])    # how far the jaw can still close before the tips meet (75 mm from its axis)
    sub=int(np.ceil(tf/keys/dt-1e-9)); out,dg=engine.simulate(N,M,par,X.reshape(-1,3),l0,ks,k0,k1,bk,t0,kt,mi,mg,rc,shapes(p,solids),A[:,:,:3].reshape(len(A),7,12),js,tf/keys,sub,keys)
    return out,ex,A[::keys],dg,solids,p
# ---------------- pictures ----------------
def band_mesh(X,ex,th,w):
    """solid strip around the node sheet; the knot is drawn wider and thicker"""
    M,N=X.shape[:2]; t=np.roll(X,-1,1)-np.roll(X,1,1); wv=X[-1]-X[0]; wl=wv/(np.linalg.norm(wv,axis=-1,keepdims=True)+1e-12); Y=X.copy(); Y[0]-=wl*(ex)[:,None]; Y[-1]+=wl*(ex)[:,None]
    n=np.cross(t,np.broadcast_to(wl,t.shape)); n/=np.linalg.norm(n,axis=-1,keepdims=True)+1e-12; h=(th/2+ex*.9)[None,:,None]*n; V=np.concatenate([(Y+h).reshape(-1,3),(Y-h).reshape(-1,3)]); i=np.arange(N); j=(i+1)%N; T=[]
    q=lambda a,b,c,d:T.extend([np.stack([a,b,c],1),np.stack([a,c,d],1)])
    for o in(0,M*N):
        for l in range(M-1): q(o+l*N+i,o+l*N+j,o+(l+1)*N+j,o+(l+1)*N+i)
    for l in(0,M-1): q(l*N+i,l*N+j,M*N+l*N+j,M*N+l*N+i)
    return V,np.concatenate(T),np.concatenate([n.reshape(-1,3),-n.reshape(-1,3)])
def static_mesh():
    C=CAL; S=[]
    for y,z in C['pegs']: S.append(cyl([C['xc'],y,z],[C['xc']+C['th'],y,z],C['Rc'],48)); S.append(cyl([C['xc']+C['th'],y,z-.0015],[C['xw'],y,z-.0015],C['r']-.001,36))   # drawing only: slightly thinner and lower, because the tight band sinks 1-2 mm into the penalty contact
    return S
def occluders(cam,A,solids,static,s=1):
    """projected triangles of pegs (id 1) and arm (id 2) for one frame"""
    P=[];T=[];I=[];n=0
    for V,t,_ in static: P.append(cam(V));T.append(t+n);I.append(np.full(len(t),1));n+=len(V)
    for l,(V,t,_),_,_ in solids: P.append(cam(V@A[l,:3,:3].T+A[l,:3,3]));T.append(t+n);I.append(np.full(len(t),2));n+=len(V)
    return np.concatenate(P),np.concatenate(T),np.concatenate(I)
def masks(out,ex,A,solids,p,cam=None,idx=None):
    cam=cam or Camera(); st=static_mesh(); W,H=cam.size; R=np.zeros((len(out),H,W),bool)
    for f in (range(len(out)) if idx is None else idx):
        P,T,I=occluders(cam,A[f],solids,st); V,t,_=band_mesh(out[f],ex,p['th'],p['w']); _,ib,_=engine.raster(W,H,np.r_[P,cam(V)],np.r_[T,t+len(P)],np.r_[I,np.full(len(t),3)]); R[f]=ib==3
    return R
