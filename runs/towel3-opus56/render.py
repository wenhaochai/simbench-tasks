"""Pictures of the simulated scene. Only the first frame is used as a source of colour."""
import numpy as np, cv2
from model import *
from robot import *
LIGHT=np.array(PAR['light'])
SS=2
def cloth_tris(x):return x.reshape(-1,3)[quads(*x.shape[:2])]
def view_mask(cam,x,rob,k):
    """visible part of the towel in frame k"""
    b=Buf(na=1);t=cloth_tris(x);b.draw(cam.proj(t),np.zeros((len(t),3,1)),np.ones(len(t)))
    T,_,_=subdivide(*arms_mesh(rob,k));b.draw(cam.proj(T),np.zeros((len(T),3,1)),np.full(len(T),2));return b.i==1
def smooth_fill(im,hole):
    """fill holes by a multi-scale weighted mean of the known pixels"""
    out=im.astype(np.float32).copy();w=(~hole).astype(np.float32);lev=[(out*w[...,None],w)]
    while min(lev[-1][1].shape)>4:
        a,b=lev[-1];lev.append((cv2.resize(a,None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA),cv2.resize(b,None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA)))
    f=None
    for a,b in lev[::-1]:
        c=a/np.maximum(b,1e-6)[...,None]
        if f is None:f=c;continue
        f=cv2.GaussianBlur(cv2.resize(f,(a.shape[1],a.shape[0]),interpolation=cv2.INTER_LINEAR),(3,3),0);m=np.clip(b,0,1)[...,None];f=m*c+(1-m)*f
    f=cv2.GaussianBlur(f,(0,0),5);m=cv2.GaussianBlur(cv2.dilate(hole.astype(np.uint8),np.ones((25,25))).astype(np.float32),(0,0),6)
    m=np.maximum(m,hole)[...,None];return out*(1-m)+f*m
def plate(first,mask,rob):
    """the empty table: first frame without towel and arms"""
    b=Buf(na=1);T,_,_=subdivide(*arms_mesh(rob,0));b.draw(CAM.proj(T),np.zeros((len(T),3,1)),np.ones(len(T)))
    dark=(first.max(2)<95).astype(np.uint8);side=np.zeros((H,W),np.uint8);side[200:466,:138]=1;side[200:466,518:]=1
    rb=((b.i>0)|((dark>0)&(side>0))).astype(np.uint8);rb[466:]=0
    rb=cv2.dilate(cv2.morphologyEx(rb,cv2.MORPH_CLOSE,np.ones((9,9))),np.ones((13,13)))
    rb|=side;rb[466:]=0
    tw=cv2.dilate((mask>0).astype(np.uint8),np.ones((17,17)))
    hole=(rb|tw)>0;p=smooth_fill(first,hole)
    # the straight seam of the table goes on under the towel
    g=cv2.cvtColor(first,cv2.COLOR_BGR2GRAY).astype(np.float32);pts=[]
    for y in range(4,455,3):
        if hole[y,300:350].any():continue
        r=g[y,300:350];q=r-cv2.blur(r[None],(15,1))[0];i=int(np.argmin(q))
        if q[i]<-8:pts.append((300+i,y))
    if len(pts)>12:
        pts=np.array(pts,float);c=np.polyfit(pts[:,1],pts[:,0],1)
        for _ in range(3):
            e=np.abs(np.polyval(c,pts[:,1])-pts[:,0]);ok=e<max(2,np.median(e)*2);c=np.polyfit(pts[ok,1],pts[ok,0],1)
        yy,xx=np.mgrid[0:H,0:W];d=np.exp(-((xx-np.polyval(c,yy))/1.1)**2)*hole*(yy<460);p-=55*d[...,None]
    rng=np.random.default_rng(0);p+=(cv2.GaussianBlur(rng.normal(0,3.,(H,W)),(0,0),.8)*hole)[...,None]
    return np.clip(p,0,255).astype(np.uint8)
def shadow(cam,tris,w,h,sc,blur):
    if sc>1:return cv2.resize(shadow(cam,tris,w//sc,h//sc,1,blur/sc),(w,h),interpolation=cv2.INTER_LINEAR)
    """soft shadow on the table plane, by projection from the lamp"""
    P=tris.copy();z=np.clip(P[...,2:],0,LIGHT[2]*.8);Q=LIGHT+(P-LIGHT)*(LIGHT[2]/(LIGHT[2]-z));Q[...,2]=0
    v=cam.proj(Q);m=np.zeros((h,w),np.uint8);ok=np.isfinite(v).all((1,2))&(np.abs(v[...,:2])<4000).all((1,2))
    pts=np.round((v[ok,:,:2]*sc+(sc-1)/2)*16).astype(np.int32)
    for q in pts:cv2.fillConvexPoly(m,q,255,cv2.LINE_8,4)
    return cv2.GaussianBlur(m,(0,0),blur).astype(np.float32)/255
class Renderer:
    def __init__(s,first,mask,rob,x):
        s.rob=rob;s.first=first;s.x0=x[0];s.plate=plate(first,mask,rob);F=quads(*x[0].shape[:2]);s.F=F
        uv=CAM.proj(x[0].reshape(-1,3))[:,:2];c=uv.mean(0);d=c-uv;s.uv=uv+d/np.linalg.norm(d,axis=1)[:,None]*1.5
        g=np.arange(x[0].shape[0]*x[0].shape[1])
        s.tex=cv2.cvtColor(first,cv2.COLOR_BGR2BGR555) if 0 else first
    def table(s,cam,w,h,sc):
        yy,xx=np.mgrid[0:h,0:w].astype(np.float64);uv=np.stack([(xx-(sc-1)/2)/sc,(yy-(sc-1)/2)/sc],-1)
        if cam is CAM:return cv2.remap(s.plate,uv[...,0].astype(np.float32),uv[...,1].astype(np.float32),cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
        n=(uv-[cam.cx,cam.cy])/cam.f;d=np.concatenate([n,np.ones(n.shape[:-1]+(1,))],-1)@cam.R.T
        P=cam.p+d*(-cam.p[2]/np.minimum(d[...,2:],-1e-3));q=CAM.proj(P);q=np.nan_to_num(q,nan=-1e4)
        clean=smooth_fill(s.plate,np.r_[np.zeros((440,W),bool),np.ones((H-440,W),bool)]).astype(np.uint8)
        t=cv2.remap(clean,q[...,0].astype(np.float32),q[...,1].astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
        base=np.array([150,155,155],np.float32);o=np.maximum(np.maximum(-q[...,0],q[...,0]-W+1),np.maximum(-q[...,1],q[...,1]-440)).clip(0,None)
        a=np.exp(-o/60.)[...,None].astype(np.float32);t=a*t+(1-a)*base
        far=(d[...,2]>-1e-3)|(np.linalg.norm(P[...,:2]-[.4,-.3],axis=-1)>3.2);t[far]=(120,116,112);return t
    def frame(s,cam,x,k,w=W,h=H):
        sc=SS;b=Buf(w*sc,h*sc,6);S=lambda t:cam.proj(t)*[sc,sc,1]+[(sc-1)/2,(sc-1)/2,0]
        P=x.reshape(-1,3);t=P[s.F];fn=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);vn=np.zeros_like(P)
        for i in range(3):np.add.at(vn,s.F[:,i],fn)
        vn/=np.linalg.norm(vn,axis=1)[:,None]+1e-12
        tt=S(t);b.draw(tt,np.concatenate([s.uv[s.F],vn[s.F],np.broadcast_to(t[...,2:],t.shape[:2]+(1,))],-1),np.ones(len(t)))
        T,C,N=subdivide(*arms_mesh(s.rob,k));ctr=T.mean(1);L_=LIGHT-ctr;L_/=np.linalg.norm(L_,axis=1)[:,None];E=cam.p-ctr;E/=np.linalg.norm(E,axis=1)[:,None]
        N=np.where((N*E).sum(1)[:,None]<0,-N,N);hv=L_+E;hv/=np.linalg.norm(hv,axis=1)[:,None]
        c=C*(.62+.42*np.clip((N*L_).sum(1),0,1)+.12*np.clip(N[:,2],0,1))[:,None]+22*np.clip((N*hv).sum(1),0,1)[:,None]**24
        b.draw(S(T),np.repeat(np.concatenate([c,np.zeros((len(c),3))],1)[:,None],3,1),np.full(len(T),2))
        key=(id(cam),w,h)
        if not hasattr(s,'tc'):s.tc={}
        if key not in s.tc:s.tc[key]=s.table(cam,w*sc,h*sc,sc)
        im=s.tc[key].copy();sh=shadow(cam,T,w*sc,h*sc,sc,6*sc);sc2=shadow(cam,t,w*sc,h*sc,sc,2.0*sc);im*=(1-.5*np.maximum(sh,.7*sc2))[...,None]
        m=b.i==1;a=b.a;tx=cv2.remap(s.first,a[...,0],a[...,1],cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
        n=a[...,2:5];nl=np.linalg.norm(n,axis=-1)+1e-6;ld=LIGHT-[.55,-.25,0];ld=ld/np.linalg.norm(ld)
        yy,xx=np.mgrid[0:h*sc,0:w*sc];up=np.abs((n@ld.astype(np.float32))/nl);lam=.45+.55*np.clip(up/ld[2],0,1.12)
        lift_=np.clip(a[...,5]/.03,0,1);shc=1-.42*sh*(1-.6*lift_)
        im[m]=(tx*(lam*shc)[...,None])[m];r=b.i==2;im[r]=a[...,:3][r]
        # contact darkening along towel edges that lie over another layer
        z=b.z;e=np.zeros_like(z);e[:-1]=np.maximum(e[:-1],np.abs(z[1:]-z[:-1]));e[:,:-1]=np.maximum(e[:,:-1],np.abs(z[:,1:]-z[:,:-1]))
        ed=(e>.012)&m;ed=cv2.GaussianBlur(ed.astype(np.float32),(0,0),1.3*sc/2);im*=(1-.45*np.clip(ed*1.5,0,1)*m)[...,None]
        return cv2.resize(np.clip(im,0,255).astype(np.uint8),(w,h),interpolation=cv2.INTER_AREA)
def novel_cam():
    p=np.array(PAR['novel_p']);t=np.array(PAR['novel_t']);z=t-p;z/=np.linalg.norm(z);x=np.cross(z,[0,0,1.]);x/=np.linalg.norm(x)
    return Cam(np.stack([x,np.cross(z,x),z],1),p,PAR['novel_f'],319.5,239.5,0.)
