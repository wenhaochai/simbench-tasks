"""Colour rendering of the simulated scene: textured table, foam, arms, shadows of one lamp."""
import numpy as np, cv2
import scene, raster
from scene import Camera, cyl, box, ZT, HAND
LIGHT=np.array([1.67,.41,2.0])                       # lamp, from the shadow of the upright box
def look(p,t,f,w,h,ss,up=(0,0,1)):
    z=np.array(t,float)-p;z/=np.linalg.norm(z);x=np.cross(z,up);x/=np.linalg.norm(x);return Camera(np.stack([x,np.cross(z,x),z],1),p,f,0,w,h,ss)
def rays(cam):
    u,v=np.meshgrid((np.arange(cam.w*cam.ss)+.5)/cam.ss,(np.arange(cam.h*cam.ss)+.5)/cam.ss)
    d=np.stack([(u-cam.w/2)/cam.f,(v-cam.h/2)/cam.f],-1);x=d.copy()
    for _ in range(8): x=d/(1+cam.k1*np.minimum((x**2).sum(-1,keepdims=True),1.5))
    return np.concatenate([x,np.ones(x.shape[:2]+(1,))],-1).astype(np.float32)@cam.R.T.astype(np.float32)
def cables(s):
    """Loose cable loops at the wrist (drawn only)."""
    o=[]
    for a,b,h in (([.0,.02,.05],[.05,.035,.05],.07),([-.01,-.02,.05],[.06,-.02,.045],.06)):
        a,b=np.array(a),np.array(b);u=np.linspace(0,1,9)[:,None];P=a+(b-a)*u+np.array([0,.35*h*(1 if a[1]>0 else -1),h])*(4*u*(1-u))
        o+=[cyl(f'{s}5',P[i],P[i+1],.0028,(.05,.06,.065),n=5) for i in range(8)]
    return o
def frame_parts():
    """Black aluminium rails around the table (needed for the second view only)."""
    C=(.05,.06,.065);o=[];z=ZT
    for x in (-.02,.04,.86,.92): o.append(box('w',(x-.011,-.42,z),(x+.011,.40,z+.022),C))
    for y in (.40,-.42): o.append(box('w',(-.03,y-.011,z),(.93,y+.011,z+.022),C))
    return o
class Renderer:
    def __init__(s,bg,ss=2):
        s.bg=bg.astype(np.float32);s.ss=ss;s.foam=scene.foam_parts();s.real=scene.real_camera(ss)
        s.robot=scene.robot_parts('l')+scene.robot_parts('r')+cables('l')+cables('r')
        s.lc=look(LIGHT,(.45,0,.05),1440,1600,1600,1)
        s.frame=frame_parts()
        s.novel=look(np.array([.62,-1.02,.62]),(.44,.03,.10),560,640,480,ss)
        s.R={};s.tex=s.table_texture()
    def table_texture(s):
        """The table seen from above (1.5 mm per pixel), sampled from the background still through the camera model."""
        x=np.arange(-.12,1.02,.0015);y=np.arange(.44,-.46,-.0015);X=np.stack([*np.meshgrid(x,y),np.full((len(y),len(x)),ZT)],-1)
        uv,_=scene.real_camera().project(X);t=cv2.remap(s.bg,uv[...,0].astype(np.float32)-.5,uv[...,1].astype(np.float32)-.5,cv2.INTER_LINEAR)
        l=t.max(-1);bad=cv2.dilate(((l<75)|(t[...,0]>t[...,2]*1.08)).astype(np.uint8),np.ones((7,7)))    # rails, bases, cloth -> wood
        clean=np.where(bad[...,None]>0,np.nan,t);row=np.nanmedian(clean,1,keepdims=True);ok=np.isfinite(row[:,0,0]);j=np.arange(len(row));row=row[j[ok][np.abs(j[:,None]-j[ok][None]).argmin(1)]]
        t=np.where(bad[...,None]>0,row,t).astype(np.float32);b=np.flatnonzero((bad>0).mean(1)<.5);a,z=b[0],b[-1];j=np.arange(len(t))
        j=np.where(j<a,2*a-j,np.where(j>z,2*z-j,j));return t[j]                   # rows hidden by the rails: mirrored planks
    def shadow_map(s,poses,k): return raster.draw(s.lc,s.foam+s.robot,poses,k,cull=False)[0]
    def lit(s,X,sm):
        uv,z=s.lc.project(X);i=np.clip(uv,0,1599).astype(int);d=sm[i[...,1],i[...,0]]
        return (1/np.maximum(z,.1)>d-.0035).astype(np.float32)
    def image(s,name,poses,k,sm):
        cam=getattr(s,name)
        if name not in s.R: s.R[name]=rays(cam)
        D=s.R[name];parts=s.foam+s.robot+(s.frame if name=='novel' else [])
        zb,ib,F=raster.draw(cam,parts,poses,k);hit=ib>=0
        # table / background
        t=(ZT-cam.p[2])/np.minimum(D[...,2],-1e-3);T=cam.p.astype(np.float32)+D*t[...,None]
        L=cv2.GaussianBlur(s.lit(T,sm),(0,0),2.2*s.ss/2)
        if name=='real':
            img=cv2.resize(s.bg,None,fx=s.ss,fy=s.ss,interpolation=cv2.INTER_LINEAR)
            on=np.clip((img.max(-1)-60)/40,0,1)*((T[...,0]>-.09)&(T[...,0]<1.)&(T[...,1]<.43)&(T[...,1]>-.44))
        else:
            v=np.linspace(0,1,D.shape[0])[:,None,None];img=np.broadcast_to(np.array([34.,30,10])*(.5+.8*v),D.shape).copy()
            fl=(D[...,2]<-1e-3)&(T[...,1]>-1.2)&(T[...,1]<.62)&(T[...,0]>-.35)&(T[...,0]<1.25);img[fl]=[205,190,95]
            on=((T[...,0]>-.10)&(T[...,0]<1.0)&(T[...,1]<.42)&(T[...,1]>-.44)&(D[...,2]<-1e-3)).astype(np.float32)
            u=((T[...,0]+.12)/.0015).astype(np.float32);w=((.44-T[...,1])/.0015).astype(np.float32)
            img=np.where(on[...,None]>0,cv2.remap(s.tex,u,w,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE),img)
        img=img*(1-(on*(1-L))[...,None]*(1-np.array([.62,.60,.53])))
        # bodies
        cols=np.zeros((len(F)+1,3),np.float32);N=np.zeros((len(F)+1,3),np.float32);kind=np.zeros(len(F)+1,np.int8)
        for i,(p,_,n) in enumerate(F): cols[i]=p.col;N[i]=n;kind[i]=p.tag=='foam'
        y,x=np.nonzero(hit);i=ib[y,x];X=cam.p.astype(np.float32)+D[y,x]/zb[y,x][:,None]
        l=LIGHT-X;l/=np.linalg.norm(l,axis=1,keepdims=True);ndl=np.clip((N[i]*l).sum(1),0,1)
        S=np.ones(hit.shape,np.float32);S[y,x]=s.lit((X+N[i]*.005)[None],sm)[0];S=cv2.GaussianBlur(S,(0,0),1.2*s.ss/2)[y,x]
        up=.5+.5*N[i][:,2]
        amb=np.array([128,118,96],np.float32)+np.array([52,34,8],np.float32)*up[:,None]
        fo=np.minimum(amb+(ndl*S)[:,None]*np.array([190,205,235],np.float32),251)
        ro=cols[i][:,::-1]*(95+up*110+ndl*S*150)[:,None]
        c=np.where(kind[i][:,None]>0,fo,ro)
        # openings in the floor of the foam: the dark table shows through
        ff=kind[i]>0
        if ff.any():
            o,M=poses['foam'][0][k],poses['foam'][1][k];b=(X-o)@M
            for x0,x1,y0,y1 in scene.HOLES:
                h=ff&(np.abs(b[:,2]-.022)<.002)&(b[:,0]>x0)&(b[:,0]<x1)&(b[:,1]>y0)&(b[:,1]<y1);c[h]=[72,78,84]
                h=ff&(np.abs(b[:,2])<.002)&(b[:,0]>x0)&(b[:,0]<x1)&(b[:,1]>y0)&(b[:,1]<y1);c[h]=[120,112,95]
        img[y,x]=c
        return np.clip(cv2.resize(img.astype(np.float32),(cam.w,cam.h),interpolation=cv2.INTER_AREA),0,255).astype(np.uint8)
