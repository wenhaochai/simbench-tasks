"""camera.mp4: robot and mug drawn into the first photo (tree and mat from the photo, depth from the model). novel.mp4: all drawn."""
import numpy as np, cv2, imageio_ffmpeg
import geom as G, raster
from sim import world
LIGHT=np.array([-.35,-.45,.85]);LIGHT/=np.linalg.norm(LIGHT)
SUN=np.array([.12,.10,-1.])      # direction the soft shadows fall
def writer(path,fps):
    w=imageio_ffmpeg.write_frames(path,(640,360),fps=fps,quality=8,macro_block_size=1,output_params=['-threads','1']);w.send(None);return w
def shadow(cam,W,h):
    im=np.zeros((cam.H,cam.W),np.uint8)
    for n,V,T,c in W:
        if n not in('mug','arm','trunk','base'):continue
        V=V[V[:,2]>G.Z0-.01]
        if len(V)<3 or V[:,2].min()>.75:continue
        X=V+SUN*((V[:,2]-G.Z0)/-SUN[2])[:,None];Y=cam.cam(X)
        if (Y[:,2]<.1).any():continue
        q=np.clip(cam.pix(Y),-3000,3000).astype(np.float32);cv2.fillConvexPoly(im,cv2.convexHull(q).astype(np.int32),255)
    return cv2.GaussianBlur(im.astype(np.float32)/255,(0,0),h)
def plate(img,mask,L,pose):
    """first photo without the mug and the moving arm"""
    z=np.zeros((360,640));ids=np.zeros((360,640),np.uint8);cam=raster.Cam(G.R_CAM,G.T_CAM,G.F)
    raster.draw(cam,[(v,t,c,1) for (n,v,t,c),d in zip(world(L,pose),L) if n=='arm' and d[0]!='a1'],z,ids)
    a=cv2.dilate(ids,np.ones((15,15)));m=cv2.dilate((mask>0).astype(np.uint8),cv2.getStructuringElement(2,(23,23)))
    # mug: a patch of mat from beside it, matched in brightness and feathered in
    tree=np.zeros((360,640),np.uint8);raster.draw(cam,[(v,t,c,1) for n,v,t,c in world(L,pose) if n in('base','trunk','branch')],np.zeros((360,640)),tree)
    bad=cv2.dilate(((mask>0)|(tree>0)|(ids>0)).astype(np.uint8),np.ones((9,9)))>0
    ys,xs=np.nonzero(m);x0,x1,y0,y1=xs.min(),xs.max()+1,ys.min(),ys.max()+1;ring=(cv2.dilate(m,np.ones((9,9)))>0)&(m==0);best=None
    X0,X1,Y0,Y1=max(x0-6,0),min(x1+6,640),max(y0-6,0),min(y1+6,360);r=ring[Y0:Y1,X0:X1];mm=m[Y0:Y1,X0:X1]>0
    for dx in range(-160,161,8):
        for dy in range(-60,61,6):
            if X0+dx<0 or X1+dx>640 or Y0+dy<0 or Y1+dy>360 or bad[Y0+dy:Y1+dy,X0+dx:X1+dx][mm|r].any():continue
            p=img[Y0+dy:Y1+dy,X0+dx:X1+dx].astype(float);d=(img[Y0:Y1,X0:X1]-p)[r];e=np.abs(d-np.median(d,0)).mean()+.2*np.abs(np.median(d,0)).mean()+.01*(abs(dx)+abs(dy))
            if best is None or e<best[0]:best=(e,p+np.median(d,0))
    bg=img.astype(float)
    if best is not None:
        w=cv2.GaussianBlur(mm.astype(np.float32),(0,0),2.5)[...,None];w=np.clip(w*1.6-.3,0,1);bg[Y0:Y1,X0:X1]=bg[Y0:Y1,X0:X1]*(1-w)+best[1]*w
        bg=np.clip(bg,0,255).astype(np.uint8)
    else: bg=cv2.inpaint(img,m,5,cv2.INPAINT_TELEA)
    return cv2.inpaint(bg,a,5,cv2.INPAINT_TELEA) if a.any() else bg
def quad(P): P=np.array(P,float);return P,np.array([[0,1,2],[0,2,3]])
def static():
    z=G.Z0;S=[]
    S.append((*quad([[-2.4,-1.4,-.7],[1.2,-1.4,-.7],[1.2,1.4,-.7],[-2.4,1.4,-.7]]),(196,196,194)))
    b=G.box((-1.5,-.80,-.05),(.32,.75,.0));S.append((*b,G.TABLE))
    n=8;xs=np.linspace(-1.42,-.17,n+1);ys=np.linspace(-.74,.66,n+1)
    for i in range(n):
        for j in range(n):
            k=(i+j)%2*5;S.append((*quad([[xs[i],ys[j],z],[xs[i+1],ys[j],z],[xs[i+1],ys[j+1],z],[xs[i],ys[j+1],z]]),tuple(c+k for c in G.MAT)))
    for x in (-1.42,.24):
        for y in (-.72,.67): S.append((*G.box((x-.03,y-.03,-.7),(x+.03,y+.03,-.05)),(80,55,35)))
    return S
def frame(cam,bg,zb,W,skip,blur):
    img=bg.copy();z=zb.copy();s=shadow(cam,[w for w in W if w[0] not in skip],blur)[...,None]
    img=img*(1-.33*s*(zb_floor(cam,zb)[...,None]))
    raster.draw(cam,[(v,t,c,1) for n,v,t,c in W if n!='fill' and n not in skip],z,None,img,LIGHT,window=None)
    return np.clip(img,0,255).astype(np.uint8)
_fl={}
def zb_floor(cam,zb):
    k=id(cam)
    if k not in _fl:
        z=np.zeros((cam.H,cam.W));V,T=quad([[-1.5,-.8,G.Z0],[.3,-.8,G.Z0],[.3,.75,G.Z0],[-1.5,.75,G.Z0]]);raster.draw(cam,[(V,T,0,1)],z)
        _fl[k]=((z>0)&(np.abs(z-zb)<.03)|((z>0)&(zb==0))).astype(np.float32)
    return _fl[k]
def render(L,poses,img,mask,OUT,fps,only=None):
    g=np.median(img[cv2.erode((mask>0).astype(np.uint8),np.ones((5,5)))>0],0);L=[(b,n,V,T,(tuple(np.minimum(g*1.02,255)) if c!=G.RIM else tuple(g+(255-g)*.35)) if n=='mug' else c) for b,n,V,T,c in L]
    ss=2;tree=('base','trunk','branch');up=lambda i:cv2.resize(i,None,fx=ss,fy=ss,interpolation=cv2.INTER_CUBIC).astype(np.float32)
    dn=lambda i:cv2.resize(i,(640,360),interpolation=cv2.INTER_AREA)
    c1=raster.Cam(G.R_CAM,G.T_CAM,G.F,ss=ss);bg=up(plate(img,mask,L,poses[0]));z1=np.zeros((c1.H,c1.W))
    raster.draw(c1,[(v,t,c,1) for n,v,t,c in world(L,poses[0]) if n in tree],z1)
    R,t=raster.lookat((.06,-1.06,.56),(-.48,-.27,.18));c2=raster.Cam(R,t,450.,ss=ss);z2=np.zeros((c2.H,c2.W));b2=np.full((c2.H,c2.W,3),(222,220,218),np.float32)
    raster.draw(c2,[(v,t_,c,1) for v,t_,c in static()],z2,None,b2,np.array([0,0,1.]))
    todo=range(len(poses)) if only is None else only
    if only is None: w1=writer(OUT+'/camera.mp4',fps);w2=writer(OUT+'/novel.mp4',fps)
    F=[]
    for i in todo:
        W=list(world(L,poses[i]));a=dn(frame(c1,bg,z1,W,tree,9*ss/2));b=dn(frame(c2,b2,z2,W,(),7*ss/2))
        if only is None:w1.send(a[...,::-1].tobytes());w2.send(b[...,::-1].tobytes())
        else:F.append((a,b))
    if only is None:w1.close();w2.close()
    return F
