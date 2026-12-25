"""Start pose of the box (x, y, yaw on the table): the drawn outline of the closed door is fitted to mask_door.png."""
import numpy as np, cv2
from scipy.optimize import least_squares
from model import *
from geom import scene_meshes
from raster import Raster

class PoseFit:
    def __init__(s, cal, mask, ph=PHYS):
        s.cal=cal; Vs=[];Fs=[];own=[];o=0; dr=np.array([0,cal.dim['vp'],cal.dim['np']])
        for n,b,V,F in scene_meshes(cal,ph):
            if n in('top','sideN','sideF','divider','door'):
                Vs.append(V+(dr if b=='door' else 0)); Fs.append(F+o); o+=len(V); own+=[n=='door']*len(F)
        s.V=np.concatenate(Vs); s.F=np.concatenate(Fs); s.own=np.array(own)
        c=max(cv2.findContours(mask.astype(np.uint8),0,cv2.CHAIN_APPROX_NONE)[0],key=len)[:,0].astype(float)
        x0,x1=c[:,0].min(),c[:,0].max(); y0,y1=c[:,1].min(),c[:,1].max()
        keep=~((c[:,0]>x0+.52*(x1-x0))&(c[:,1]<y0+.52*(y1-y0)))        # the strap hides the upper right part of the outline
        s.c=c[keep][::2]; s.o=np.array([max(x0-25,0),max(y0-25,0)]).round(); s.R=Raster(int(2*(x1+25-s.o[0])),int(2*(y1+25-s.o[1]))); s.c=s.c-s.o
    def mask(s, p):
        P=s.cal.project(s.V@box_R(p[2]).T+np.array([p[0],p[1],0])); P[:,:2]=(P[:,:2]-s.o)*2+.5
        tri,_,_=s.R.draw(P,s.F); return (tri>=0)&s.own[tri]
    def res(s, p):
        m=s.mask(p).astype(np.uint8)
        if m.sum()<200: return np.full(len(s.c),50.)
        D_=cv2.distanceTransform(1-m,cv2.DIST_L2,5)-cv2.distanceTransform(m,cv2.DIST_L2,5)
        return cv2.remap(D_.astype(np.float32),(s.c[:,:1].T*2+.5).astype(np.float32),(s.c[:,1:].T*2+.5).astype(np.float32),1)[0].astype(float)/2
def fit_pose(cal, mask, ph=PHYS, full=False):
    P=PoseFit(cal,mask,ph); best=None
    for yaw in(-3.22,-3.4,-3.05):
        if best is not None and best[1]<1.5*1.5*len(best[2]): break       # rms below 1.5 px: found
        x=np.array([.125,-.24,yaw]); lam=1e-2; f=P.res(x); w=lambda f:1/np.sqrt(1+(f/2)**2); c=np.sum(w(f)*f*f)
        for it in range(25):
            h=[.0008,.0008,.003]; Jm=np.stack([(P.res(x+np.eye(3)[j]*h[j])-P.res(x-np.eye(3)[j]*h[j]))/(2*h[j]) for j in range(3)],1); W=w(f)[:,None]
            A=(Jm*W).T@Jm; g=(Jm*W).T@f; ok=False
            for l in(lam,lam*10,lam*100,lam*1000):
                y=x-np.linalg.solve(A+np.diag(np.diag(A)*l+1e-6),g); fy=P.res(y); cy=np.sum(w(fy)*fy*fy)
                if cy<c-1e-3: ok=True; break
            if not ok: break
            done=np.abs(y-x).max()<1e-4; x,f,c,lam=y,fy,cy,l/10
            if done: break
        if best is None or c<best[1]: best=(x,c,f)
    best[0][:]+=np.array(ph['pose_bias'])      # mask_door.png sits ~0.6 px off the masks of the later frames
    return best if full else best[0]
