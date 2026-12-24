"""Start state from the first frame: mug (x, y, yaw on the mat) from its mask, tree (x, y, yaw) from the wood pixels."""
import numpy as np, cv2
from scipy.optimize import least_squares
import geom as G
def pj(X): Y=X@G.R_CAM.T+G.T_CAM;return Y[:,:2]/Y[:,2:]*G.F+[320,180]
def onz(uv,z):
    d=np.array([(uv[0]-320)/G.F,(uv[1]-180)/G.F,1.])@G.R_CAM;o=-G.R_CAM.T@G.T_CAM;return o+d*(z-o[2])/d[2]
def sil(Vs,s,box,SC=4):
    x,y,yaw=s;c,q=np.cos(yaw),np.sin(yaw);R=np.array([[c,-q,0],[q,c,0],[0,0,1]]);x0,y0,x1,y1=box
    im=np.zeros(((y1-y0)*SC,(x1-x0)*SC),np.uint8)
    for V in Vs:
        p=(pj(V@R.T+[x,y,G.Z0])-[x0,y0])*SC-.5
        cv2.fillConvexPoly(im,cv2.convexHull((np.clip(p,-3000,3000)*16).astype(np.float32)).astype(np.int32),255,cv2.LINE_AA,4)
    return cv2.resize(im,None,fx=1/SC,fy=1/SC,interpolation=cv2.INTER_AREA).astype(np.float32)/255
def fit(Vs,T,W,box,starts):
    x0,y0,x1,y1=box;T=T[y0:y1,x0:x1].astype(np.float32);W=W[y0:y1,x0:x1].astype(np.float32)
    def res(s,b=1.2):
        e=(sil(Vs,s,box)-T)*W;return np.r_[cv2.GaussianBlur(e,(0,0),b).ravel(),cv2.GaussianBlur(e,(0,0),5)[::3,::3].ravel()*2]
    C=[(np.sum(res(s)**2),i) for i,s in enumerate(starts)];C.sort();best=None
    st=np.array([.0005,.0005,.01])
    jac=lambda s:np.stack([(res(s+np.eye(3)[i]*st[i])-res(s-np.eye(3)[i]*st[i]))/2/st[i] for i in range(3)],1)
    for _,i in C[:4]:
        r=least_squares(res,starts[i],jac=jac,x_scale=st,loss='soft_l1',f_scale=.2,max_nfev=25)
        if best is None or r.cost<best.cost:best=r
    return best.x,best.cost
def mug_start(mask):
    D=[d for d in G.drawables() if d[0]=='mug'];Vs=[d[2] for d in D]
    ys,xs=np.nonzero(mask);b=(max(xs.min()-15,0),max(ys.min()-15,0),min(xs.max()+16,640),min(ys.max()+16,360))
    c=onz((xs.mean(),ys.mean()),G.Z0+.04)
    S=[(c[0],c[1],a) for a in np.arange(0,2*np.pi,np.pi/8)]
    return fit(Vs,mask>0,np.ones(mask.shape),b,S)
def tree_start(img,mask,weight=False):
    # bright and yellowish = wood (brightness edges are sharp, the colour planes of the photo are not); bright and grey = not judged
    f=img.astype(int);v=f.max(2);d=f[...,2]-f[...,0];w=(v>148)&(d>14)&(f[...,1]>f[...,0]);dull=(v>140)&(d<=20)
    w=cv2.morphologyEx(w.astype(np.uint8),cv2.MORPH_OPEN,np.ones((2,2)))
    if not w.any(): return (np.array([-.64,-.0733,1.592]),np.inf,w) if not weight else None   # no tree seen: usual place
    n,l,st,_=cv2.connectedComponentsWithStats(w);k=1+np.argmax(st[1:,4])
    near=cv2.dilate((l==k).astype(np.uint8),np.ones((25,25)));w=w&near
    ys,xs=np.nonzero(w);b=(max(xs.min()-12,0),0,min(xs.max()+13,640),min(ys.max()+13,360))
    W=1-cv2.dilate(((mask>0)|(dull&~w.astype(bool))).astype(np.uint8),np.ones((3,3)))
    if weight:return w,W,b
    D=[d for d in G.drawables() if d[0]=='tree'];Vs=[d[2] for d in D]
    # the front corner of the base is the lowest wood pixel
    j=ys.argmax();fc=onz((xs[ys==ys.max()].mean(),ys.max()),G.Z0)
    e=fc-(-G.R_CAM.T@G.T_CAM);e=e[:2]/np.linalg.norm(e[:2]);c=fc[:2]+e*.10
    S=[(c[0]+dx,c[1]+dy,a) for a in np.arange(0,2*np.pi,np.pi/8) for dx in (-.03,0,.03) for dy in (-.03,0,.03)]
    return (*fit(Vs,w,W,b,S),w)
