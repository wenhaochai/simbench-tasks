import os
for k in('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
import sys,json
HERE=os.path.dirname(os.path.abspath(__file__));sys.path.insert(0,HERE);sys.dont_write_bytecode=True
import numpy as np,cv2
from scipy.optimize import least_squares
from kin import *
from geo import polys,dist
import physics
from render import *
cv2.setNumThreads(1)
C=json.load(open(os.path.join(HERE,'params.json')));p=C['p'];P=C['P']
def contour(m,n=120):
    c,_=cv2.findContours(m.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE);c=max(c,key=cv2.contourArea)[:,0].astype(float)
    return c[np.linspace(0,len(c)-1,n).astype(int)]
def bluemask(img):
    h=cv2.cvtColor(img,cv2.COLOR_BGR2HSV);b=(h[...,0]>88)&(h[...,0]<108)&(h[...,1]>95)&(h[...,2]>85);b[:,260:]=0;b[:190]=0;b[385:]=0
    return cv2.morphologyEx(b.astype(np.uint8),cv2.MORPH_OPEN,np.ones((5,5)))
def startpose(img,mask):
    """box pose on the table from the first frame only (door outline + blue panel outline)"""
    d=contour(mask>127);bm=bluemask(img);b=contour(bm) if bm.sum()>2000 else None
    d=d[(d>1).all(1)]
    f=lambda r:np.sign(r)*np.sqrt(2*2.25*(np.sqrt(1+r*r/2.25)-1))
    x0=np.array(C['pose0'])
    def res(x):
        D,B=polys(p,[x[0],x[1],x[2],0,0]);o=[f(dist(D,d)) if len(D)>2 else np.full(len(d),50.)]
        if b is not None:o.append(.6*f(dist(B,b)))
        return np.concatenate(o+[(x-x0)/[.1,.1,.5]])
    best=min((least_squares(res,x0+np.array(e),x_scale=[.01,.01,.05]) for e in((0,0,0),(0,0,-.15),(0,0,.15),(-.03,0,0),(0,-.03,0))),key=lambda s:s.cost)
    return best.x
def recorded_cam(scale=1):
    R,c=cam(p);return Cam(R,c,p['f'],p['k1'],scale)
def qat(J,G,i,lag):
    t=np.clip(i+lag,0,len(J)-1);a=np.arange(len(J));return [np.interp(t,a,J[:,j]) for j in range(5)],np.interp(t,a,G)
def main(IN,OUT,render=False,states=None):
    img=cv2.imread(f'{IN}/first.png');mask=cv2.imread(f'{IN}/mask_door.png',0);r=np.load(f'{IN}/robot.npz')
    J,G=r['joints'].astype(float),r['gripper'].astype(float);n=len(r['t']);lag=C['lag']
    pose=startpose(img,mask)
    S=states or physics.simulate(p,P,pose,None,lag,J,G)
    os.makedirs(OUT,exist_ok=True)
    cm=recorded_cam();M=np.zeros((n,H_,W_),bool);bl=np.zeros((H_,W_,3),np.float32)
    from render import Tex
    dummy=Tex(np.full((4,4,3),128,np.float32),1.,1.);tx=dict(side=dummy,front=dummy,door=dummy)
    for i in range(n):
        s=Painter(cm,bl,True);teabox(s,p,P['D'],S[i],tx);q,g=qat(J,G,i,lag);robot(s,p,q,g);M[i]=s.id==1
    np.savez_compressed(f'{OUT}/masks.npz',door=M)
    if render:
        import video;video.make(img,mask,p,P,pose,S,J,G,lag,OUT,qat)
if __name__=='__main__':
    a=[x for x in sys.argv[1:] if not x.startswith('--')];main(a[0],a[1],'--render' in sys.argv)
