"""Place the microwave in the first frame: edge points of its front (3-D, on the front plane) are matched along their normals
to the image gradient. params.json 'edges': [right, up, normal_right, normal_up, sign] per point."""
import numpy as np,cv2
from scipy.optimize import least_squares
import scene
def fwd(E,p):
    O,F=scene.frame(np.r_[p[:3],0]);X=np.c_[E[:,0],0*E[:,0],E[:,1]];q=scene.project(O+X@F.T)[0];q2=scene.project(O+(X+1e-3*np.c_[E[:,2],0*E[:,0],E[:,3]])@F.T)[0];n=q2-q;return q,n/np.linalg.norm(n,axis=1)[:,None]
def grad_along(g,q,n,w):
    s=np.arange(-w-1,w+1.01,.5);P=q[:,None]+s[None,:,None]*n[:,None];v=cv2.remap(g,P[...,0].astype(np.float32),P[...,1].astype(np.float32),cv2.INTER_LINEAR);return s[1:-1],(v[:,2:]-v[:,:-2])
def locate(img,p0):
    E=np.array(scene.P['edges']);g=cv2.GaussianBlur(cv2.cvtColor(img,cv2.COLOR_BGR2GRAY).astype(np.float32),(0,0),1.);p=np.array(p0[:3],float)
    for w in(8,6,4,3,2,2,2):
        q,n=fwd(E,p);s,d=grad_along(g,q,n,w);d=d*E[:,4:5];i=d.argmax(1);r=np.arange(len(E));ok=(i>0)&(i<d.shape[1]-1)&(d[r,i]>3);i=np.clip(i,1,d.shape[1]-2)
        a,b,c=d[r,i-1],d[r,i],d[r,i+1];o=s[i]+.25*(a-c)/np.minimum(a-2*b+c,-1e-3);t=q+o[:,None]*n
        f=lambda x:np.r_[((fwd(E,x)[0]-t)*n).sum(1)[ok],(x-p0[:3])/[.03,.03,.1]*.3]
        p=least_squares(f,p,loss='cauchy',f_scale=.4 if w<4 else 1.,x_scale=[.01,.01,.01]).x
    e=f(p)[:-3];return np.r_[p,0],(np.abs(e)<.6).mean(),np.median(np.abs(e))
