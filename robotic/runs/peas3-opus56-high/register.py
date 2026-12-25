"""Finds the tray (x, y, yaw on its stand) in the first frame: red silhouette for the coarse pose, then image edges."""
import numpy as np,cv2
from scipy.optimize import least_squares,minimize
from scene import *
def silhouette(pose,shape=(H_,W_)):
    m=np.zeros(shape,np.uint8)
    for a,b,r,z in ((TRAY['a'],TRAY['b'],TRAY['r'],TRAY['zr']),(TRAY['a']-TRAY['ta'],TRAY['b']-TRAY['tb'],TRAY['rb'],TRAY['zb']-.002)):
        R=ring(a,b,r,6);uv=project(place(np.c_[R,np.full(len(R),z)],pose))[0];cv2.fillPoly(m,[np.round(uv*16).astype(np.int32)],1,shift=4)
    return m
def lines(ps):
    a,b,zr,zb,tp=TRAY['a'],TRAY['b'],TRAY['zr'],TRAY['zb'],TRAY['ta'];A,B=a-tp,b-tp;u=np.linspace(-1,1,13);n=u*0;o=.0015
    W=lambda x,y,z:place(np.stack([x+n,y+n,z+n],-1),ps)
    return [(W(-a,u*(b-.03),zr),0,W(-a-.01,u*(b-.03),zr)),(W(u*(a-.035),-b,zr),0,W(u*(a-.035),-b-.01,zr)),(W(u*(a-.035),b,zr),0,W(u*(a-.035),b+.01,zr)),
        (W(-A,u*(B-.03),zb),1,W(-A+.01,u*(B-.03),zb)),(W(u*(A-.04)-.01,B,zb),1,W(u*(A-.04)-.01,B-.01,zb)),
        (W(A+o,np.sign(u)*(.03+abs(u)*(B-.055)),zb-.002),0,W(A+o+.01,np.sign(u)*(.03+abs(u)*(B-.055)),zb-.002))]
def tray_pose(img,region=None):
    f=img.astype(np.float32);b,g,r=cv2.split(f);red=((r>70)&(r>2.0*g)&(r>2.0*b)).astype(np.uint8)
    red=cv2.morphologyEx(red,cv2.MORPH_OPEN,np.ones((3,3),np.uint8));n,l,s,c=cv2.connectedComponentsWithStats(red)
    k=1+int(np.argmax(s[1:,4]));red=cv2.morphologyEx((l==k).astype(np.uint8),cv2.MORPH_CLOSE,np.ones((9,9),np.uint8));cen=c[k]
    p=np.array([(cen[0]-W_/2)/F_,(cen[1]-H_/2)/F_,1.])@RC;X=EYE+p*(.02-EYE[2])/p[2]
    cost=lambda q:float((silhouette((q[0],q[1],q[2]))!=red).sum())
    best=min((cost((X[0]+dx,X[1]+dy,w)),(X[0]+dx,X[1]+dy,w)) for dx in np.arange(-.015,.016,.005) for dy in np.arange(-.01,.011,.005) for w in np.arange(-.12,.13,.03))
    q=minimize(cost,best[1],method='Nelder-Mead',options=dict(initial_simplex=np.array(best[1])+np.array([[0,0,0],[.004,0,0],[0,.004,0],[0,0,.03]]),maxiter=150)).x
    s_=cv2.GaussianBlur(f,(0,0),.8);ch=[-(s_[...,2]-s_[...,1]),s_[...,1]+.3*s_[...,2]];q0=q.copy()
    for ms in (4,3,3):
        O=[];s=np.arange(-ms,ms+.01,.25)
        for i,(W,c,Wo) in enumerate(lines(q)):
            uv=project(W)[0];t=np.gradient(uv,axis=0);t/=np.maximum(np.linalg.norm(t,axis=1),1e-9)[:,None];nn=np.stack([t[:,1],-t[:,0]],1);nn*=np.sign((nn*(project(Wo)[0]-uv)).sum(1))[:,None]
            Q=(uv[:,None]+s[None,:,None]*nn[:,None]).astype(np.float32);P=cv2.remap(ch[c],Q[...,0],Q[...,1],cv2.INTER_LINEAR);v=np.gradient(P,axis=1)/.25*np.exp(-(s/(ms*.8))**2);b_=v.argmax(1)
            O+=[(i,j,nn[j],uv[j]+s[b_[j]]*nn[j]) for j in np.where(v.max(1)>5)[0]]
        if len(O)<25:return tuple(q0)
        def res(x):L=[project(W)[0] for W,_,_ in lines(x)];return np.array([((L[i][j]-m)*n).sum() for i,j,n,m in O])
        q=least_squares(res,q,loss='soft_l1',f_scale=.5,x_scale=.01).x
    return tuple(q) if np.linalg.norm(q[:2]-q0[:2])<.01 else tuple(q0)
if __name__=='__main__':
    import sys
    for a in sys.argv[1:]:print(a,np.round(tray_pose(cv2.imread(a)),4))
