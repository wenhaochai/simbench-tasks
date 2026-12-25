"""Forward kinematics of the arm (5 joints and gripper) with the fitted dimensions p and joint signs sg."""
import numpy as np
D=np.pi/180
def rod(rv):
    th=np.linalg.norm(rv)
    if th<1e-12: return np.eye(3)
    k=rv/th; K=np.array([[0,-k[2],k[1]],[k[2],0,-k[0]],[-k[1],k[0],0]])
    return np.eye(3)+np.sin(th)*K+(1-np.cos(th))*K@K
def fk(p,sg,j,g):
    """vectorized: j (N,5) deg, g (N,). returns dict of (N,3) world points (and frames)"""
    j=np.atleast_2d(j); g=np.atleast_1d(g); N=len(j)
    q0=sg['pan']*j[:,0]*D+p['opan']
    z=np.array([0,0,1.]); o=np.zeros(N)
    u=np.stack([np.cos(q0),np.sin(q0),o],1); n=np.stack([-np.sin(q0),np.cos(q0),o],1)
    S=p['r1']*u+p['h1']*z+p['e1']*n
    def dirs(t):
        c,s=np.cos(t)[:,None],np.sin(t)[:,None]
        return c*u+s*z, -s*u+c*z
    t1=j[:,1]*D+p['o1']; d1,d1p=dirs(t1); E=S+p['L1']*d1
    t2=t1-sg['s2']*j[:,2]*D+p['o2']; d2,d2p=dirs(t2); W=E+p['L2']*d2
    t3=t2-sg['s3']*j[:,3]*D+p['o3']; a,m0=dirs(t3)
    q4=sg['s4']*j[:,4]*D+p['o4']; c,s=np.cos(q4)[:,None],np.sin(q4)[:,None]
    n4=c*n+s*m0; m4=-s*n+c*m0
    O=W+p['wm']*m0+p['wn']*n
    H=np.stack([a,n4,m4],2)  # hand frame columns (N,3,3)
    P=O+H@p['P']; F=O+H@p['F']
    ang=sg['sg']*(g*p['kg'])+p['og']
    c,s=np.cos(ang),np.sin(ang); M0=p['M']
    Ml=np.stack([c*M0[0]+s*M0[2], np.full(N,M0[1]), -s*M0[0]+c*M0[2]],1)
    M=P+np.einsum('nij,nj->ni',H,Ml)
    U=S+p['U'][0]*d1+p['U'][1]*d1p+p['U'][2]*n
    V=E+p['V'][0]*d2+p['V'][1]*d2p+p['V'][2]*n
    return dict(S=S,E=E,W=W,O=O,F=F,M=M,P=P,U=U,V=V,H=H,u=u,n=n,d1=d1,d2=d2,a=a,m0=m0,ang=ang,t1=t1,t2=t2,t3=t3)
