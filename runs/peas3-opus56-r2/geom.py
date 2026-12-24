"""Geometry of the scene in the base frame of the arm (metres), fitted to the three dev videos."""
import numpy as np, cv2
CAL=np.array([1.96245, 1.977142, -0.527654, -0.217008, -0.395701, 0.679788, 402.99254, 0.053965, -0.020012, -0.000226, -0.036218, 0.029944, -0.058749, -0.034872, 0.027118, 0.060264, -0.035078, 0.146913, 0.002236, -0.032093, 0.031076, -0.000723, -0.093051])
CAM=CAL[:8]                       # rotation vector, translation, focal length, radial distortion
SCOOP=CAL[8:23].reshape(5,3)      # B L R T K: back, left, right, tip of the rim, deepest point, in the hand frame
LIGHT=np.array([.132,.369,1.241]) # from the shadows of the scoop on the table
ZT=-.042                          # table top
# arm (all offsets recovered exactly from joints -> hand)
OFF=np.array([[.02,0,.104],[-.264,0,0],[.245,0,.06],[.074,0,0],[.085,0,0],[.085,0,0]]); AX='zyyyzx'; SG=[1,1,-1,-1,-1,1]
def rot(ax,a):
    c,s=np.cos(a),np.sin(a)
    return np.array({'x':[[1,0,0],[0,c,-s],[0,s,c]],'y':[[c,0,s],[0,1,0],[-s,0,c]],'z':[[c,-s,0],[s,c,0],[0,0,1]]}[ax])
def fk(q):
    R=np.eye(3);p=np.zeros(3);out=[]
    for j in range(6): R=R@rot(AX[j],SG[j]*q[j]); out.append((R,p)); p=p+R@OFF[j]
    out.append((R,p)); return out
RC=cv2.Rodrigues(CAM[:3])[0]; TC=CAM[3:6]; CC=-RC.T@TC
def proj(X):
    Y=np.asarray(X)@RC.T+TC; u=Y[...,:2]/Y[...,2:]; return u*(1+CAM[7]*(u**2).sum(-1,keepdims=True))*CAM[6]+[320,240]
def rays(uv):
    r=(np.asarray(uv,float)-[320,240])/CAM[6]; u=r.copy()
    for _ in range(20): u=r/(1+CAM[7]*(u**2).sum(-1,keepdims=True))
    return np.concatenate([u,np.ones(u.shape[:-1]+(1,))],-1)@RC
def back(uv,z): d=rays(uv); return CC+d*((z-CC[2])/d[...,2])[...,None]
def hitplane(uv,p0,n): d=rays(uv); return CC+d*(((p0-CC)@n)/(d@n))[...,None]
# white box, inner corners: far-left, far-right, near-right, near-left
BZ0,BZ1=-.040,.063
BR=np.array([[.213,-.134],[.216,.031],[.459,.027],[.456,-.138]])
BF=np.array([[.234,-.117],[.236,.015],[.451,.011],[.449,-.121]])
def quads(F,R,z0,z1):
    n=len(F); f=np.c_[F,np.full(n,z0)]; r=np.c_[R,np.full(n,z1)]
    return [f]+[np.array([f[i],f[(i+1)%n],r[(i+1)%n],r[i]]) for i in range(n)]
BOX=quads(BF,BR,BZ0,BZ1)
# red tray (position of dev/1), chamfered corners
TZ0,TZ1=-.010,.036
def octo(x0,x1,y0,y1,c):          # rectangle with round corners, 16 corners
    a=np.array([0,30,60,90])*np.pi/180; o=[]
    for sx,sy,b in ((x0+c,y0+c,2),(x0+c,y1-c,1),(x1-c,y1-c,0),(x1-c,y0+c,3)):
        A=a[::-1]+b*np.pi/2; o+=[[sx+c*np.cos(t),sy+c*np.sin(t)] for t in A]
    return np.array(o)
TR=octo(.2455,.446,.149,.2835,.026); TF=octo(.254,.440,.151,.278,.020); TCEN=np.array([.351,.2165])
def tray(dx=0,dy=0,a=0):
    M=rot('z',a)[:2,:2]; g=lambda P:(P-TCEN)@M.T+TCEN+[dx,dy]
    return quads(g(TF),g(TR),TZ0,TZ1)
SF=[[0,1,4],[1,3,4],[3,2,4],[2,0,4]]  # scoop faces
TABLE=np.array([[-.1,-.5,ZT],[1.,-.5,ZT],[1.,.9,ZT],[-.1,.9,ZT]])
