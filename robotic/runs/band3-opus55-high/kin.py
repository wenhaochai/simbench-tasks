import numpy as np
def rpy(r,p,y):
    cr,sr,cp,sp,cy,sy=np.cos(r),np.sin(r),np.cos(p),np.sin(p),np.cos(y),np.sin(y)
    Rx=np.array([[1,0,0],[0,cr,-sr],[0,sr,cr]]);Ry=np.array([[cp,0,sp],[0,1,0],[-sp,0,cp]]);Rz=np.array([[cy,-sy,0],[sy,cy,0],[0,0,1]])
    return Rz@Ry@Rx
def T(xyz,r):
    M=np.eye(4);M[:3,:3]=rpy(*r);M[:3,3]=xyz;return M
def Rz(a):
    M=np.eye(4);c,s=np.cos(a),np.sin(a);M[:2,:2]=[[c,-s],[s,c]];return M
J=[((0.0388353,-8.97657e-09,0.0624),(3.14159,4.18253e-17,-3.14159)),
   ((-0.0303992,-0.0182778,-0.0542),(-1.5708,-1.5708,0)),
   ((-0.11257,-0.028,1.73763e-16),(-3.63608e-16,8.74301e-16,1.5708)),
   ((-0.1349,0.0052,3.62355e-17),(4.02456e-15,8.67362e-16,-1.5708)),
   ((5.55112e-17,-0.0611,0.0181),(1.5708,0.0486795,3.14159)),
   ((0.0202,0.0188,-0.0234),(1.5708,-5.24284e-08,-1.41553e-15))]
GF=((-0.0079,-0.000218121,-0.0981274),(0,3.14159,0))
def fk(q,grip=0):
    """q degrees (5). returns list of link frames (4x4) and gripper frame"""
    M=np.eye(4); fr=[M.copy()]
    qs=list(np.radians(q))+[np.radians(grip)]
    for k,(x,r) in enumerate(J[:5]):
        M=M@T(x,r)@Rz(qs[k]); fr.append(M.copy())
    G=M@T(*GF)
    return fr,G

_JT=[T(x,r) for x,r in J]
_GF=T(*GF)
def Rz_b(a):
    n=len(a); M=np.zeros((n,4,4)); c,s=np.cos(a),np.sin(a)
    M[:,0,0]=c;M[:,0,1]=-s;M[:,1,0]=s;M[:,1,1]=c;M[:,2,2]=1;M[:,3,3]=1; return M
def fk_batch(Q):
    """Q (n,5) degrees -> frames (n,6,4,4): base, f1..f5"""
    Q=np.radians(np.asarray(Q,float)); n=len(Q)
    M=np.tile(np.eye(4),(n,1,1)); out=[M]
    for k in range(5):
        M=M@_JT[k]@Rz_b(Q[:,k]); out.append(M)
    return np.stack(out,1)
HAND=np.array([0.012,-0.0002,-0.0981,1.0])
