import numpy as np, cv2
def look_R(C, target, roll=0.0):
    """world->cam rotation. cam: x right, y down, z forward"""
    fwd=np.asarray(target,float)-C; fwd/=np.linalg.norm(fwd)
    up=np.array([0,0,1.0]); right=np.cross(fwd,up); right/=np.linalg.norm(right); down=np.cross(fwd,right)
    R=np.stack([right,down,fwd])
    c,s=np.cos(roll),np.sin(roll); Rr=np.array([[c,-s,0],[s,c,0],[0,0,1]])
    return Rr@R
class Cam:
    def __init__(s, params):
        # params: C(3), rvec(3) world->cam, f, cx, cy, k1
        s.p=np.asarray(params,float)
        s.C=s.p[:3]; s.R=cv2.Rodrigues(s.p[3:6])[0]; s.f=s.p[6]; s.cx=s.p[7]; s.cy=s.p[8]; s.k1=s.p[9] if len(s.p)>9 else 0.0
    def tocam(s,P): return (np.asarray(P)-s.C)@s.R.T
    def proj(s,P):
        Q=s.tocam(P); z=Q[...,2]; x=Q[...,0]/z; y=Q[...,1]/z
        r2=x*x+y*y; dd=1+s.k1*r2
        return np.stack([s.f*x*dd+s.cx, s.f*y*dd+s.cy],-1), z
