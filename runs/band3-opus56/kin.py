import numpy as np
def q2R(q):
    w,x,y,z=np.array(q,float)/np.linalg.norm(q)
    return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],[2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],[2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])
B=[([0.0388353,0,0.0624],[0,0,-1,0]),
   ([-0.0303992,-0.0182778,-0.0542],[.5,-.5,-.5,-.5]),
   ([-0.11257,-0.028,0],[.707107,0,0,.707107]),
   ([-0.1349,0.0052,0],[.707107,0,0,-.707107]),
   ([0,-0.0611,0.0181],[0.0172091,-0.0172091,0.706897,0.706897])]
JAW=([0.0202,0.0188,-0.0234],[.707107,.707107,0,0])
def Rz(a):
    c,s=np.cos(a),np.sin(a);return np.array([[c,-s,0],[s,c,0],[0,0,1.]])
def fk(j):
    """returns list of (R,p) for shoulder,upper,lower,wrist,gripper"""
    R=np.eye(3);p=np.zeros(3);out=[]
    for (t,q),a in zip(B,np.radians(j)):
        p=p+R@np.array(t);R=R@q2R(q)@Rz(a);out.append((R,p))
    return out
