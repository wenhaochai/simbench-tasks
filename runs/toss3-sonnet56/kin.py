import numpy as np
# SO-100 forward kinematics, fitted to the dev hand positions (residual < 1e-7 m)
def arm_frames(q):
    q=np.radians(q)
    a1=-q[0]-np.pi; a2=-q[1]+6.52697; a3=a2+q[2]-3.4239; a4=a3+q[3]+0.03853
    base=np.array([0,-0.0452,0]); f=np.array([np.sin(a1),-np.cos(a1),0]); l=np.array([np.cos(a1),np.sin(a1),0]); z=np.array([0,0,1.])
    d=lambda a:np.cos(a)*f+np.sin(a)*z
    lift=base-0.0306*f+0.119*z
    elbow=lift-0.116*d(a2); wrist=elbow+0.135*d(a3); roll=wrist+0.0601*d(a4); hand=wrist+0.1601*d(a4)
    return dict(base=base,f=f,l=l,lift=lift,elbow=elbow,wrist=wrist,roll=roll,hand=hand,
                d2=-d(a2),d3=d(a3),d4=d(a4),n4=-np.sin(a4)*f+np.cos(a4)*z)
def grip_frame(F,q5,sign):
    a=np.radians(q5)*sign
    a_=F['d4']; o=np.cos(a)*F['n4']+np.sin(a)*F['l']; t=np.cross(a_,o)
    return a_,o,t
