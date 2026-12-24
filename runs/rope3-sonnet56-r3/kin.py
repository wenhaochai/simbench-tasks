import numpy as np
S=np.array([-1,1,-1,-1,-1.])
O=np.array([-np.pi/2,-0.2438,0.2823,-0.0385])
def frames(joints,dj=(0,0,0,0),roll0=0.):
    """hand point (n,3) and tool frame: a (tool axis), n, s, d (jaw closing axis, fixed->moving)."""
    q=np.radians(joints)*S
    q0=q[:,0]+O[0]+dj[0];a1=q[:,1]+O[1]+dj[1];a2=a1+q[:,2]+O[2]+dj[2];a3=a2+q[:,3]+O[3]+dj[3]
    rad=0.0306+0.116*np.cos(a1)+0.135*np.cos(a2)+0.1601*np.cos(a3)
    z=0.119+0.116*np.sin(a1)+0.135*np.sin(a2)+0.1601*np.sin(a3)
    Z=np.zeros_like(q0);r=np.c_[np.cos(q0),np.sin(q0),Z];s=np.c_[-np.sin(q0),np.cos(q0),Z];up=np.array([0,0,1.])
    H=r*rad[:,None]+z[:,None]*up+[0,-0.0452,0]
    a=r*np.cos(a3)[:,None]+up*np.sin(a3)[:,None];n=-r*np.sin(a3)[:,None]+up*np.cos(a3)[:,None]
    ro=q[:,4]+roll0;d=np.cos(ro)[:,None]*s+np.sin(ro)[:,None]*n
    return H,a,n,s,d
