"""Convex pieces of the AlphaBot 2 arm (measured from the dev videos). Coordinates: hand frame of the LEFT arm in metres
(z along the gripper, x outwards, y towards the wrist-camera bracket); the right arm is the mirror image y -> -y.
Every piece is a point cloud whose convex hull is the body; link = index of the arm link (6 = after joint 7)."""
import numpy as np
mm=.001
def circ(n=20): a=np.linspace(0,2*np.pi,n,endpoint=False);return np.cos(a),np.sin(a)
def cyl(a,b,r,r2=None,n=20):
    a,b=np.array(a,float),np.array(b,float);r2=r if r2 is None else r2;w=(b-a)/np.linalg.norm(b-a)
    u=np.cross(w,[1,0,0] if abs(w[0])<.8 else [0,1,0]);u/=np.linalg.norm(u);v=np.cross(w,u);c,s=circ(n);d=np.outer(c,u)+np.outer(s,v);return np.r_[a+r*d,b+r2*d]
def cap(a,b,r,r2=None,n=12):
    a,b=np.array(a,float),np.array(b,float);r2=r if r2 is None else r2;i=np.arange(40)+.5;ph=np.arccos(1-i/20);th=np.pi*(1+5**.5)*i
    s=np.stack([np.cos(th)*np.sin(ph),np.sin(th)*np.sin(ph),np.cos(ph)],1);return np.r_[a+r*s,b+r2*s]
def box(x,y,z,ch=0):
    P=np.array([[a,b,c] for a in x for b in y for c in z],float)
    if ch:
        m=P.mean(0);Q=[]
        for ax in range(3):
            q=P.copy()
            for o in range(3):
                if o!=ax:q[:,o]-=np.sign(q[:,o]-m[o])*ch
            Q.append(q)
        P=np.concatenate(Q)
    return P
def ring(z,rx,ry,cx=0,cy=0,n=20,p=1.): c,s=circ(n);return np.stack([cx+rx*np.sign(c)*abs(c)**p,cy+ry*np.sign(s)*abs(s)**p,np.full(n,float(z))],1)
K0,L1=np.array([32.,3,85.]),46.
def fpose(g):
    """angle of the bars and of the tip (rad, + = outwards) for the gripper opening g (0 closed .. 1 open)"""
    return np.radians(-41+59*g),-np.arctan2(2+12*g,30.)
def finger(side):
    """linkage finger: pieces in their own frames; side = +1/-1 along x. bars start at the pivot, tip at the second pivot"""
    b=lambda r,h:np.r_[cyl([0,-h,0],[0,h,0],r),cyl([0,-h,L1],[0,h,L1],r)]
    return dict(knuckle=np.r_[cyl([0,-14,0],[0,11,0],5.5),cyl([side*6,-14,-3],[side*6,11,-3],4.5)],bar1=b(5,9),bar2=b(3.5,9),
      tip=np.r_[box((-5,5),(-8,8),(-2,4)),box((-7,7),(-12,9),(13,17)),box((-3.5,3.5),(-15,6),(28,30.5))])
def pivot(side): return np.array([side*K0[0]+3,K0[1],K0[2]])
def roty(a): c,s=np.cos(a),np.sin(a);return np.array([[c,0,s],[0,1,0],[-s,0,c]])
def finger_posed(side,g):
    a,t=fpose(g);k=pivot(side);F=finger(side);Ra,Rt=roty(side*a),roty(side*t);j=k+Ra@[0,0,L1];o=np.array([side*6.,0,-3.])
    return [('knuckle','black',F['knuckle']+k),('bar1','black',F['bar1']@Ra.T+k),('bar2','black',F['bar2']@Ra.T+k+o),('tip','pad',F['tip']@Rt.T+j)]
def slope(x,s,n):
    """box in the tilted frame of the camera bracket: s along the bracket, n forward normal; origin (3.5, 45, -58)"""
    c,q=np.cos(np.radians(30)),np.sin(np.radians(30));P=box(x,s,n,3);return np.stack([P[:,0]+3.5,45+c*P[:,1]-q*P[:,2],-58+q*P[:,1]+c*P[:,2]],1)
def hand(g=None):
    P=[('cuff','silver',cyl([0,2,-76],[0,3,-6],27.5,n=36)),('cuffring','silver2',cyl([0,3,-6],[0,3,4],27,n=36)),
       ('tube','black',np.r_[ring(0,22,22),ring(56,23,18,2,0)]),('palm','black',np.r_[ring(46,22,16,2,0),ring(74,31,14,2,0,p=.7)]),
       ('palmtop','black',np.r_[ring(62,30,13,3,0,p=.7),ring(84,34,12,2,0,p=.6),ring(98,22,11,3,0,p=.6)]),
       ('rootp','black',cyl([37,-14,73],[37,9,73],9.5)),('rootn','black',cyl([-32,-14,73],[-32,9,73],9.5)),('bracketfoot','silver',box((-10,18),(20,46),(-80,-55),2)),('bracketarm','silver',slope((-14,14),(-4,72),(0,27))),('wristcam','silver',slope((-21.5,21.5),(71,119),(0,25)))]
    if g is not None:
        for s in (-1,1):P+=finger_posed(s,g)
    return [(n,c,p*mm) for n,c,p in P]
# arm pieces in the same axes, origin at the hand point: wrist centre z=-.122, elbow z=-.432
def arm():
    P=[('barrel','brown',5,cyl([0,-40,-122],[0,37,-122],29.5,n=36)),('goldcap','gold',5,cyl([0,37,-122],[0,40,-122],29.5,n=36)),
       ('wristbrown','brown',6,cyl([0,0,-122],[0,2,-76],30,n=36)),
       ('fore1','brown',4,cap([44,12,-138],[46,6,-300],24,30)),('fore2','brown',4,cyl([4,-22,-178],[4,-8,-432],33,42,n=36)),('upper','brown',2,cap([0,0,-432],[0,0,-721],45,50))]
    return [(n,c,l,p*mm) for n,c,l,p in P]
def pieces(g,side):
    f=np.array([1,1,1.]) if side else np.array([1,-1,1.])
    return [(n,c,6,p*f) for n,c,p in hand(g)]+[(n,c,l,p*f) for n,c,l,p in arm()]
