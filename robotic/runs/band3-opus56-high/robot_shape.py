"""Robot shape: convex-ish parts per link, millimetres in the link frame.
Modelled by hand after the parts seen in the dev videos. Each part: (link, colour name, vertices (n,3), triangles)."""
import numpy as np

def loft(rings):
    """close a stack of equally sized rings (k,n,3) with end caps"""
    R=np.asarray(rings,float);k,n=R.shape[:2];V=R.reshape(-1,3);T=[]
    for a in range(k-1):
        for i in range(n):
            j=(i+1)%n;p,q,r,s=a*n+i,a*n+j,(a+1)*n+j,(a+1)*n+i;T+=[(p,q,r),(p,r,s)]
    c0,c1=len(V),len(V)+1;V=np.vstack([V,R[0].mean(0),R[-1].mean(0)])
    for i in range(n):
        j=(i+1)%n;T+=[(c0,j,i),(c1,(k-1)*n+i,(k-1)*n+j)]
    return V,np.array(T)
def rrect(u0,u1,v0,v1,r,m=3):
    r=min(r,(u1-u0)/2-1e-3,(v1-v0)/2-1e-3);o=[]
    for cu,cv,a in ((u1-r,v1-r,0),(u0+r,v1-r,90),(u0+r,v0+r,180),(u1-r,v0+r,270)):
        for t in np.radians(np.linspace(a,a+90,m+1)): o.append((cu+r*np.cos(t),cv+r*np.sin(t)))
    return np.array(o)
def box(x0,x1,y0,y1,z0,z1,r=1.0,ax=2):
    """box with edges rounded around axis ax"""
    lo,hi=[(x0,x1),(y0,y1),(z0,z1)][ax];o=[i for i in range(3) if i!=ax];lim=[(x0,x1),(y0,y1),(z0,z1)]
    P=rrect(*lim[o[0]],*lim[o[1]],r);R=[]
    for h in (lo,hi):
        Q=np.zeros((len(P),3));Q[:,o[0]]=P[:,0];Q[:,o[1]]=P[:,1];Q[:,ax]=h;R.append(Q)
    return loft(R)
def finger(levels,r=2.5):
    """levels: (z,x0,x1,y0,y1)"""
    R=[]
    for z,x0,x1,y0,y1 in levels:
        P=rrect(x0,x1,y0,y1,r);R.append(np.c_[P,np.full(len(P),z)])
    return loft(R)
def cyl(c,axis,r,h0,h1,n=20):
    t=np.linspace(0,2*np.pi,n+1)[:-1];o=[i for i in range(3) if i!=axis];R=[]
    for h in (h0,h1):
        Q=np.tile(np.asarray(c,float),(n,1));Q[:,o[0]]+=r*np.cos(t);Q[:,o[1]]+=r*np.sin(t);Q[:,axis]=h;R.append(Q)
    return loft(R)
def prism(poly,ax,h0,h1):
    """convex or star-shaped polygon (n,2) in the two other axes, extruded along ax"""
    poly=np.asarray(poly,float);o=[i for i in range(3) if i!=ax];R=[]
    for h in (h0,h1):
        Q=np.zeros((len(poly),3));Q[:,o[0]]=poly[:,0];Q[:,o[1]]=poly[:,1];Q[:,ax]=h;R.append(Q)
    return loft(R)

# ---- jaws: used for contact and for drawing. Levels (z, x0, x1, y0, y1) in the GRIPPER frame (moving jaw: at joint angle 0)
FIX_LEVELS=[(-36,-30,-19,-13,13),(-50,-29.5,-16,-12,12),(-65,-27.5,-13,-10.5,10.5),(-76,-24.5,-11.5,-9,9),(-86,-21.5,-11,-8,8),(-95,-19,-11,-6.3,6.3),(-101,-17,-11,-4.5,4.5),(-103.5,-15.5,-11.5,-2.5,2.5)]
# moving jaw given in the pose where the tips touch (joint angle MOV_REF degrees)
MOV_REF=-7.1
MOV_LEVELS=[(-40.0,3.0,19.0,-17.0,17.0),(-52.0,3.0,16.5,-13.0,13.0),(-65.0,1.5,13.0,-12.0,12.0),(-76.0,-1.5,10.0,-11.0,11.0),(-82.04,-3.62,7.7,-9.61,9.61),(-86.0,-7.74,6.2,-8.7,8.7),(-89.04,-10.9,4.41,-7.79,7.79),(-94.0,-10.9,1.5,-6.3,6.3),(-99.0,-10.9,-3.0,-4.5,4.5),(-101.5,-10.9,-6.0,-2.5,2.5)]
TRAY_Y=np.array([0,.741,-.671]);TRAY_N=np.array([0,-.671,-.741])   # tray long direction and lens direction
def tray(m,o=(0,54.0,-19.8)):
    V,T=m;V=np.asarray(V);return np.outer(V[:,0],[1,0,0])+np.outer(V[:,1],TRAY_Y)+np.outer(V[:,2],TRAY_N)+np.array(o),T

# boxes (x0,x1,y0,y1,z0,z1) that the band can touch besides the jaws: gripper frame, tray frame, moving-jaw frame
BODY_BOXES=[(-30,-17,-22,22,-40,-8),(-17,29,-25,24,-36,-3),(-14,24,24,30,-25,-5),(-22,22,30,49,-30,-24)]
TRAY_BOXES=[(-22,22,0,46,0,14),(-7,7,17,31,14,27)]
JAW_BOXES=[(4,28,-24,23,-44,-36)]
def tray_frame():
    M=np.eye(4);M[:3,1]=TRAY_Y;M[:3,2]=TRAY_N;M[:3,3]=[0,.054,-.0198];return M
PV=np.array([20.2,18.8,-23.4])
def jaw_ref_frame():
    """gripper axes of the reference pose -> moving jaw frame (metres)"""
    a=np.radians(MOV_REF);c,s=np.cos(a),np.sin(a);Rz=np.array([[c,s,0],[-s,c,0],[0,0,1]]);S=np.array([[1,0,0],[0,0,1],[0,-1,0.]])
    M=np.eye(4);M[:3,:3]=Rz@S;M[:3,3]=-M[:3,:3]@PV*1e-3;return M
def pillar(x0,x1,h,rs,rc,y,z,n=48):
    t=np.linspace(0,2*np.pi,n+1)[:-1];f=lambda x,r:np.c_[np.full(n,x),y+r*np.cos(t),z+r*np.sin(t)]
    return [loft([f(x0,rc-.0006),f(x0+.0006,rc),f(x0+h,rc)]),loft([f(x0+h-.001,rs),f(x1,rs)])]

def parts():
    P=[]
    def add(link,col,m): P.append((link,col,*m))
    G,J,W,L,U=4,5,3,2,1
    # gripper body (fixed)
    add(G,'purple',box(-27,29,-26,26,-9,-3,8))
    add(G,'purple',box(-27,-17,-22,22,-40,-8,3))
    add(G,'black',box(-15,30.3,-17.5,18,-35.8,-11,1.5,1))
    add(G,'purple',finger(FIX_LEVELS))
    # camera mount: plate, arm, tray
    add(G,'purple',box(-14,24.5,24.7,30,-25,-5,.8,1))
    add(G,'purple',loft([[(-14,30,-25),(24.5,30,-25),(24.5,30,-21.5),(-14,30,-21.5)],[(-22,47,-29.5),(22,47,-29.5),(22,49,-26.5),(-22,49,-26.5)]]))
    add(G,'purple',tray(box(-22,22,0,46,2,14,1.5)))
    add(G,'purple',tray(box(-22,22,0,4,0,3,.6)));add(G,'purple',tray(box(-22,22,44,46,0,3,.6)))
    add(G,'purple',tray(box(-22,-20,0,46,0,3,.6)));add(G,'purple',tray(box(20,22,0,46,0,3,.6)))
    add(G,'purple',tray(box(10.2,16,20,31,-4,3,.6)));add(G,'purple',tray(box(-15,-9.2,20,31,-4,3,.6)))
    add(G,'white',tray(box(-5.5,6.5,5,11.5,-3,3,.6)))
    add(G,'black',tray(cyl((0,24,0),2,7.5,14,27)))
    # moving jaw
    a=np.radians(MOV_REF);cr,sr=np.cos(a),np.sin(a)
    pv=np.array([20.2,18.8,-23.4])
    def jaw(m):
        V,T=m;V=V-pv;return np.c_[V[:,0],V[:,2],-V[:,1]],T     # gripper axes at angle 0 -> jaw frame
    def jawref(m):
        V,T=jaw(m);return V@np.array([[cr,-sr,0],[sr,cr,0],[0,0,1]]),T     # undo the reference rotation
    add(J,'purple',jawref(finger(MOV_LEVELS)))
    add(J,'purple',jawref(box(4,28,20.5,24.5,-42,-12,9,1)));add(J,'purple',jawref(box(4,28,-25,-21,-42,-12,9,1)))
    add(J,'purple',jawref(box(5,24,-23,22,-44,-37,3)))
    add(J,'metal',jaw(cyl((20.2,0,-23.4),1,9.5,18,21)));add(J,'metal',jaw(cyl((20.2,0,-23.4),1,9.5,-22,-18)))
    # screw heads and finger holes (decoration)
    for u in (45,135,225,315): add(J,'metal',jawref(cyl((20.2+7*np.cos(np.radians(u)),0,-23.4+7*np.sin(np.radians(u))),1,2.2,24.3,25.4,10)))
    for x in (.5,-8): add(G,'metal',cyl((x,0,-18.2),1,2.7,29.5,31.5,12))
    def hole(L,x,z):
        zs=[l[0] for l in L[::-1]];h=float(np.interp(z,zs,[l[4] for l in L[::-1]]));return [cyl((x,0,z),1,.95,*sorted((sg*(h-.5),sg*(h+.12))),8) for sg in (1,-1)]
    for x,z in ((15.4,-47.6),(11.5,-57.8),(7.9,-68.3),(3.8,-79)):
        for m in hole(MOV_LEVELS,x,z): add(J,'dark',jawref(m))
    for x,z in ((-24.5,-54.5),(-23.2,-65),(-21.7,-75.6),(-19.5,-85.7)):
        for m in hole(FIX_LEVELS,x,z): add(G,'dark',m)
    # wrist: housing of the roll motor, two cheeks around the flex motor
    rnd=lambda cx,cy,r,a0,a1,m=8:[(cx+r*np.cos(t),cy+r*np.sin(t)) for t in np.radians(np.linspace(a0,a1,m))]
    add(W,'purple',box(-15.5,15.5,-57,-21,-3,53,3,1))
    add(W,'purple',prism(rnd(0,0,12.5,0,180)+[(-15.5,-40),(-8,-56),(8,-56),(15.5,-40)],2,-12,-5.5))
    add(W,'purple',prism(rnd(0,0,11,0,180)+[(-15.5,-24),(15.5,-24)],2,32,36))
    add(W,'purple',loft([[(-15,-19,35.5),(15,-19,35.5),(15,-23,35.5),(-15,-23,35.5)],[(-9,2,35.5),(9,2,35.5),(9,0,37),(-9,0,37)][::1],[(-15,-20.5,53),(15,-20.5,53),(15,-23,53),(-15,-23,53)]][::2]))
    add(W,'purple',loft([[(-13,-1,34.5),(13,-1,34.5),(13,-1,36.5),(-13,-1,36.5)],[(-15,-22,34.5),(15,-22,34.5),(15,-22,52),(-15,-22,52)]]))
    for sx in (1,-1):
        for z0,z1 in ((5,10.5),(16,22)): add(W,'purple',box(*sorted((sx*15.4,sx*18)),-42,-30,z0,z1,.8,0))
    add(W,'metal',cyl((0,0,0),1,8,-60.5,-57));P[-1][2][:,2]+=18
    # lower arm: flex motor at its end, cross plate, hollow body
    add(L,'black',box(-147,-102,-7.2,17.5,-4,31,1.5));add(L,'metal',cyl((-134.9,5.2,0),2,9,-5.6,-4));add(L,'metal',cyl((-134.9,5.2,0),2,9,31,32.5))
    add(L,'purple',box(-97,-87,-13,20,-12,38,2,0))
    add(L,'purple',loft([[(-88,-13,-9),(-88,20,-9),(-88,20,38),(-88,-13,38)],[(-58,-13,-8),(-58,20,-8),(-58,20,41),(-58,-13,41)],[(-34,-14,-9),(-34,16,-9),(-34,16,46),(-34,-14,46)]]))
    for y0,y1 in ((19.5,20.4),(-13.4,-12.5)):
        add(L,'dark',prism([(-86.5,4),(-86.5,25)]+[(-72+10.5*np.sin(t)*.9,14.5+10.5*np.cos(t)) for t in np.linspace(0,np.pi,9)],1,y0,y1))
        for zz in (-4,4,24,32):
            for xx in (-94.5,-90): add(L,'dark',cyl((xx,0,zz),1,.9,y0,y1,8))
    for y0,y1 in ((20,24),(-17,-13)): add(L,'purple',box(-99,-89,y0,y1,8,11,.8));add(L,'purple',box(-99,-89,y0,y1,16,19,.8))
    add(L,'purple',prism(rnd(0,0,15,-90,90)+[(-45,14),(-45,-14)],2,-10,-5));add(L,'purple',prism(rnd(0,0,15,-90,90)+[(-45,14),(-45,-14)],2,40,46))
    # upper arm with the elbow motor at its end
    add(U,'black',box(-125,-100,-38,7,0,36,1.5));add(U,'metal',cyl((-112.6,-28,0),2,9,-2,0));add(U,'metal',cyl((-112.6,-28,0),2,9,36,38))
    add(U,'purple',box(-102,-14,-20,14,-4,41,3,0));add(U,'purple',prism(rnd(0,0,15,-90,90)+[(-30,14),(-30,-14)],2,-5,-1));add(U,'purple',prism(rnd(0,0,15,-90,90)+[(-30,14),(-30,-14)],2,38,43))
    for y0,y1 in ((13.6,14.4),(-20.4,-19.6)): add(U,'dark',box(-85,-35,y0,y1,8,26,8,1))
    # shoulder with the lift motor, base with the pan motor
    add(0,'black',box(-43,-18,-18.5,17.5,-64,-19,1.5,1));add(0,'purple',cyl((0,0,0),2,32,-9,-3,28));add(0,'purple',box(-46,-14,-25,23,-20,-8,4));add(0,'purple',box(-47,-43,-22,20,-66,-10,2,0))
    add(-1,'purple',box(-32,62,-36,36,0,16,5));add(-1,'purple',box(-22,58,-27,27,14,58,6));add(-1,'black',box(-6,58.5,-13,13,18,50,2));add(-1,'purple',cyl((38.8,0,0),2,30,50,59,28))
    add(-1,'purple',box(-40,30,-55,-36,0,8,3));add(-1,'purple',box(-40,30,36,55,0,8,3))
    return P

# cables: way points (link, x, y, z in mm), radius mm, colours of the strands
def cables():
    return [([(4,.5,58,-23),(4,2,62,-12),(4,6,56,6),(3,-28,-30,2),(2,-95,24,13.5),(2,-84,28,24),(2,-70,27,33),(2,-30,24,38),(1,-90,-26,38),(1,-50,-28,36)],1.9,['black']),
            ([(2,-128,8,20),(2,-140,10,8),(3,-17.5,-28,17),(3,-17.5,-44,17),(3,-24,-58,8),(3,-22,-60,-16),(4,2,-22,-1),(4,14,-20,-9)],.9,['white','red','cblack'])]
