"""Procedural shells for the motor stack, two link forks and roll joint."""
import numpy as np
from geometry import Mesh, norm, disc, ARM, METAL, X,Y,Z,DEG

BLACK=(12,9,8)
DARK=(8,6,5)
PLATE=(25,18,14)
SATIN=(30,22,19)
RIM=(49,42,36)
SILVER=(133,121,112)
STEEL=(79,70,62)


def bevel(m,o,dims,axes,col=BLACK,e=1.8):
    """Small chamfers catch the light on the matte black extrusions."""
    a,b,c=np.array(dims)*.5
    e=min(a*.55,b*.55,c*.55,e)
    def rect(da,db,t):
        return [[da-e,db,t],[-da+e,db,t],[-da,db-e,t],[-da,-db+e,t],
                [-da+e,-db,t],[da-e,-db,t],[da,-db+e,t],[da,db-e,t]]
    rings=np.array([rect(a-e,b-e,-c),rect(a,b,-c+e),rect(a,b,c-e),rect(a-e,b-e,c)])
    m.loft(rings @ np.asarray(axes)+o,col)


def bolt(m,P,vector,radius=2.25,depth=2.1):
    group=m.group;m.group=METAL
    m.cyl(P,P+depth*vector,radius,SILVER,8,radius*.79)
    m.cyl(P+depth*vector,P+(depth+.16)*vector,radius*.45,(17,13,14),6)
    m.group=group


def hub(m,center,axis,U,V):
    m.cyl(center-19*axis,center+19*axis,11.9,DARK,18)
    for sign in [1,-1]:
        n=sign*axis
        m.cyl(center+n*16,center+n*22.4,11.2,PLATE,20)
        m.group=METAL
        m.cyl(center+n*22.3,center+n*23.1,9.3,STEEL,24)
        m.cyl(center+n*23.1,center+n*23.7,8.8,(103,95,90),24)
        m.group=ARM
        m.cyl(center+n*23.6,center+n*25.8,4.7,BLACK,12,3.8)
        bolt(m,center+25.7*n,n,2.3,1.4)
        for a in [12,102,192,282]:
            k=6.9*(U*np.cos(a*DEG)+V*np.sin(a*DEG))
            c=center+k+23.57*n
            if (a==12 or a==102) and sign==1:bolt(m,c,n,1.7,1.6)
            else:m.cyl(c,c+n*.55,1.3,DARK,7)


def servobody(m,center,ax,N,style=0):
    P=np.cross(ax,N)
    frame=[ax,P,N]
    bevel(m,center-15*ax,[51,27,34.2],frame,BLACK,2.4)
    bevel(m,center-37.5*ax,[7,28,36.8],frame,(19,15,14),1.1)
    m.box(center-42*ax,[2.1,23,29],DARK,frame)
    for sign in [1,-1]:
        pos=center-22*ax+N*(17.3*sign)
        m.box(pos,[19.7,12,1.0],(7,6,4),frame)
        m.box(pos+sign*1.2*N-1.5*P,[15,5,.35],(24,19,17),frame)
        for i in range(7):
            m.box(pos+sign*1.45*N-2*P+ax*(i*2.15-6),[1.1,4.5,.4],(28,73,94),frame)
        m.box(pos+sign*1.7*N+3*P,[15,1.3,.32],(28,32,97),frame)
        for t in [-1,1]:bolt(m,center-36*ax+t*9*P+sign*18*N,sign*N,1.25,.9)
        # small joint strap and visible bright seam
        bevel(m,center-42*ax+sign*15*N,[6,26,6],frame,PLATE,.8)
        m.box(center-42.5*ax+sign*18.2*N,[1.5,20,.35],RIM,frame)


def link(m,start,end,N,num):
    ax=norm(end-start);side=np.cross(ax,N)
    frame=[ax,side,N]
    servobody(m,end,ax,N,num)
    for sign in [1,-1]:
        v=N*sign
        # Distinctive forked links (bearing plates on both sides of motor)
        bevel(m,start+ax*20+v*19,[53.,22,5.2],frame,(25,19,14),1.)
        bevel(m,start+ax*62+v*18,[56.,23.6,6.4],frame,PLATE,1.5)
        bevel(m,start+ax*89+v*17,[10.,24.0,7.4],frame,BLACK,.9)
        m.box(start+ax*38+v*21.5,[2.,21.,.4],(44,36,29),frame)
        # circular boss in the middle and four screws
        p=start+60.2*ax
        m.cyl(p+v*18,p+v*22.3,5.0,BLACK,14)
        m.group=METAL
        m.cyl(p+v*22.3,p+v*22.8,4.15,(145,139,132),14)
        m.group=ARM
        for T in [side,-side,ax,-ax]:bolt(m,p+21.1*v+T*8.4,v,1.55,1.7)
        bolt(m,p+14.4*v+side*11.6,side,2.1,2.0)
        bolt(m,p+14.4*v-side*11.6,-side,2.1,2.0)
    m.cyl(start+60.2*ax-17*N,start+60.2*ax+17*N,4.4,(29,22,18))
    m.box(start+89*ax,[6.8,21,30],DARK,frame)
    if num==0:
        # Servo wiring loops along the inside of the first joint
        u=np.linspace(0.,1.,21)[:,None]
        centerline=start-ax*12+u*ax*111+side*(-7-21*np.sin(np.pi*u)**.72)+N*6
        for k,color in enumerate([(9,8,12),(16,15,53),(20,17,24)]):
            m.cable(centerline+side*(k-1)*1.8,1.18,color)
    else:
        u=np.linspace(0.,1.,18)[:,None]
        centerline=end+ax*(25-57*u)-side*11-9*np.sin(np.pi*u)*side
        for k,col in enumerate([(15,14,32),(8,7,9)]):m.cable(centerline+N*k*1.5,1.,col)


def base_mesh(m):
    p=np.array([123.805,598.968,0.])
    m.frame(ARM)
    axes=[X,Y,Z]
    # Fixed mounting frame, two ears at the edge of the table, yaw bearing
    bevel(m,p+Z*3+X*7,[91,66,6],axes,DARK,1.2)
    bevel(m,p+Z*26,[60,52,45],axes,(8,6,5),2.0)
    m.cyl(p+Z*4,p+Z*45,26.5,BLACK,32)
    m.cyl(p+Z*43,p+Z*50,22.5,(20,16,14),28)
    m.cyl(p+Z*48,p+Z*51,17,(56,49,39),24)
    m.cyl(p+Z*51,p+Z*55,16,DARK,24)
    for s in [-1,1]:
        c=p+31*X*s
        m.box(c+Z*24,[4,55,44],PLATE)
        bevel(m,p+X*4+Y*s*30+Z*45,[68,4,4],axes,BLACK,.8)
        for j in [-1,1]:
            a=c+Y*j*22+Z*35
            bolt(m,a+X*2*s,X*s,2.6)
        m.box(p+31*Y*s+X*23+Z*24,[21,5,41],PLATE)
        for z in [13,24,35]:bolt(m,p+Y*s*34+X*23+Z*z,s*Y,2.25)
    for k in [-1,1]:
        p0=p+X*64+Y*k*21
        bevel(m,p0+Z*14,[13,5.,28],axes,PLATE,1.)
        v=norm(X+Z*.68)
        m.box(p0-18*X+11*Z,[44,5,6],BLACK,[v,Y,np.cross(v,Y)])
        bolt(m,p0+Y*3*k+Z*22,Y*k,2.5)
        m.cyl(p0-Y*2.5+Z*27,p0+Y*2.5+Z*27,3.,PLATE)
    m.box(p+64*X+6*Z,[17,43,11],DARK)


def robot_arm(m,r):
    upper,M,D,S,fixed,U,G,_,J0,J1,J2,F,N,A,B,V,wrist,pivot=r
    m.frame(ARM)
    base_mesh(m)
    # yaw/shoulder and the two links
    bevel(m,J0-45*Z,[32.,44.,9.],[F,N,Z],SATIN,1.4)
    servobody(m,J0,Z,N)
    link(m,J0,J1,N,0)
    link(m,J1,J2,N,1)
    for P,T in [(J0,A),(J1,B),(J2,V)]:hub(m,P,N,T,np.cross(T,N))
    # pitch bracket, roll servo and finger mounting plate
    for sign in [-1,1]:
        bevel(m,J2+V*16+N*sign*19,[22,6.2,42],[U,N,V],PLATE,1.1)
    bevel(m,J2+V*35,[24,46,6],[U,N,V],DARK,1.4)
    center=wrist+7*U
    truss=J2+V*34
    a=norm(center-truss);b=norm(np.cross(a,U));c=np.cross(a,b)
    bevel(m,(truss+center)*.5,[np.linalg.norm(center-truss)+4,25,25],[a,b,c],PLATE,1.8)
    bevel(m,center,[32,38,34],[U,N,V],(23,17,13),2.8)
    m.cyl(center+U*12,center+U*22,16,(15,12,9),18)
    m.cyl(center+U*20,center+U*24,12.,(45,43,39),18)
    m.box(center+U*23,[5.,31.,37.],(13,11,9),[U,G,S])
    for s in [-1,1]:
        bolt(m,center+13.1*V+19*s*N,s*N,2.,1.9)
        bolt(m,center-13.1*V+19*s*N,s*N,2.,1.9)
    t=np.linspace(0.,1.,17)[:,None]
    path=(1-t)*(J2+15*N-8*V)+t*(center-9*U+15*N)+np.sin(t*np.pi)*(28*F-8*Z)
    m.cable(path,1.4,(17,16,31))
