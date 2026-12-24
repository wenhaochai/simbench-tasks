"""UR5 visual model. Transform a fixed local mesh for each link by DH FK."""
import numpy as np
from mechanics import yaw
from geometry import (Builder,O,I,Z,frame,unit,material,place,assemble,
                      steel,silver,metal,blue,black)


D=[89.159,0.,0.,109.15,94.65,82.3]
A=[0.,-425.,-392.25,0.,0.,0.]
TWIST=[np.array([[1,0,0],[0,0,-1],[0,1,0.]]),I,I,
       np.array([[1,0,0],[0,0,-1],[0,1,0.]]),np.array([[1,0,0],[0,0,1],[0,-1,0.]]),I]


def fk(joints):
    R=I;p=O
    P=[p];Q=[R]
    for q,a,d,alpha in zip(joints,A,D,TWIST):
        R=R@yaw(q)
        p=p+d*R[:,2]+a*R[:,0]
        R=R@alpha
        P.append(p);Q.append(R)
    return np.array(P),np.array(Q)


def cap(b,p,axis,z,r):
    # Rubber break, slightly domed powder-blue cover and central fastener.
    s=r/45.
    a=p+z*axis
    b.rod(a,axis,-2,2.1,r+.7,metal,32)
    b.lathe(a,axis,[(r,0),(r+1.3,2,1,0),(r+1.3,4,1,0),(r,5,.7,.7),
            (r-.6,12*s,.98,.18),(r-3*s,16*s,.75,.65),(.77*r,20*s,.31,.95),
            (.52*r,22*s,.12,.99),(.15*r,23*s,.04,1),(0.,23*s,0,1)],blue,36)
    b.rod(a,axis,22*s,23.5*s,4.5*s,steel,12)
    b.rod(a,axis,23*s,23.8*s,2.4*s,metal,8)


def ring(b,p,axis,z,r):
    b.rod(p,axis,z-5.,z+4.,r-.9,black,28)
    b.rod(p,axis,z-4.7,z-2.,r+.2,silver,28)
    b.rod(p,axis,z+2.,z+4.3,r,metal,28)


def base():
    b=Builder(4)
    b.rod(O,Z,-2.,5,73,black,48,1.)
    b.rod(O,Z,5,16,72,silver,48,2.)
    for a in np.arange(6)*np.pi/3:
        b.rod([64*np.cos(a),64*np.sin(a),0],Z,15,20,5,black,8)
    b.rod(O,Z,16,35,57,steel,36,1.)
    ring(b,O,Z,36,57)
    return b.finish()


def shoulder():
    # In DH frame 1 the local Y axis is vertical, Z the shoulder axis.
    b=Builder(4)
    b.rod(O,I[1],-51,4,57,steel,36)
    b.rod(O,Z,-36,68,59,steel,36,4.)
    cap(b,O,-Z,38,58)
    ring(b,O,Z,68,59)
    return b.finish()


def upper():
    b=Builder(4)
    d=134.
    near=I[0]*425;far=O
    b.rod(near,Z,71,d+35,59,steel,32,4.)
    cap(b,near,Z,d+34,57.)
    b.rod(far,Z,71,d+33,56,steel,32,3.)
    cap(b,far,Z,d+33,55.)
    b.rod(Z*d,I[0],12,410,44.5,silver,36)
    for u in [58,367]:
        b.rod(Z*d,I[0],u-4,u+4,46.3,steel,36,1.2)
        b.rod(Z*d,I[0],u-.75,u+.75,46.7,metal,36)
    ring(b,far,Z,68,56.)
    return b.finish()


def forearm():
    b=Builder(4)
    near=I[0]*392.25
    b.rod(near,Z,-35,65,56,steel,32,3.)
    cap(b,near,-Z,33,54.)
    b.rod(O,I[0],0,383,37.,silver,36)
    for u in [52,333]:
        b.rod(O,I[0],u-4,u+4,38.5,steel,32)
        b.rod(O,I[0],u-.8,u+.8,38.8,metal,32)
    b.rod(O,Z,-24,51,45,steel,36,3.)
    cap(b,O,-Z,23,44.5)
    ring(b,O,Z,54,45.)
    return b.finish()


def wrist(first):
    # Rx(+/-pi/2) in the DH transform puts the old axis along +/-Y.
    b=Builder(4)
    old=I[1] if first else -I[1]
    b.rod(O,old,-52 if first else -44,3.,45.,steel,32)
    b.rod(O,Z,-33.,45. if first else 50.,45.,steel,36,4.)
    cap(b,O,-Z,32.,44.5)
    ring(b,O,Z,47. if first else 51.,44.3)
    return b.finish()


def flange():
    b=Builder(4)
    b.rod(O,Z,-30.,-4.,42.,material((169,171,167),115,12,.33),48,2.)
    b.rod(O,Z,-5.,-1.,41.,steel,40,1.)
    b.rod(O,Z,-1.,0.,38.,black,32)
    for theta in np.arange(6)*np.pi/3:
        a=np.array([np.cos(theta),np.sin(theta),0]);p=Z*-16
        b.rod(p,a,41.,42.4,4.,steel,12)
        b.rod(p,a,42.4,42.7,2.8,metal,8)
    b.rod(-16*Z,-I[1],40.,44.,8.,silver,12)
    b.rod(-16*Z,-I[1],44.,45.,6.,metal,16)
    return b.finish()


def wires(P,Q,hand):
    # Flexible service lines, approximated by cubic arcs from the connectors
    # around the outside of the rotating wrist and back up the forearm.
    b=Builder(4);q=hand[3:12].reshape(3,3).T
    p=hand[:3]
    t=np.linspace(0,1,14)[:,None]
    for sign in (-1,1):
        start=p+q@[71,10*sign,-4]
        end=P[3]-Q[3][:,2]*39+Q[3][:,0]*(55+sign*20.)
        a=start-90*q[:,2]+q[:,0]*(12+sign*5)
        c=end-Q[3][:,2]*(25+sign*29)+Q[4][:,2]*(65+sign*21)
        pts=(1-t)**3*start+3*(1-t)**2*t*a+3*(1-t)*t*t*c+t**3*end
        for u,v in zip(pts[:-1],pts[1:]):b.cylinder(u,v,1.8,metal if sign==1 else black,7)
    return b.finish()


class Arm:
    def __init__(self):
        self.meshes=[base(),shoulder(),upper(),forearm(),wrist(True),wrist(False),flange()]

    def move(self,joints,hand):
        p,r=fk(joints)
        return [place(m,R,q) for m,R,q in zip(self.meshes,r,p)]+[wires(p,r,hand)]
