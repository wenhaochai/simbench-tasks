"""Procedural meshes. All coordinates, including mesh detail, are in decimetres."""
import numpy as np
from scene import hand, HALF_H, HANDLE_W, HANDLE_R

I = np.eye(3)
pi = np.pi


def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-9)


# A face has 3 vertices, a colour in display RGB, gloss, and an object id.
# Keep the normals separate to let us represent both round and crisp edges.
class Mesh:
    def __init__(self, parts):
        self.v, self.n, self.rgb, self.gloss, self.id = [np.concatenate(a) for a in zip(*parts)]

    def at(self, pos, R=I):
        return (self.v @ R.T + pos, self.n @ R.T, self.rgb, self.gloss, self.id)


class Builder:
    def __init__(self, group=0):
        self.parts=[]
        self.id=group

    def done(self):
        return Mesh(self.parts)

    def triangles(self, xyz, color, gloss=0., normals=None):
        v=np.array(xyz,dtype=float).reshape(-1,3,3)
        if normals is None:
            n=unit(np.cross(v[:,1]-v[:,0],v[:,2]-v[:,0]))
            normals=np.broadcast_to(n[:,None],v.shape)
        colors=np.broadcast_to(np.asarray(color,dtype=float),(len(v),3))
        self.parts.append((v,np.asarray(normals).reshape(-1,3,3),colors,np.full(len(v),float(gloss)),np.full(len(v),self.id,np.int16)))

    def box(self, p, size, color, gloss=0., R=I):
        v=np.array([[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],[-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]])
        v=(v*np.array(size)*.5)@R.T+p
        faces=[[3,2,1,0],[4,5,6,7],[0,1,5,4],[1,2,6,5],[2,3,7,6],[3,0,4,7]]
        self.triangles(v[faces][:,[[0,1,2],[0,2,3]]],color,gloss)

    def strip(self, a, b, color, gloss=0., smooth=True):
        # Connect two equally sampled cross sections.
        c=np.roll(a,-1,axis=0); d=np.roll(b,-1,axis=0)
        v=np.stack([a,c,d,b],axis=1)
        ix=[[0,1,2],[2,3,0]]
        n=None
        if smooth:
            normal=unit(np.cross((c-a)+(d-b), (b-a)+(d-c)))
            norm=unit(normal+np.roll(normal,1,axis=0))
            nxt=np.roll(norm,-1,axis=0)
            n=np.stack([norm,nxt,nxt,norm],axis=1)[:,ix]
        self.triangles(v[:,ix],color,gloss,n)

    def cap(self, v, color, gloss=0.):
        self.triangles(np.stack([v,np.roll(v,-1,axis=0),np.broadcast_to(v.mean(0),v.shape)],axis=1),color,gloss)

    def lathe(self, p, profile, color, gloss=0., R=I, steps=32, caps=True):
        a=np.arange(steps)*2*pi/steps
        ca,sa=np.cos(a),np.sin(a)
        rings=[np.column_stack([ca*r,sa*r,np.full(steps,z)])@R.T+p for r,z in profile]
        for r0,r1 in zip(rings,rings[1:]):
            self.strip(r0,r1,color,gloss)
        if caps:
            self.cap(rings[0][::-1],color,gloss)
            self.cap(rings[-1],color,gloss)

    def rod(self, a,b,r,color,gloss=0.,segments=16,bevel=0.):
        a,b=np.array(a),np.array(b)
        direction=b-a
        length=np.linalg.norm(direction)
        w=unit(direction)
        u=unit(np.cross(w,[0,1,0] if abs(w[1])<.95 else [0,0,1]));v=np.cross(w,u)
        basis=np.stack([u,v,w],axis=1)
        profile=[(r,0),(r,length)]
        if bevel>0:
            e=min(bevel,length*.46,r*.95)
            profile=[(r-e,0),(r,e),(r,length-e),(r-e,length)]
        self.lathe(a,profile,color,gloss,basis,segments)

    def rounded(self, p, size, corner, color, gloss=0., bevel=0., R=I, steps=4):
        w,h,d=np.array(size)*.5
        c=min(corner,w-.0001,h-.0001)
        e=min(bevel,d*.95,c*.9)
        levels=[(0.,-d),(0.,d)]
        if e: levels=[(e,-d),(0.,-d+e),(0.,d-e),(e,d)]
        rings=[rounded_ring(w-t,h-t,c-t,z,steps)@R.T+p for t,z in levels]
        for r0,r1 in zip(rings,rings[1:]):
            self.strip(r0,r1,color,gloss,False)
        self.cap(rings[0][::-1],color,gloss)
        self.cap(rings[-1],color,gloss)


def rounded_ring(w,h,r,z,steps=5):
    t=np.linspace(0,.5*pi,steps+1)
    x=w+r*(np.cos(t)-1); y=h+r*(np.sin(t)-1)
    return np.column_stack([np.r_[x,-x[::-1],-x,x[::-1]],np.r_[y,y[::-1],-y,-y[::-1]],np.full(4*len(t),z)])


def pot_mesh():
    # A continuous surface of revolution from the base, over the lip and
    # down inside the pot. The cream band has integral short flat handles.
    b=Builder(1)
    teal=(124,151,165); cream=(193,171,153); p=(0,0,0)
    def lat(profile, color, gloss):
        b.lathe(p,profile,color,gloss,steps=64,caps=False)
    lat([(0,-HALF_H),(.518,-HALF_H),(.552,-.261),(.565,-.236),(.590,.105)],teal,.12)
    lat([(.590,.105),(.606,.116),(.614,.138)],(157,145,137),.1)
    lat([(.614,.138),(.616,.25),(.606,HALF_H)],cream,.11)
    lat([(.606,HALF_H),(.575,HALF_H)],(169,187,185),.09)
    lat([(.575,HALF_H),(.570,.20),(.534,-.162),(.510,-.192)],(95,126,138),.055)
    lat([(.510,-.192),(.468,-.208),(0,-.208)],(82,110,123),.055)
    for side in [-1,1]:
        b.rounded([side*(HANDLE_R+.576)/2,0,.197],[HANDLE_R-.576,HANDLE_W,.107],.047,(224,189,159),.21,.015)
    return b.done()


def finger_mesh(side):
    b=Builder(2)
    # Local origin at centre of compliant slider, as in the collision model.
    h=hand.length/2; w=hand.width/2
    dark=(49,56,67)
    b.rounded([side*.008,0,.019],[hand.width-.016,hand.span,.317],.027,dark,.04,.013,steps=3)
    b.rod([side*.005,-.064,-h+.042],[side*.005,.064,-h+.042],.042,dark,.02,12,.013)
    b.rounded([-side*(w-.010),0,-.010],[.022,hand.span-.009,hand.length-.075],.009,(95,102,108),.025,.004,steps=2)
    b.rounded([side*.035,0,h+.080],[.15,.211,.218],.027,(49,55,64),.03,.013,steps=3)
    b.rod([side*.032,-.118,h+.060],[side*.032,-.101,h+.060],.026,(182,175,158),.35,12)
    b.rod([side*.032,-.12,h+.060],[side*.032,-.117,h+.060],.009,(74,74,76),.24,8)
    return b.done()


def wrist_mesh():
    b=Builder(2)
    # Origin at the end of the jaws; +z runs to the flange. Rounded white
    # housing, the guide rail, six screw heads, wrist collar and spindle.
    dark=(46,53,63); white=(211,230,250);metal=(145,144,143)
    b.rounded([0,0,.499],[.977,.366,.117],.064,dark,.075,.025)
    b.rounded([0,0,.575],[.973,.445,.095],.08,(77,86,95),.12,.013)
    levels=[(.421,.188,.082,.578),(.482,.229,.086,.592),(.506,.252,.098,.659),
            (.515,.268,.10,.79),(.501,.274,.10,1.157),(.468,.263,.095,1.393),
            (.432,.246,.092,1.471),(.386,.214,.083,1.510)]
    rings=[rounded_ring(w,h,c,z,5) for w,h,c,z in levels]
    for r,s in zip(rings,rings[1:]): b.strip(r,s,white,.13,False)
    b.cap(rings[0][::-1],(130,146,170));b.cap(rings[-1],white,.1)
    for side in [-1.,1.]:
        for x,z in [(.405,.785),(.415,1.115),(.351,1.305)]:
            y=-.274 if z<1.2 else -.270
            b.rod([side*x,y+.022,z],[side*x,y-.007,z],.026,(122,129,139),.23,12)
            b.rod([side*x,y-.008,z],[side*x,y-.012,z],.014,(60,67,81),.08,8)
        b.rounded([side*.51,0,.70],[.041,.224,.22],.020,dark,.025,.008)
    b.lathe([0,0,0],[(.359,1.475),(.367,1.518),(.357,1.54)],dark,.09)
    b.lathe([0,0,0],[(.366,1.527),(.385,1.548),(.388,1.754),(.391,1.768),(.387,1.986),(.371,2.027)],metal,.56,steps=48)
    b.lathe([0,0,0],[(.39,1.753),(.40,1.765),(.40,1.781),(.391,1.794)],(157,164,170),.54)
    b.lathe([0,0,0],[(.392,1.786),(.392,1.796)],(104,107,112),.25)
    b.rod([-.354,0,1.814],[-.527,0,1.814],.067,(139,146,154),.39,16,.012)
    for x in [-.225,.225]:
        b.rod([x,-.31,1.901],[x,-.337,1.901],.026,(105,107,113),.31,10)
    b.lathe([0,0,0],[(.377,1.997),(.393,2.036),(.417,2.394),(.410,2.55),(.368,2.655),(.29,2.75),(.13,2.821)],white,.16)
    # Short transverse joint joining the tool to the rising link.
    b.rod([-.80,0,2.335],[.018,0,2.335],.327,white,.12,32,.042)
    b.rod([-.523,0,2.335],[-.467,0,2.335],.336,(169,179,192),.21,28)
    return b.done()


def arm_link():
    b=Builder(2); white=(219,234,249)
    b.lathe([0,0,0],[(.04,-.448),(.196,-.408),(.325,-.315),(.413,-.19),(.46,-.056),(.455,.17),(.405,1.32),(.371,2.24),(.43,2.68),(.43,2.916),(.38,3.08),(.25,3.21),(.05,3.276)],white,.135)
    b.lathe([0,0,0],[(.381,2.245),(.388,2.30)],(136,150,167),.18)
    return b.done()


POT=pot_mesh()
FINGERS=[finger_mesh(side) for side in [-1,1]]
WRIST=wrist_mesh()
LINK=arm_link()


def moving(pos,R,robot):
    tip,Q,gap=hand.pose(robot)
    centers,_=hand.centers(robot)
    deflection=np.array(robot[7:]).reshape(2,3) @ Q.T
    mount = tip+Q@[-.011,0,.109]
    parts=[POT.at(pos,R), WRIST.at(mount,Q)]
    for mesh,center in zip(FINGERS,centers+deflection):
        parts.append(mesh.at(center,Q))
    # Approximate the rising link's elbow sweep with an inclined fixed
    # length link. Only the Cartesian tool trajectory was recorded.
    pivot=mount+Q@[-.942,0,2.29]
    axis=unit([-1.,-.19+.065*(tip[1]-2.7),.795+.098*(tip[0]-2.)])
    u=unit(np.cross([0,1,0],axis))
    parts.append(LINK.at(pivot,np.stack([u,np.cross(axis,u),axis],axis=1)))
    return Mesh(parts)
