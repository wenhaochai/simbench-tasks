"""Static scenery for the second camera."""
import numpy as np
from geometry import Mesh, X, Y, Z, rot, unit
from model import unproject


def axis(deg):
    return X*np.cos(np.deg2rad(deg))+Y*np.sin(np.deg2rad(deg))


def cheese(r, o, deg, color):
    # Three sectors of a perforated triangular block. Each sector is
    # swept from the circular hole out to the sides of the triangle.
    o=np.asarray(o);color=np.array(color)
    for j in range(3):
        a=deg+120*j
        tip=axis(a)*31
        mid1=(tip+axis(a-120)*31)/2
        mid2=(tip+axis(a+120)*31)/2
        corner=[np.zeros(3),mid1,tip,mid2,np.zeros(3)]
        edge=np.vstack([np.linspace(k,l,12,endpoint=False) for k,l in zip(corner,corner[1:])])
        center=axis(a)*13.8
        u=unit(edge-center)
        path=np.stack([o+center+u*6.35,o+center+u*6.35+Z*11,o+center+u*6.8+Z*12,o+edge+Z*12],1)
        n=np.stack([-u,-u,unit(Z-u),Z+0*u],1)
        r.surface(path,n,np.array([.54,.78,.96,1])[:,None]*color,6)
        for i in (1,2):
            p,q=corner[i:i+2];d=unit(np.cross(q-p,Z))
            v=np.array([o+p,o+q,o+q+Z*12,o+p+Z*12]);vx=np.column_stack((v,np.tile(d,(4,1)),np.tile(color*.82,(4,1)),np.full(4,6)))
            r.add(vx,np.array([[0,1,2],[2,3,0]]))


def cookie(r,o,c,rad=19):
    o=np.array(o);c=np.array(c)
    r.rod(o,o+Z*7,rad,c*.83,6,32)
    r.torus(o+6*Z,np.eye(3),rad*.83,2.6,c,6,32,7)
    r.torus(o+7*Z,np.eye(3),rad*.58,.85,c*1.15,6,28,6)
    for i in range(14):
        r.bulb(o+axis(i*360/14)*(rad*.78)+Z*8,1.6,c*1.09,6,8)
    for i in range(6):
        r.bulb(o+axis(i*60)*(rad*.33)+Z*7,[2.8,2.8,1.],c*1.17,6,8)


def cupcake(r,o,berry):
    o=np.asarray(o);gold=np.array([223,144,60]);cream=np.array([255,235,201])
    r.rod(o,o+Z*39,26,gold*.87,6,32,cap=.09,taper=1.27)
    for i in range(32):
        a=axis(360*i/32)
        r.rod(o+26*a+Z*2,o+a*32+Z*36,1.55,gold,6,6)
    r.bulb(o+Z*38,[34,34,14],gold,6,32)
    for i in range(11):
        r.bulb(o+Z*48+axis(360*i/11)*15,[10,10,9],cream,6,12)
    r.bulb(o+Z*53,[21,21,9],cream,6,22)
    if berry:
        for j in (-1,1):
            u=o+Z*65+X*j*7
            r.bulb(u,[11,11,16],(194,34,35),6,18,rot([16,19*j,0]))
            for i in range(12):
                r.bulb(u+axis(i*137)*10+Z*(i%3-1)*5,1,(250,162,92),6,6)
            for i in range(4):r.bulb(u+Z*13+axis(i*90)*5,[5,5,2],(107,130,44),6,8)
    else:
        for j in range(2):
            r.bulb(o+Z*(55+j*6)+Y*(j*7-14),[27,6,10],(255,176,32),6,20,rot([10,-4,-22]),.68)
        r.bulb(o+[13,6,62],7,(187,48,47),6,16)
        r.rod(o+[13,6,63],o+[7,5,78],1,(99,143,74),6,8)


def scenery(im):
    r=Mesh()
    red=(186,34,40)
    cheese(r,[-205,456,0],82,[255,195,26]);cheese(r,[-155,414,0],-85,red)
    cheese(r,[65,434,0],-4,[74,138,61]);cheese(r,[52,792,0],-43,[42,143,199])
    cookie(r,[-90,416,0],(211,216,98))
    cookie(r,[-120,416,3],(89,52,43));cookie(r,[-63,775,0],(236,171,99))
    r.bulb([-151,808,16],[30,15,16],(200,65,61),6,32,rot([0,0,-50]),.18)
    for j,c in enumerate([(185,78,60),(76,140,184),(237,171,70),(106,156,72)]):
        o=np.array([-5,791,10.2*j]);r.rod(o,o+10.5*Z,20,c,6,32)
        r.torus(o+9*Z,np.eye(3),13,6.7,c,6,32,10,vertical=.42)
        r.rod(o+10*Z,o+11*Z,6.3,(53,63,32),5,24)
    cupcake(r,[-207,782,0],False);cupcake(r,[132,788,0],True)
    y,x=np.where((im[344:425,480:,2].astype(int)-im[344:425,480:,1])>60)
    xy=(np.mean(x)+480,np.median(y)+344-4) if len(x)>80 else (540,390)
    o=unproject(xy,28)[0]-Z*28
    r.rod(o,o+28*Z,15.6,red,6,36,cap=.09)
    r.torus(o+28*Z,np.eye(3),7.9,1.95,(242,220,200),6,26,8,.47)
    r.rod(o+[-8,-9,28.5],o+[-3,-3,28.5],1.55,(242,220,200),6)
    return r.result()
