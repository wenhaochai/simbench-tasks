"""Procedural meshes, millimetres and RGB. ID 1 is the cup, 2 the stand,
3 the hand, 4 the UR arm, 5 the optical bench and 6 the surroundings.
"""
import numpy as np
import cv2
from mechanics import handle_lines,branches,yaw

I=np.eye(3)
Z=I[2]
O=np.zeros(3)

def unit(v):
    return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-10)


def frame(z):
    z=unit(np.asarray(z,dtype=float))
    x=unit(np.cross(I[int(np.argmin(np.abs(z)))],z))
    return np.stack([x,np.cross(z,x),z],axis=1)


def place(mesh,R=I,p=O):
    v,f=mesh
    out=v.copy()
    out[:,:3]=v[:,:3]@R.T+p
    out[:,3:6]=v[:,3:6]@R.T
    return out,f


def assemble(meshes):
    n=0;verts=[];faces=[]
    for v,f in meshes:
        verts.append(v);faces.append(f+n);n+=len(v)
    return np.vstack(verts).astype('f',copy=False),np.vstack(faces).astype('i',copy=False)


def material(rgb,spec=0,gloss=20,amb=.63):
    return (*rgb,spec,gloss,amb)


class Builder:
    def __init__(self,tag):
        self.tag=tag
        self.parts=[]

    def finish(self):
        return assemble(self.parts)

    def add(self,p,n,faces,mat):
        p=np.asarray(p).reshape(-1,3)
        n=np.broadcast_to(np.asarray(n).reshape(-1,3),p.shape)
        if len(mat)==3:mat=material(mat)
        v=np.empty((len(p),13),dtype='f')
        v[:,:3]=p;v[:,3:6]=n;v[:,6:12]=mat;v[:,12]=self.tag
        self.parts.append((v,np.asarray(faces,dtype='i').reshape(-1,3)))

    def quad(self,a,b,c,d,mat):
        n=unit(np.cross(b-a,d-a))
        self.add([a,b,c,d],n,[[0,1,2],[0,2,3]],mat)

    def strip(self,u,v,n,m,mat):
        a=np.arange(len(u));b=(a+1)%len(u);c=a+len(u);d=b+len(u)
        self.add(np.vstack((u,v)),np.vstack((n,m)),np.vstack((np.stack((a,b,c),1),np.stack((c,b,d),1))),mat)

    def extrude(self,points,delta,mat):
        a=np.asarray(points,dtype=float)
        v=np.asarray(delta,dtype=float)
        b=a+v
        n=unit(v)
        # convex cross-section
        tri=[[0,i,i+1] for i in range(1,len(a)-1)]
        self.add(a,-n,tri,mat);self.add(b,n,tri,mat)
        for j in range(len(a)):self.quad(a[j-1],a[j],b[j],b[j-1],mat)

    def box(self,p,size,mat,R=I):
        u,v,w=R.T*(np.asarray(size)[:,None]*.5)
        p=np.asarray(p)-w
        self.extrude([p-u-v,p+u-v,p+u+v,p-u+v],2*w,mat)

    def lathe(self,p,axis,profile,mat,n=32):
        # profile entries (radius, axial coordinate[, radial normal, axial normal])
        rot=frame(axis)
        a=np.arange(n)*2*np.pi/n
        dirs=np.stack((np.cos(a),np.sin(a)),axis=1)@rot[:,:2].T
        axis=rot[:,2]
        rings=[np.asarray(p)+dirs*r[0]+axis*r[1] for r in profile]
        for k,(u,v) in enumerate(zip(profile[:-1],profile[1:])):
            slope=unit(np.array([v[1]-u[1],u[0]-v[0]]))
            def norm(w):
                s=w[2:] if len(w)>2 else slope
                return dirs*s[0]+axis*s[1]
            self.strip(rings[k],rings[k+1],norm(u),norm(v),mat)

    def cylinder(self,p,q,r,mat,n=24,rounding=0.):
        p=np.asarray(p);d=np.asarray(q)-p;L=np.linalg.norm(d)
        if L<1e-6:return
        if rounding:
            b=min(rounding,L*.48,r*.95)
            profile=[(0,0),(r-b,0,0,-1),(r-.3*b,.3*b,.707,-.707),(r,b,1.,0.),(r,L-b,1.,0.),
                     (r-.3*b,L-.3*b,.707,.707),(r-b,L,0,1),(0,L)]
        else:profile=[(0,0),(r,0),(r,L),(0,L)]
        self.lathe(p,d,profile,mat,n)

    def rod(self,p,axis,z0,z1,r,mat,n=24,rounding=0.):
        p=np.asarray(p);d=np.asarray(axis)
        self.cylinder(p+z0*d,p+z1*d,r,mat,n,rounding)


def cup_mesh(s):
    b=Builder(1)
    z=s.height/2;rb=s.rb;rt=s.rt
    green=material((161,207,93),28,23,.86)
    rim=material((212,244,163),63,26,.91)
    inside=material((157,201,89),25,32,.91)
    shade=material((149,188,88),12,45,.86)
    b.lathe(O,Z,[(0,-z),(rb-4,-z,0,-1),(rb-1,-z+1,.75,-.65),
                 (rb,-z+4,1,0),(rt,z-.55,1,-.02)],green,64)
    b.lathe(O,Z,[(rt,z-.55,1,0),(rt-.36,z,0,1),(rt-1.8,z,0,1),(rt-2.3,z-.65,-1,0)],rim,64)
    b.lathe(O,Z,[(rt-2.3,z-.65,-1,.02),(rb-2.4,-z+8,-1,.02),
                 (rb-4,-z+5,-.65,.75),(rb-6,-z+4,0,1)],inside,64)
    b.lathe(O,Z,[(rb-6,-z+4,0,1),(0,-z+4,0,1)],shade,64)
    # flat moulded handle with a small radius on the outer corners
    for line in handle_lines(s):
        tang=unit(np.gradient(line,axis=0))
        perp=np.column_stack((-tang[:,1],tang[:,0]))
        top=line+s.band*.5*perp;bottom=line-s.band*.5*perp
        left=np.array([0,s.handle_width/2,0])
        for k in range(len(line)-1):
            def point(xz):return np.array([xz[0],0,xz[1]])
            t0,t1=point(top[k]),point(top[k+1]);b0,b1=point(bottom[k]),point(bottom[k+1])
            b.quad(t0-left,t0+left,t1+left,t1-left,material((168,212,105),18,26,.84))
            b.quad(b0-left,b0+left,b1+left,b1-left,inside)
            for side in (-left,left):b.quad(t0+side,t1+side,b1+side,b0+side,green)
    return b.finish()


def stand_mesh(s,tree):
    b=Builder(2)
    whitewood=material((235,214,167),11,24,.65)
    edge=material((207,172,108),7,24,.71)
    post=material((215,175,108),7,24,.68)
    # rounded square base and central timber
    for half,z0,z1,rounding,color in [(s.block,0,s.base-1.5,7,edge),
             (s.block-1.5,s.base-1.5,s.base,7,whitewood),(s.post,s.base,s.post_z,1.3,post)]:
        a=np.arange(24)*np.pi/12+np.pi/24
        xy=np.stack((np.cos(a),np.sin(a)),1)
        outline=np.sign(xy)*(half-rounding)+rounding*xy
        b.extrude(np.c_[outline,xy[:,0]*0+z0],[0,0,z1-z0],color)
    for peg in branches(s):
        p=peg[:3];q=peg[3:6];d=unit(q-p)
        b.cylinder(p-3*d,p+2*d,peg[-1]+.6,material((165,122,73)),16)
        b.cylinder(p-1*d,q+3*d,peg[-1],whitewood,20,1.)
    return place(b.finish(),yaw(tree[2]),np.r_[tree[:2],s.table])


# UR wrist and parallel gripper materials
steel=material((153,151,145),47,18,.51)
silver=material((195,196,192),71,25,.55)
metal=material((73,71,66),22,22,.60)
black=material((27,27,26),12,22,.56)
blue=material((177,217,231),42,14,.63)
white=material((255,251,243),30,18,.92)
orange=material((242,137,52),24,20,.79)
darkorange=material((195,81,19),9,24,.70)


def housing(detail=True):
    b=Builder(3)
    b.box([0,0,8],[131,50,16],black)
    b.box([0,0,49],[151,51,69],material((90,86,78),24,19,.68))
    b.box([0,0,84.5],[150,49,3],material((72,70,65)))
    b.box([0,0,89],[131,28,7],black)
    b.box([0,0,18],[74,52,29],black)
    if detail:
        for side in [-1,1]:
            for x in [17.7,-2.3,-22.3,-42.3,-62.3]:
                b.cylinder([x,side*25.5,71],[x,side*26.2,71],2.6,silver,12)
            b.cylinder([-.3,side*25.5,52],[-.3,side*26.5,52],3.,material((218,255,249),14,21,.97),16)
            for x in [-59,59]:b.rod([x,side*20,0],Z,-1.3,1.5,3.2,silver,10)
            b.rod([71,side*10,0],Z,-1.,19,6.5,material((78,138,104)),16)
            b.rod([71,side*10,0],Z,-8.,1.,4.5,material((66,116,88)),16)
    return b.finish()


def finger(s,side,detail=True):
    # Local x is the opening direction. The orange flexible part has a
    # continuous inside web and diagonal ribs to the tapering outside web.
    b=Builder(3)
    b.box([21,0,94],[32,27,13],metal)
    b.box([23,0,90],[37,28.5,7],black)
    def section(vertices,a,c,color):
        b.extrude([[x,a,z] for x,z in vertices],[0,c-a,0],color)
    holder=[(0,102),(6,95),(37,95),(41,105),(41,155),(37,160),(32,160),(0,123)]
    for face in [-1,1]:
        section(holder,face*12.2,face*16.4,white)
        if detail:
            for x,z in [(35.5,118.7),(5.5,118.7),(35.5,154.6)]:
                b.cylinder([x,face*16,z],[x,face*16.9,z],2.6,metal,12)
                b.cylinder([x,face*16.9,z],[x,face*17.1,z],1.35,black,10)
    b.box((21,0,107),(39,26,14),white)
    z=s.tip;w=s.width*.5;h=s.shoulder;th=s.thickness;t=s.toe
    section([(0,113),(th,113),(th,h),(t,z),(0,z)],-w,w,darkorange if detail else orange)
    if detail:
        section([(-.2,112),(4,112),(4,z),(-.2,z)],-w-.3,w+.3,material((240,144,67),16,18,.76))
        section([(th-3,h),(th+.6,h),(t+.3,z),(t-2,z)],-w-.1,w+.1,orange)
        section([(th-3,113),(th+.6,113),(th+.6,h+1),(th-3,h+1)],-w,w,orange)
        for j in range(13):
            a=126+j*7.6
            d=min(11,(z-a)*.6);right=th-max(0,(a+d-h)/(z-h))*(th-t)
            section([(2,a),(right,a+d),(right,a+d+2.9),(2,a+3.1)],-w-.2,w+.2,orange)
        b.box((34.4,0,135),(6.,23.,41.),orange)
    return place(b.finish(),np.diag([side,1,1]))


def tool_meshes(s,detail=True):
    return housing(detail),finger(s,1,detail),finger(s,-1,detail)


def place_tool(parts,hand):
    p=hand[:3];r=hand[3:12].reshape(3,3).T;g=hand[12]*.5
    return [place(part,r,p+sign*g*r[:,0]) for part,sign in zip(parts,[0,1,-1])]
