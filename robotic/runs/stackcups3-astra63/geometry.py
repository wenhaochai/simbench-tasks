"""Procedural meshes for the scene and the articulated Piper arm.

Units: mm. Vertices are laid out as [position, normal, BGR, specular,
material, object]. The same meshes shade the videos and occlude the masks.
"""
import numpy as np
from camera import R0, R1, HEIGHT, FLOOR, unit
from physics import PARAMS

BLACK = (23, 23, 17)
RUBBER = (12, 11, 9)
GRAPHITE = (35, 35, 29)
STEEL = (187, 186, 185)
SILVER = (206, 201, 191)
LED = (44, 118, 49)
EYE = np.eye(3)


def axes(z, ref=None):
    z = unit(np.asarray(z, float))
    if ref is None:
        ref = [0, 1, 0] if abs(z[1])<.93 else [1, 0, 0]
    x = unit(np.cross(ref, z))
    return np.stack((x, np.cross(z,x), z))


def strips(n, count):
    # Join successive rings by two triangles per segment.
    j = np.arange(n*(count-1)).reshape(-1,n)
    k = np.roll(j, -1, axis=1).ravel()
    j = j.ravel()
    return np.vstack((np.c_[j,k,k+n],np.c_[j,k+n,j+n])).astype(np.int32)


def make_part(pts, normals, col, shine, mat, obj, faces):
    pts = np.reshape(pts, (-1,3))
    v = np.empty((len(pts),12), 'f')
    v[:, :3] = pts
    v[:, 3:6] = np.reshape(normals,(-1,3))
    v[:, 6:9] = col
    v[:, 9:] = (shine, mat, obj)
    return v, np.ascontiguousarray(faces,np.int32)


def join(parts):
    vertices = []
    faces = []
    offset = 0
    for v, f in parts:
        vertices.append(v)
        faces.append(f+offset)
        offset += len(v)
    return np.concatenate(vertices), np.concatenate(faces)


class Shape:
    def __init__(self, obj=4):
        self.parts = []
        self.obj = obj

    def piece(self, pts, normals, color, faces, shine, mat=0):
        self.parts.append(make_part(pts, normals, color, shine, mat, self.obj, faces))

    def lathe(self, p, direction, profile, color, shine=12., n=28, mat=0):
        """Turn an (axial coordinate, radius) profile around an axis."""
        rot = axes(direction)
        t = np.arange(n)*(2*np.pi/n)
        radial = np.cos(t)[:,None]*rot[0]+np.sin(t)[:,None]*rot[1]
        profile = np.asarray(profile)
        z,r = profile[:,0],profile[:,1]
        points = p+z[:,None,None]*rot[2]+r[:,None,None]*radial
        # Interpolate adjacent profile face normals, retaining rings at creases.
        diff = unit(np.diff(profile,axis=0))
        d = unit(np.vstack((diff[0],diff[:-1]+diff[1:],diff[-1])))
        normals = d[:,None,0:1]*radial-d[:,None,1:2]*rot[2]
        col = np.asarray(color)
        if col.ndim==2:
            col = np.repeat(col,n,axis=0)
        self.piece(points,normals,col,strips(n,len(z)),shine,mat)

    def cyl(self, p, end, radius, color=BLACK, shine=16., bevel=1.3, n=24, mat=0):
        d = np.subtract(end,p)
        h = np.linalg.norm(d)
        b = min(bevel,.48*h,.74*radius)
        r = radius
        self.lathe(p,d,[(0,0),(0,r-b),(.32*b,r-.24*b),(b,r),
                        (h-b,r),(h-.32*b,r-.24*b),(h,r-b),(h,0)],color,shine,n,mat)

    def box(self, p, size, color=BLACK, shine=9., radius=0., rot=EYE, mat=0):
        """Extruded rectangle with a rounded footprint, local z is extrusion."""
        a,b,c = np.array(size)*.5
        r = min(radius, a*.99, b*.99)
        if r>0:
            angle = np.arange(4)[:,None]*np.pi/2+np.linspace(0,np.pi/2,5)
            cs = np.stack((np.cos(angle),np.sin(angle)),axis=2)
            xy = cs*r+np.array([[1,1],[-1,1],[-1,-1],[1,-1]])[:,None]*[a-r,b-r]
            xy = xy.reshape(-1,2)
            normal = cs.reshape(-1,2)
        else:
            xy = np.array([[a,b],[-a,b],[-a,-b],[a,-b]])
            normal = None
        q = np.stack((np.c_[xy,np.full(len(xy),-c)],np.c_[xy,np.full(len(xy),c)]))
        for s in range(2):
            i = np.arange(1,len(xy)-1)
            self.piece(p+q[s]@rot,(2*s-1)*rot[2],color,np.c_[i*0,i,i+1],shine,mat)
        if normal is None:
            for j in range(4):
                self.piece(p+q[:,[j,(j+1)%4]]@rot,[rot[1],-rot[0],-rot[1],rot[0]][j],
                           color,[[0,1,2],[1,3,2]],shine,mat)
        else:
            self.piece(p+q@rot,np.tile(normal@rot[:2],(2,1)),color,strips(len(xy),2),shine,mat)

    def mesh(self):
        return join(self.parts)


def tumbler(ident, detailed):
    obj = Shape(ident)
    r,h,b = R1,HEIGHT,R0
    n = 72 if detailed else 56
    wall = np.array([173,172,171])
    lip = [214,215,214]
    # Different tones of white plastic. A shallow dish inside the closed end,
    # a thin hollow shell and a rolled bead around its open end.
    profile = [(1.,b-1.38),(2.5,b-1.4),(8.,b-2.0),(30.,b-4.75),
               (67.,b-9.15),(h-3,r+.26),(h-.35,r)]
    colors = [lip,[204,203,202],wall+[2,1,0],wall-[1,1,1],wall,wall+[4,4,4],[197,197,196]]
    obj.lathe([0,0,0],[0,0,1],profile,colors,1.,n,1)
    obj.lathe([0,0,0],[0,0,1],[(0,b-1.2),(.17,b-.37),(.88,b),(1.9,b-.04),(2.67,b-.42),(2.95,b-1.40)],
              [[202,202,201],lip,[226,225,223],[225,225,223],lip,[208,207,205]],1.1,n,2)
    obj.lathe([0,0,0],[0,0,1],[(h-.4,r),(h,r-.22),(h,r-.85),(h-.32,r-1),
              (h-4.8,r-.67),(h-6.3,r-1.6),(h-6.6,r-4),(h-6.6,13),(h-6.6,0)],
              [[202,203,200],[218,218,215],[215,215,212],[202,202,199],[195,195,191],
               [199,201,197],[215,215,210],[221,220,216],[222,220,216]],.48,n,2)
    obj.lathe([0,0,0],[0,0,1],[(h-7.3,0),(h-7.3,r-1.2),(h-10,r-.18),(3,b-2.5),(0,b-1.2)],
              [[138,139,140],[136,136,135],[139,140,139],[177,176,173],lip],.3,n,1)
    return obj.mesh()


def gripper(detailed):
    b = Shape(5)
    # End link, encoders and aluminium flange.
    b.cyl((0,-5,-91),(0,-5,3),27.1,BLACK,22.,3.)
    b.cyl((0,-5,-79),(0,-5,-47),27.9,BLACK,24.,3.)
    b.cyl((0,-5,-21),(0,-5,-7),27.4,(213,216,210),23.,.6)
    b.cyl((0,-5,-5),(0,-5,11),27.5,RUBBER,12.,.7)
    b.cyl((-27,-5,-37),(-28,-5,-37),1.1,LED,6.,.3,10,3)
    b.cyl((-26,-5,-62),(-29.7,-5,-62),5.,GRAPHITE,18.,.8,16)
    b.cyl((-28,-5,-62),(-30.6,-5,-62),3.7,RUBBER,3.,.4,16)
    b.box((-3,-5,30),(56,57,51),BLACK,14.,6.)
    b.box((-5,-6,49),(24,160,13),BLACK,14.,2.)
    b.box((-4,-6,57),(18,147,7),GRAPHITE,24.,1.)
    for sign in (-1,1):
        def rail(y):return -6+sign*y
        b.box((-5,rail(78.),49),(26,5,20),BLACK,15.,1.)
        for xx in (-14,3):
            b.cyl((xx,rail(19),25),(xx,rail(79),40),2.05,GRAPHITE,15.,.5,12)
            b.cyl((xx,rail(22),45),(xx,rail(76),45),3.2,GRAPHITE,19.,.4,12)
        b.box((-6,rail(48),44),(15,56,8),RUBBER,14.)
        b.box((-5,rail(43),38),(12,38,9),BLACK,24.)
    # Mount and wrist depth camera. The top plate carries two bright bolts.
    b.box((-48,-7,21),(64,41,9),BLACK,14.,3.)
    for y in (-27,13):
        b.box((-48,y,15.5),(53,3,11),GRAPHITE,18.,1.)
    b.box((-60,-19,18),(29,54,7),BLACK,12.,4.)
    b.box((-80.5,-36.6,22.6),(18.8,86.8,14.9),SILVER,40.,7.)
    b.box((-79.3,-35.6,14.6),(23.5,82.3,3.6),GRAPHITE,19.,8.)
    b.box((-80.7,-36.6,30.1),(15.6,80,1.5),GRAPHITE,24.,6.)
    for y in (-59.28,-15.05):
        b.cyl((-83.15,y,14.8),(-83.15,y,11.3),7.05,STEEL,85.,1.25,22)
        if detailed:
            b.cyl((-83.15,y,11.33),(-83.15,y,10.97),5.25,(135,137,137),61.,.28,22)
        b.cyl((-83.15,y,11.35),(-83.15,y,10.8),2.65,(82,85,87),50.,.1,6)
        if detailed:
            b.cyl((-83.15,y,10.9),(-83.15,y,10.65),1.28,(144,145,147),6.,.1,6)
    for y in (-68.,-41.,-5.):
        b.cyl((-81.3,y,30.4),(-81.3,y,31.2),5.2,RUBBER,5.,.5,18)
        b.cyl((-81.3,y,31.),(-81.3,y,31.55),3.8,(54,39,26),41.,.1,16)
    b.box((-80,-87,20),(8,17,8),GRAPHITE,19.,2.)
    b.cyl((-80,-94,20),(-80,-101,20),3.4,GRAPHITE,18.,.55,12)
    b.box((-80,-30,22),(15,79,16),SILVER,38.,7.)
    if detailed:
        for yy in np.arange(-70.,-1.,3.15):
            b.box((-89.9,yy,24),(1.,1.19,3.),(72,71,71),4.)
            b.box((-89.87,yy,27.2),(1.,.79,1.2),(98,96,94),10.)
        for ang in np.arange(-1.3,1.3,.187):
            p = np.array([-27.25*np.cos(ang),-5+27.25*np.sin(ang),-15.+1.6*np.sin(22*ang)])
            b.cyl(p,p+[0,0,2+np.sin(ang*31)],.62,(88,85,83),2.,.1,5)
    return b.mesh()


def jaw(sign):
    b = Shape(6)
    # The pad y=0 plane is the inside. Cross-sections of the cast finger
    # transition from thin rubber near the tip to a much wider root.
    xp = PARAMS['x0']
    w = PARAMS['halfwidth']
    z = PARAMS['tip']
    # Rubber projects past the backing. Wider shoulder and convex back
    # match the sample profile used in the contact calculation.
    pts = []
    for t in [55.,62.,69.,76.,83.,90.,97.,104.,111.,118.,125.,132.,z-2.,z]:
        y0 = np.interp(t,[55,66,88,z-3,z],[4.,2.,0.,0.,1.5])
        y1 = 7+PARAMS['backY']*(max(0.,(131.-max(t,64.))/64.))**1.7
        xb = xp+w+(PARAMS['backX']-xp-w)*np.clip((121.-t)/26.,0.,1.)
        xlo = xp-w
        if t>=z-2:
            xlo += (t-z+2)*1.5
            xb -= (t-z+2)*1.5
            y1 -= (t-z+2)*.8
        pts.append(np.array([[xlo,sign*y0,t],[xp+w,sign*y0,t],
                             [xb,sign*y1,t],[xlo,sign*y1,t]]))
    pts = np.array(pts)
    for k,n in enumerate(([0,-sign,0],[1,0,0],[0,sign,.23],[-1,0,0])):
        face = pts[:,[k,(k+1)%4]]
        j = np.arange(0,len(pts)*2-2,2)
        b.piece(face,unit(np.array(n)),RUBBER if k==0 else BLACK,
                np.r_[np.c_[j,j+1,j+3],np.c_[j,j+2,j+3]],7.)
    b.piece(pts[-1],[0,0,1],RUBBER,[[0,1,2],[0,2,3]],6.)
    b.box((-2,sign*13,60),(29,26,12),BLACK,16.,2.)
    for xx in (-13,5):
        b.cyl((xx,sign*13,61),(xx,sign*13,51),3.7,(79,75,65),24.,.6,12)
    return b.mesh()


def wrist():
    b = Shape()
    b.cyl((0,-38,0),(0,31,0),30.6,BLACK,19.,4.,32)
    b.cyl((0,-38,0),(0,-32,0),31.2,GRAPHITE,16.,1.,30)
    b.cyl((0,23,0),(0,30,0),31.3,RUBBER,12.,1.,30)
    b.cyl((0,-40,0),(0,-36,0),26.,BLACK,14.,.8)
    b.cyl((0,29,0),(0,32,0),26.,BLACK,14.,.8)
    b.cyl((0,-40,0),(0,-40.8,0),13.,GRAPHITE,16.,.3)
    b.cyl((-30,14,0),(-31.5,14,0),1.1,LED,9.,.4,10,3)
    b.cyl((0,-38.6,0),(0,-37.0,0),30.,(58,61,60),30.,.4,30)
    b.cyl((0,30.5,0),(0,33,0),17.,GRAPHITE,29.,.7,22)
    for y in (-16,7):
        b.cyl((-17,y,-21),(-20.2,y,-24),2.4,(148,149,148),39.,.55,12)
        b.cyl((-20,y,-23.7),(-20.5,y,-24.4),1.23,GRAPHITE,27.,.12,6)
    return b.mesh()


def arm_segment(upper):
    b = Shape()
    length = 285 if upper else 251.8
    if upper:
        b.lathe([0,0,0],[0,0,1],[(0,0),(0,41),(25,43),(86,32),(190,30),
                 (239,34),(261,37),(284,35),(284,0)],BLACK,20.)
        b.cyl((0,0,43),(0,0,50),39.,GRAPHITE,11.,1.)
        b.box((-6,-25,151),(26,16,157),GRAPHITE,16.,5.)
        for y in [-41,41]:
            b.cyl((0,y,0),(0,y,38),6.2,BLACK,21.,1.,16)
    else:
        b.lathe([0,0,0],[0,0,1],[(0,0),(0,35),(46,36),(89,29),(128,28),
                 (148,30),(194,30),(210,28),(235,22),(241,0)],BLACK,22.)
        b.cyl((0,0,109),(0,0,113),29.,RUBBER,13.)
        b.cyl((0,0,142),(0,0,154),30.2,GRAPHITE,19.,1.)
        for side in [-1,1]:
            b.box((0,side*29,length-27),(36,7,52),BLACK,16.,3.)
            b.cyl((-16,side*11,length-42),(-23,side*11,length-42),2.45,STEEL,20.,.5,12)
    return b.mesh()


def pivot(elbow=False):
    b = Shape()
    r = 37.6 if elbow else 47.
    length = 48. if elbow else 56.
    b.cyl((0,-length,0),(0,length,0),r,BLACK,21.,3.,36)
    for s in (-1,1):
        b.cyl((0,s*(length-7),0),(0,s*(length+2),0),r+.7,GRAPHITE,20.,1.5,32)
        b.cyl((0,s*(length+1),0),(0,s*(length+6),0),r-4,BLACK,18.,1.5,32)
        b.cyl((0,s*(length+5),0),(0,s*(length+7),0),r-10,RUBBER,11.,.8,28)
        for a in np.arange(6)*np.pi/3:
            x,z = (r-6.5)*np.array([np.cos(a),np.sin(a)])
            b.cyl((x,s*(length+4),z),(x,s*(length+6.2),z),1.7,(112,112,110),18.,.3,10)
    return b.mesh()


def base():
    b = Shape(8)
    b.box((-54,-.5,FLOOR+4.4),(201,257,9.),BLACK,14.,7.)
    b.box((-35,0,FLOOR+11.),(129,186,6.),RUBBER,9.,4.)
    for y in [-113,-73,73,113]:
        for x in [30.,-136.]:
            b.cyl((x,y,FLOOR+8.),(x,y,FLOOR+9.6),5.,RUBBER,3.,.4,14)
    b.cyl((0,0,FLOOR+13),(0,0,23.),60.,BLACK,21.,2.,36)
    b.cyl((0,0,20.),(0,0,62.),53.,BLACK,17.,2.,36)
    b.cyl((0,0,55.),(0,0,64.),53.3,GRAPHITE,22.,2.,36)
    b.cyl((0,0,63.),(0,0,111.),48.7,BLACK,19.,2.,36)
    b.cyl((0,0,67.),(0,0,70.),48.95,(45,43,40),17.,.6,36)
    return b.mesh()


def cable(centers, radius, color, count=8):
    x = np.arange(count)*2*np.pi/count
    tangents = unit(np.gradient(centers,axis=0))
    side = unit(np.cross(tangents,[0,0,1]))
    up = np.cross(side,tangents)
    normals = side[:,None]*np.cos(x)[None,:,None]+up[:,None]*np.sin(x)[None,:,None]
    return make_part(centers[:,None]+radius*normals, normals, color,17.,0,7,strips(count,len(centers)))


def smooth_path(points,n=22):
    # Catmull-Rom chain in 3D.
    p = np.array(points)
    vals = np.linspace(0,len(p)-1.000001,n)
    j = vals.astype(int)
    t = (vals-j)[:,None]
    q = np.concatenate([p[:1],p,p[-1:]])
    a,b,c,d = (q[j+k] for k in range(4))
    return b+.5*t*(c-a+t*(2*a-5*b+4*c-d+t*(-a+3*b-3*c+d)))


class Model:
    """Shared meshes cached in each link frame, transformed by FK at runtime."""
    def __init__(self, detailed=False):
        self.detailed = detailed
        self.parts = [tumbler(i+1,detailed) for i in range(3)]
        self.parts.extend([gripper(detailed),jaw(-1),jaw(1),wrist(),arm_segment(False),
                           pivot(True),arm_segment(True),pivot(),base()])
        self.v, self.f = join(self.parts)
        self.groups = []
        offset = 0
        for vertices,_ in self.parts:
            self.groups.append((slice(offset,offset+len(vertices)),vertices))
            offset += len(vertices)

    def frame(self, hand, joints, cups):
        p = hand[:3]
        r = hand[3:12].reshape(3,3)
        c,s = np.cos(joints[0]),np.sin(joints[0])
        shoulder = np.array([0.,0.,123.])
        yaw = np.array([[c,s,0],[-s,c,0],[0,0,1.]])
        angle = joints[1]-np.deg2rad(82.22)
        upper = np.array([np.sin(angle),0,np.cos(angle)])@yaw
        elbow = shoulder+upper*285.
        wrist_pt = p-r[2]*90.89
        forearm = axes(wrist_pt-elbow,yaw[1])
        start = p+r[1]*PARAMS['center']
        gap = max(0.,hand[12]*PARAMS['separationScale']*.5-PARAMS['skin'])
        groups = [(q[:3],axes(q[3:6])) for q in cups]
        groups.extend([(p,r), (start-r[1]*gap,r), (start+r[1]*gap,r), (wrist_pt,r), (elbow,forearm),
                       (elbow,yaw), (shoulder,axes(upper,yaw[1])), (shoulder,yaw), (np.zeros(3),EYE)])
        v = self.v.copy()
        for (part,vs),(xyz,rot) in zip(self.groups,groups):
            R = np.asarray(rot, 'f')
            v[part,:3] = vs[:,:3]@R+np.asarray(xyz,'f')
            v[part,3:6] = vs[:,3:6]@R
        # Two flexible leads, one strapped to the forearm, one around the wrist.
        q = p+np.array([[-80,-98,20],[-78,-114,15],[-50,-141,-12],[-12,-150,-35]])@r
        end = wrist_pt+np.array([[76,-117,-9],[52,-57,-87],[10,-32,-166],[2,-26,-185]])@forearm
        lead = cable(smooth_path(np.vstack([q,end]),40),2.1,(45,43,41))
        q2 = p+np.array([[-7,-32,-41],[-8,-45,-41],[-8,-65,-46],[-6,-80,-34],
                          [-6,-65,-9],[-8,-46,-12],[-8,-32,7]])@r
        coil = cable(smooth_path(q2,23),2.35,(30,29,26))
        verts,faces = join([(v,self.f),lead,coil])
        lights = np.r_[cups[:,:6].ravel(),p,r[2],r[0],r[1],gap+4.].astype('f')
        return verts, faces, lights
