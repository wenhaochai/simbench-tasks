"""Procedural table, arm and moulded packing insert meshes for both views.
A mesh is a list of triangles with vertex normals and one material per face.
"""
from functools import lru_cache
import numpy as np
from model import ry, BASE, MOUNT, SIZE, material, PARAM

# Materials in RGB, specularity. 1 and 2 have special shaders.
FOAM, WOOD, PLY, IRON, MOTOR, RIM, BLACK, CABLE, GREY, ALU, SCREW, WHITE, LED, RUBBER, TAPE, BLUE = range(1,17)
MATERIAL = np.array([
    [0,0,0,0], [235,252,255,0], [210,165,132,0], [145,102,73,.09],
    [12,17,22,.38], [16,22,27,.72], [23,29,36,.72], [6,9,12,.24],
    [9,11,15,.33], [47,56,64,.45], [79,92,110,.79], [126,139,150,.93],
    [152,160,163,.25], [34,255,199,-1], [12,15,16,.12], [224,173,73,.12], [23,38,56,.41]
], dtype=np.float32)


def unit(x):
    return x / np.maximum(1e-9, np.linalg.norm(x, axis=-1, keepdims=True))


def orient(a,b):
    z = unit(np.subtract(b,a))
    x = unit(np.cross([0,0,1.] if abs(z[2]) < .92 else [0,1.,0],z))
    return np.stack([x,np.cross(z,x),z],-1)


def move(mesh, p, r=None):
    m = mesh.copy()
    v = m[:,:18].reshape(-1,6,3)
    if r is not None:
        v[:] = v @ np.asarray(r,dtype=np.float32).T
    v[:,::2] += np.asarray(p,dtype=np.float32)
    return m


class Parts:
    def __init__(self):
        self.pieces = []

    def tri(self, pts, color, normals=None):
        pts = np.asarray(pts).reshape(-1,3,3)
        if normals is None:
            normals = unit(np.cross(pts[:,1]-pts[:,0],pts[:,2]-pts[:,0]))[:,None,:]
        t = np.empty((len(pts),19),np.float32)
        v = t[:,:18].reshape(-1,3,6)
        v[:,:,:3] = pts
        v[:,:,3:] = normals
        t[:,18] = color
        self.pieces.append(t)

    def face(self, pts, color, normal=None):
        pts = np.asarray(pts)
        idx = [[0,k,k+1] for k in range(1,len(pts)-1)]
        self.tri(pts[idx],color,normal)

    def add(self, mesh, p=(0,0,0), r=None):
        self.pieces.append(move(mesh,p,r))

    def box(self, center, dims, color, bevel=0., r=None):
        self.add(block(*map(float,dims),color,float(bevel)),center,r)

    def between(self, a,b,w,d,color,bevel=0.):
        self.box(np.add(a,b)*.5,[w,d,np.linalg.norm(np.subtract(a,b))],color,bevel,orient(a,b))

    def rod(self, a,b,r,color,n=16,bevel=0.):
        self.add(barrel(float(np.linalg.norm(np.subtract(b,a))),float(r),color,n,float(bevel)),a,orient(a,b))

    def wire(self, pts, r=3., color=CABLE, count=14, n=6):
        from scipy.interpolate import CubicSpline
        # Cubic interpolation through cable guides; parallel-transport frames.
        u = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts,axis=0),axis=1))]
        t = np.linspace(0,u[-1],count)
        sp = CubicSpline(u,pts)
        line = sp(t)
        tangent = unit(sp(t,1))
        a = np.empty_like(line)
        a[0] = orient(pts[0],pts[1])[:,0]
        for k in range(1,count):
            a[k] = unit(a[k-1]-tangent[k]*tangent[k].dot(a[k-1]))
        b = np.cross(tangent,a)
        phi = np.arange(n)*2*np.pi/n
        norm = a[:,None]*np.cos(phi)[None,:,None]+b[:,None]*np.sin(phi)[None,:,None]
        pos = line[:,None]+r*norm
        ids = np.arange(n*count).reshape(count,n)
        quads = np.stack([ids[:-1],np.roll(ids,-1,1)[:-1],np.roll(ids,-1,1)[1:],ids[1:]],-1)
        idx = quads.reshape(-1,4)[:,[[0,1,2],[0,2,3]]].reshape(-1,3)
        self.tri(pos.reshape(-1,3)[idx],color,norm.reshape(-1,3)[idx])

    def mesh(self):
        return np.concatenate(self.pieces)


@lru_cache(None)
def block(w,d,h,col,b):
    out = Parts()
    l = np.array([w,d,h],float)*.5
    b = min(b,l.min()*.85)
    core = l-b
    axes = np.eye(3)
    for i in range(3):
        j,k = (i+1)%3,(i+2)%3
        for s in [-1,1]:
            n = axes[i]*s
            pts = [[0,0,0]]*4
            for m,(u,v) in enumerate(((-1,-1),(1,-1),(1,1),(-1,1))):
                pts[m] = n*l[i]+axes[j]*(core[j]*u)+axes[k]*(core[k]*v)
            out.face(pts,col,n)
            if b>0:
                for t in [-1,1]:
                    p = s*axes[i]*core[i]+t*axes[j]*core[j]
                    p0,p1 = p+axes[k]*core[k],p-axes[k]*core[k]
                    dx,dy = n*b,axes[j]*(b*t)
                    out.face([p0+dx,p1+dx,p1+dy,p0+dy],col,unit(n+axes[j]*t))
    if b>0:
        for s in np.array(np.meshgrid([-1,1],[-1,1],[-1,1])).reshape(3,-1).T:
            out.tri(core*s+axes*(s*b),col,unit(s))
    return out.mesh()


@lru_cache(None)
def barrel(length,r,col,n,b):
    out = Parts()
    a = np.arange(n)*(2*np.pi/n)
    radial = np.stack([np.cos(a),np.sin(a),np.zeros(n)],-1)
    b = min(b,.85*r,.45*length)
    rings = [(r-b,0),(r,b),(r,length-b),(r-b,length)] if b else [(r,0),(r,length)]
    pts = [radial*q+[0,0,z] for q,z in rings]
    out.face(pts[0],col,[0,0,-1])
    out.face(pts[-1],col,[0,0,1])
    for k in range(len(rings)-1):
        norm = unit(radial+[0,0,np.sign(rings[k][0]-rings[k+1][0])])
        idx = np.stack([np.arange(n),np.roll(np.arange(n),-1)],-1)
        quad = np.concatenate([idx,idx[:,::-1]+n],-1)
        tri = quad[:,[[0,1,2],[0,2,3]]].reshape(-1,3)
        out.tri(np.vstack(pts[k:k+2])[tri],col,norm[tri%n])
    return out.mesh()


@lru_cache(None)
def foam_mesh(h):
    """The lobes, the shallow centre rib, two see-through openings and the
    slots in the raised end walls are built in the body's rest frame."""
    w,d = SIZE[:2]/2
    b = Parts()

    def slab(a,x,c,y,lo,hi,bevel=1.6):
        b.box([(a+x)*.5,(c+y)*.5,(lo+hi)*.5-h], [x-a,y-c,hi-lo], FOAM,bevel)

    high = 2*h
    # Low connecting web and two stepped through-holes. Overlap sections
    # below the shoulder of each rib to avoid cracks in the lower surface.
    slab(-126,126,-129,-84,0,38,.45)
    slab(-126,126,-26,124,0,38,.45)
    slab(-81,81,-89,155,0,80,1.8)
    slab(-73,73,-155,-82,0,80,1.1)
    for s in [-1,1]:
        def cut(a,x,*parts):
            slab(*( (a,x) if s>0 else (-x,-a) ),*parts)
        cut(103,127,-90,-21,0,38,.6)
        cut(69,127,-155,-122,0,43,.5)
        cut(123,w,-d,d,0,44,.9)
        cut(123,w,-d,-16,39,high,2.)
        cut(123,w,16,d,39,high,2.)
        # Small widened part of the finger-shaped cutout.
        cut(122.5,145,-19,19,36,50,1)
        cut(14,130,-d,-123,34,high,1.8)
        cut(79,125,120,129,0,39,1.)
    return b.mesh()


def bolt(b, pt, dr, rad=4, brass=False):
    n=unit(np.array(dr,dtype=float))
    b.rod(pt,pt+n*1.6,rad,ALU if not brass else WHITE,8,.55)
    b.rod(pt+n*1.5,pt+n*1.95,rad*.5,BLACK,6)


def servo(b,center,r,w):
    x,y,z=center
    b.rod([x,y-w*.5,z],[x,y+w*.5,z],r,MOTOR,20,3.)
    for s in [-1,1]:
        a1 = np.array([x,y+s*w*.5,z]);a2=a1+[0,s*4,0]
        b.rod(a1,a2,r*.87,RIM,20,1.3)
        b.rod(a2,a2+[0,s*2,0],r*.61,IRON,16)
        for th in np.arange(0,2*np.pi,2*np.pi/5):
            bolt(b,a2+[r*.72*np.cos(th),0,r*.72*np.sin(th)],[0,s,0],2.5)


@lru_cache(None)
def base_mesh():
    b=Parts()
    b.box([0,0,-5],[92,138,11],BLACK,3)
    b.box([0,0,21],[69,85,48],IRON,4)
    b.rod([0,0,0],[0,0,59],41,MOTOR,24,4)
    b.rod([0,0,51],[0,0,61],42,RIM,24,1.5)
    for u in (-1,1):
        for v in (-1,1):bolt(b,np.array([u*31,v*56,1]),[0,0,1])
    return b.mesh()


@lru_cache(None)
def rotary_mesh():
    b=Parts()
    b.rod([0,0,53],[0,0,75],38,BLACK,24,2.)
    b.box([8,0,85],[60,55,47],MOTOR,6)
    for s in (-1,1):b.box([12,29*s,89],[56,5,64],RIM,2)
    servo(b,[20,0,103.5],31.,67)
    return b.mesh()


@lru_cache(None)
def upper_mesh():
    b=Parts()
    b.box([-132,0,0],[235,42,45],IRON,4.)
    for s in (-1,1):
        b.box([-130,s*23,0],[241,6,50],MOTOR,2.5)
        for x in (-25,-231):
            b.box([x,s*29,0],[61,8,55],RIM,3)
            for dz in (-17,17):bolt(b,np.array([x,s*33,dz]),[0,s,0],3.)
    b.box([-67,0,-23],[74,22,3],BLACK,1.)
    b.box([-200,0,24],[65,25,4],BLACK,1.)
    servo(b,[-264,0,0],32,67)
    b.wire([[-12,24,15],[-80,20,27],[-150,21,26],[-225,25,25],[-264,31,28],[-282,37,6]],3.4)
    return b.mesh()


@lru_cache(None)
def forearm_mesh():
    b=Parts()
    M=ry(-np.arctan2(60.,245.))
    # Long two-sided black anodized arm. The bright stripe on the outside
    # is a printed equipment marking made of small light insets.
    b.box([118,0,29],[232,41,43],IRON,3.8,M)
    b.box([110,0,51],[178,40,4],MOTOR,1.6,M)
    b.box([148,0,66],[92,32,7],RIM,2.1,M)
    for s in [-1,1]:
        b.box([118,23*s,29],[236,6,47],MOTOR,1.7,M)
        b.box([29,28*s,7],[67,5,51],RIM,1.7,M)
        b.box([206,28*s,51],[75,5,51],RIM,1.7,M)
        for x in (28,52,168,210,222):
            for z in (-15,15):bolt(b,np.array([x,32*s,x*60/245+z]),[0,s,0],2.55)
        for k in range(7):
            x=75+12*k
            b.box([x,26.3*s,x*60/245-5],[8,.9,10],ALU,.3,M)
            if k not in (0,4):b.box([x,27.*s,x*60/245-5],[3,.9,4],MOTOR,.2,M)
    b.rod([44,0,34],[185,0,69],4.3,CABLE,8)
    b.box([209,0,52],[62,54,51],MOTOR,4.,M)
    servo(b,[245,0,60],29,61)
    b.wire([[0,24,23],[4,18,35],[56,12,42],[147,12,69],[220,16,88],[246,23,85]],3.2)
    return b.mesh()


@lru_cache(None)
def wrist_mesh():
    b=Parts()
    b.box([35,0,0],[69,49,41],MOTOR,4.)
    for s in [-1,1]:
        b.box([35,26*s,0],[72,6,42],RIM,2.7)
        for x in (17,52):bolt(b,np.array([x,29*s,6]),[0,s,0],3.1)
    b.rod([67.75,0,-28],[67.75,0,28],28,MOTOR,20,2.)
    b.rod([67.75,0,27],[67.75,0,31],24,GREY,20,1.2)
    return b.mesh()


@lru_cache(None)
def roll_mesh():
    b=Parts()
    b.box([26,0,0],[61,46,50],IRON,5)
    b.rod([23,0,0],[74,0,0],31,MOTOR,20,2)
    b.rod([55,0,0],[66,0,0],33,RIM,20,2)
    for s in [-1,1]:
        b.box([25,0,s*29],[87,47,5],GREY if s==1 else RIM,2.)
        b.rod([54,0,s*25],[54,0,s*31],23,GREY if s==1 else RIM,18,1.)
        for x in [12,44]:
            for y in [-15,15]:bolt(b,np.array([x,y,s*32]),[0,0,s],3.1)
    return b.mesh()


@lru_cache(None)
def hand_mesh():
    b=Parts()
    b.rod([-130,0,0],[-69,0,0],30,MOTOR,24,3)
    b.rod([-106,0,0],[-95,0,0],32,BLACK,24,2)
    b.box([-85,0,0],[60,66,48],IRON,4)
    b.box([-68,0,3],[39,57,63],MOTOR,3.6)
    b.box([-53,0,0],[23,93,42],RIM,4.)
    b.box([-68,0,34],[39,53,5],RIM,1.)
    b.box([-70,0,37],[24,39,3],GREY,1.)
    b.rod([-91,-83,5],[-91,83,5],9,MOTOR,14)
    for s in (-1,1):
        b.box([-83,s*36,5],[70,6,48],IRON,2.)
        b.rod([-91,56*s,5],[-91,89*s,5],24,RUBBER,20,4.)
        b.rod([-91,88*s,5],[-91,91*s,5],19,IRON,20,1.)
        b.rod([-91,91*s,5],[-91,93*s,5],8,BLACK,16)
        b.box([-87,s*40,2],[40,10,28],BLACK,2)
        b.box([-63,s*39,18],[22,16,14],GREY,2)
        for x in (-54,-101):bolt(b,np.array([x,39*s,0]),[0,s,0],3.)
    b.box([-119,22,17],[20,11,16],CABLE,1.5)
    b.rod([-120,-23,18],[-120,-26,22],3.,LED,8)
    b.rod([-94,-28,17],[-94,-31,20],3.,LED,8)
    for y in (-11,11):
        b.rod([-87,y,34],[-87,y,36],3.0,LED if y>0 else BLACK,10)
    b.wire([[-180,-12,21],[-140,-34,83],[-115,-56,94],[-91,-70,62],[-82,-41,15]],4.2)
    b.wire([[-159,-14,22],[-142,-40,79],[-111,-66,78],[-96,-63,54],[-94,-39,10]],2.9)
    return b.mesh()


@lru_cache(None)
def finger_mesh(s):
    b=Parts()
    b.box([-51,26*s,0],[20,26,34],RIM,2.8)
    b.box([-45,22*s,0],[14,20,39],MOTOR,2)
    # A tapered finger seen nearly end-on when the wrist is pitched down.
    outline=np.array([[-53,5],[-53,28],[-35,19],[-8,9.7],[0,7.8],[1.5,4.3],[-1,3.9],[-40,3.5]])
    top=np.c_[outline[:,0],s*outline[:,1],np.interp(outline[:,0],[-53,1],[14,11])]
    bot=top*[1,1,-1]
    b.face(top,IRON,[0,0,1]);b.face(bot,IRON,[0,0,-1])
    for k in range(len(top)):
        m=k-1
        b.face([top[m],top[k],bot[k],bot[m]],MOTOR if k in (2,3,4) else IRON)
    b.box([-16,2*s,-1],[31,4.,16],RUBBER,1.)
    return b.mesh()


def arm_parts(robot, j, side):
    base=BASE[side]
    shoulder,elbow,wrist,pivot,_=[v[j,side] for v in robot.points]
    r0,r1,r2,r3,r4,r5=[v[j,side] for v in robot.axes]
    # The optical model fixes the positions of the actuators. The compliant
    # pad volume is offset from the ideal jaw centre; taper into the mount.
    delta=material(PARAM)[2][side]
    tip=robot.tip[j,side]+delta*.48
    items=[(base_mesh(),base,MOUNT[side]),(rotary_mesh(),base,r0),
           (upper_mesh(),shoulder,r1),(forearm_mesh(),elbow,r2),
           (wrist_mesh(),wrist,r3),(roll_mesh(),pivot,r4), (hand_mesh(),tip,r5)]
    for sign in (-1,1):
        p=tip+delta*.29+sign*.5*robot.gap[j,side]*r5[:,1]
        items.append((finger_mesh(sign),p,r5))
    return [move(mesh,p,r) for mesh,p,r in items]


@lru_cache(None)
def table_mesh():
    b=Parts()
    # The worktop is tessellated to approximate the calibrated radial lens.
    b.box([10,0,-48],[1212,784,4],PLY,1)
    for x in np.arange(-600,620,61):
        for y in range(-396,396,66):
            b.face([[x,y,0],[x+61,y,0],[x+61,y+66,0],[x,y+66,0]],WOOD,[0,0,1])
        for s in [-1,1]:
            y=396*s
            b.face([[x,y,0],[x+61,y,0],[x+61,y,-49],[x,y,-49]],PLY,[0,s,0])
    for y in range(-396,396,66):
        for s in [-1,1]:
            x=10+610*s
            b.face([[x,y,0],[x,y+66,0],[x,y+66,-49],[x,y,-49]],PLY,[s,0,0])
    for s in [-1,1]:
        b.box([0,s*365,11],[971,22,22],IRON,1.6)
        b.box([0,s*365,22],[964,5,1.5],BLACK,.25)
        b.box([0,s*357,22.4],[954,1.6,1],GREY,.2)
        for z in (426,485):
            b.box([s*z,0,11],[22,754,22],IRON,1.5)
            b.box([s*z,0,22],[6,749,1.5],BLACK,.4)
            b.box([s*(z+7),0,22.4],[1.6,744,1],GREY,.3)
        for t in [-1,1]:
            b.box([453*s,352*t,24],[86,48,5],MOTOR,2.)
            for x in (429,480):bolt(b,np.array([s*x,t*355,26]),[0,0,1],5)
            b.between([s*427,t*311,12],[s*378,t*365,12],16,19,IRON,1.4)
            b.box([s*455,t*304,-378],[48,48,716],IRON,4.)
        b.box([455*s,0,24],[112,160,9],IRON,4)
        b.wire([[455*s,33,51],[467*s,-38,48],[458*s,-110,37],[452*s,-168,29],
                [468*s,-271,31],[499*s,-367,35],[555*s,-398,12],[606*s,-424,-70]],6.2,count=28)
        b.wire([[455*s,11,44],[490*s,-76,40],[483*s,-191,34],[502*s,-251,32],[570*s,-355,35],[620*s,-384,-4]],3.9,count=24)
        b.rod([s*428,-365,32],[s*656,-437,34],9.3,BLACK,10)
    for x in (-407,-123,92,419):
        b.box([x,366,25],[29,32,11],RIM,2)
        b.wire([[x-9,354,19],[x-2,383,62],[x+2,391,69],[x+9,395,25],[x+11,401,-27]],5.6,count=15)
    b.box([6,-366,27],[54,30,18],MOTOR,2.5)
    b.box([6,-378,28],[27,11,14],GREY,2)
    b.box([48,-378,29],[7,4,6],LED,1)
    return b.mesh()
