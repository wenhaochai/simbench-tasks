import numpy as np
from geometry import UP,normalize,FLOOR,EYE
from pathlib import Path
# SO-101 links. Local length, lateral and vertical directions are x, y and z.
X,Y,Z=np.eye(3)
I=np.eye(3)
PLA=np.array([210,91,100.])
DARK=np.array([58,49,46.])
METAL=np.array([187,184,166.])
PURPLE=np.array([168,60,78.])
BLACK=np.array([35,26,23.])

def merge(meshes):
    v,f,c=[],[],[]
    n=0
    for a,b,d in meshes:
        v.append(a)
        f.append(b+n)
        c.append(d)
        n+=len(a)
    return np.vstack(v),np.vstack(f).astype('int32'),np.vstack(c)

def rings(points,color,ends=True):
    n,m,_=points.shape
    faces=[]
    verts=[]
    colors=[]
    def poly(p):
        start=len(verts)
        verts.extend(p)
        colors.extend([color]*len(p))
        faces.extend([[start,start+k,start+k+1] for k in range(1,len(p)-1)])
    for i in range(n-1):
        for j in range(m):
            k=(j+1)%m
            poly([points[i,j],points[i,k],points[i+1,k],points[i+1,j]])
    if ends:
        poly(points[0,::-1])
        poly(points[-1])
    return np.array(verts),np.array(faces),np.array(colors)

def box(p,half,col,R=I,bevel=.0012):
    a,b,c=half
    d=min(bevel,b*.45,c*.45)
    profile=np.array([[b,c-d],[b-d,c],[-b+d,c],[-b,c-d],[-b,-c+d],[-b+d,-c],[b-d,-c],[b,-c+d]])
    q=np.array([np.column_stack([np.full(8,x),profile*s]) for x,s in [(-a,.96),(-a+min(d,a*.3),1),(a-min(d,a*.3),1),(a,.96)]])
    return rings(q@R.T+p,col)

def cyl(p,axis,r,length,col,n=16):
    a=normalize(axis)
    b=normalize(np.cross(Z if abs(a@Z)<.92 else X,a))
    c=np.cross(a,b)
    phi=np.arange(n)*2*np.pi/n
    circ=r*(b*np.cos(phi)[:,None]+c*np.sin(phi)[:,None])
    return rings(np.array([p+circ*.95,p+circ+a*min(.0005,length*.2),p+circ+a*(length-min(.0005,length*.2)),p+circ*.95+a*length]),col)

def bolts(p,axis,r=.0024):
    return [cyl(p,axis,r,.0010,METAL,12),cyl(p+axis*.001,axis,r*.42,.00012,BLACK,6)]

def tube(points,r,col):
    pts=np.array(points)
    tan=normalize(np.gradient(pts,axis=0))
    a=normalize(np.cross(tan,[0.23,.91,.34]))
    b=np.cross(tan,a)
    s=np.arange(7)*2*np.pi/7
    return rings(pts[:,None]+r*(a[:,None]*np.cos(s)[None,:,None]+b[:,None]*np.sin(s)[None,:,None]),col)

def cable(points,r,col):
    from scipy.interpolate import CubicSpline
    p=np.asarray(points)
    t=np.r_[0,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]
    return tube(CubicSpline(t,p,bc_type='natural')(np.linspace(0,t[-1],max(12,int(t[-1]/.004)))),r,col)

def material(mesh):
    # Flat shading on the printed facets, including the bevels. Store normals
    # per vertex so lighting stays fixed in world coordinates as the links turn.
    v,f,c=mesh
    n=np.zeros_like(v)
    nn=np.cross(v[f[:,1]]-v[f[:,0]],v[f[:,2]]-v[f[:,0]])
    nn=normalize(nn)
    for k in range(3):
        np.add.at(n,f[:,k],nn)
    return v,f,c,normalize(n)

def build_models():
    models=[]
    metal=[]
    for i in range(4):
        with np.load(Path(__file__).with_name(f'link{i}.npz')) as data:
            models.append((data['v'],data['f'],data['c'].astype('float32'),data['n'].astype('float32')))
            metal.append(np.flatnonzero(data['metal']) if 'metal' in data.files else np.empty(0,int))
    # Long printed shoulder link. Its two flanges surround the elbow actuator.
    dr=normalize(np.array([.028,0,.11257]))
    ur=np.cross(dr,Y)
    ru=np.stack([dr,Y,ur],1)
    upper=[box(dr*.053,[.056,.015,.011],PLA,ru),box(dr*.095,[.023,.018,.016],DARK,ru)]
    for sign in (-1,1):
        upper.append(box(dr*.053+Y*.014*sign,[.044,.002,.0135],PURPLE,ru))
        upper.append(box(dr*.109+Y*.021*sign,[.019,.003,.018],PLA,ru))
        upper.extend(bolts(dr*.116+Y*.024*sign,Y*sign,.005))
        upper.extend(bolts(dr*.018+Y*.017*sign,Y*sign,.0035))
        for d in [.04,.068]:
            upper.extend(bolts(dr*d+ur*.0115+Y*.009*sign,ur,.0021))
    upper.append(cable([dr*.02+ur*.014+Y*.015,dr*.052+ur*.019+Y*.020,
                        dr*.083+ur*.021+Y*.019,dr*.094+ur*.017+Y*.009],.0015,BLACK))
    models.append(material(merge(upper)))
    # Fixed base and the yoke which follows the first (pan) motor.
    fixed=[box([.045,0,FLOOR+.006],[.046,.041,.006],DARK,bevel=.0035),
           box([.039,0,FLOOR+.015],[.039,.036,.005],PURPLE,bevel=.003),
           box([.039,0,-.004],[.031,.026,.030],PLA,bevel=.003),
           box([.039,0,.032],[.029,.023,.010],DARK),
           cyl([.03884,0,.036],Z,.028,.007,PURPLE,28)]
    for sign in (-1,1):
        fixed.append(box([.048,sign*.026,.004],[.014,.0017,.017],DARK))
        for x in [.027,.052]:
            fixed.extend(bolts(np.array([x,sign*.028,.014]),sign*Y,.0023))
        for x in [.009,.080]:
            fixed.extend(bolts(np.array([x,sign*.033,FLOOR+.012]),Z,.0028))
    models.append(material(merge(fixed)))
    yoke=[cyl([0,0,.042],Z,.029,.008,PLA,28),box([.008,0,.064],[.027,.022,.017],PURPLE),
          box([.023,0,.087],[.024,.022,.015],DARK),cyl([.0304,-.022,.1166],Y,.0165,.044,DARK,24)]
    for sign in (-1,1):
        yoke.append(box([.024,sign*.025,.091],[.021,.0035,.028],PLA,bevel=.0025))
        yoke.append(cyl([.0304,sign*.026,.1166],sign*Y,.015,.006,PLA,24))
        yoke.extend(bolts(np.array([.0304,sign*.032,.1166]),sign*Y,.0062))
        for x in [.0075,.041]:
            yoke.extend(bolts(np.array([x,sign*.029,.071]),sign*Y,.0021))
    models.append(material(merge(yoke)))
    metal.extend(np.empty(0,int) for _ in models[len(metal):])
    return [(*mesh,indices) for mesh,indices in zip(models,metal)]

def part_frames(pose,j):
    H,R,g,wr,el,sh,fore,upper=[v[j] for v in pose]
    side=normalize(np.array([0,.987,-.160]))
    back=np.cross(X,side)
    hinge=np.array([-.008,.0095,-.0115])-.066*X-.017*side
    ang=np.deg2rad((g-1.60)*1.50)
    c=np.cos(ang)
    s=np.sin(ang)
    hingeR=np.outer(X*c-side*s,X)+np.outer(X*s+side*c,side)+np.outer(back,back)
    b=fore[:,1]
    t=R[:,0]
    wrist=np.stack([t,b,np.cross(t,b)],axis=1)
    return [(H,R),(H+R@(hinge-hingeR@hinge),R@hingeR),(wr,wrist),(el,fore),(sh,upper),(np.zeros(3),I),(np.array([.038835,0,0]),np.stack([np.cross(b,UP),b,UP],axis=1))]

def polished_steel(vertices, normals, eye, light):
    view = normalize(eye - vertices)
    reflected = 2*(normals*view).sum(1)[:,None]*normals - view
    sky = np.clip(.5 + .5*reflected[:,2], 0., 1.)
    key = np.maximum(0., reflected @ light)
    fill = np.maximum(0., reflected @ normalize(np.array([.42,.65,.68])))
    luminance = 52 + 111*sky**2 + 158*key**10 + 94*fill**8
    return luminance[:,None]*np.array([.98, 1., .985])


def robot_mesh(pose,j,models,lit=True,other_eye=None):
    local=part_frames(pose,j)
    parts=[]
    light=normalize(np.array([-.25,-.50,1.]))
    highlights=[]
    offset=0
    for (v,f,col,normal,metal),(pos,rot) in zip(models,local):
        world=v@rot.T+pos
        colors=col
        if lit:
            n=normal@rot.T
            illum=.76+.25*np.maximum(0,n@light)+.10*np.maximum(0,n@[-.2,.8,.3])
            colors=col*illum[:,None]
            purple_weight=np.clip((col[:,0]-col[:,1]-16)/45,0,1)
            colors*=1+.162*purple_weight[:,None]
            if len(metal):
                colors[metal]=polished_steel(world[metal],n[metal],EYE,light)
                if other_eye is not None:
                    highlights.append((metal+offset,polished_steel(world[metal],n[metal],other_eye,light)))
        parts.append((world,f,colors))
        offset+=len(world)
    # Flexible wires span the wrist. The terminal points follow their own
    # rigid links, with a short bow between the connectors.
    p0,r0=local[0]
    p2,r2=local[2]
    p3,r3=local[3]
    ts=np.linspace(0.,1.,18)[:,None]
    for off,co in [(-.0013,BLACK),(.0028,[219,230,230])]:
        x0=p3+r3@np.array([.119,.019+off,.013])
        x3=p2+r2@np.array([-.015,-.022+off,.014])
        x1=x0+r3@np.array([.005,.004,.018])
        x2=x3+r2@np.array([-.009,-.002,.024])
        curve=(1-ts)**3*x0+3*(1-ts)**2*ts*x1+3*(1-ts)*ts**2*x2+ts**3*x3
        parts.append(tube(curve,.00095,co))
    x0=p0+r0@np.array([-.136,.017,.022])
    x3=p2+r2@np.array([.038,-.019,.016])
    x1=x0+r0@np.array([-.013,.004,.005])
    x2=x3+r2@np.array([.002,-.012,.022])
    curve=(1-ts)**3*x0+3*(1-ts)**2*ts*x1+3*(1-ts)*ts**2*x2+ts**3*x3
    parts.append(tube(curve,.0016,BLACK))
    vertices,faces,colors=merge(parts)
    if other_eye is not None:
        side_colors=colors.copy()
        for indices,values in highlights:
            side_colors[indices]=values
        colors=(colors,side_colors)
    return vertices,faces,colors
