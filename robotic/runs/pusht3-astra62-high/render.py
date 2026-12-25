from pathlib import Path
import ctypes
from functools import lru_cache
import cv2
import numpy as np
from geometry import CAM, DIMS, vertices, project, polygon

ROOT=Path(__file__).parent
SHADING=np.load(ROOT/'shading.npy')
Z=np.array([0.,0.,1.])
ARM_CAM=CAM.copy()
ARM_CAM[:,2]=[-100.51,-236.89,-.64203]
F64=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
I32=np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS')
U8=np.ctypeslib.ndpointer(dtype=np.uint8,flags='C_CONTIGUOUS')
F32=np.ctypeslib.ndpointer(dtype=np.float32,flags='C_CONTIGUOUS')
_draw=ctypes.CDLL(str(ROOT/'raster.so')).draw
_draw.argtypes=[ctypes.c_int,ctypes.c_int,U8,F32,ctypes.c_int,F64,F64,I32]
_draw.restype=None
_textured=ctypes.CDLL(str(ROOT/'raster.so')).textured
_textured.argtypes=_draw.argtypes+[F64,F32]
_textured.restype=None

def unit(v):
    return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1.e-15)

def view(eye,target,f):
    d=unit(target-eye)
    right=unit(np.cross(d,Z))
    down=np.cross(d,right)
    rot=np.stack([right,down,d])
    K=np.array([[f,0,159.5],[0,f,119.5],[0,0,1]])
    return K@rot@np.column_stack([np.eye(3),-eye])

# Colors are BGR. Each material also has diffuse and specular coefficients.
metal=(108,106,104,.46,.45)
tube=(164,160,162,.58,.75)
blue=(167,151,117,.44,.16)
black=(28,28,28,.47,.19)
rubber=(34,32,30,.43,.08)
flange=(157,155,152,.5,.48)

def ring_faces(n,m):
    j=np.arange(n)
    a=(np.arange(m-1)[:,None]*n+j).ravel()
    b=(np.arange(m-1)[:,None]*n+(j+1)%n).ravel()
    return np.concatenate((np.stack((a,b,b+n),axis=-1),np.stack((a,b+n,a+n),axis=-1))).astype('int32')

@lru_cache(maxsize=256)
def profile_mesh(profile,n):
    rings=np.array(profile,float)
    t,r=rings.T
    angle=2*np.pi*np.arange(n)/n
    cs=np.cos(angle)
    ss=np.sin(angle)
    verts=np.stack(np.broadcast_arrays(r[:,None]*cs,r[:,None]*ss,t[:,None]),axis=-1)
    slopes=unit(np.column_stack([np.diff(t),-np.diff(r)]))
    nr=np.vstack([slopes[0],unit(slopes[1:]+slopes[:-1]),slopes[-1]])
    normals=np.stack(np.broadcast_arrays(nr[:,:1]*cs,nr[:,:1]*ss,nr[:,1:2]),axis=-1)
    return verts.reshape(-1,3),normals.reshape(-1,3),ring_faces(n,len(rings))

def profile(scene,origin,axis,rings,mat,n=32):
    a=unit(axis)
    b=unit(np.cross(a,Z if abs(a[2])<.90 else [0,1,0]))
    R=np.array([b,np.cross(a,b),a])
    p,norm,f=profile_mesh(tuple(rings),n)
    scene.append((p@R+origin,norm@R,f,mat))

def cyl(scene,p,q,r,mat,n=28):
    d=q-p
    length=np.linalg.norm(d)
    if length<1.e-6:
        return
    # Unit-length cylinder, with separate normals at the flat ends.
    rings=((0.,0.),(0.,.998*r),(0.,r),(.002,r),(.998,r),(1.,r),(1.,.998*r),(1.,0.))
    a=unit(d)
    b=unit(np.cross(a,Z if abs(a[2])<.9 else [0,1,0]))
    R=np.array([b,np.cross(a,b),a])
    u,v,f=profile_mesh(rings,n)
    scene.append((u@np.array([b,np.cross(a,b),d])+p,v@R,f,mat))

def face(scene,p,mat):
    p=np.array(p)
    n=unit(np.cross(p[1]-p[0],p[2]-p[0]))
    inds=np.c_[np.zeros(len(p)-2,int),np.arange(1,len(p)-1),np.arange(2,len(p))].astype('int32')
    scene.append((p,np.tile(n,(len(p),1)),inds,mat))

def arm(tip):
    sc=[]
    T=np.r_[tip,0.]
    base=np.array([-.007,-.009,.0])
    disp=T-base
    r=np.linalg.norm(disp[:2])
    a=np.arctan2(disp[1],disp[0])+np.arcsin(np.clip(.1147/max(r,.001),-.95,.95))
    R=np.array([np.cos(a),np.sin(a),0])
    S=np.cross(Z,R)
    # Tool shaft, clamp, flange and upright wrist bearing.
    profile(sc,T,Z,[(.000,0.),(.001,.007),(.004,.0104),(.167,.0104),(.173,.009),(.174,0)],rubber)
    profile(sc,T,Z,[(.158,0),(.160,.022),(.165,.034),(.181,.039),(.192,.039),(.195,.034),(.195,0)],black)
    profile(sc,T,Z,[(.189,0),(.189,.035),(.195,.039),(.211,.039),(.215,.036),(.215,0)],flange)
    profile(sc,T,Z,[(.212,0),(.212,.034),(.218,.038),(.271,.039),(.289,.038),(.294,.035),(.294,0)],metal)
    profile(sc,T,Z,[(.273,0),(.273,.036),(.277,.039),(.284,.040),(.285,.039),(.300,.039),(.312,.037),(.318,.034),(.320,.031),(.320,.028),(.320,0)],blue)
    # Small recesses on the end cover and flange screws.
    for ang in (0.,2.0944,4.1888):
        axis=np.cos(ang)*R+np.sin(ang)*S
        v=T+.028*axis+.3200*Z
        cyl(sc,v,v+.0008*Z,.0026,metal,12)
        v=T+.039*axis+.202*Z
        cyl(sc,v,v+.0006*axis,.0037,black,12)
    J=T+.280*Z-.077*R
    A=J+.090*S
    # Two transverse wrist bearing housings, with blue molded end covers.
    profile(sc,J,R,[(-.042,0),(-.042,.033),(-.033,.040),(.026,.040),(.038,.037),(.060,.026),(.069,.015),(.070,0)],metal)
    profile(sc,J,-R,[(.032,0),(.032,.039),(.039,.040),(.053,.038),(.062,.033),(.065,.023),(.065,0)],blue)
    profile(sc,J,S,[(-.029,0),(-.026,.030),(-.005,.040),(.031,.041),(.038,.039),(.039,0)],metal)
    profile(sc,J,S,[(.040,0),(.040,.039),(.047,.041),(.097,.042),(.120,.040),(.122,.035),(.122,0)],metal)
    profile(sc,J,S,[(.113,0),(.113,.039),(.125,.041),(.136,.039),(.145,.032),(.147,.020),(.147,0)],blue)
    # Elbow-up inverse kinematics in the shoulder plane.
    Sh=base+.100*Z+np.dot(A-base,S)*S
    delta=A-Sh
    d=max(np.linalg.norm(delta),1e-6)
    along=unit(delta)
    ortho=unit(np.cross(along,S))
    l1=.425
    l2=.392
    k=np.clip((l1*l1-l2*l2+d*d)/(2*d),-l1,l1)
    E=Sh+k*along+np.sqrt(max(l1*l1-k*k,0))*ortho
    fore=unit(E-A)
    cyl(sc,A,A+.069*fore,.035,metal)
    cyl(sc,A+.067*fore,A+.097*fore,.034,black)
    cyl(sc,A+.096*fore,E,.030,tube)
    cyl(sc,E-.044*S,E+.034*S,.055,metal)
    cyl(sc,E+.033*S,E+.040*S,.051,blue)
    shoulder=Sh-.110*S
    elbow=E-.110*S
    d1=unit(elbow-shoulder)
    cyl(sc,elbow-.06*d1,elbow+.034*d1,.050,metal)
    cyl(sc,shoulder+.040*d1,elbow-.049*d1,.037,tube)
    cyl(sc,E-.120*S,E-.038*S,.048,metal)
    cyl(sc,E-.127*S,E-.120*S,.046,blue)
    cyl(sc,Sh+.046*S,shoulder-.029*S,.051,metal)
    cyl(sc,shoulder-.029*S,shoulder-.046*S,.049,blue)
    # A cable loop runs from the forearm down to the tool collar.
    p0=A+.100*fore+.026*S
    p1=A+.016*fore+.154*S+.045*Z
    p2=T+.134*S+.218*Z
    p3=T+.036*S+.194*Z
    ts=np.linspace(0,1,19)[:,None]
    path=(1-ts)**3*p0+3*ts*(1-ts)**2*p1+3*ts**2*(1-ts)*p2+ts**3*p3
    for p,q in zip(path,path[1:]):
        cyl(sc,p,q,.0034,black,10)
    # Machined rims, a connector and the fastener spots around the transverse housings.
    cyl(sc,J+.0368*S,J+.0390*S,.0392,flange)
    cyl(sc,A+.064*fore,A+.067*fore,.0352,flange)
    cyl(sc,p3-.002*S,p3+.012*S,.0062,black,16)
    for k in [0,1,2]:
        a=2.0944*k
        direction=np.cos(a)*R+np.sin(a)*Z
        center=J+.1468*S+.022*direction
        cyl(sc,center,center+.0011*S,.0025,metal,10)
    profile(sc,shoulder-.045*S,-S,[(0,0),(0,.046),(.004,.047),(.010,.044),(.014,.036),(.014,0)],blue)
    profile(sc,E+.040*S,S,[(0,0),(0,.051),(.006,.051),(.014,.047),(.017,.036),(.017,0)],blue)
    # The last three meshes are the fixed post visible in the reconstructed room.
    cyl(sc,base-.245*Z,base+.006*Z,.044,rubber)
    cyl(sc,base-.004*Z,base+.015*Z,.055,flange)
    profile(sc,base,Z,[(.010,0),(.010,.050),(.019,.055),(.035,.052),(.104,.051),(.119,.041),(.125,0)],metal)
    return sc

def block(pose,top):
    v=vertices(pose)
    topmat=(*top,.12,.018)
    sidemat=(*(top*.86),.42,.03)
    sc=[]
    for i in range(8):
        j=(i+1)%8
        face(sc,v[[i,j,j+8,i+8]],sidemat)
    for ids in ([0,1,6,7],[2,3,4,5]):
        face(sc,v[np.array(ids)+8],topmat)
    return sc

def draw(frame,depth,scene,cam,scale,robot=False,texture=None):
    if not scene:
        return
    pts=np.concatenate([e[0] for e in scene])
    norm=np.concatenate([e[1] for e in scene])
    start=np.cumsum([0]+[len(e[0]) for e in scene[:-1]])
    faces=np.concatenate([e[2]+int(k) for k,e in zip(start,scene)])
    mat=np.concatenate([np.broadcast_to(e[3],(len(e[0]),5)) for e in scene])
    v=pts@cam[:,:3].T+cam[:,3]
    v[:,:2]=(v[:,:2]/np.maximum(v[:,2:],.001)+.5)*scale-.5
    eye=-np.linalg.solve(cam[:,:3],cam[:,3])
    ld=unit(np.array([.45,-.40,1.]))
    toeye=unit(eye-pts)
    half=unit(ld+toeye)
    nd=(norm*ld).sum(axis=1).clip(0,1)
    nh=(norm*half).sum(axis=1).clip(0,1)
    amb=(.14+.13*norm[:,2]+.08*norm[:,0])
    light=1+mat[:,3]*(nd+amb-.94)
    spec=mat[:,4]*(52*nh**9+92*nh**55)
    colors=mat[:,:3]*light[:,None]+spec[:,None]
    if robot:
        lighting=lighting_features(norm,toeye)
        groups=np.concatenate([np.full(len(e[0]),part_group(i,e[3])) for i,e in enumerate(scene)])
        for group in range(1,9):
            choose=groups==group
            if not np.any(choose):
                continue
            fitted=lighting[choose]@SHADING[group-1]
            weight=(.90 if cam is ARM_CAM else .73) if group!=6 else .54
            if group==5 and cam is not ARM_CAM:
                weight=.48
            colors[choose]=colors[choose]*(1-weight)+weight*np.clip(fitted,6,230)
            if group in (4,5):
                n=norm[choose]
                viewdir=toeye[choose]
                reflected=2*np.sum(n*viewdir,axis=1)[:,None]*n-viewdir
                glint=np.maximum(0,reflected@unit(np.array([-.39,.60,.68])))**35
                colors[choose]+=(85 if group==5 else 35)*glint[:,None]
    args=(frame.shape[1],frame.shape[0],frame,depth,len(faces),np.ascontiguousarray(v),np.ascontiguousarray(colors),np.ascontiguousarray(faces,np.int32))
    if texture is not None and len(texture[0])==len(pts):
        ref=texture[0].copy()
        incidence=np.sum(norm*toeye,axis=1)
        ref[:,3]=np.clip(2.7*ref[:,3]-.1,0,1)*np.clip(1.1-.9*np.abs(ref[:,3]-incidence),.1,1)
        _textured(*args,ref,texture[1])
    else:
        _draw(*args)

def box_mesh(sc,x0,x1,y0,y1,z0,z1,mat):
    p=np.array([[x0,y0,z0],[x1,y0,z0],[x1,y1,z0],[x0,y1,z0]])
    v=np.vstack([p,p+[0.,0.,z1-z0]])
    face(sc,v[4:],mat)
    for i in range(4):
        j=(i+1)%4
        face(sc,v[[i,j,j+4,i+4]],mat)

def background(first):
    plate=cv2.imread(str(ROOT/'room.png')).astype(float)
    delta=first.astype(float)-plate
    candidates=(plate.mean(2)>150)&(np.max(np.abs(delta),axis=2)<18)
    offset=np.median(delta[candidates],axis=0) if candidates.any() else np.zeros(3)
    plate=(plate+offset).clip(0,255)
    diff=np.max(np.abs(plate-first),axis=2)
    alpha=np.exp(-(cv2.GaussianBlur(diff,(0,0),2.2)/6)**2)*.88
    return np.uint8(plate*(1-alpha[:,:,None])+first*alpha[:,:,None])

def backdrop(plate,cam,scale,novel):
    h,w=240*scale,320*scale
    v,u=np.indices((h,w))
    uv=np.stack([(u+.5)/scale-.5,(v+.5)/scale-.5,np.ones_like(v)],axis=-1)
    xyh=uv@np.linalg.inv(cam[:,[0,1,3]]).T
    xy=xyh[:,:,:2]/xyh[:,:,2:]
    x,y=xy.transpose(2,0,1)
    mask=(x>.259-.016*(y+.1))&(x<.834-.016*(y+.1))&(y>-.612)&(y<.504)
    table_depth=np.where(mask,xyh[:,:,2],0).astype('float32')
    if not novel:
        frame=cv2.resize(plate,(w,h),interpolation=cv2.INTER_CUBIC)
        return frame,mask,table_depth
    floorH=cam[:,[0,1,3]].copy()
    floorH[:,2]-=.73*cam[:,2]
    fh=uv@np.linalg.inv(floorH).T
    fx,fy=(fh[:,:,:2]/fh[:,:,2:]).transpose(2,0,1)
    noise=np.random.default_rng(17).normal(0,1,(h,w))
    floor=108+7*np.cos(3*fx+fy)+3*np.sin(8*fx-5*fy)+noise
    floor-=22*np.exp(-((fx-.35)/.49)**4-((fy+.04)/.65)**4)+11*np.exp(-((fx+.04)/.18)**2-((fy-.02)/.16)**2)
    frame=np.uint8(np.stack([floor*.91,floor*.99,floor],axis=-1).clip(0,255))
    sc=[]
    depth=np.zeros((h,w),np.float32)
    leg=(53,53,53,.7,.3)
    wood=(102,131,160,.4,.09)
    for xx in [.287,.796]:
        for yy in [-.565,.455]:
            box_mesh(sc,xx-.019,xx+.019,yy-.019,yy+.019,-.73,-.025,leg)
    box_mesh(sc,.26,.834,-.612,.504,-.030,-.004,wood)
    box_mesh(sc,-.103,.089,-.105,.092,-.73,-.215,(48,49,47,.6,.12))
    box_mesh(sc,-.111,.099,-.116,.104,-.230,-.208,(61,62,61,.6,.2))
    draw(frame,depth,sc,cam,scale)
    src=project(np.dstack([xy,np.zeros((h,w))]),CAM)
    sample=cv2.remap(plate,src[:,:,0].astype('float32'),src[:,:,1].astype('float32'),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    tint=182.5+3.5*np.sin(.9+2.6*x-1.6*y)
    table=np.stack([tint+2,tint-.7,tint+1.1],axis=2)
    edge=np.minimum.reduce([src[:,:,0]-4,315-src[:,:,0],src[:,:,1]-73,227-src[:,:,1]])
    blend=np.clip(edge/7,0,1)
    blend[sample.mean(2)<110]=0
    table=sample*blend[:,:,None]+table*(1-blend[:,:,None])
    frame[mask]=table[mask].clip(0,255)
    depth[mask]=table_depth[mask]
    return frame,mask,depth

def shadow(scene,cam,scale,mask,frame):
    # Area-light shadow on the table. A larger blocker-table gap increases penumbra width.
    h,w=mask.shape
    layers=np.zeros((4,h//scale,w//scale),np.uint8)
    for p,_,_,_ in scene:
        z=p[:,2]
        height=z.mean()
        if height<0 or np.ptp(p[:,0])+np.ptp(p[:,1])<.025:
            continue
        level=0 if height<.045 else (1 if height<.15 else (2 if height<.38 else 3))
        offset=np.array([-.24,.04])
        q=np.c_[p[:,:2]+z[:,None]*offset,np.zeros(len(p))]
        uv=project(q,cam)
        if not np.isfinite(uv).all() or np.max(abs(uv))>5000:
            continue
        ring=cv2.convexHull(np.rint(uv*8).astype('int32'))
        cv2.fillConvexPoly(layers[level],ring,255,shift=3)
    light=np.ones(layers.shape[1:],np.float32)
    for m,sigma,strength in zip(layers,[1.7,7.8,12.,26.],[.21,.53,.42,.15]):
        light*=1-(strength/255)*cv2.GaussianBlur(m,(0,0),sigma)
    light=cv2.resize(light,(w,h))
    light[~mask]=1
    np.multiply(frame,light[:,:,None],out=frame,casting='unsafe')

class Renderer:
    def __init__(self,first,mask):
        plate=background(first)
        self.scale=2
        novel=view(np.array([.94,-.76,1.08]),np.array([.395,-.055,.165]),307)
        novel[1]+=13.5*novel[2]
        self.cams=[CAM,novel]
        self.bgs=[backdrop(plate,c,self.scale,i>0) for i,c in enumerate(self.cams)]
        colored=mask & (first[:,:,2].astype(float)>first[:,:,1]+30.)
        self.color=np.percentile(first[colored],70,axis=0) if np.any(colored) else np.array([29,29,153])
        self.color=np.clip(self.color,[10,10,105],[80,80,200])
        self.first=first
        self.texture=None
        self.link_textures=None

    def capture_link_detail(self,robot):
        visible=robot[:-3]
        source=np.zeros_like(self.first)
        depth=np.zeros(source.shape[:2],np.float32)
        draw(source,depth,visible,ARM_CAM,1,robot=True)
        delta=self.first.astype(float)-source
        interior=cv2.distanceTransform((depth>0).astype('uint8'),cv2.DIST_L2,5)
        confidence=np.clip(interior-1.1,0,1)*np.clip((90-np.max(np.abs(delta),axis=2))/32,0,1)
        confidence*=self.first[:,:,2].astype(float)<self.first[:,:,1]+30.
        texture=np.dstack([np.clip(delta,-52,52),depth,confidence]).astype('float32')
        eye=-np.linalg.solve(ARM_CAM[:,:3],ARM_CAM[:,3])
        references=[]
        for parts in [visible,robot]:
            pts=np.concatenate([e[0] for e in parts])
            n=np.concatenate([e[1] for e in parts])
            incidence=np.sum(unit(eye-pts)*n,axis=1)
            ref=np.c_[pts@ARM_CAM[:,:3].T+ARM_CAM[:,3],incidence]
            references.append((np.ascontiguousarray(ref),texture))
        return references

    @staticmethod
    def texture_map(pose,cam,scale):
        x,y,a=pose
        l,w,_,_,h=DIMS
        c,s=np.cos(a),np.sin(a)
        local=np.array([[c*l/125,-s*w/125,x+s*w/2],
                        [s*l/125,c*w/125,y-c*w/2],
                        [0,0,h],[0,0,1]])
        hom=cam@local
        return np.array([[scale,0,.5*(scale-1)],[0,scale,.5*(scale-1)],[0,0,1.]])@hom

    def texture_top(self,im,pose,cam):
        size=(126,126)
        if self.texture is None:
            from scipy.ndimage import distance_transform_edt
            hom=self.texture_map(pose,CAM,1)
            colors=cv2.warpPerspective(self.first,hom,size,flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)
            poly=polygon(DIMS)
            uv=(poly+[0,DIMS[1]/2])*[125/DIMS[0],125/DIMS[1]]
            alpha=np.zeros(size,np.uint8)
            cv2.fillPoly(alpha,[np.rint(uv*16).astype('int32')],255,shift=4)
            r=colors[:,:,2].astype(float)
            g=colors[:,:,1].astype(float)
            reliable=(r>70)&(r-g>45)&(alpha>0)&(g<self.color[1]+25)
            reliable=cv2.erode(reliable.astype('uint8'),np.ones((3,3),np.uint8)).astype(bool)
            if reliable.any():
                nearest=distance_transform_edt(~reliable,return_distances=False,return_indices=True)
                colors=colors[tuple(nearest)].clip(np.maximum(0,self.color-28),self.color+20).astype('uint8')
            else:
                colors[:]=self.color
            self.texture=np.dstack((colors,alpha))
        tex=cv2.warpPerspective(self.texture,self.texture_map(pose,cam,self.scale),(im.shape[1],im.shape[0]))
        a=tex[:,:,3:4].astype(float)/255
        np.copyto(im,tex[:,:,:3]*a+im*(1-a),casting='unsafe')

    def images(self,pose,tip):
        robot=arm(tip)
        obj=block(pose,self.color) if pose is not None else []
        if self.link_textures is None:
            self.link_textures=self.capture_link_detail(robot)
        for i,(cam,(bg,mask,static_depth)) in enumerate(zip(self.cams,self.bgs)):
            im=bg.copy()
            depth=static_depth.copy()
            shadow(obj+robot,cam,self.scale,mask,im)
            draw(im,depth,obj,cam,self.scale)
            if pose is not None:
                self.texture_top(im,pose,cam)
            # The fixed post is present in the reconstructed camera background.
            visible=robot if i else robot[:-3]
            draw(im,depth,visible,cam if i else ARM_CAM,self.scale,robot=True,texture=self.link_textures[i])
            small=cv2.resize(im,(320,240),interpolation=cv2.INTER_AREA)
            yield cv2.GaussianBlur(small,(3,3),.43)

def part_group(i,mat):
    if mat==blue:
        return 1 if i==4 else 2
    if mat==metal:
        return 3 if i==3 else 4
    if mat==tube:
        return 5
    if mat==flange:
        return 6
    if mat==rubber:
        return 7
    return 8

def lighting_features(n,v):
    r=2*(n*v).sum(1)[:,None]*n-v
    def sh(k):
        x,y,z=k.T
        return np.stack([x,y,z,x*y,x*z,y*z,x*x-y*y,3*z*z-1],axis=1)
    lights=unit(np.array([[.5,-.4,1.],[-.45,-.65,1.],[-.5,.45,1.],[.55,.45,1.],[0,0,1.],[-1,0,.1],[1,0,.1],[0,-1,.1],[0,1,.1]]))
    spec=np.maximum(r@lights.T,0)**10
    return np.column_stack((np.ones(len(n)),sh(n),sh(r),spec))
