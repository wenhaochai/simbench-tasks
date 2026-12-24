"""Render both films from a single particle trajectory and articulated scene."""
import ctypes as ct
from pathlib import Path
import numpy as np
import cv2
from scene import CAM, Camera, FRAME, FLOOR, unit

lib=ct.CDLL(str(Path(__file__).resolve().with_name('raster.so')))
u8=np.ctypeslib.ndpointer(dtype=np.uint8,flags='C_CONTIGUOUS')
f32=np.ctypeslib.ndpointer(dtype=np.float32,flags='C_CONTIGUOUS')
i32=np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS')
lib.draw.argtypes=[ct.c_int,ct.c_int,u8,f32,f32,ct.c_int,f32,ct.c_int,i32,ct.c_int]
lib.draw.restype=None
lib.beads.argtypes=[ct.c_int,ct.c_int,u8,f32,f32,ct.c_int,f32,ct.c_float]
lib.beads.restype=None


def calibration(cam):
    return np.r_[cam.loc,cam.axes.ravel(),cam.f,cam.center].astype('f')


def occluders(robot, count):
    """Depth-only pass using the same meshes as the colour renderer."""
    cam = Camera(False, (448, 448))
    data = calibration(cam)
    depth = np.zeros((448, 448), np.float32)
    scratch = np.empty((448, 448, 3), np.uint8)
    out = np.empty((count, 224, 224), bool)
    for k in range(count):
        vert, tri = robot.frame(k)
        depth.fill(0.)
        lib.draw(*cam.size, scratch, depth, data, len(vert), vert, len(tri), tri, 1)
        # More than half the sample points must be covered to occlude a pixel.
        coverage = cv2.resize((depth > 0).astype('f'), (224, 224), interpolation=cv2.INTER_AREA)
        out[k] = coverage > .5
    return out


def box_poly(x,y,w,h):
    return np.array([[x-w/2,y-h/2],[x+w/2,y-h/2],[x+w/2,y+h/2],[x-w/2,y+h/2]])


def table_frame(im,cam):
    # project the thin black painted rectangle as four narrow strips
    corners=CAM.plane(FRAME,FLOOR)
    for i in range(4):
        p=corners[i];q=corners[(i+1)%4];e=unit(np.cross(q-p,[0,0,1]))*(1.38 if cam.side else .85)
        a=cam.project(np.array([p-e,q-e,q+e,p+e]));c=(39,30,16) if cam.side else [(136,90,46),(77,55,26),(48,30,12),(103,75,20)][i]
        cv2.fillConvexPoly(im,np.int32(16*a),c,lineType=cv2.LINE_AA,shift=4)
    for x,y in [(50.5,17.3),(166.8,14.1),(201.8,178.1),(5.7,181.5)]:
        center=CAM.plane(np.array([x,y]),FLOOR);a=cam.project(np.column_stack((box_poly(*center[:2],23.,23.),np.full(4,FLOOR))))
        col=(132,246,255) if cam.side or y<100 else (194,251,255)
        cv2.fillConvexPoly(im,np.int32(a*16),col,lineType=cv2.LINE_AA,shift=4)


def clean_camera(first,mask,cam):
    # Keep the empty parts of the actual work surface, including the base
    # plates. Reconstruct the areas under the two tools and red bed with a
    # broad illumination field, not image patches of any moving object.
    y,x=np.mgrid[:224,:224].astype('f');b,g,r=first.astype('f').transpose(2,0,1)
    xx=(x-119)/111;yy=(y-96)/112;ax=np.abs(xx)
    mid=np.exp(-((x-116)/51.)**2-((y-90)/63.)**2)
    top=np.exp(-y/13.);shine=np.exp(-((y-173)/40.)**2)*ax**3
    bb=174+30*ax-34*mid-8*xx-10*yy+14*top+24*shine
    gg=146+36*ax-30*mid+5*xx-7*yy+21*top+13*shine
    rr=23+49*ax**1.7+11*mid+52*top-20*yy+45*shine
    pred=np.stack([bb,gg,rr],-1)
    keep=(b>110)&(g>85)&(r+53<g)&(b>r+70)&(b-g<68)&(b-g>-10)
    keep&=~cv2.dilate(mask.astype(np.uint8),np.ones((13,13),np.uint8)).astype(bool)
    keep&=~(((x<58)|(x>165))&(y<106))
    keep&=~((x>61)&(x<161)&(y>38)&(y<140))
    keep&=(y>4)&(y<194)
    weight=keep.astype('f');s=cv2.GaussianBlur(weight,(0,0),12)
    residual=cv2.GaussianBlur((first-pred)*weight[:,:,None],(0,0),12)/(s[:,:,None]+.12)
    pred+=residual
    # Soft blend onto measured empty table. The top of the work mat is white.
    alpha=cv2.GaussianBlur(weight,(0,0),2.75)*weight
    alpha[y>=190]=1.;alpha[(y>=157)&(x>=63)&(x<179)]=1.
    pred=pred*(1-alpha[:,:,None])+first*alpha[:,:,None]
    topedge=np.clip(3.15-.013*x-y,0,1)
    pred=pred*(1-topedge[:,:,None])+np.array([253.,254.,250.])*topedge[:,:,None]
    result=cv2.resize(np.clip(pred,0,255).astype('uint8'),cam.size,interpolation=cv2.INTER_CUBIC)
    table_frame(result,cam)
    return result


def novel_background(cam):
    # Workbench extends past the painted area. A quiet studio background.
    w,h=cam.size;v,u=np.mgrid[0:h,0:w].astype('f');x=u/w;y=v/h
    value=160+47*y+25*x+12*np.cos(4*x+1)
    result=np.stack([value+9,value+2,value-9],2)
    pts=cam.plane(np.stack([u,v],2),FLOOR);X,Y=pts[...,0],pts[...,1]
    area=(X>-616)&(X<616)&(Y>-232)&(Y<704)
    # white table edge and dark support rail
    for z0,z1,col in [(FLOOR-53,FLOOR-9,(71,75,74)),(FLOOR-26,FLOOR,(207,207,198))]:
        for p,q in [((-616,-232),(-616,704)),((-616,704),(616,704))]:
            quad=cam.project(np.array([[*p,z0],[*p,z1],[*q,z1],[*q,z0]]));cv2.fillConvexPoly(result,np.int32(quad),col)
    U=X/500;V=(Y-300)/430
    dark=np.exp(-1.7*U*U-V*V)
    shine=np.exp(-9*(V+.25)**2-4*(U+.87)**2)+np.exp(-5*(V-.1)**2-4*(U-.93)**2)
    level=-33*dark+28*shine+11*V+7*U
    mat=np.stack([187+level,160+level,40+level*.65],-1)
    edge=(np.abs(X)>608)|(Y<-223)|(Y>695)
    mat[edge]=[233.,234.,233.]
    result[area]=mat[area]
    result+=np.random.default_rng(711).normal(0.,.95,(h,w,1))
    im=np.clip(result,0.,255.).astype('uint8');table_frame(im,cam)
    return im


class View:
    def __init__(self,side,first,mask,ss=None):
        self.outsize=(640,544) if side else (224,224)
        if ss is None:ss=2 if side else 3
        self.cam=Camera(side,tuple(sz*ss for sz in self.outsize));self.ss=ss;self.side=side
        self.data=calibration(self.cam)
        self.bkg=novel_background(self.cam) if side else clean_camera(first,mask,self.cam)
        self.depth=np.zeros(self.bkg.shape[:2],np.float32)
        self.small=Camera(side,self.outsize)
        self.rng=np.random.default_rng(721)

    def shadows(self,background,robot,k,grains):
        cam=self.small;w,h=self.outsize
        def flat(q,drift=.13):
            p=np.asarray(q).reshape(-1,3).copy();p[:,0]+=drift*(p[:,2]-FLOOR);p[:,1]+=.065*(p[:,2]-FLOOR);p[:,2]=FLOOR
            return np.round(cam.project(p)).astype('int32')
        def darken(g,amount,sigma):
            nonlocal shadow
            shadow+=amount*cv2.GaussianBlur(g,(0,0),sigma) if sigma<5 else amount*cv2.resize(cv2.GaussianBlur(cv2.resize(g,(w//4,h//4),interpolation=cv2.INTER_AREA),(0,0),sigma*.25),(w,h))
        surf=np.zeros((h,w),np.float32);shadow=surf.copy()
        if self.side:
            for i,a in enumerate(robot.arms):
                o,s,e,b,*_=robot.links[i]
                x=flat([o,s,e[k],b[k],a.p[k],a.p[k]+a.r[k,:,2]*140])
                for p,q,wd in zip(x,x[1:],[46,32,28,25,18]):cv2.line(surf,p,q,1,wd,cv2.LINE_AA)
            darken(surf,.19,18);surf.fill(0)
            for i,a in enumerate(robot.arms):
                c=flat([robot.links[i][0]])[0];cv2.ellipse(surf,c,(53,29),12,0,360,1.,-1)
            darken(surf,.24,7);surf.fill(0)
        for i,a in enumerate(robot.arms):
            root=robot.hair[i].root[k];tip=robot.hair[i].tips[k];z=max(0.,float(tip[:,2].mean()-FLOOR))
            p=flat(np.vstack([tip,root,a.p[k]+a.r[k,:,2]*125]))
            cv2.fillConvexPoly(surf,cv2.convexHull(p),1.)
            darken(surf,(.23 if self.side else .155)*np.exp(-z/145.),(5 if self.side else 2.4)+z*.04);surf.fill(0.)
            if z<45:
                xy=flat(tip);cv2.fillConvexPoly(surf,cv2.convexHull(xy),1.)
                darken(surf,.32*np.exp(-z/15.),1.6 if self.side else 1.1);surf.fill(0.)
        # near-field occlusion from grains; including this under the projected
        # spheres keeps their edges dark where the pile is tightly packed
        pt=flat(grains[:,:3],.34);valid=(pt[:,0]>=0)&(pt[:,0]<w)&(pt[:,1]>=0)&(pt[:,1]<h)
        u,v=pt[valid].T;surf[v,u]=1.
        if self.side:
            darken(cv2.dilate(surf,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5))),.54,1.2)
        else:
            darken(cv2.dilate(surf,np.ones((3,3),'f')),.44,.74)
            darken(cv2.dilate(surf,np.ones((3,3),'f')),.11,3.8)
        fac=np.clip(1-shadow,.29,1.).astype('f');fac=cv2.resize(fac,self.cam.size)
        return cv2.multiply(background,cv2.merge([fac,fac,fac]),dtype=cv2.CV_8U)

    def frame(self,robot,k,mesh,grains):
        w,h=self.cam.size;depth=self.depth;depth.fill(0.)
        im=self.shadows(self.bkg,robot,k,grains)
        lib.beads(w,h,im,depth,self.data,len(grains),grains,.971 if self.side else 1.006)
        v,f=mesh
        if not self.side:
            # The lower frame already sees the fixed mounting plates, so use
            # the measured plate appearance instead of drawing them twice.
            f=f[robot.base_triangles:]
        lib.draw(w,h,im,depth,self.data,len(v),v,len(f),f,0)
        if self.side:
            im=cv2.resize(im,self.outsize,interpolation=cv2.INTER_AREA)
        else:
            im=cv2.GaussianBlur(im,(5,5),1.14)
            im=cv2.resize(im,self.outsize,interpolation=cv2.INTER_AREA)
            # modest color bleed in the small camera
            a=cv2.cvtColor(im,cv2.COLOR_BGR2YCrCb);a[:,:,1:]=cv2.GaussianBlur(a[:,:,1:],(5,5),.91)
            im=cv2.cvtColor(a,cv2.COLOR_YCrCb2BGR)
            # Sensor noise and slight highlight bloom on bright bristles.
            l=a[:,:,0];glow=cv2.GaussianBlur(np.maximum(l.astype('f')-190.,0),(13,13),2.35)
            noise=self.rng.normal(0.,2.05,l.shape)+.18*glow
            im=np.clip(im.astype('f')+noise[:,:,None],0,255).astype('uint8')
        return im


def bead_template(start):
    grains=np.empty((len(start),5),'f');grains[:,2]=FLOOR+start[:,2];grains[:,3]=start[:,2]*1.025
    grains[:,4]=np.random.default_rng(500).uniform(.71,1.22,len(start))
    return grains


def render(out,first,mask,robot,start,history):
    import imageio_ffmpeg as ff
    grains=bead_template(start)
    views=[View(False,first,mask),View(True,first,mask)];writers=[]
    try:
        for view,name in zip(views,('camera.mp4','novel.mp4')):
            stream=ff.write_frames(str(out/name),view.outsize,pix_fmt_in='bgr24',codec='libx264',fps=10,quality=None,output_params=['-threads','1','-preset','fast','-crf','15','-movflags','+faststart'],ffmpeg_log_level='error')
            stream.send(None);writers.append(stream)
        for k,pts in enumerate(history):
            grains[:,:2]=pts
            mesh=robot.frame(k,True)
            for view,writer in zip(views,writers):
                writer.send(view.frame(robot,k,mesh,grains))
    finally:
        for stream in writers:stream.close()
