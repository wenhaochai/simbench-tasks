"""The two views use the same posed meshes and illumination. The camera view
has a cleaned static plate derived from the input RGB. For the other view we
build the set including the table, backdrop, blue tape and controls in 3-D.
"""
import cv2
import numpy as np
import imageio_ffmpeg
from scene import Camera,DIM,SIGNS,Z,rot
from geometry import Mesh,METAL,OTHER,DARK,STEEL,CABLE,unit,draw

# Measured table markings in the recorded camera
TAPE=[[(287,377),(300,377),(291,427),(286,431),(279,426)],
      [(287,371),(294,371),(296,368),(355,370),(358,372),(357,376),(299,375),(299,377),(288,376)],
      [(360,369),(364,369),(371,374),(377,435),(364,435)],
      [(283,427),(364,433),(378,435),(380,438),(377,443),(287,437),(277,433),(281,432)],
      [(182,335),(189,337),(133,429),(119,432)]]


def novel_camera():
    cam=Camera()
    p=np.array([851,1010,965]);z=unit([315,0,258]-p);x=unit(np.cross(z,Z));y=np.cross(z,x)
    cam.R=np.array([x,y,z]);cam.T=-cam.R@p;cam.f=665.;cam.center=np.array([319.5,239.5])
    return cam


def clean_background(I,mask):
    """Clear moving foreground from the stationary picture, continuing the
    folds of the drape and extending the plane of the tabletop underneath."""
    H,W=I.shape[:2];y,x=np.mgrid[:H,:W].astype(np.float32)
    # clone flanking curtain texture. Blend down the folds with a cool black
    # lower part, and a little of the original overhead light.
    source=(x-176.+np.sin(y/81.+x/24.)*3).clip(34,246).astype('f')
    back=cv2.remap(I,source,np.minimum(y,252.),cv2.INTER_LINEAR).astype('f')
    back=np.minimum(back*np.array([1.22,1.08,1.01]),[141,119,114])
    back=back*(1.-.66*(y[:,:,None]/254.).clip(0,1)**2)+[2,1,1]
    mask1=(np.minimum(x-202,454-x)/32.).clip(0,1)
    mask1=cv2.GaussianBlur(mask1,(0,0),3.)
    # The arm is central, the static metal rig and the wooden bench are not.
    base=I.astype('f')*(1-mask1[...,None])+back*mask1[...,None]
    # Construct the occluded flat part of the work surface. Replace also
    # shadows in this region since we will cast those from the new poses.
    fold=274.5+.033*(x-209.)
    t=(y-fold).clip(0,230)/210.
    mid=np.exp(-((x-330.)/110.)**2)
    grad=np.exp(-((x-260.)/97.)**2-((y-336.)/67.)**2)
    illum=(float(I[303:335,405:442].mean())-218.)*.8
    v=213.+12*t+mid*4.+(x-330.)*.018-7*grad+illum
    v+=8*np.exp(-((x-321.)/32.)**2-((y-308.)/35.)**2)
    table=np.stack([v+4-4*t+5*grad,v+.6*t,v-3+3*t-3*grad],-1)
    table=np.ascontiguousarray(table.clip(0,255),dtype='uint8')
    for k,a in enumerate(TAPE[:4]):
        blue=(231,138,96) if k!=3 else (230,143,95)
        cv2.fillPoly(table,[np.array(a,np.int32)],blue,cv2.LINE_AA)
        cv2.polylines(table,[np.array(a,np.int32)],True,(213,124,85),1,cv2.LINE_AA)
    cv2.line(table,(290,372),(354,374),(241,155,106),1,cv2.LINE_AA)
    cv2.line(table,(282,431),(373,437),(240,150,102),1,cv2.LINE_AA)
    cv2.line(table,(285,319),(288,319),(169,162,160),1)
    cv2.line(table,(372,335),(376,335),(177,172,177),1)
    cv2.line(table,(295,298),(370,300),(189,183,182),1)
    table=cv2.GaussianBlur(table,(3,3),.62)
    rim=np.clip((y-fold+1.)/2.,0,1)[...,None]
    base=base*(1-rim)+table*rim
    alpha=mask1*(1-np.clip((y-fold)/33.,0.,1.))
    alpha=np.maximum(alpha,(np.minimum(x-208.,451.-x)/48.).clip(0,1)*(y>fold))
    # robust to a first pose somewhat outside the nominal tape rectangle
    hole=cv2.dilate(mask.astype('uint8'),np.ones((31,31),np.uint8))>0
    alpha=np.maximum(alpha,cv2.GaussianBlur(hole.astype('f'),(0,0),3.))
    bg=I*(1-alpha[...,None])+base*alpha[...,None]
    return np.clip(bg,0,255).astype(np.uint8)


def set_mesh(floor):
    m=Mesh(); p=Camera();rng=np.random.default_rng(195)
    # white bench, light plywood bench, dark undersides
    m.block([480,0,floor-19],[1100,758,38],(216,216,221),OTHER,bevel=12)
    m.block([475,-755,floor-18],[1100,724,38],(186,147,103),OTHER,bevel=10)
    for j in range(18):
        y=-405-38*j
        m.block([475,y,floor+1.1],[1077,38,.8],np.array([183,154,110])+rng.uniform(-10,10),OTHER)
        for k in range(4):
            m.block([rng.uniform(70,840),y+rng.uniform(-15,15),floor+1.7],
                    [rng.uniform(28,195),rng.uniform(.6,2),.8],(173,139,100),OTHER)
    for color,a in enumerate(TAPE):
        points=p.unproject(a,floor+1.4)
        for i in range(1,len(points)-1):
            v=points[[0,i,i+1]]; m.add(v,Z,[[0,1,2]],(78,126,214),OTHER)
    # aluminum rail and the instrument with emergency stop
    for z in (-68,4):
        m.block([394,558,z],[1300,94,62],(147,153,163),METAL,bevel=4.)
    for y in (522,542,579,600):
        m.block([396,y,34],[1300,4,4],(68,72,83),METAL)
    m.block([410,630,-240],[1300,156,442],(42,46,63),DARK,bevel=12.)
    m.block([-140,540,443],[55,40,960],STEEL,METAL,bevel=3.)
    m.block([-109,540,443],[9,20,960],(70,71,74),METAL)
    m.block([309,587,99],[266,137,133],(144,143,144),METAL,bevel=8.)
    m.block([321,572,158],[180,82,30],(26,28,35),DARK,bevel=6.)
    m.tube([397,611,160],[397,611,179],24,(199,160,44),OTHER,3)
    m.tube([397,611,176],[397,611,199],17,(208,57,40),OTHER,5)
    for j,d in enumerate([541,580,620]):
        m.tube([441,d,94],[455,d,94],16,(46,51,58),METAL,2)
        m.bend([455,d,94],[680,d-15,132],[481,388,-124],[872+j*95,441,-175],7 if j!=1 else 13,CABLE,DARK)
    for j in range(3):
        m.bend([28,-450,1.6],[363,-474-j*77,2.4],[211,-634-j*24,3.2],[721,-553-j*92,2.4],3,CABLE,DARK)
    m.block([615,-750,15],[357,212,22],(49,52,55),DARK,rot(Z,-.062),8.)
    for j in range(6):
        for k in range(14):
            m.block([472+k*22,-675-j*27,30],[20,22,9],(21,24,30),DARK,bevel=2.)
    return m.finish()


def set_background(cam,floor):
    ids,depth,img=draw(cam,set_mesh(floor),2)
    y,x=np.mgrid[:960,:1280].astype('f');x/=2;y/=2
    dy=y/480.;dx=x/640.
    a=x+6.*np.sin(dx*11.+dy*1.1)+2.*dy*np.sin(dx*43.)
    u=(.5+.5*np.sin(a*.117+np.cos(.072*a)*1.1))**5
    u+=.27*(.5+.5*np.sin(a*.18))**7
    u*=(.18+np.exp(-dy*5.))*(.6+.4*np.cos(.063*a))*(.6+.4*np.cos(.035*a+2.9))
    u+=.04*np.sin(.027*a+1.7)**2
    curtain=np.stack([9+145*u,4+81*u,5+61*u],-1)
    comp=np.where(ids[...,None]>0,img,curtain).astype('f')
    flat=(ids==OTHER)&(img[:,:,0]>160)&(img[:,:,2]>175)
    comp[flat]=comp[flat]*np.array([1.01,.994,.985])
    comp*=1.0-.18*((dx-.48)**2+(dy-.6)**2)[...,None]
    comp=cv2.GaussianBlur(comp,(5,5),1.16)
    return np.clip(cv2.resize(comp,(640,480),interpolation=cv2.INTER_AREA),0,255).astype(np.uint8)


class View:
    def __init__(self,cam,bg,floor):
        self.cam=cam;self.bg=bg;self.floor=floor
        poly=cam.project([[-73,-376,floor],[-73,378,floor],[1030,378,floor],[1030,-376,floor]])
        self.table=np.zeros((480,640),np.float32)
        cv2.fillConvexPoly(self.table,np.int32(poly),1.)
        self.table=cv2.GaussianBlur(self.table,(5,5),1.55)
        self.last_projection = None
        self.grain = np.random.default_rng(5).normal(0,1.15,(480,640,1)).astype('f')
    def shadow(self,box,R,hand,arm):
        """Approximate soft area light shadows on the stationary tabletop."""
        opacity=np.zeros((240,320),np.float32)
        def layer(pts,offset,sigma,alpha):
            m=np.zeros_like(opacity)
            for q in pts:
                q=np.asarray(q);s=q[:,:2]-(q[:,2:]-self.floor)*offset
                v=self.cam.project(np.column_stack([s,np.full(len(s),self.floor)]))*.5
                poly=cv2.convexHull(np.rint(v*8).astype('i'))
                cv2.fillConvexPoly(m,poly,1.,shift=3)
            opacity[:]+=cv2.GaussianBlur(m,(0,0),sigma)*alpha
        corners=box+((SIGNS*DIM*.5)@R.T)
        dist=max(0.,corners[:,2].min()-self.floor)
        layer([corners],np.array([.06,-.19]),2.25+dist*.06,.135*np.exp(-dist/62.))
        layer([corners],np.array([.10,.29]),7.+dist*.05,.11*np.exp(-dist/230.))
        # Small extra contact occlusion at low corners.
        low=corners[corners[:,2]<self.floor+9]
        if len(low):layer([low],np.array([0,0]),1.4,.14)
        layer([hand.reshape(-1,3)],np.array([.12,.29]),9,.14)
        layer([hand.reshape(-1,3),arm[5:]],np.array([-.17,-.2]),13,.105)
        return cv2.resize(opacity,(640,480))*self.table
    def render(self,mesh,box,R,hand,arm):
        ids,depth,img=draw(self.cam,mesh,2)
        shade=self.shadow(box,R,hand,arm)
        bg=self.bg*(1.-shade[...,None]*np.array([.83,.96,1.0],dtype='f'))
        # Supersampled foreground coverage; a small lens blur. For fast
        # motions, use a short symmetric shutter on the current image only.
        obj=cv2.resize(img,(640,480),interpolation=cv2.INTER_AREA)
        alpha=cv2.resize((ids!=0).astype('f'),(640,480),interpolation=cv2.INTER_AREA)
        frame=bg*(1-alpha[...,None])+obj
        frame=frame.clip(0,255).astype('uint8')
        smooth=cv2.GaussianBlur(frame,(3,3),.56)
        fg=cv2.dilate(alpha,np.ones((5,5),np.uint8))>.01
        frame[fg]=smooth[fg]
        corners=box+((SIGNS*DIM*.5)@R.T)
        current=(self.cam.project(corners),self.cam.project(hand.reshape(-1,3)))
        if self.last_projection is not None:
            for j,(old,new) in enumerate(zip(self.last_projection,current)):
                velocity=(new-old).mean(0)
                speed=np.linalg.norm(velocity)
                if speed<8:continue
                tag=(ids==1) if j==0 else (ids>=2)
                part=cv2.resize(tag.astype('uint8'),(640,480),interpolation=cv2.INTER_NEAREST)
                area=cv2.dilate(part,np.ones((9,9),np.uint8))>0
                kernel=np.zeros((13,13),np.float32)
                delta=velocity*min(.12,5.8/speed)
                for t in np.linspace(-1.,1.,17):
                    x,y=np.rint(6+delta*t).astype(int)
                    kernel[y,x]+=1./17
                blur=cv2.filter2D(frame,-1,kernel)
                frame[area]=blur[area]
        self.last_projection=current
        return (frame+self.grain).clip(0,255).astype('uint8')


class Movie:
    def __init__(self,filename):
        self.stream=imageio_ffmpeg.write_frames(str(filename),(640,480),fps=10,codec='libx264',
            pix_fmt_in='bgr24',pix_fmt_out='yuv420p',quality=None,macro_block_size=1,
            output_params=['-preset','fast','-crf','16','-threads','1','-movflags','+faststart'],
            ffmpeg_log_level='error')
        self.stream.send(None)
    def write(self,frame):self.stream.send(np.ascontiguousarray(frame))
    def close(self):self.stream.close()
