import os,ctypes
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from geometry import I, unit, links, make_cup, arm_parts
from plastic import features
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter
from scene import Camera,CAM
from physics import TABLE,dim,MOUNT_OFFSET,MOUNT_ROT,JAW_OFFSET

_lib=ctypes.CDLL(os.path.join(os.path.dirname(__file__),'raster.so'));_draw=_lib.raster;_draw.restype=None
_draw.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int,ctypes.c_int]

def lookat(eye,target,focal):
    forward=unit(np.array(target)-eye);right=unit(np.cross(forward,[0,0,1]));return Camera(eye,np.stack([right,np.cross(forward,right),forward]),focal)
WIRE_POINTS=np.array([[-.0018,-.0344,-.052],[.003,-.0408,-.0418],[.0075,-.0491,-.0416],[.0133,-.0601,-.0431],[.0207,-.072,-.0385],[.0222,-.081,-.032],[.0193,-.0837,-.0236],[.015,-.0786,-.013],[.0132,-.0694,-.006],[.0073,-.0595,-.0083],[.0015,-.0519,-.0158],[-.0005,-.0424,-.0128],[-.0066,-.0333,-.0007]])
SHORT_WIRE=CubicSpline(np.arange(len(WIRE_POINTS)),WIRE_POINTS)(np.linspace(0,len(WIRE_POINTS)-1,45))
NOVEL=lookat(np.array([.90,-.54,.54]),[.245,.012,.15],550)

def camera_background(im,mask):
    # Recover cloth beneath the initial objects from nearby clean fabric,
    # preserving its weave. The black tape is a flat marking on the fabric.
    Y,X=np.indices(mask.shape,dtype=np.float32);m=(mask>0).astype('uint8');m=cv2.dilate(m,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(51,51)))
    outer=np.int32([[199,301],[452,303],[460,479],[179,477]]);inner=np.int32([[215,318],[436,322],[439,456],[201,456]]);tape=np.zeros_like(m);cv2.fillConvexPoly(tape,outer,1);cv2.fillConvexPoly(tape,inner,0)
    cloth = X < 545 + .178*Y
    luminance = cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
    patch = im[40:263,16:190]
    if m[40:263,16:190].any():
        clean = ((m==0) & (tape==0) & cloth & (luminance>75) & (luminance<170)).astype(np.uint8)
        distance = cv2.distanceTransform(np.pad(clean,1),cv2.DIST_L2,5)[1:-1,1:-1]
        cy,cx = np.unravel_index(distance.argmax(),distance.shape)
        half = min(96,int(.69*distance[cy,cx]))
        if half >= 5:
            patch = im[cy-half:cy+half+1,cx-half:cx+half+1]
    sy,sx = 2*(np.array(patch.shape[:2])-1)
    tx=X%sx;ty=Y%sy
    shift=cv2.remap(patch,np.float32(np.minimum(tx,sx-tx)),np.float32(np.minimum(ty,sy-ty)),cv2.INTER_LINEAR)
    support = ((m==0)&(tape==0)&cloth&(luminance>70)&(luminance<170)).astype('float32')
    weight = cv2.GaussianBlur(support,(0,0),41)
    mean = cv2.GaussianBlur(im.astype('float32')*support[:,:,None],(0,0),41) / np.maximum(.012,weight[:,:,None])
    texture = shift.astype('float32') - cv2.GaussianBlur(shift,(0,0),12)
    fill = np.clip(mean+texture,0,255)
    alpha = cv2.GaussianBlur(m.astype('float32'),(0,0),5.5)
    alpha[(~cloth)&(mask==0)] = 0
    bg = np.uint8(np.clip(im*(1-alpha[:,:,None])+fill*alpha[:,:,None],0,255))
    # Preserve both antialiased edges of unobstructed tape.
    nearby = cv2.dilate(tape,np.ones((7,7),'uint8'))>0
    known = (luminance<83)&nearby&(mask==0)
    known = (cv2.dilate(known.astype('uint8'),np.ones((3,3),'uint8'))>0)&(mask==0)
    bg[known]=im[known]
    stripe=cv2.remap(im,np.float32(260+(X%74)),Y,cv2.INTER_LINEAR)
    touch=(tape>0)&(cv2.dilate(mask,np.ones((5,5),np.uint8))>0)
    exposed_tape = (tape>0) & (m==0) & (luminance<85)
    if exposed_tape.any():
        tone = np.median(im[exposed_tape],axis=0)
        repair = touch & (stripe.mean(axis=2)>85)
        stripe[repair] = np.uint8(np.clip(tone+.25*texture[repair],0,255))
    bg[touch]=stripe[touch]
    return bg

def novel_background(bg,z):
    y,x=np.indices((480,640));pix=np.stack([x,y],axis=-1);world=NOVEL.on_plane(pix,z);ref=CAM.project(world);xx=world[:,:,0];yy=world[:,:,1];
    # An extended tabletop uses a repeat of a clean patch of the same cloth.
    tile=bg[75:193,54:182];px=np.float32((yy*992)%254);py=np.float32((xx*960)%234);px=np.minimum(px,254-px);py=np.minimum(py,234-py);fabric=cv2.remap(tile,px,py,cv2.INTER_LINEAR)
    # Filter the grout width by the world-space footprint of a camera pixel.
    from_x=np.minimum((xx-.096)%.136,.136-(xx-.096)%.136);from_y=np.minimum((yy-.324-.011*xx)%.137,.137-(yy-.324-.011*xx)%.137)
    def groove(d,v):
        footprint=np.maximum(.0003,np.hypot(*np.gradient(v)));return np.clip((.0013+.5*footprint-d)/footprint,0,1)*np.minimum(1,.0026/footprint)
    grid=np.maximum(groove(from_x,xx),groove(from_y,yy));noise=(fabric.astype(float).mean(axis=2)-fabric.mean())*.28
    tiles=np.uint8(np.clip(np.array([139,149,158])+noise[:,:,None]-grid[:,:,None]*60,0,255));cloth=(yy<.279)&(yy>-.62)&(xx<.86)&(xx>-.51);ext=np.where(cloth[:,:,None],fabric,tiles)
    # The front of the tape falls just at the source image boundary.
    tape=np.zeros((480,640),np.uint8)
    for poly,value in [([[199,301],[452,303],[460,479],[179,477]],1),([[215,318],[436,322],[439,456],[201,456]],0)]:
        uv=NOVEL.project(CAM.on_plane(poly,z));cv2.fillConvexPoly(tape,np.int32(np.rint(uv*16)),value,shift=4)
    stripe=(bg[305:316,240:410].mean(axis=(0,1))+.25*(fabric.astype(float)-fabric.mean(axis=(0,1)))).clip(0,255);ext[tape>0]=stripe[tape>0]
    u,v=ref.transpose(2,0,1);valid=np.minimum.reduce([u,639-u,v,479-v]);alpha=np.clip(valid/11,0,1);alpha[(v<32)&(u>217)&(u<444)]=0
    patch=cv2.remap(bg,u.astype('float32'),v.astype('float32'),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE);return np.uint8(patch*alpha[:,:,None]+ext*(1-alpha[:,:,None]))

def tube(path,r,col):
    # Parallel-transport-like cross sections of the flexible electrical cables.
    path=np.asarray(path);t=unit(np.gradient(path,axis=0));u=unit(np.cross(t,[0,0,1])+1e-9);v=np.cross(t,u);an=np.arange(8)*np.pi/4;normal=u[:,None,:]*np.cos(an)[None,:,None]+v[:,None,:]*np.sin(an)[None,:,None];points=path[:,None,:]+r*normal;i=np.arange((len(path)-1)*8);j=i//8*8+(i+1)%8;f=np.vstack([np.c_[i,j,i+8],np.c_[j,j+8,i+8]]);verts=points.reshape(-1,3);return verts,normal.reshape(-1,3),np.broadcast_to(col,verts.shape),np.full(len(verts),11.),f.astype('int32')

def bezier(points,num=27):
    a,b,c,d=np.array(points);s=np.linspace(0,1,num)[:,None];return (1-s)**3*a+3*s*(1-s)**2*b+3*s*s*(1-s)*c+s**3*d

def transformed(mesh,R,p):
    v,n,c,s,f=mesh;return v@R.T+p,n@R.T,c,s,f

def fastener_material(vertices, shine):
    washers = shine == 50
    sockets = (shine == 18) & (vertices[:, 0] < -.065) & (vertices[:, 2] < .008)
    selected = np.where(washers | sockets)[0]
    xy = vertices[selected, :2]
    centers = np.array([[-.08397, -.05444], [-.08397, -.01114]])
    center_index = np.argmin(np.linalg.norm(xy[:, None] - centers, axis=2), axis=1)
    radius = np.linalg.norm(xy - centers[center_index], axis=1)
    radial = np.interp(radius, [0, .0017, .0034, .0048, .0061], np.arange(5))
    return selected, center_index, radial


def fastener_color(eye, wrist, hand, center_index, radial):
    # Two broad lights are visible in the polished rings on the camera mount.
    centers = np.array([[-.08397, -.05444, .0037], [-.08397, -.01114, .0037]])
    view = unit(eye - (hand + centers @ wrist.T))
    normal = -wrist[:, 2]
    reflection = 2 * (view @ normal)[:, None] * normal - view
    y, z = reflection[:, 1:].T
    lobes = []
    for yc, zc, width, height, slope in [(-.054, .598, .382, .031, .066),
                                          (-.057, .131, .061, .127, -.50)]:
        dy = y - yc
        lobes.append(np.exp(-.5 * ((dy / width)**2 + ((z-zc-slope*dy)/height)**2))
                     * np.clip(-reflection[:, 0]*2, 0, 1))
    env = np.stack([np.ones(2), z, y, *lobes], axis=1)
    rings = env @ np.array([[123.5, 123.1, 127.3, 122.9, 112.0],
                            [-1.8, 10.5, 19.6, 6.5, -6.6],
                            [-17.8, -21.6, -8.4, 6.4, 6.6],
                            [38.8, 85.7, 77.4, 127.8, 144.3],
                            [88.1, 105.8, 92.7, 98.4, 122.6]])
    i = radial.astype(int)
    shade = rings[center_index, i] + (radial-i)*(rings[center_index, np.minimum(4, i+1)]-rings[center_index, i])
    return shade[:, None] * np.array([1.025, 1.01, .985])


class Scene:
    def __init__(self,im,mask,init,z,video):
        self.z=z
        self.cups=[make_cup(*dim(z))]*3
        self.arm=arm_parts(z)
        self.bg=camera_background(im,mask) if video else np.zeros_like(im);self.novelbg=novel_background(self.bg,z) if video else None
        self.plastic=np.load(os.path.join(os.path.dirname(__file__),"plastic.npy"));self.radii=dim(z);self.light=unit([.25,-.55,.91])

        with np.load(os.path.join(os.path.dirname(__file__),'finish.npz')) as asset:
            names=['arm3','arm4','arm5','hand','jaw0','jaw1']
            fitted=[tuple(asset[key+s] for s in 'vncsf') for key in names]
        self.arm.extend(fitted[:3]);self.hand=fitted[3];self.jaws=fitted[4:]
        self.fasteners=fastener_material(self.hand[0],self.hand[3])
        self.meter_ref=None;self.exposure_gain=1.;self.rng=np.random.default_rng(24)
        self.albedo=self.first_material(im,mask,init) if video else None

    def first_material(self,im,mask,init):
        depth=np.full(mask.shape,1e4,np.float32);ids=np.zeros_like(mask);dummy=np.empty(3,'uint8');samples=[]
        for j,((local,ln,c,s,f),p) in enumerate(zip(self.cups,init)):
            v=local+p;uv=CAM.project(v);buf=np.empty((len(v),6),np.float32);buf[:,:2]=uv;buf[:,2]=(v-CAM.eye)@CAM.matrix[2];_draw(buf.ctypes.data,f.ctypes.data,len(f),640,480,depth.ctypes.data,ids.ctypes.data,dummy.ctypes.data,j+1,0);samples.append((v,uv,buf[:,2]))
        centers=init+[0,0,self.radii[2]*.53];dist=cv2.distanceTransform((mask>0).astype('uint8'),cv2.DIST_L2,5);out=[]
        for j,(v,uv,d) in enumerate(samples):
            local,ln=self.cups[j][:2];x,y=np.rint(uv).astype(int).T;x=np.clip(x,0,639);y=np.clip(y,0,479);nv=np.sum(ln*unit(CAM.eye-v),axis=1);visible=(ids[y,x]==j+1)&(abs(depth[y,x]-d)<.0018)&(dist[y,x]>1.5)&(nv>.05)
            pred=features(v,ln,local,ln,CAM,np.array([0,0,.36]),I,centers,j,self.z,*self.radii,I)@self.plastic
            gain=np.clip((im[y,x].astype(float)+1)/(np.maximum(90,pred)+1)-1,-.16,.17)
            def smooth(a):return gaussian_filter(a.reshape(-1,64),(.65,1.3),mode=('nearest','wrap')).ravel()
            weight=visible*np.clip(nv*4,0,1);den=smooth(weight);comp=np.stack([smooth(weight*k)/(den+.09) for k in gain.T],axis=1)
            out.append(1+.91*comp)
        return out

    def objects(self,q,hand,rot,cups,sliders):
        flange=Rotation.from_euler('xyz',rot).as_matrix();hand=hand+flange@MOUNT_OFFSET;wrist=flange@MOUNT_ROT;Ts=links(q);parts=[];self.wrist=wrist;self.hand_origin=hand;self.cup_rot=Rotation.from_quat(np.roll(cups[:,3:],-1,axis=1)).as_matrix();self.centers=cups[:,:3]+self.cup_rot[:,:,2]*self.radii[2]*.53
        for i,(cup,pose) in enumerate(zip(self.cups,cups)):
            parts.append((i+1,transformed(cup,self.cup_rot[i],pose[:3])))
        parts.append((4,self.arm[0]));parts.extend((4,transformed(m,T[:3,:3],T[:3,3])) for m,T in zip(self.arm[1:],Ts))
        parts.append((4,transformed(self.hand,wrist,hand)))
        for j,s in enumerate([-1,1]):
            parts.append((4,transformed(self.jaws[j],wrist,hand+wrist@(JAW_OFFSET+np.array([0.,-.0039+s*sliders[j],0.])))))
        toworld=lambda p:hand+wrist@p
        port=toworld([-.081,-.093,.018]);elbow=Ts[2][:3,3];forearm=Ts[2][:3,:3]
        cable=bezier([port,port+wrist@np.array([.0199,-.136,-.0891]),elbow+forearm@np.array([.1276,-.2423,-.0765]),elbow+forearm@np.array([-.014,-.1371,-.030])],36)
        parts.append((4,tube(cable,.0024,(42,44,44))))
        parts.append((4,tube(SHORT_WIRE@wrist.T+hand,.00255,(28,31,30))))
        return parts

    def draw(self,parts,cam,hand,video=False):
        depth=np.full((960,1280),1e4,'float32');ids=np.zeros((960,1280),np.uint8);bg=self.bg if cam is CAM else self.novelbg
        rgb=bg.copy() if video else np.empty((1,1,3),np.uint8)
        if video:
            shadow=np.zeros((120,160),np.float32)
            for index,(part,mesh) in enumerate(parts[:10]):
                if index==3 and cam is CAM:continue
                v=mesh[0][::3];w=v.copy();height=w[:,2]-self.z;w[:,:2]-=height[:,None]*[.075,-.16];w[:,2]=self.z;poly=cv2.convexHull((cam.project(w)*.25).astype('float32'));sm=np.zeros_like(shadow);cv2.fillConvexPoly(sm,np.rint(poly*16).astype('int32'),1.,shift=4);avg=max(.01,height.mean());width=np.mean(cam.focal)/np.linalg.norm(cam.eye-w.mean(axis=0));blur=max(1.5,avg*.24*width*.25);sm=cv2.GaussianBlur(sm,(0,0),blur);shadow+=sm*(.15 if part<4 else .095)*np.exp(-avg*2.8)
            rgb=np.uint8(rgb*(1-np.minimum(.25,cv2.resize(shadow,(640,480)))[:,:,None]));rgb=cv2.resize(rgb,(1280,960),interpolation=cv2.INTER_NEAREST)
        for index,(part,(v,n,c,s,f)) in enumerate(parts):
            if cam is CAM and index==3:continue # photographed fixed mounting plate
            cc=(v-cam.eye)@cam.matrix.T;uv=cam.project(v)
            if uv[:,0].min()>640 or uv[:,0].max()<0 or uv[:,1].min()>480 or uv[:,1].max()<0 or cc[:,2].max()<.015:continue
            vert=np.empty((len(v),6),np.float32);vert[:,:2]=uv*2+.5;vert[:,2]=cc[:,2]
            if video:
                view=unit(cam.eye-v);ndotl=np.sum(n*self.light,axis=1);half=unit(view+self.light);spec=np.clip(np.sum(n*half,axis=1),0,1)**19;facing=np.maximum(0,np.sum(n*view,axis=1))
                if part<4:
                    j=part-1;local,ln=self.cups[j][:2];feat=features(v,n,local,ln,cam,hand,self.wrist,self.centers,j,self.z,*self.radii,self.cup_rot[j]);vert[:,3:]=np.clip((feat@self.plastic)*self.albedo[j],68,248)
                    # The small clear ridges conduct light around the thicker,
                    # frosted wall. Their highlights stay on the rolled edges.
                    rt, rb, height = self.radii
                    outer = np.exp(-((local[:,2]-height)/.00072)**2)
                    foot = np.exp(-((local[:,2]-.00135)/.00105)**2)
                    clear = (.53*outer+.27*foot) * np.clip(1-.48*facing,0,1)
                    vert[:,3:] += clear[:,None] * (242.-vert[:,3:])
                else:
                    refl=2*facing[:,None]*n-view
                    sky=np.clip(refl[:,2],0,1);strip=np.exp(-((refl[:,0]-.2)/.22)**2);other=np.exp(-((refl[:,1]+.60)/.18)**2)
                    shade=.58+.29*np.maximum(ndotl,0)+.14*n[:,2];shine=s*(spec+.49*sky**2+.59*sky*strip+.29*other*sky+.15*(1-facing)**3)
                    vert[:,3:]=c*shade[:,None]+shine[:,None]*np.array([1.08,1.04,1.])
                    if f is self.hand[4]:
                        selected, centers, radial = self.fasteners
                        measured = fastener_color(cam.eye,self.wrist,self.hand_origin,centers,radial)
                        vert[selected,3:] = .87*measured + .13*vert[selected,3:]
            _draw(vert.ctypes.data,f.ctypes.data,len(f),1280,960,depth.ctypes.data,ids.ctypes.data,rgb.ctypes.data,part,int(video))
        # A camera pixel includes four depth-tested area samples. A translucent
        # rim remains visible against the cloth at one-quarter coverage.
        covered=(ids>0)&(ids<=3)
        visible=covered[0::2,0::2]|covered[0::2,1::2]|covered[1::2,0::2]|covered[1::2,1::2]
        if video:
            rgb=cv2.resize(rgb,(640,480),interpolation=cv2.INTER_AREA)
            ids=ids[::2,::2];depth=depth[::2,::2]
        if video:
            for part in (1,2,3,4):
                binary=(ids==part).astype('uint8')
                x,y,w,h=cv2.boundingRect(binary)
                if not w:
                    continue
                region=np.s_[max(0,y-7):min(480,y+h+7),max(0,x-7):min(640,x+w+7)]
                mask=binary[region]
                median_depth=np.median(depth[region][mask>0])
                sigma=np.clip(.55+.40*max(0,1/median_depth-1/.61),.55,3.6) if cam is CAM else .62
                blurred=cv2.GaussianBlur(rgb[region],(0,0),sigma)
                extent=2*int(np.ceil(1.5*sigma))+1
                use=cv2.dilate(mask,np.ones((extent,extent),'uint8'))>0
                rgb[region][use]=blurred[use]
        return visible,rgb

    def sensor(self,rgb,cam):
        gain=1.
        if cam is CAM:
            metered=cv2.cvtColor(cv2.resize(rgb,(32,24),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2GRAY).astype('float32')/128
            reading=np.mean(metered**3)**(1/3)
            if self.meter_ref is None:
                self.meter_ref=reading
            target_gain=np.clip((self.meter_ref/reading)**.65,.944,1.067)
            self.exposure_gain=.21*self.exposure_gain+.79*target_gain
            gain=self.exposure_gain
        noise=self.rng.standard_normal((480,640,1),dtype=np.float32)*1.1
        return np.uint8(np.clip(rgb.astype('float32')*gain+noise,0,255))
