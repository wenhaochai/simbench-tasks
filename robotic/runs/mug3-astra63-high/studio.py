import numpy as np
import cv2
from model import unpack
from view import camera

# Static background for the fixed camera. Restore the textured mat under
# the moving objects. The tree has its own geometry in the depth pass.
def clean_plate(first,mask,seg):
    a=first.copy()
    patch=cv2.dilate(mask.astype(np.uint8),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(15,21)))
    patch=np.maximum(patch,np.roll(patch,6,axis=0))
    y,x=np.nonzero(mask)
    shift=int(x.max()-x.min()+40)
    clone=np.roll(a,shift+34,axis=1)

    # Use nearby mat detail with the low frequencies matched across the seam.
    plain=cv2.inpaint(a,patch,6,cv2.INPAINT_NS).astype(np.float32)
    detail=clone.astype(np.float32)-cv2.GaussianBlur(clone,(13,13),3)
    plain+=detail*patch[:,:,None]*.55
    arm=cv2.dilate((seg>=3).astype(np.uint8),np.ones((9,9),np.uint8))
    return cv2.inpaint(plain.clip(0,255).astype(np.uint8),arm,6,cv2.INPAINT_NS)

def rays(cam,scale):
    y,x=np.indices((360*scale,640*scale),np.float32)
    a=(x-cam[13])/cam[12];b=(y-cam[14])/cam[12];f=1+cam[15]*(a*a+b*b)
    return np.stack([a/f,b/f,np.ones_like(a)],-1).astype(np.float32)@cam[3:12].reshape(3,3).astype(np.float32)

def table(cam,scale,z):
    v=rays(cam,scale);t=(z-cam[2])/np.minimum(v[...,2],-.0001)
    p=cam[:3]+v*t[...,None];x,y=p[...,0],p[...,1]
    valid=(x>-1420)&(x<240)&(y>-655)&(y<360)
    return x,y,valid

def backdrop(cam,scale,z,tree):
    # A second view of the lab bench. Model the blue optical table, its tapped
    # mounting grid and the gray interlocking, embossed EVA floor tiles.
    x,y,valid=table(cam,scale,z);v=rays(cam,scale)
    col=np.array([209,213,216])-(y.clip(360,2000)-360)[...,None]*.012
    # Back wall and a pale lower trim
    wall=cam[:3]+v*((530-cam[1])/np.maximum(v[...,1:],.05)[...,:1]);u,w=wall[...,0],wall[...,2]
    col+=np.clip(.016*u+.014*w,-25,22)[...,None]
    col+=(-32*np.exp(-np.maximum(w-5,0)/90)-12*np.exp(-((u+1140)/12)**2))[...,None]
    col[np.abs(u+1144)<8]=[54,55,55]
    col[np.abs(u-122)<6]=[54,55,55]
    col[np.abs(u-126)<2]=[130,130,130]
    col[np.abs(u+1146)<2]=[123,123,123]
    # Near table edge and extrusion.
    front=cam[:3]+v*((-655-cam[1])/v[...,1])[...,None]
    x1,z1=front[...,0],front[...,2]
    lip=(x1<240)&(x1>-1420)&(z1<z)&(z1>z-72)
    col[lip]=[65,48,38]
    col[lip&(z1>z-14)]=[112,81,52]
    col[lip&(abs(z1-z+14)<1.5)]=[176,143,105]
    col[lip&(abs(z1-z+36)<5)]=[32,28,22]
    # Regular grid of countersunk holes, with dark centers.
    edge=(x<-155)&(y<284)&(y>-638)
    holes=valid&~edge
    b,g,r=[np.full_like(x,q) for q in (121.,86.,58.)]
    dx=(x+12.5)%25-12.5;dy=(y+12.5)%25-12.5
    holesR=np.sqrt(dx*dx+dy*dy)
    c=np.stack([b,g,r],2)
    c[holesR<4]=[61,43,30];c[holesR<2.9]=[42,31,24];c[(holesR<5)&(holesR>4)&(dy>1)]+=[23,21,16]
    c*=np.clip(.96-.00042*y+.00024*x,.52,1.22)[...,None]
    col[holes]=c[holes]
    # alternating raised treads with beveled sides
    ax=(x+21)%46-23;ay=(y+24)%45-22.5
    s=2*((np.floor((x+21)/46)+np.floor((y+24)/45))%2)-1
    d=((ax+s*ay)/23)**2+((ay-s*ax)/7.8)**2
    h=3*np.exp(-d)-5*np.exp(-((d-1)**2)*5)*np.sign(ay-s*ax)
    seam=np.minimum(np.abs((x+151+6*np.tanh(np.sin(.101*y)*3))%610-305),np.abs((y+32+6*np.tanh(np.sin(.101*x)*3))%610-305))
    h-=19*np.exp(-seam*seam/2)
    rng=np.random.default_rng(2311);h+=rng.normal(size=h.shape)*2.4
    h+=.021*x+.007*y+3*np.sin(x/131)*np.cos(y/103)
    foam=np.array([129.,139.,143.])+h[...,None]
    col[edge&valid]=foam[edge&valid]
    base=tree[:2]
    dist=np.maximum(np.abs(x-base[0])-73,0)**2+np.maximum(np.abs(y-base[1])-73,0)**2
    occl=.26*np.exp(-dist/320)+.16*np.exp(-dist/3100)+.45*np.exp(-(x*x+y*y)/9800)
    col*=1-occl[...,None]
    return np.uint8(np.clip(col,0,255)),valid

class Studio:
    def __init__(self,video,tree,first,mask,novel,scale=2):
        self.video=video;self.scale=scale;self.cam=camera(scale,novel);self.novel=novel
        self.floor=video.scene.floorZ
        if novel:self.bg,plane=backdrop(self.cam,scale,self.floor,tree)
        else:
            plate=clean_plate(first,mask,video.raster(0,mask=True)[1])
            self.plate=plate
            self.bg=cv2.resize(plate,(640*scale,360*scale),interpolation=cv2.INTER_CUBIC)
            plane=table(self.cam,scale,self.floor)[2]
        self.plane=plane.astype(np.float32)
    def shadows(self,j):
        # Soft shadows with penumbra increasing with height. Project Gaussian
        # kernels for the cup, wrist and links onto the table plane.
        s=self.scale;cam=self.cam;eye=cam[:3];r=cam[3:12].reshape(3,3)
        accum=np.zeros((360,640),np.float32)
        def shadow(p,radius,alpha,dx=.12,dy=.06,spread=.34):
            z=max(0,p[2]-self.floor);p=np.array([p[0]+z*dx,p[1]+z*dy,self.floor]);a=(p-eye)@r.T
            if a[2]<10:return
            uv=a[:2]/a[2];u,v=(uv*(1+cam[15]*uv.dot(uv))*cam[12]+cam[13:15]+.5)/s-.5
            sig=np.hypot(radius,z*spread)
            sx=cam[12]/s/a[2]*sig;sy=sx*min(1.,(eye[2]-self.floor)/a[2])
            x0=max(0,int(u-3.6*sx));x1=min(640,int(u+3.6*sx+1));y0=max(0,int(v-3.6*sy));y1=min(360,int(v+3.6*sy+1))
            if x1<=x0 or y1<=y0:return
            gx=np.exp(-.5*((np.arange(x0,x1)-u)/sx)**2);gy=np.exp(-.5*((np.arange(y0,y1)-v)/sy)**2)
            accum[y0:y1,x0:x1]+=np.outer(gy,gx)*(alpha*radius/sig)
        p,q=unpack(self.video.out[j]);base=p-q[:,2]*self.video.scene.height
        shadow(base,32,.28,spread=.55);shadow(p-q[:,2]*30,43,.14)
        t,rh=unpack(self.video.arms[j]);shadow(t+rh[:,2]*90,54,.10)
        for sign in [-1.,1.]:shadow(t+rh@[sign*(self.video.arms[j,12]/2+10),0,193],22,.13)
        for k,pos in enumerate(self.video.joints[j,:5,:3]):shadow(pos,68,.08 if k else .32)
        return cv2.resize(np.exp(-accum),(640*s,360*s))
    def frame(self,j):
        rgb,ids,depth=self.video.raster(j,self.scale,self.novel)
        mul=1-(1-self.shadows(j))*self.plane
        bg=cv2.multiply(self.bg,cv2.merge([mul]*3),dtype=cv2.CV_8U)
        # Reuse the original wood finish at the camera view, with simulated depth
        # testing against the cup and the robot.
        keep=(ids==0) if self.novel else ((ids==0)|(ids==2))
        cv2.copyTo(bg,keep.astype(np.uint8),rgb)
        rgb=cv2.resize(rgb,(640,360),interpolation=cv2.INTER_AREA)
        if self.novel:
            return cv2.GaussianBlur(rgb,(3,3),.45)
        # Match camera softness on synthetic edges while retaining the recorded
        # fine detail in the immobile scenery.
        moving=cv2.resize((~keep).astype(np.uint8),(640,360),interpolation=cv2.INTER_AREA)
        moving=cv2.dilate(moving,np.ones((5,5),np.uint8))
        soft=cv2.GaussianBlur(rgb,(5,5),.73)
        color=cv2.GaussianBlur(soft,(7,7),1.45)
        soft=cv2.addWeighted(soft,.83,color,.17,0)
        light=cv2.resize(mul,(640,360),interpolation=cv2.INTER_AREA)
        frame=cv2.multiply(self.plate,cv2.merge([light]*3),dtype=cv2.CV_8U)
        cv2.copyTo(soft,moving,frame)
        return frame
