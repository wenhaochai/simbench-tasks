"""Laboratory environment, lighting and video output for the two cameras."""
import cv2
import numpy as np
import imageio_ffmpeg as ffmpeg
from calibration import Camera,C
from mechanics import yaw
from arm import Arm
from geometry import (Builder,place,cup_mesh,stand_mesh,tool_meshes,place_tool,
                      material,metal,black,silver)
from projection import Canvas


def side_camera():
    cam=Camera((62.,14.,0.),f=936.,uv=(319.5,179.5),k=0.)
    cam.pos=np.array([-407.,-321.,155.])-1740.*cam.R[2]
    return cam


def oval(size):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(size,size))


def clean_background(first,mask):
    # Use the initial still as a texture for the fixed background, never
    # for the cup, hand or moving links. Remove the original cup and its
    # contact shadow, then extend nearby mat texture over the cleared area.
    y,x=np.where(mask)
    support=np.uint8(mask)
    grow=cv2.dilate(support,oval(13))
    grow=cv2.dilate(grow,oval(13),anchor=(6,12))
    env=cv2.inpaint(first,grow,5,cv2.INPAINT_TELEA)
    # Synthesize high frequency foam texture from clean neighbouring pixels.
    xx,yy=round(x.mean()),round(y.mean())
    rect=(slice(max(0,yy-55),min(360,yy+64)),slice(max(0,xx-54),min(640,xx+54)))
    src=first[rect].astype('f')
    patch=first[202:321,82:190].astype('f')
    detail=patch-cv2.GaussianBlur(patch,(0,0),4.)
    w=cv2.GaussianBlur(grow.astype('f'),(11,11),2.4)[rect]
    fill=env[rect].astype('f');fill=cv2.GaussianBlur(fill,(9,9),3.)
    fill+=detail[:src.shape[0],:src.shape[1]]
    env[rect]=np.clip(src*(1-w[...,None])+fill*w[...,None],0,255).astype('uint8')
    # The rotating shoulder above the mount protrudes into the top border.
    cover=np.zeros(mask.shape,np.uint8)
    cv2.fillConvexPoly(cover,np.array([[423,0],[499,0],[487,22],[459,31],[438,21]],np.int32),1)
    return cv2.inpaint(env,cover,3,cv2.INPAINT_NS)


def laboratory(s):
    b=Builder(6)
    b.box((-360.,-90.,-41.),(1530.,1100.,78.),material((46,59,69),15,24,.60))
    b.box((-360.,-90.,-5.),(1533.,1104.,9.),material((60,84,108),28,17,.64))
    b.box((-632.,-147.,s.table/2-1),(1000.,964.,s.table),material((96,91,82),0,15,.70))
    # Extrusion framing and lab wall behind the bench.
    b.box((-340.,840.,430.),(5200.,24.,2700.),material((194,199,198),0,15,.87))
    b.box((1000.,-70.,450.),(32.,3000.,2700.),material((200,203,204),0,20,.84))
    for x in (-1110.,365.):
        b.box([x,470.,475.],[30.,35.,1090.],metal)
        for dx in (-10.,10.):b.box([x+dx,451.,480.],[3.,4.,1080.],black)
        for y in (-600.,420.):b.box([x,y,-340.],[65,65,605.],metal)
        for h in (53.,78.,106.,129.):b.cylinder([x,451.,h],[x,447.,h],4.,silver,10)
    for x in (-1160.,-188.,774.):
        b.box([x,822.,440.],[3.,5.,2600.],material((170,173,173)))
    b.box([-324.,818.,-75.],[3900.,3.,135.],material((165,172,174)))
    b.box([-377.,838.,670.],[3300.,28.,4.],material((165,169,168)))
    return b.finish()


def texture(x,y,on_mat):
    rng=np.random.default_rng(471)
    # Surface of the optical breadboard, perforated on a regular grid.
    u=(x+5.)/22.5;v=(y+5.)/22.5
    d=np.hypot(u-u.round(),v-v.round())
    radius=.128+.113*((u.round()%10==2)&(v.round()%5<3))
    lt=.6+.4*np.exp(-((x+220)/650)**2-((y+360)/630)**2)
    plate=np.stack([120*lt+12,88*lt+10,56*lt+8],-1)
    plate*=(1-.61*np.clip((radius+.06-d)*13,0,1))[...,None]
    plate+=((np.abs(d-radius)<.045)&(v>v.round()))[...,None]*16
    # Embossed slanted lozenges and interlocking seams on the foam tiles.
    u=(x+y)*.707107;v=(x-y)*.707107
    step=29.
    j=np.floor(u/step);k=np.floor(v/step)
    a=u/step-j-.5;b=v/step-k-.5
    swap=(j+k)%2==1
    ds=np.maximum(0,np.abs(np.where(swap,b,a))-.27)
    short=np.where(swap,a,b)
    dr=np.sqrt(ds*ds+short*short)
    slope=np.exp(-((dr-.083)/.047)**2)*np.tanh(-short*17)
    def joint(a,b):
        t=(a+310.)%620.-310.
        off=6.5*np.tanh(4*np.sin(b*np.pi/31.))
        return np.exp(-((t+off)/1.3)**2)
    seams=joint(x+739,y)+joint(y+2,x)
    light=119+5*np.sin(x/280)+7*np.cos((y+400)/310)-12*((x+480)/1120.)**2
    noise=rng.normal(0,2.5,x.shape)
    noise+=cv2.GaussianBlur(rng.normal(0,6,x.shape),(7,7),2)
    foam=light+noise+6*slope-29*seams
    rgb=np.stack([foam-6.,foam,foam+5.],-1)
    return np.where(on_mat[...,None],rgb,plate).clip(0,255).astype('uint8')


def lab_plate(s,cam,scale):
    buf=Canvas(cam,scale,rgb=True);buf.img[:]=(179,181,180)
    buf.draw(laboratory(s))
    # Per-sample inverse projection for a perspective-correct plane texture.
    y,x=np.mgrid[:buf.height,:buf.width].astype('f')
    u=(x+.5)/scale-.5;v=(y+.5)/scale-.5
    rays=cam.R[2].astype('f')+((u-cam.uv[0])/cam.f)[...,None]*cam.R[0].astype('f')+((v-cam.uv[1])/cam.f)[...,None]*cam.R[1].astype('f')
    def surface(z):
        depth=(z-cam.pos[2])/np.minimum(rays[:,:,2],-.001)
        return cam.pos[0]+depth*rays[:,:,0],cam.pos[1]+depth*rays[:,:,1],1./depth
    xm,ym,dm=surface(s.table);xb,yb,db=surface(0.)
    mat=(xm>=-1132)&(xm<=-132)&(ym>=-629)&(ym<=335)
    bench=(xb>=-1125)&(xb<=405)&(yb>-640)&(yb<460)
    dep=np.where(mat,dm,db)
    keep=(mat|bench)&(dep>buf.depth-1e-7)
    tex=texture(np.where(mat,xm,xb).astype('f'),np.where(mat,ym,yb).astype('f'),mat)
    buf.img[keep]=tex[keep];buf.ids[keep]=5;buf.depth[keep]=dep[keep]
    # Soft falloff on the wall, a little cool daylight from high on the left.
    shade=(1+.06*np.exp(-((u-205)/420)**2-((v-18)/145)**2)-.06*(v/360))
    buf.img[:]=np.clip(buf.img*shade[:,:,None],0,255)
    return buf


def shadow_poly(camera,verts,z,light):
    # Oblique light from above. Project the silhouettes onto the bench.
    q=verts.copy()
    q[:,:2]+=(q[:,2:3]-z)*light
    q[:,2]=z
    a=camera.project(q)
    return cv2.convexHull(np.rint(a*16).astype(np.int32))


def penumbra(polys,sigma,opacity):
    mask=np.zeros((360,640),np.uint8)
    for poly in polys:cv2.fillConvexPoly(mask,poly,255,cv2.LINE_AA,shift=4)
    # Approximate area lighting with a Gaussian footprint.
    if sigma>6:
        m=cv2.resize(mask,(320,180),interpolation=cv2.INTER_AREA)
        mask=cv2.resize(cv2.GaussianBlur(m,(0,0),sigma*.5),(640,360),interpolation=cv2.INTER_LINEAR)
    else:
        mask=cv2.GaussianBlur(mask,(0,0),sigma)
    return mask.astype('f')*(opacity/255.)


class Scene:
    def __init__(self,s,tree,first,mask):
        self.s=s;self.arm=Arm();self.tool=tool_meshes(s,True)
        self.cup=cup_mesh(s);self.rack=stand_mesh(s,tree);self.tree=tree
        self.side=side_camera()
        self.scale=2
        self.plate=clean_background(first,mask)
        self.static=lab_plate(s,self.side,self.scale)
        # Only fixed geometry is cached. Both sets of dynamic objects are
        # rebuilt from the recorded joints and one rigid-body trajectory.
        self.front=Canvas(C,self.scale)
        self.front.draw(self.rack)
        static=self.static
        base=np.r_[tree[:2],s.table]
        square=np.array([[-1,1,0],[1,1,0],[1,-1,0],[-1,-1,0]])*s.block
        corners=base+square@yaw(tree[2]).T
        img=static.img
        def soft(verts,light,sigma,alpha):
            return penumbra([shadow_poly(self.side,verts,s.table,light)],sigma,alpha)
        shade=soft(corners,[0,0],4.5,.39)
        shade+=soft(corners+[0.,0.,s.base],[-.42,-.19],4.,.20)
        for direction in [[-.28,-.18],[.18,.25]]:
            shade+=soft(np.vstack([base+square*.19,base+square*.18+[0.,0.,s.post_z]]),direction,7.,.12)
        shade+=soft(np.array([[68*np.cos(a),68*np.sin(a),0] for a in np.arange(30)*np.pi/15]),[0.,0.],7,.42)
        shadow=cv2.resize(shade,(static.width,static.height))
        img[:]=img*(1.-shadow[...,None])
        static.draw(self.rack);static.ao()
        self.noise=np.random.default_rng(88).normal(0.,1.65,(360,640)).astype('f')

    def build(self,pose,hand,joints):
        mug=place(self.cup,pose[3:12].reshape(3,3).T,pose[:3])
        tool=place_tool(self.tool,hand)
        arm=self.arm.move(joints,hand)
        return mug,tool,arm

    def shadows(self,camera,mug,tool,arm):
        z=self.s.table
        def poly(mesh,light,stride=6):return shadow_poly(camera,mesh[0][::stride,:3],z,light)
        height=max(0.,float(np.min(mug[0][:,2]))-z)
        wrist=max(0.,float(np.min(tool[1][0][:,2]))-z)
        occ=np.zeros((360,640),'f')
        if height<130:
            occ+=penumbra([poly(mug,[0,0])],4.8+height*.12,.23*np.exp(-height/38))
            # Darker, sharp core at the exact point of support.
            v=mug[0][:,:3];low=v[v[:,2]<height+z+7]
            occ+=penumbra([shadow_poly(camera,low,z,[0.,0.])],2.+height*.1,.34*np.exp(-height/13))
        for direction in [[-.06,-.32],[-.36,.05]]:
            occ+=penumbra([poly(mug,direction)],2.5+.031*height,.11)
            # A high arm makes a broad faint shadow under the strip lights.
            attenuation=1./(1.+(wrist/510.)**4)
            occ+=penumbra([poly(part,direction) for part in tool],4.+.019*wrist,.087*attenuation)
            occ+=penumbra([poly(part,direction,12) for part in arm[2:7]],9.+.015*wrist,.065*attenuation)
        return np.clip(occ,0,.65)

    def view(self,objects,novel=False):
        mug,tool,arm=objects;scale=self.scale
        camera=self.side if novel else C
        static=self.static if novel else self.front
        buf=Canvas(camera,scale,rgb=True)
        buf.depth[:]=static.depth
        shade=self.shadows(camera,mug,tool,arm)
        if novel:
            shade=cv2.resize(shade,(buf.width,buf.height))
            buf.img[:]=static.img*(1-shade[...,None])
        buf.draw(mug)
        for mesh in tool:buf.draw(mesh)
        for mesh in arm:buf.draw(mesh)
        buf.ao()
        if not novel:
            # Composite linear coverage against the cleaned stationary scene.
            mask=np.uint8(buf.ids>0)*255
            alpha=cv2.resize(mask,(640,360),interpolation=cv2.INTER_AREA).astype('f')/255.
            foreground=cv2.resize(buf.img,(640,360),interpolation=cv2.INTER_AREA)
            back=self.plate.astype('f')*(1.-shade[...,None])
            image=foreground.astype('f')+back*(1-alpha[...,None])
            softness=cv2.GaussianBlur(image,(5,5),.68)
            weight=cv2.GaussianBlur(cv2.dilate(alpha,oval(5)),(5,5),.9)[...,None]
            image+=(softness-image+self.noise[...,None])*weight
        else:
            image=cv2.resize(buf.img,(640,360),interpolation=cv2.INTER_AREA)
            image=cv2.GaussianBlur(image,(3,3),.52).astype('f')+self.noise[...,None]*.55
        return np.clip(image,0,255).astype('uint8')


def movies(s,out,poses,hands,joints,tree,first,mask):
    scene=Scene(s,tree,first,mask)
    def writer(name):
        w=ffmpeg.write_frames(str(out/name),(640,360),fps=10,pix_fmt_in='bgr24',
                pix_fmt_out='yuv420p',codec='libx264',quality=None,macro_block_size=1,
                input_params=['-threads','1','-filter_threads','1'],
                output_params=['-preset','fast','-threads','1','-crf','14','-movflags','+faststart'])
        w.send(None)
        return w
    primary=writer('camera.mp4');side=writer('novel.mp4')
    try:
        for pose,hand,q in zip(poses,hands,joints):
            parts=scene.build(pose,hand,q)
            primary.send(scene.view(parts))
            side.send(scene.view(parts,True))
    finally:
        primary.close();side.close()
