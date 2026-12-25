"""Video rendering of the simulated scene: recorded camera view and a novel viewpoint."""
import os, numpy as np, cv2
import imageio.v2 as iio
import scene
from scene import PAR

COL={'ferrule':(225,225,230),'upper':(40,40,44),'fore':(30,30,34),'wrist':(25,25,28),'grip':(20,20,22),'handle':(230,190,30),'head':(248,240,215),'base':(35,35,38),'link1':(45,45,50)}

def background(IN,cam,AF0):
    img=cv2.cvtColor(cv2.imread(os.path.join(IN,'first.png')),cv2.COLOR_BGR2RGB)
    mask=cv2.imread(os.path.join(IN,'mask_beads.png'),0)>127
    rob=scene.robot_mask(cam,AF0)>0
    hsv=cv2.cvtColor(img,cv2.COLOR_RGB2HSV)
    # anything near the robot model that is not table coloured is robot
    nt=~((hsv[...,0]>=75)&(hsv[...,0]<=110)&(hsv[...,1]>50)&(hsv[...,2]>70))
    near=cv2.dilate(rob.astype(np.uint8),np.ones((15,15),np.uint8))>0
    reddish=((hsv[...,0]<=12)|(hsv[...,0]>=150))&(hsv[...,1]>60)
    m=cv2.dilate(mask.astype(np.uint8),np.ones((3,3),np.uint8))>0
    m=m|rob|(nt&near)|(reddish&cv2.dilate(m.astype(np.uint8),np.ones((9,9),np.uint8))>0)
    m=cv2.dilate(m.astype(np.uint8),np.ones((5,5),np.uint8))>0
    # smooth table illumination: cubic polynomial fit to clean table pixels, used to fill hidden areas
    table=(~nt)&~m
    ys,xs=np.nonzero(table); H,W=mask.shape
    def basis(x,y):
        x=x/W-0.5; y=y/H-0.5
        return np.stack([np.ones_like(x),x,y,x*x,x*y,y*y,x**3,x*x*y,x*y*y,y**3],1)
    A=basis(xs.astype(float),ys.astype(float))
    out=img.copy()
    yy,xx=np.nonzero(m); Bm=basis(xx.astype(float),yy.astype(float))
    for ch in range(3):
        coef,*_=np.linalg.lstsq(A,img[ys,xs,ch].astype(float),rcond=None)
        out[yy,xx,ch]=np.clip(Bm@coef,0,255).astype(np.uint8)
    return out

FACES=[[0,1,3,2],[4,5,7,6],[0,1,5,4],[2,3,7,6],[0,2,6,4],[1,3,7,5]]
def shade(col,k):
    return tuple(int(np.clip(c*k,0,255)) for c in col)

def full_arm_parts(frames,arm):
    """robot parts including base and shoulder (for the novel view)."""
    Tb=scene.base_T(arm)
    o0=Tb[:3,3]; up=Tb[:3,2]
    parts=[('base','cyl',(o0,o0+up*0.11,0.05)),('link1','cyl',(o0+up*0.08,frames[0][:3,3]+up*0.03,0.045))]
    return parts+scene.arm_parts(frames,arm)

def draw_scene(cam,S,bg,beads,frames_by_arm,full=False,light=np.array([0.3,-0.4,0.86])):
    """painter's algorithm over bead spheres and convex robot parts"""
    img=bg.copy()
    r=PAR['bead_r']; z=PAR['z0']+r
    items=[]
    if len(beads):
        X=beads if beads.shape[1]==3 else np.c_[beads,np.full(len(beads),z)]; Xc=cam.tocam(X); ok=Xc[:,2]>0.02
        uv=cam.proj_c(Xc[ok])*S; rp=cam.f*r/Xc[ok,2]*S; dep=Xc[ok,2]
        for (u,v),rr,d in zip(uv,rp,dep):
            if -20<u<cam.W*S+20 and -20<v<cam.H*S+20: items.append((d,'bead',(u,v,rr)))
    for arm,frames in zip(('left','right'),frames_by_arm):
        parts=full_arm_parts(frames,arm) if full else scene.arm_parts(frames,arm)
        Tb,h=scene.brush_frame(frames[5],arm)
        parts=parts+[('ferrule','box',scene.box_pts(Tb,np.array([0,0,-0.75*h[2]]),h*np.array([1.03,1.08,0.3])))]
        for name,kind,data in parts:
            poly=scene.part_poly(cam,kind,data,S=S)
            if poly is None: continue
            if kind=='cyl':
                a,b,rr=data; c=(a+b)/2; axis=(b-a)/(np.linalg.norm(b-a)+1e-9)
                k=0.55+0.45*np.sqrt(max(0,1-np.dot(axis,light)**2))
                d=cam.tocam(c[None])[0,2]
                items.append((d,name,[(poly,k)]))
            else:
                c=data.mean(0)
                if name=='ferrule': c=c+(cam.center-c)*0.02
                faces=[]
                for f in FACES:
                    fc=data[f].mean(0); n=fc-c; n/=np.linalg.norm(n)+1e-12
                    if np.dot(n,cam.center-fc)<=0: continue
                    Xc=cam.tocam(data[f])
                    if (Xc[:,2]<0.02).any(): continue
                    k=0.72+0.33*max(0.0,float(np.dot(n,light)))
                    faces.append((cam.proj_c(Xc)*S,k))
                d=cam.tocam(c[None])[0,2]
                items.append((d,name,faces))
    items.sort(key=lambda t:-t[0])
    for d,name,data in items:
        if name=='bead':
            u,v,rr=data; rr=max(rr,1.0)
            cv2.circle(img,(int(u*16),int(v*16)),int(rr*16),(150,8,25),-1,cv2.LINE_AA,4)
            cv2.circle(img,(int((u-rr*0.3)*16),int((v-rr*0.3)*16)),int(rr*0.55*16),(235,30,45),-1,cv2.LINE_AA,4)
        else:
            for poly,k in data:
                col=shade(COL.get(name,(60,60,60)),k)
                pp=np.round(np.clip(poly,-4000,4000)*16).astype(np.int32)
                cv2.fillConvexPoly(img,pp,col,cv2.LINE_AA,4)
                cv2.polylines(img,[pp],True,shade(col,0.7),1,cv2.LINE_AA,4)
    return img

def table_texture_warp(bg,cam,ncam,W,H,z0,fill):
    """render the table plane of the novel view from the background image of the recorded camera"""
    ys,xs=np.mgrid[0:H,0:W]
    uv=np.c_[xs.ravel()+0.5,ys.ravel()+0.5].astype(float)
    o,d=ncam.rays(uv/ (W/ncam.W))
    k=(z0-o[2])/d[:,2]; P=o+k[:,None]*d
    good=(k>0)
    src=cam.project(P)
    mx=src[:,0].reshape(H,W).astype(np.float32); my=src[:,1].reshape(H,W).astype(np.float32)
    out=cv2.remap(bg,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=(-1,-1,-1))
    inside=(mx>=0)&(mx<cam.W-1)&(my>=0)&(my<cam.H-1)&good.reshape(H,W)
    base=np.zeros((H,W,3),np.uint8); base[:]=fill
    # floor beyond the recorded view: plain table colour with grid lines for depth cues
    gx=(np.abs(((P[:,0]+1)/0.1)%1-0.5)<0.02)|(np.abs(((P[:,1]+1)/0.1)%1-0.5)<0.02)
    dist=np.linalg.norm(P[:,:2]-np.array([0.3,0.27]),axis=1)
    wgt=np.clip(1-(dist-0.4)/0.5,0,1)*gx*good
    base=(base*(1-0.08*wgt.reshape(H,W,1))).astype(np.uint8)
    base[~good.reshape(H,W)]=(200,210,215)
    base[inside]=out[inside]
    return base

def render_all(IN,OUT,cam,AF,fidx,traj,robot):
    from sim import frames_list
    T=len(fidx)
    bg=background(IN,cam,frames_list(AF,0))
    # recorded view
    w=iio.get_writer(os.path.join(OUT,'camera.mp4'),fps=10,codec='libx264',quality=8,macro_block_size=1)
    S=2
    bg2=cv2.resize(bg,None,fx=S,fy=S,interpolation=cv2.INTER_CUBIC)
    for k in range(T):
        img=draw_scene(cam,S,bg2,traj[k],frames_list(AF,fidx[k]))
        w.append_data(cv2.resize(img,(224,224),interpolation=cv2.INTER_AREA))
    w.close()
    # novel view: from the far side of the table, lower and to the side
    z0=PAR['z0']
    tgt=np.array([0.32,0.27,z0+0.05])
    eye=np.array([0.95,-0.15,0.55])
    W=H=448
    ncam=scene.Camera.look_at(eye,tgt,np.array([0,0,1.]),f=330,cx=W/2,cy=H/2,W=W,H=H)
    fill=tuple(int(v) for v in np.median(bg.reshape(-1,3),0))
    tb=table_texture_warp(bg,cam,ncam,W,H,z0,fill)
    w=iio.get_writer(os.path.join(OUT,'novel.mp4'),fps=10,codec='libx264',quality=8,macro_block_size=1)
    for k in range(T):
        img=draw_scene(ncam,1,tb,traj[k],frames_list(AF,fidx[k]),full=True)
        w.append_data(img)
    w.close()
