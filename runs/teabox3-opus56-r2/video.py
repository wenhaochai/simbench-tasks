"""camera.mp4 (recorded view) and novel.mp4 (other viewpoint). Textures and background are derived from first.png."""
import numpy as np,cv2,imageio_ffmpeg
from kin import *
from render import *
from render import Tex
def lookat(eye,at,f):
    z=np.array(at,float)-eye;z/=np.linalg.norm(z);x=np.cross(z,[0,0,1.]);x/=np.linalg.norm(x);y=np.cross(z,x)
    return np.array([x,y,z]),np.array(eye,float),f
def plate(img,p,P,pose,S0,q,g):
    """first frame without box and arm; the bolted base stays"""
    I=img.astype(np.float32).copy()
    R,c=cam(p);cm=Cam(R,c,p['f'],p['k1'])
    s=Painter(cm,np.zeros((H_,W_,3),np.float32),True);d=Tex(np.zeros((4,4,3),np.float32),1,1);teabox(s,p,P['D'],S0,dict(side=d,front=d,door=d))
    bm=cv2.dilate((s.id>0).astype(np.uint8),np.ones((9,9)))>0
    # arm mask: painted model plus dark/orange pixels in the arm's area
    s=Painter(cm,np.zeros((H_,W_,3),np.float32),True);robot(s,p,q,g);am=cv2.dilate((s.id>0).astype(np.uint8),np.ones((9,9)))>0
    hsv=cv2.cvtColor(img,cv2.COLOR_BGR2HSV);x0,x1,yt,yb=402,604,78,366
    dk=(img.max(2)<120)|((hsv[...,1]>120)&(hsv[...,2]>90));lab=np.zeros_like(dk);lab[yt:yb,x0:x1]=dk[yt:yb,x0:x1];am|=cv2.dilate(lab.astype(np.uint8),np.ones((17,17)))>0
    am[:yt-4]=False
    # table line in the arm area: straight between both sides
    g_=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY).astype(float)
    te=lambda x:int(np.argmax(np.convolve(-np.diff(g_[300:400,x]),np.ones(3),'same')))+301
    xl,xr=398,612;yl,yr=te(xl),te(xr)
    top=I[50:76,:,:].mean(0);W=I.copy()
    for x in range(395,612):
        y=yl+(yr-yl)*(x-xl)/(xr-xl);t=np.clip((x-xl)/(xr-xl),0,1)
        ref=(1-t)*I[:,xl-6:xl+1].mean(1)/np.maximum(I[50:76,xl-6:xl+1].mean((0,1)),1)+t*I[:,xr-3:xr+4].mean(1)/np.maximum(I[50:76,xr-3:xr+4].mean((0,1)),1)
        col=top[x]*ref;yy=int(y);W[:yy,x]=col[:yy]
        ys=np.arange(yy,480);a=I[np.minimum(ys-yy+yl,479),xl-3];b=I[np.minimum(ys-yy+yr,479),xr];W[yy:,x]=(1-t)*a+t*b
    m=am.copy();keep=np.zeros_like(m);keep[297:376,403:498]=True;keep[322:376,498:531]=True;m[362:]=False;m&=~keep
    mf=cv2.GaussianBlur(m.astype(np.float32),(0,0),1.5)[...,None];I=I*(1-mf)+W*mf
    # box area: continue wall and table to the left
    xr=np.clip([np.max(np.nonzero(r)[0])+6 if r.any() else 0 for r in bm],0,250)
    ye=te(230);F=I.copy()
    xs=int(xr.max());ref=np.median(I[:,xs+0:xs+8],1);ref=cv2.GaussianBlur(ref[:,None],(1,0) if False else (1,9),0)[:,0]
    # skip the shelf/plant rows for the wall colour
    good=np.r_[0:45,170:ye-6];wl=np.array([np.interp(np.arange(ye),good,ref[good,k]) for k in range(3)]).T
    for y in range(480):
        n=xr[y]
        if n<=0:continue
        F[y,:n]=wl[y] if y<ye else I[y,min(n+3,639)]
    b=cv2.GaussianBlur(F,(0,0),3);k=cv2.GaussianBlur((bm).astype(np.float32),(0,0),1.2)[...,None];k[~bm]=0;I=np.where(bm[...,None],b,I)
    return I
def textures(img,p,P,pose,S0,strapmask):
    R,x=S0['bR'],S0['bx'];ax,ay,az=R.T;W,H=p['W'],p['H'];w=lambda v:x+R@np.array(v,float)
    d=.02
    while d<P['D'] and proj(p,np.array([w([-d-.003,-W/2,0]),w([-d-.003,-W/2,H])]))[:,0].min()>2:d+=.002
    side=quadtex(img,p,None,w([-.004,-W/2,H-.004]),-ax,-az,d-.004,H-.010)
    front=quadtex(img,p,None,w([0,-W/2,H]),ay,-az,W,H,mask=strapmask)
    i=p['ins'];y0,y1=-W/2+p['mN'],W/2-p['mF'];door=quadtex(img,p,None,w([-i,y0,p['zDt']]),ay,-az,y1-y0,p['zDt']-p['zDb'],mask=strapmask)
    return dict(side=Tex(side,d-.004,H-.010),front=Tex(front,W,H),door=Tex(door,y1-y0,p['zDt']-p['zDb']))
class Out:
    def __init__(s,f):s.w=imageio_ffmpeg.write_frames(f,(W_,H_),fps=10,codec='libx264',quality=8,macro_block_size=1,ffmpeg_log_level='error',output_params=['-threads','1','-pix_fmt','yuv420p']);s.w.send(None)
    def add(s,im):s.w.send(np.clip(im,0,255).astype(np.uint8)[...,::-1].tobytes())
    def close(s):s.w.close()
def make(img,mask,p,P,pose,S,J,G,lag,OUT,qat,frames_=None,save=True):
    ss=2;R,c=cam(p);cm=Cam(R,c,p['f'],p['k1'],ss);q,g=qat(J,G,0,lag);S0=S[0]
    m1=Cam(R,c,p['f'],p['k1']);d=Tex(np.zeros((4,4,3),np.float32),1,1);t=Painter(m1,np.zeros((H_,W_,3),np.float32),True);teabox(t,p,P['D'],S0,dict(side=d,front=d,door=d))
    sm=cv2.dilate((t.id==7).astype(np.uint8),np.ones((7,7)));h=cv2.cvtColor(img,cv2.COLOR_BGR2HSV);near=cv2.dilate(sm,np.ones((13,13)))
    sm|=(near>0)&(h[...,1]<38)&(h[...,2]>150)
    tx=textures(img,p,P,pose,S0,sm);bg=plate(img,p,P,pose,S0,q,g);bgs=cv2.resize(bg,None,fx=ss,fy=ss,interpolation=cv2.INTER_CUBIC)
    # novel camera: from the robot's side of the scene and above
    Rn,cn,fn=lookat([-.20,.62,.26],[.16,.015,.005],640.);cn_=Cam(Rn,cn,fn,0.,ss)
    wall=np.median(bg[90:170,280:400],(0,1));tab=np.median(bg[400:470,300:520],(0,1))
    v=np.linspace(1.08,.86,H_*ss)[:,None,None];nb=np.broadcast_to(wall*v,(H_*ss,W_*ss,3)).astype(np.float32)
    zt=p['ztab'];a=np.linspace(0,2*np.pi,40);tb=np.c_[.12+.62*np.sign(np.cos(a))*abs(np.cos(a))**.5,.02+.42*np.sign(np.sin(a))*abs(np.sin(a))**.5,np.full(40,zt)]
    t0=Painter(cn_,nb);t0.poly(tb-[0,0,.02],tab*.6,id=11,bias=-.001);t0.poly(tb,tab*1.25+6,id=11);base(t0,p,q);nim,nz=t0.im,t0.z
    # soft contact shadow under the box is drawn per frame on the table
    outs=[Out(f'{OUT}/camera.mp4'),Out(f'{OUT}/novel.mp4')] if save else None;res=[]
    for i in (range(len(S)) if frames_ is None else frames_):
        q,g=qat(J,G,i,lag);r=[]
        s=Painter(cm,bgs);teabox(s,p,P['D'],S[i],tx);robot(s,p,q,g);r.append(cv2.resize(s.im,(W_,H_),interpolation=cv2.INTER_AREA))
        s=Painter(cn_,nim);s.z=nz.copy();B=S[i];h=lambda v:B['bx']*[1,1,0]+[0,0,zt+.0006]+(np.array(v)@B['bR'].T)*[1,1,0]
        for e,k in((.012,.8),(.004,.6)):s.poly([h(v) for v in ([e,-p['W']/2-e,0],[e,p['W']/2+e,0],[-P['D']-e,p['W']/2+e,0],[-P['D']-e,-p['W']/2-e,0])],(tab*1.25+6)*k,id=11,bias=(1-k)*.001)
        teabox(s,p,P['D'],B,tx);robot(s,p,q,g);r.append(cv2.resize(s.im,(W_,H_),interpolation=cv2.INTER_AREA))
        if save:
            for o,im in zip(outs,r):o.add(im)
        else:res.append(r)
    if save:[o.close() for o in outs]
    return res
