"""Pictures: camera.mp4 (recorded camera) and novel.mp4 (other viewpoint). Everything is made from IN/first.png at run time."""
import numpy as np,cv2,mujoco,imageio_ffmpeg
from scene import C,ZT,CAM,RM,proj,undist,ground,P,knots
import model as M
F=M.F
def clean_plate(img,hole,static,wall):
    """remove arm and rope from the first frame: fill the hole with the rendered static scene, matched in colour at the rim"""
    h=hole.astype(np.uint8);S=static.astype(np.float32);I=img.astype(np.float32);rim=cv2.dilate(h,np.ones((25,25)))>0
    d=np.zeros_like(I)
    for zone in (wall,~wall):   # low-frequency colour difference, each side of the wall edge on its own
        ok=(zone&~hole&rim).astype(np.float32);num=cv2.GaussianBlur((I-S)*ok[...,None],(0,0),25);den=cv2.GaussianBlur(ok,(0,0),25)[...,None]
        e=num/np.maximum(den,1e-5);e[den[...,0]<1e-5]=0;d[zone]=np.clip(e,-60,60)[zone]
    a=cv2.GaussianBlur(cv2.dilate(h,np.ones((3,3))).astype(np.float32),(0,0),1.5)[...,None]
    return np.clip(I*(1-a)+(S+d)*a,0,255).astype(np.uint8)
def png(a): return cv2.imencode('.png',a)[1].tobytes()
def looks(q,p):
    """extra visual geoms (no contact): wrapped strands on the knots, screws"""
    x={};n=p['N'];l=p['L']/n
    for c,r in knots(p):
        i=int(np.clip(c//l,0,n-1));r=r*p.get('kscale',1.);s='';u=c-i*l
        for tilt,ph in ((.55,0),(-.5,1.5)):
            a=np.linspace(0,2*np.pi,13);rr=r*.80
            pt=np.c_[u+rr*np.sin(tilt)*np.cos(a+ph)*1.2,rr*np.cos(a),rr*np.sin(a)]
            for k in range(12): s+=f'<geom class="vis" group="4" type="capsule" fromto="{F(pt[k])} {F(pt[k+1])}" size="{p["r"]*.85:.5g}" rgba=".80 .77 .57 1"/>'
        x[i]=x.get(i,'')+s
    return x
def fluff(q,p):
    n=p['N'];l=p['L']/n;rng=np.random.default_rng(0);o={}
    for i,u in ((0,.001),(n-1,l-.001)):
        s=''
        for k in range(40):
            d=rng.normal(size=3);d/=np.linalg.norm(d);d[0]=abs(d[0])*(-1 if i==0 else 1);a=np.array([u,0,0]);b=a+d*p['rt']*rng.uniform(.95,1.2)
            s+=f'<geom class="vis" group="4" type="capsule" fromto="{F(a)} {F(b)}" size=".0011" rgba=".84 .81 .62 1"/>'
        o[i]=s
    return o
class Film:
    W0,H0=960,744
    def __init__(s,first,mask,q,p,fr0):
        s.p=p;x=M.xml(q,p)
        for add in (looks(q,p),fluff(q,p)):
            for i,t in add.items(): x=x.replace(f'<geom name="g{i}" ',t+f'<geom name="g{i}" ')
        s.fp=C['f']*1.14;s.first=first
        # pass 1: bare model to find the arm in the first frame
        m=mujoco.MjModel.from_xml_string(x);s._open(m)
        ys,xs=np.mgrid[0:480,0:640];u=undist(np.stack([xs,ys],-1).astype(float));s.mx=(u[...,0]*s.fp+s.W0/2-.5).astype(np.float32);s.my=(u[...,1]*s.fp+s.H0/2-.5).astype(np.float32)
        sg=s.shot(fr0,CAM,RM,s.fp,(0,1,0,0,0,0),seg=True);arm=cv2.remap((sg>=0).astype(np.float32),s.mx,s.my,1)>.2
        hole=cv2.dilate(arm.astype(np.uint8),np.ones((17,17)))>0
        # the arm's cables stick out of the model: also take dark/reddish thin things just around it
        hole|=cv2.dilate((mask>0).astype(np.uint8),np.ones((27,27)))>0
        # the nut and rope ends can be missing in the mask
        r0=cv2.remap((s.shot(fr0,CAM,RM,s.fp,(1,0,0,0,1,0),seg=True)>=0).astype(np.float32),s.mx,s.my,1)>.2;hole|=cv2.dilate(r0.astype(np.uint8),np.ones((27,27)))>0
        # frayed ends that the mask misses: yellow pixels close to the rope
        hs=cv2.cvtColor(cv2.GaussianBlur(first,(0,0),1.5),cv2.COLOR_BGR2HSV);ye=((hs[...,0]>19)&(hs[...,0]<36)&(hs[...,1]>45)&(hs[...,2]>110)).astype(np.uint8)
        ye=cv2.morphologyEx(ye,cv2.MORPH_OPEN,np.ones((5,5)))&(cv2.dilate((mask>0).astype(np.uint8),np.ones((71,71))))
        hole|=cv2.dilate(ye,np.ones((21,21)))>0
        s.hole=hole
        s.r.close()
        # rough plate for the textures: rope and arm smoothed over, then the real plate from the rendered static scene
        s.plate=first;s._textures(x,arm)
        st=s.shot(fr0,CAM,RM,s.fp,(0,0,0,1,0,1),shadow=False);st=cv2.remap(st,s.mx,s.my,1)
        sg=s.shot(fr0,CAM,RM,s.fp,(0,0,0,1,0,1),seg=True);wl=np.isin(sg,[s.m.geom('wall').id,s.m.geom('wall2').id]);wl=cv2.remap(wl.astype(np.float32),s.mx,s.my,1)>.5
        s.plate=clean_plate(first,hole,st,wl)
        s.plate0=st
    def _open(s,m):
        s.m=m;s.d=mujoco.MjData(m);s.r=mujoco.Renderer(m,s.H0,s.W0);s.opt=mujoco.MjvOption()
    def _textures(s,x,arm):
        # table seen from above, from the clean plate
        px=.0008;X=np.arange(-.75,.75,px);Y=np.arange(.25,-1.0,-px);XX,YY=np.meshgrid(X,Y);uv,_=proj(np.stack([XX,YY,np.full_like(XX,ZT)],-1));uv=np.clip(uv,-1e4,1e4).astype(np.float32)
        paper=np.array([C['paper'][0],C['paper'][1]]);th=C['paper'][2];u=np.array([-np.cos(th),-np.sin(th)]);v=np.array([-np.sin(th),np.cos(th)]);w,h=C['paper_w'],C['paper_h']
        a=(XX-paper[0])*u[0]+(YY-paper[1])*u[1];b=(XX-paper[0])*v[0]+(YY-paper[1])*v[1]
        inp=(a>0)&(a<w)&(b>0)&(b<h)
        rec=cv2.remap(s.plate,uv[...,0],uv[...,1],1,borderMode=cv2.BORDER_REFLECT)
        # granite: mirror tiles of the sharp part in front of the camera
        def at(xa,xb,ya,yb): return rec[int((.25-yb)/px):int((.25-ya)/px),int((xa+.75)/px):int((xb+.75)/px)]
        # the hole left by rope/arm in the top view; on the paper copy along the ruled lines, elsewhere use synthetic stone
        hl=(cv2.remap(s.hole.astype(np.float32),uv[...,0],uv[...,1],1)>.05)
        for sh in (.02,-.02,.04,-.04,.06,-.06,.08,-.08,.1,-.1,.13,-.13):
            i,j=int(round(-sh*u[1]/px)),int(round(sh*u[0]/px));src=np.roll(rec,(-i,-j),(0,1));bad=np.roll(hl,(-i,-j),(0,1));ok2=np.roll(inp&(a>.004)&(a<w-.004),(-i,-j),(0,1));t=hl&inp&~bad&ok2
            t=t&(b>.001);rec[t]=src[t];hl=hl&~t
        regs=[(-.196,-.138,-.31,-.22),(-.145,-.045,-.44,-.378),(-.06,.04,-.44,-.378)]
        cut=lambda im,r:im[int((.25-r[3])/px):int((.25-r[2])/px),int((r[0]+.75)/px):int((r[1]+.75)/px)]
        S0=cut(rec,min(regs,key=lambda r:cut(hl,r).mean()));rng=np.random.default_rng(3);H,Wd=XX.shape;acc=np.zeros((H,Wd,3),np.float32);wt=np.full((H,Wd,1),1e-6,np.float32);B=64
        yy,xx_=np.mgrid[-1:1:B*1j,-1:1:B*1j];win=(np.clip(1.25-np.maximum(abs(yy),abs(xx_))*1.25,0,1)**2)[...,None].astype(np.float32)+1e-4
        S0=S0.astype(np.float32);S0+=S0.mean((0,1))-cv2.GaussianBlur(S0,(0,0),30)
        for y0 in range(0,H,42):
            for x0 in range(0,Wd,42):
                i,j=rng.integers(0,S0.shape[0]-B+1),rng.integers(0,S0.shape[1]-B+1);t=S0[i:i+B,j:j+B]
                if rng.integers(2):t=t[::-1]
                if rng.integers(2):t=t[:,::-1]
                hh,ww=min(B,H-y0),min(B,Wd-x0);acc[y0:y0+hh,x0:x0+ww]+=(t*win)[:hh,:ww];wt[y0:y0+hh,x0:x0+ww]+=win[:hh,:ww]
        g=acc/wt;mu=S0.mean((0,1));g=np.clip(mu+(g-mu)*1.25,0,255)
        near=inp|(cv2.dilate(inp.astype(np.uint8),np.ones((41,41)))>0)
        al=cv2.GaussianBlur(near.astype(np.float32),(0,0),6)[...,None];al[inp]=1;al[cv2.dilate(hl.astype(np.uint8),np.ones((5,5)))>0]=0
        tex=(g*(1-al)+rec*al).astype(np.uint8)
        ass=dict();ass['table.png']=png(tex);ass['gran.png']=png(g[:900,:900].astype(np.uint8))
        # back wall and stone upstand, placed where the first frame shows them
        quat=lambda e:f'{np.cos(e/2)} 0 0 {np.sin(e/2)}'
        def seg(q0,q1,ext0=0,ext1=0):
            p1,p2=ground(np.array([q0,q1],float),ZT);L=np.linalg.norm(p2-p1);d=(p2-p1)/L;n=np.array([-d[1],d[0],0]);n=n*np.sign(n@(p1-np.array([0,-.3,ZT])));p1=p1-d*ext0;p2=p2+d*ext1
            return (p1+p2)/2,np.linalg.norm(p2-p1)/2,np.arctan2(d[1],d[0]),n
        world='';o='contype="0" conaffinity="0"'
        c,L,e,n=seg((325,92),(636,130),0,.05);up=.071
        world+=f'<geom name="ups" type="box" pos="{F(c+n*.02+[0,0,up/2])}" quat="{quat(e)}" size="{L} .02 {up/2}" material="gran" group="3" {o}/><geom name="wall" type="box" pos="{F(c+n*.03+[0,0,.4])}" quat="{quat(e)}" size="{L} .01 .4" material="wall" group="3" {o}/>'
        c,L,e,n=seg((205,108),(325,92),.6,.0)
        world+=f'<geom name="wall2" type="box" pos="{F(c+n*.01+[0,0,.4])}" quat="{quat(e)}" size="{L} .01 .4" material="wall" group="3" {o}/>'
        world+=f'<geom type="box" pos="0 -.25 {ZT-.021}" size=".75 .625 .02" rgba=".5 .48 .45 1" group="3" contype="0" conaffinity="0"/>'
        b=lambda c,h,col,g=5:f'<geom class="vis" group="{g}" type="box" pos="{F(c)}" size="{F(h)}" rgba="{col}"/>'
        W=M.W;K=M.K;base=b((0,.0,.006),(.055,.055,.008),W)+b((0,-.015,.03),(.034,.045,.024),W)+b((0,-.043,.028),(.0235,.028,.0255),K)+b((0,-.050,.052),(.03,.033,.003),W)+b((0,.05,.012),(.05,.012,.014),'.1 .45 .3 1')
        x=x.replace('</asset>','<texture type="skybox" builtin="gradient" rgb1=".78 .77 .80" rgb2=".62 .61 .64" width="64" height="384"/><texture name="table" type="2d" file="table.png"/><texture name="gran" type="2d" file="gran.png"/><material name="wall" rgba=".74 .72 .76 1" emission=".45"/><material name="table" texture="table" specular="0" emission=".45"/><material name="gran" texture="gran" texuniform="false" texrepeat="4 1" specular="0" emission=".45"/></asset>')
        world+=f'<geom type="plane" size=".75 .625 .1" pos="0 -.375 {ZT+.0002}" material="table" group="3" contype="0" conaffinity="0"/>'
        x=x.replace('<geom name="table"',world+base+'<geom name="table"')
        s.x=x;m=mujoco.MjModel.from_xml_string(x,ass)
        m.geom_rgba[m.geom('table').id]=[.55,.55,.55,1];s._open(m)
        s.flat=s.shot(None,CAM,RM,s.fp,(0,0,1,0,0,0)).astype(np.float32).mean(-1)+1
    def shot(s,qpos,pos,R3,fpx,groups,seg=False,shadow=True):
        if qpos is not None:
            s.d.qpos[:]=qpos;mujoco.mj_kinematics(s.m,s.d);mujoco.mj_camlight(s.m,s.d)
        else: mujoco.mj_forward(s.m,s.d)
        s.opt.geomgroup[:]=groups;s.r.update_scene(s.d,camera=-1,scene_option=s.opt)
        for c in s.r.scene.camera:
            c.pos[:]=pos;c.forward[:]=R3[2];c.up[:]=-R3[1];n=c.frustum_near;c.frustum_center=0;c.frustum_top=n*s.H0/2/fpx;c.frustum_bottom=-c.frustum_top;c.frustum_width=n*s.W0/2/fpx
        s.r.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW]=shadow
        if seg:
            s.r.enable_segmentation_rendering();y=s.r.render()[...,0].copy();s.r.disable_segmentation_rendering();return y
        return s.r.render()[...,::-1].copy()
    def camera(s,qpos):
        full=s.shot(qpos,CAM,RM,s.fp,(1,1,1,0,1,0)).astype(np.float32)
        sg=s.shot(qpos,CAM,RM,s.fp,(1,1,0,0,1,0),seg=True)>=0
        rm=lambda a:cv2.remap(a,s.mx,s.my,1)
        k=cv2.GaussianBlur(sg.astype(np.float32),(0,0),.9)
        obj=cv2.GaussianBlur(full*sg[...,None],(0,0),.9)/np.maximum(k,1e-3)[...,None]
        sh=np.where(sg|(s.flat<20),1.,np.clip(full.mean(-1)/s.flat,0,1)).astype(np.float32);sh=cv2.GaussianBlur(sh,(0,0),4)
        a=rm(k)[...,None];o=rm(obj)*s.gain;b=s.plate*(1-.5*(1-rm(sh)))[...,None]
        return np.clip(b*(1-a)+o*a,0,255).astype(np.uint8)
    gain=np.array([1.09,1.06,1.08],np.float32)
    def novel(s,qpos,eye=(.33,-.60,.30),at=(.03,-.225,.03),f=620):
        eye,at=np.array(eye),np.array(at);z=at-eye;z/=np.linalg.norm(z);r=np.cross(z,[0,0,1]);r/=np.linalg.norm(r)
        y=s.shot(qpos,eye,np.array([r,np.cross(z,r),z]),f*s.H0/480/1.0,(1,1,0,1,1,1))
        c=int(round(s.H0*4/3));x0=(s.W0-c)//2
        return cv2.resize(y[:,max(x0,0):max(x0,0)+c],(640,480),interpolation=cv2.INTER_AREA)
def write(path,frames,fps):
    w=imageio_ffmpeg.write_frames(path,(640,480),fps=fps,codec='libx264',pix_fmt_in='bgr24',macro_block_size=8,output_params=['-crf','18','-pix_fmt','yuv420p','-threads','1']);w.send(None)
    for f in frames:w.send(np.ascontiguousarray(f))
    w.close()
