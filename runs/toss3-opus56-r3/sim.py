"""python sim.py IN OUT [--render]   see NOTES.md"""
import sys, os, json
import numpy as np, cv2
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from robot import HERE, PAR, recorded_camera, look_at
from perceive import fit, black_mask
from physics import simulate
from render import Frame, robot_faces, cube_faces, BCUBE, robot_model
cv2.setNumThreads(1)
def draw(F,o,i,tone=1.,skip_robot=False):
    F.add(cube_faces(o['red_R'][i],o['red_p'][i],PAR['side']),2,tone)
    if o['black_R'][i].any(): F.add(cube_faces(o['black_R'][i],o['black_p'][i],PAR['side_black'],BCUBE),3,tone)
    if not skip_robot:
        f,c=robot_faces(o['hinge'][i],o['jaw'][i]);F.add(f,1,tone);F.tube(c,.0016,(40,25,75))
    return F
def plate(im,o,cam,redmask):
    """the empty room: first frame without robot and cubes"""
    m=(draw(Frame(cam),o,0).id>0)|redmask
    hsv=cv2.cvtColor(im,cv2.COLOR_BGR2HSV);near=cv2.dilate(m.astype(np.uint8),np.ones((41,41),np.uint8))>0
    m|=near&((hsv[...,1]>120)|(im.max(2)<75));m=cv2.dilate(m.astype(np.uint8),np.ones((9,9),np.uint8))
    b=im.astype(np.float32).copy()
    n,lab,st,_=cv2.connectedComponentsWithStats(m)
    for k in range(1,n):                                     # row by row from both sides (rows of this room are almost constant)
        x0,y0,w,h=st[k,:4]
        for y in range(y0,y0+h):
            xs=np.nonzero(lab[y]==k)[0]
            if not len(xs):continue
            a,c=xs[0],xs[-1];L=im[y,max(0,a-8):a];R=im[y,c+1:c+9]
            ok=lambda q,M:len(q)>3 and not M.any()
            l=L.mean(0) if a>=40 and ok(L,m[y,max(0,a-8):a]) else None;r=R.mean(0) if ok(R,m[y,c+1:c+9]) else None
            if l is None and r is None: continue
            l=r if l is None else l;r=l if r is None else r;u=np.linspace(0,1,c-a+1)[:,None];b[y,a:c+1]=np.where(lab[y,a:c+1,None]==k,l*(1-u)+r*u,b[y,a:c+1])
    soft=cv2.GaussianBlur(b,(0,0),4);a=cv2.GaussianBlur(m.astype(np.float32),(0,0),2)[...,None];b=b*(1-a)+soft*a
    # the glossy table mirrors the red cube: take the colour (not the brightness) below it from the table beside it
    ys,xs=np.nonzero(redmask);x0,x1,y1=max(0,xs.min()-25),xs.max()+25,ys.max();lab=cv2.cvtColor((b/255).astype(np.float32),cv2.COLOR_BGR2Lab)
    w=np.zeros(b.shape[:2],np.float32);w[y1-45:,x0:x1]=1;w=cv2.GaussianBlur(w,(0,0),9)[...,None]
    ref=np.median(lab[:,x1+30:x1+130],1)[:,None];low=cv2.GaussianBlur(lab,(0,0),5);lab[...,1:]+=(w*(ref-low))[...,1:]
    return np.clip(cv2.cvtColor(lab,cv2.COLOR_Lab2BGR)*255,0,255)
def shadows(im,cam,o,i,grid):
    """soft shadow of cubes and gripper on the table, and the faint mirror image of the red cube"""
    H,W=im.shape[:2];X,ok=grid;dark=np.zeros((H,W),np.float32)
    def blob(p,s,k,spread):
        h=max(0,p[2]-s/2);q=np.array([p[0]+.25*h,p[1]+.35*h]);r=s*.62+spread*h;d2=((X[...,0]-q[0])**2+(X[...,1]-q[1])**2)/r**2
        return k*(s*.62/r)**1.2*np.exp(-d2**1.5*.9)
    dark+=blob(o['red_p'][i],PAR['side'],.36,.5)
    if o['black_R'][i].any(): dark+=blob(o['black_p'][i],PAR['side_black'],.40,.5)
    from robot import chain
    R,p=chain(o['hinge'][i])['grip']
    for z,s,k in((-.15,.03,.22),(-.10,.05,.25),(-.05,.05,.25)): dark+=blob(p+R@[0,0,z],s,k,.45)
    im=im*(1-np.clip(dark*ok,0,.6))[...,None]
    if o['red_p'][i][2]<.09:
        M=np.diag([1.,1,-1]);F=Frame(cam);p=o['red_p'][i]*[1,1,-1];f=[(x@M,c,n@M) for x,c,n in cube_faces(o['red_R'][i],o['red_p'][i],PAR['side'])];F.add(f,2)
        a=cv2.GaussianBlur((F.id==2).astype(np.float32),(0,0),4)*.20*np.exp(-max(0,o['red_p'][i][2]-.02)/.03)*ok;im=im*(1-a[...,None])+np.array([20,15,200.])*a[...,None]*.9
    return im
def table_grid(cam,W=640,H=480):
    v,u=np.mgrid[:H,:W].astype(float);d=cam.ray(np.stack([u,v],-1));t=-cam.pos[2]/np.where(d[...,2]<-1e-6,d[...,2],-1e-6);X=cam.pos+d*t[...,None];return X[...,:2],((d[...,2]<-1e-6)&(X[...,0]<1.6)).astype(np.float32)
def novel_room(bg,cam,nc):
    """re-project the plate on the table plane and on a wall behind it"""
    H,W=480,640;v,u=np.mgrid[:H,:W].astype(float);d=nc.ray(np.stack([u,v],-1))
    xw=cam.on_z(np.array([320.,300.]),0.)[0]                 # far edge of the table in the recorded view
    t1=-nc.pos[2]/np.where(d[...,2]<-1e-6,d[...,2],-1e-6);t2=(xw-nc.pos[0])/np.where(np.abs(d[...,0])>1e-6,d[...,0],1e-6);t2=np.where(t2>0,t2,1e9)
    tab=(d[...,2]<0)&(t1<t2);X=nc.pos+d*np.where(tab,t1,np.minimum(t2,20))[...,None]
    Y=cam.cam(X);front=Y[...,2]>.1;z=np.where(front,Y[...,2],.1);uv=np.stack([320+cam.f*Y[...,0]/z,240+cam.f*Y[...,1]/z],-1)
    P=cv2.remap(bg.astype(np.float32),np.clip(uv[...,0],0,639).astype(np.float32),np.clip(uv[...,1],0,479).astype(np.float32),cv2.INTER_LINEAR)
    far=np.maximum(np.maximum(-uv[...,0],uv[...,0]-639),np.maximum(-uv[...,1],uv[...,1]-479));a=np.clip(far/40,0,1)[...,None]
    base=np.where(tab[...,None],bg[350:470,200:460].mean((0,1)),bg[60:250,150:560].mean((0,1)));a=np.where(front[...,None],a,1)
    out=P*(1-a)+base*a;edge=cv2.GaussianBlur(tab.astype(np.float32),(0,0),1.2);return out.astype(np.float32),tab.astype(np.float32)
def video(path,frames):
    import imageio_ffmpeg
    w=imageio_ffmpeg.write_frames(path,(640,480),fps=30,codec='libx264',pix_fmt_in='bgr24',output_params=['-crf','17','-pix_fmt','yuv420p','-threads','1'],macro_block_size=8);w.send(None)
    for f in frames: w.send(np.ascontiguousarray(f).tobytes())
    w.close()
def main(IN,OUT,render):
    os.makedirs(OUT,exist_ok=True);im=cv2.imread(f'{IN}/first.png');rm=cv2.imread(f'{IN}/mask_cube.png',0)>127;r=np.load(f'{IN}/robot.npz');t=r['t'].astype(float)
    cam=recorded_camera();P=json.load(open(os.path.join(HERE,'physics.json')))
    red,_=fit(rm,cam);b=black_mask(im);black=None
    if b is not None:
        q,e=fit(b,cam,PAR['side_black'])
        if e<4: black=q
    # one run; states are also saved 6 and 12 ms before each frame, only for the motion blur of the video
    o=simulate(t,r['joints'],r['gripper'],red,black,P);n=len(t);M=np.zeros((n,480,640),bool)
    for i in range(n): M[i]=draw(Frame(cam),o,i).id==2
    np.savez_compressed(f'{OUT}/masks.npz',cube=M)
    if not render: return
    bg=plate(im,o,cam,rm)
    nc=look_at((-.42,-.80,.36),(.0,-.26,.05),640.);nb,ntab=novel_room(bg,cam,nc)
    def frames(c,room,grid):
        for i in range(n):
            ks=['','_a','_b'] if i and (np.abs(o['hinge'][i]-o['hinge'][i-1]).max()>.02 or np.abs(o['red_p'][i]-o['red_p'][i-1]).max()>.004 or abs(o['jaw'][i]-o['jaw'][i-1])>.03) else ['']
            acc=0
            for k in ks:
                s={a:o[a+k] for a in('hinge','jaw','red_R','red_p','black_R','black_p')}
                B=shadows(room,c,s,i,grid);F=draw(Frame(c,np.repeat(np.repeat(B,2,0),2,1),2),s,i);acc=acc+cv2.resize(F.im,(640,480),interpolation=cv2.INTER_AREA)
            f=acc/len(ks);yield np.clip(f+.5,0,255).astype(np.uint8)
    video(f'{OUT}/camera.mp4',frames(cam,bg,table_grid(cam)))
    G=table_grid(nc);video(f'{OUT}/novel.mp4',frames(nc,nb,(G[0],ntab)))
if __name__=='__main__':
    a=[x for x in sys.argv[1:] if not x.startswith('--')];main(a[0],a[1],'--render' in sys.argv)
