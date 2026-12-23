"""camera.mp4 and novel.mp4 from the simulated states (drawing only, no influence on the simulation)"""
import numpy as np,cv2,imageio_ffmpeg
import scene as sc,sim
FRAME=np.array([(75,42.5),(147,41),(158.5,133),(62.5,135.5)])  # black frame corners, px
def poly(xy,d=4):
    x,y=xy[...,0]/112-1,xy[...,1]/112-1;return np.stack([x**i*y**j for i in range(d+1) for j in range(d+1-i)],-1)
def background(img,hide,cam):
    """first frame without beads and robot: smooth table colour where they were"""
    im=img.astype(float);g=np.stack(np.meshgrid(np.arange(224.),np.arange(224.)),-1);hsv=cv2.cvtColor(img,cv2.COLOR_RGB2HSV)
    teal=(hsv[...,0]>78)&(hsv[...,0]<112)&(hsv[...,1]>70)&(hsv[...,2]>70);ok=teal&~hide;ok=cv2.erode(ok.astype(np.uint8),np.ones((3,3)))>0
    A=poly(g);c=np.linalg.lstsq(A[ok],im[ok],rcond=None)[0];fit=A@c;res=(im-fit)*ok[...,None]
    num=np.zeros_like(im);den=np.zeros((224,224,1))
    for s,w in((3,1),(8,.05),(20,.002)): num+=w*cv2.GaussianBlur(res,(0,0),s);den+=w*cv2.GaussianBlur(ok.astype(float),(0,0),s)[...,None]
    fill=fit+num/np.maximum(den,1e-6);out=im.copy();lay=fill.copy()
    cv2.polylines(lay,[np.round(FRAME*8).astype(np.int32)],True,(35,62,82),1,cv2.LINE_AA,3)
    a=cv2.GaussianBlur(hide.astype(np.float32),(0,0),.8)[...,None];a=np.where(hide[...,None],1,a);return np.clip(out*(1-a)+lay*a,0,255),np.clip(fit,0,255),teal
def look(eye,at,f,size):
    z=np.array(at,float)-eye;z/=np.linalg.norm(z);x=np.cross(z,[0,0,1.]);x/=np.linalg.norm(x);y=np.cross(z,x);R=np.stack([x,y,z]);return sc.Cam(R,-R@np.array(eye,float),f,1.,0,0,np.array([(size-1)/2]*2),size)
def table(pt,bg,fit,cam):
    """textured table for the novel view"""
    xs=np.arange(-.14,.66,.0025);ys=np.arange(-.86,.27,.0025);X,Y=np.meshgrid(xs,ys,indexing='ij');V=np.c_[X.ravel(),Y.ravel(),np.zeros(X.size)]
    q=cam.proj(V)[:,:2];tex=bg.copy();tex[188:]=tex[186:187]*(.5)+.5*tex[186,62:178].mean(0)
    tex[:6]=tex[6:7]
    tex=np.clip(tex,np.percentile(fit[8:],1,(0,1)),255)
    m=np.stack([np.clip(q[:,0],1,222),np.clip(q[:,1],3,222)],-1).astype(np.float32);C=cv2.remap(tex.astype(np.float32),m[:,0].reshape(X.shape),m[:,1].reshape(X.shape),cv2.INTER_LINEAR).reshape(-1,3)
    n=X.shape[1];i=(np.arange(X.shape[0]-1)[:,None]*n+np.arange(n-1)).ravel();pt.mesh(V,np.r_[np.c_[i,i+1,i+n],np.c_[i+1,i+n+1,i+n]],C,3,False)
    c=cam.unproj(FRAME,0.)
    for a,b in zip(c,np.roll(c,-1,0)):
        d=(b-a)/np.linalg.norm(b-a);w=np.array([-d[1],d[0],0])*.0011;pt.mesh(np.array([a-w,a+w,b-w,b+w])+[0,0,.0006],np.array([[0,1,2],[1,3,2]]),(30,45,60),3,False)
    pt.mesh(*sc.box([-.14,-.86,-.03],[.66,.27,-.001],(70,95,105)),3)
    for y in(0,sc.BT['right'][1]): pt.mesh(*sc.box([-.10,y-.085,0],[.085,y+.085,.012],(45,46,52)),2)
def videos(IN,OUT,res):
    P,X,B,M,cam=res;img=cv2.cvtColor(cv2.imread(f'{IN}/first.png'),cv2.COLOR_BGR2RGB);T=len(X);mask=cv2.imread(f'{IN}/mask_beads.png',0)>127
    p0=sim.Painter(cam,2,False);p0.begin();sim.draw_robot(p0,M,0,B[0],P);p0.flush();rb=cv2.resize((p0.id==2).astype(np.float32),(224,224),interpolation=cv2.INTER_AREA)>.05
    hsv=cv2.cvtColor(img,cv2.COLOR_RGB2HSV);red=((hsv[...,0]<12)|(hsv[...,0]>135))&(hsv[...,1]>70)
    near=cv2.dilate(rb.astype(np.uint8),np.ones((15,15)))>0;near[130:]=0;light=(hsv[...,1]<95)&near      # brush pixels just outside the model
    hide=(cv2.dilate((mask|red).astype(np.uint8),np.ones((5,5)))>0)|(cv2.dilate((rb|light).astype(np.uint8),np.ones((5,5)))>0);hide[:4]&=rb[:4]
    keep=np.zeros_like(hide);keep[190:,:62]=1;keep[190:,178:]=1;hide&=~keep
    bg,fit,_=background(img,hide,cam);n=X.shape[1];rng=np.random.default_rng(1);col=(np.array([246,14,40])*rng.uniform(.80,1.06,(n,1))+rng.uniform(-6,8,(n,3))).clip(0,255).astype(np.float32);g=[0,0,P['ztab']]
    S1,S2=448,560;ss=2
    c1=sc.Cam(size=224);pt=sim.Painter(c1,4,True);b1=cv2.resize(bg.astype(np.float32),(896,896),interpolation=cv2.INTER_CUBIC)
    nov=look([.93,.30,.60],[.27,-.26,.06],480,S2);pn=sim.Painter(nov,ss,True);W=S2*ss;yy=np.linspace(0,1,W)[:,None,None];b2=np.broadcast_to(np.array([206,210,214])*(1-.25*yy),(W,W,3)).astype(np.float32)
    pn.begin(b2);table(pn,bg,fit,cam);pn.flush();sb,sz,sid=pn.rgb.copy(),pn.z.copy(),pn.id.copy()
    def shade(pnt,x,top):  # soft contact shadow of the beads on the table
        pnt.beads(x*[1,1,0]+[-.0012,.0012,.0004],P['r']*1.25,np.zeros((n,3),np.float32));s=cv2.GaussianBlur((pnt.id==1).astype(np.float32),(0,0),2.2)[...,None];return s*top
    vw=[]
    for name,S in(('camera',S1),('novel',S2)):
        w=imageio_ffmpeg.write_frames(f'{OUT}/{name}.mp4',(S,S),fps=10,codec='libx264',quality=None,macro_block_size=8,output_params=['-crf','17','-threads','1']);w.send(None);vw.append(w)
    for i in range(T):
        pt.begin(b1);s=shade(pt,X[i],.42);pt.begin(b1*(1-s));sim.draw_robot(pt,M,i,B[i],P);pt.flush();pt.beads(X[i]+g,P['r']*1.03,col)
        f=cv2.GaussianBlur(pt.rgb,(0,0),1.6);f=cv2.resize(f,(S1,S1),interpolation=cv2.INTER_AREA);vw[0].send(np.ascontiguousarray(f.clip(0,255).astype(np.uint8)))
        pn.z,pn.id,pn.rgb=sz.copy(),np.zeros_like(sid),sb.copy();s=shade(pn,X[i],.40);pn.z,pn.id,pn.rgb=sz.copy(),sid.copy(),(sb*(1-s)).astype(np.float32)
        sim.draw_robot(pn,M,i,B[i],P);pn.flush();pn.beads(X[i]+g,P['r'],col)
        f=cv2.resize(pn.rgb,(S2,S2),interpolation=cv2.INTER_AREA);vw[1].send(np.ascontiguousarray(f.clip(0,255).astype(np.uint8)))
    for w in vw: w.close()
