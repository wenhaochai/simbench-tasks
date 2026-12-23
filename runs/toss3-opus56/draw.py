"""camera.mp4 and novel.mp4 from the simulated states.  The only picture used is first.png of the run:
robot and cubes are removed from it (row-wise interpolation) and the rest is the texture of table and wall."""
import os, json, time, subprocess, numpy as np, cv2, imageio_ffmpeg
import geom as G
from sim import C8, CF, robot_items, cube_item
T0=time.time()
def tube(P,r=.0016,n=5):
    """thin tube along a 3-D polyline"""
    P=np.asarray(P,float);V=[];F=[]
    for i,p in enumerate(P):
        d=P[min(i+1,len(P)-1)]-P[max(i-1,0)];d/=np.linalg.norm(d);a=np.cross(d,[1,.1,.2]);a/=np.linalg.norm(a);b=np.cross(d,a)
        for k in range(n): t=2*np.pi*k/n;V.append(p+r*(a*np.cos(t)+b*np.sin(t)))
        if i: 
            for k in range(n): q=(i-1)*n;k2=(k+1)%n;F+=[(q+k,q+k2,q+n+k),(q+k2,q+n+k2,q+n+k)]
    V=np.array(V);F=np.array(F);N=np.cross(V[F[:,1]]-V[F[:,0]],V[F[:,2]]-V[F[:,0]]);c=V.reshape(len(P),n,3).mean(1)
    out=(N*(V[F].mean(1)-c[np.minimum(F.min(1)//n,len(P)-1)])).sum(1);F[out<0]=F[out<0][:,::-1];return V,F
def spline(K,m=16):
    from scipy.interpolate import CubicSpline
    K=np.array(K,float);return CubicSpline(np.arange(len(K)),K)(np.linspace(0,len(K)-1,m))
CABLE=[(4,(60,40,120),*tube(spline([(-.022,-.079,.006),(-.024,-.068,.016),(-.024,-.055,.032),(-.022,-.036,.045),(-.02,-.019,.036),(-.018,-.013,.018)])))]
CABLE+=[(4,(150,150,170),*tube(spline([(-.0215,-.0805,.007),(-.0235,-.0695,.016),(-.0235,-.057,.032),(-.0215,-.036,.0475),(-.0195,-.017,.037),(-.0175,-.011,.018)]),.0008))]
def plate(img,objs):
    """first frame without robot and cubes"""
    h,w=img.shape[:2];m=np.zeros((h,w),np.uint8)
    for o,g in objs: m|=cv2.dilate(o.astype(np.uint8),np.ones((g,g)))
    sat=(img.max(2).astype(int)-img.min(2)>60)|(img.max(2)<90);sat[:,230:]=0;sat[345:]&=(img[345:].max(2).astype(int)-img[345:].min(2)>60);m|=cv2.dilate(cv2.morphologyEx(sat.astype(np.uint8),cv2.MORPH_OPEN,np.ones((2,2)))*np.uint8(1),np.ones((11,11)))
    ys,xs=np.nonzero(m[:,:230]);
    # the soft shadow of the arm on the table at the left border
    m[318:388,:max(8,min(105,int(xs.min()) if len(xs) and xs.min()>0 else 105))]=1
    f=img.astype(np.float32).copy();X=np.arange(w);base=cv2.GaussianBlur(img,(0,0),2).astype(np.float32)
    for y in np.nonzero(m.any(1))[0]:
        g=m[y]==0;g[:6]=False
        for c in range(3): f[y,~g,c]=np.interp(X[~g],X[g],base[y,g,c])
    b=cv2.GaussianBlur(f,(0,0),3);a=cv2.GaussianBlur(m.astype(np.float32),(0,0),1.5)[...,None];a=np.where(m[...,None]>0,1,a);f=f*(1-a)+b*a
    # red reflection of the cube: keep brightness, take the colour of the neighbourhood
    lab=cv2.cvtColor((f/255).clip(0,1),cv2.COLOR_BGR2Lab);ref=np.zeros((h,w),bool);o=objs[1][0];ys,xs=np.nonzero(o);y0=ys.max();ref[y0-6:min(h,y0+75),max(0,xs.min()-14):xs.max()+14]=1
    for y in np.nonzero(ref.any(1))[0]:
        for c in (1,2): lab[y,ref[y],c]=np.interp(X[ref[y]],X[~ref[y]],lab[y,~ref[y],c])
    f=cv2.cvtColor(lab,cv2.COLOR_Lab2BGR)*255
    # printed rings of the table that were hidden (scene layout, table coordinates seen through the camera)
    for x,y,a in DOTS:
        if m[int(y),int(x)]:
            q=np.zeros((h*4,w*4),np.uint8);cv2.ellipse(q,(int(x*4+2),int(y*4+2)),(int(a*4),max(4,int(a*1.15))),-3,0,360,255,4,cv2.LINE_AA);q=cv2.resize(q,(w,h),interpolation=cv2.INTER_AREA)[...,None]/255.;f=f*(1-.5*q)
    return f+np.random.default_rng(0).normal(0,.6,f.shape)*(m[...,None]>0)
class View:
    def __init__(s,cam,bg,table): s.cam=cam;s.bg=bg.astype(np.float32);s.table=table
def novel_view(P,cam,pl):
    """second camera; table and wall planes textured from the plate through the real camera"""
    eye=np.array([-.50,-.80,.40]);tg=np.array([-.03,-.27,.07]);z=tg-eye;z/=np.linalg.norm(z);x=np.cross(z,[0,0,1]);x/=np.linalg.norm(x);M=np.stack([x,np.cross(z,x),z])
    nc=G.Cam(M,-M@eye,700.);z0=P['z0'];u,v=np.meshgrid(np.arange(640),np.arange(480));d=np.stack([(u-320)/700.,(v-240)/700.,np.ones_like(u)],-1)@M
    from sim import to_table
    A,B=to_table(cam,(20,311),z0),to_table(cam,(620,297),z0);t=(B-A)[:2];n=np.array([-t[1],t[0]]);n/=np.linalg.norm(n)
    tt=np.where(d[...,2]<-1e-6,(z0-eye[2])/np.minimum(d[...,2],-1e-6),1e9);dn=d[...,:2]@n;tw=((A[:2]-eye[:2])@n)/np.where(np.abs(dn)<1e-6,1e-6,dn);tw=np.where(tw>0,tw,1e9)
    k=np.minimum(np.minimum(tt,tw),50.);X=eye+d*k[...,None];p=cam.px(X);uv=p[...,:2].astype(np.float32);table=tt<tw
    ok=p[...,2]>.05;uv[...,0]=np.where(ok,uv[...,0],0).clip(4,635);uv[...,1]=np.where(ok,uv[...,1],470).clip(4,475)
    uv[...,1]=np.where(table,np.maximum(uv[...,1],322),np.minimum(uv[...,1],290))
    bg=cv2.remap(pl.astype(np.float32),uv[...,0],uv[...,1],cv2.INTER_LINEAR);out=(p[...,0]<4)|(p[...,0]>635)|(p[...,1]>475)|~ok
    sm=cv2.GaussianBlur(bg,(0,0),14);a=cv2.GaussianBlur(out.astype(np.float32),(0,0),5)[...,None];e=cv2.GaussianBlur(table.astype(np.float32),(0,0),14)
    st=cv2.GaussianBlur(bg*table[...,None],(0,0),14)/np.maximum(e,1e-3)[...,None];sw=cv2.GaussianBlur(bg*(~table)[...,None],(0,0),14)/np.maximum(1-e,1e-3)[...,None]
    sm=np.where(table[...,None],st,sw);return View(nc,bg*(1-a)+sm*a,table)
DOTS=json.load(open(os.path.dirname(os.path.abspath(__file__))+'/rings.json'))
SH=np.array([.10,.10])       # shadow offset per metre of height
def frame(P,vw,PT,st,ss):
    cam=vw.cam;it=[(c,V,F,1) for c,V,F,_ in robot_items(P,PT+[(b,c,V,F) for b,c,V,F in CABLE],st[0],st[1])]
    red=cube_item(st[2],st[3],P['s'],2,(12,8,200));cubes=[red]
    if st[4] is not None: cubes.append(cube_item(*st[4],P['sb'],3,(17,18,18)))
    z0=P['z0'];sh=np.zeros((cam.H,cam.W),np.float32);near=np.zeros_like(sh)
    for src,tgt,g in((it,sh,.75),(cubes,sh,1.),(cubes,near,1.)):
        tmp=np.zeros((cam.H,cam.W),np.uint8)
        for c,V,F,_ in src:
            h=V[:,2:]-z0
            if tgt is near and h.min()>.012: continue
            S=np.c_[V[:,:2]+h*SH,np.full(len(V),z0)];p=cam.px(S)
            if p[:,2].min()<.05: continue
            cv2.fillConvexPoly(tmp,cv2.convexHull(np.round(p[:,:2]).astype(np.int32).clip(-3000,3000)),1)
        np.maximum(tgt,tmp*g,out=tgt)
    dark=1-(.24*cv2.GaussianBlur(sh,(0,0),7)+.25*cv2.GaussianBlur(near,(0,0),2.2))*vw.table
    bg=vw.bg*dark[...,None]
    V=red[1].copy();V[:,2]=2*z0-V[:,2];p=cam.px(V)          # faint mirror image on the table
    if p[:,2].min()>.05:
        r=np.zeros((cam.H,cam.W),np.float32);cv2.fillConvexPoly(r,cv2.convexHull(np.round(p[:,:2]).astype(np.int32)),1);r=cv2.blur(cv2.GaussianBlur(r,(0,0),4),(5,25))*vw.table*max(0,1-(st[2][2]-z0)/.12)
        bg=bg*(1-.17*r[...,None])+np.array([40,50,190.])*.17*r[...,None]
    im,ids,_=G.raster(cam,it+cubes,ss);m=(ids>0).astype(np.float32)
    if ss>1: im=cv2.resize(im,(cam.W,cam.H),interpolation=cv2.INTER_AREA);m=cv2.resize(m,(cam.W,cam.H),interpolation=cv2.INTER_AREA)
    return im+bg*(1-m[...,None])
def writer(fn):
    return subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(),'-y','-loglevel','error','-f','rawvideo','-pix_fmt','bgr24','-s','640x480','-r','30','-i','-','-threads','1','-c:v','libx264','-preset','veryfast','-crf','17','-pix_fmt','yuv420p',fn],stdin=subprocess.PIPE)
def tone(f):  # recorded videos are darker than first.png
    return f*TONE[0]+TONE[1]
TONE=(1.005,-2.5)
def render(P,cam,PT,img,mk,run,SUB,O):
    from sim import find_black
    b=find_black(img,cam);_,ids,_=G.raster(cam,robot_items(P,PT,run[0][0],run[0][1]),shade=False)
    pl=plate(img,[(ids>0,21),(mk,11)]+([] if b is None else [(b,13)]))
    vs=[View(cam,pl,np.arange(480)[:,None]*np.ones((1,640))>308),novel_view(P,cam,pl)];ws=[writer(O+'/camera.mp4'),writer(O+'/novel.mp4')]
    n=len(run)//SUB;last=[None,None];lk=None
    key=lambda s:np.r_[s[0],s[1],s[2]*8,s[3].ravel()*.3]
    for k in range(n):
        el=time.time()-T0;ss=2 if el<330 else 1;c=k*SUB;S=[run[min(max(c+i,0),len(run)-1)] for i in (-2,-1,0,1,2)]
        mv=max(np.abs(key(S[0])-key(S[2])).max(),np.abs(key(S[4])-key(S[2])).max());same=lk is not None and np.abs(key(S[2])-lk).max()<2e-4
        for i,(vw,w) in enumerate(zip(vs,ws)):
            if not same or last[i] is None:
                use=S if (mv>.006 and el<330 and i==0) else [S[2]]
                f=sum(frame(P,vw,PT,s,ss) for s in use)/len(use);last[i]=tone(f).clip(0,255).astype(np.uint8)
            w.stdin.write(last[i].tobytes())
        if not same: lk=key(S[2])
    for w in ws: w.stdin.close();w.wait()
