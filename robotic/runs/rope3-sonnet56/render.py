"""Draws the simulated scene: camera.mp4 (recorded camera) and novel.mp4 (another viewpoint).
Small software renderer: textured table and back wall, shaded solids painted far to near.
The only image used is the first frame of the input."""
import os
import numpy as np,cv2,imageio_ffmpeg
import sim

WHITE=(214,218,222); DARK=(32,30,30); GREEN=(55,135,112); LIGHT=np.array([-.35,-.45,.82])
LIGHT=LIGHT/np.linalg.norm(LIGHT)

def shade(col,n): return tuple(float(c)*(0.55+0.5*max(0.,float(n@LIGHT))) for c in col)
def unit(v): return v/(np.linalg.norm(v)+1e-12)

class Scene:
    def __init__(self,cam): self.cam=cam; self.items=[]
    def prism(self,A,B,side,wa,ha,wb,hb,col,stripe=None,split=2):
        """tapered box from A to B; width along `side`, height perpendicular"""
        ax=B-A; u=unit(side-unit(ax)*(side@unit(ax))); v=np.cross(unit(ax),u)
        for i in range(split):
            s0,s1=i/split,(i+1)/split
            def ring(s):
                w=(wa+(wb-wa)*s)/2; h=(ha+(hb-ha)*s)/2; c=A+ax*s
                return np.array([c+u*w+v*h,c-u*w+v*h,c-u*w-v*h,c+u*w-v*h])
            p,q=ring(s0),ring(s1); centre=(p.sum(0)+q.sum(0))/8
            faces=[np.array([p[j],p[(j+1)%4],q[(j+1)%4],q[j]]) for j in range(4)]
            if i==0: faces.append(p)
            if i==split-1: faces.append(q)
            for f in faces:
                m=f.mean(0); n=unit(np.cross(f[1]-f[0],f[2]-f[1]))
                if n@(m-centre)<0: n=-n
                if n@(self.cam.pos-m)<=0: continue
                self.poly(f,shade(col,n))
                if stripe is not None and len(f)==4 and abs(n@v)>.8:  # green mark on the side faces
                    w=np.array([.32+.3*s0,.68-.3*s0,.68-.3*s1,.32+.3*s1])
                    g=np.array([f[0]*(1-w[0])+f[1]*w[0],f[0]*(1-w[1])+f[1]*w[1],f[3]*(1-w[2])+f[2]*w[2],f[3]*(1-w[3])+f[2]*w[3]])
                    self.poly(g+n*.0003,shade(stripe,n),bias=-.002)
    def poly(self,P,col,bias=0.):
        q,z=self.cam.project(P)
        if z.min()<.05: return
        self.items.append((z.mean()+bias,0,np.round(q.clip(-3000,3000)*8).astype(np.int32),col))
    def capsule(self,A,B,ra,rb,col):
        p,r=sim.spheres(A,B,ra,rb,.0007); q,z=self.cam.project(p)
        for k in range(len(r)):
            if z[k]>.05: self.items.append((z[k],1,(q[k],self.cam.f*r[k]/z[k]),col))
    def draw(self,img):
        for z,kind,g,col in sorted(self.items,key=lambda t:-t[0]):
            if kind==0: cv2.fillConvexPoly(img,g,col,cv2.LINE_AA,3)
            else:
                (x,y),r=g
                if not (-100<x<740 and -100<y<580): continue
                for k,(sc,off) in enumerate(((1.,0.),(.72,.14),(.34,.3))):
                    f=(.74,1.,1.14)[k]
                    cv2.circle(img,(int(round((x-off*r)*8)),int(round((y-off*r)*8))),int(round(r*sc*8)),
                               tuple(min(255,c*f) for c in col),-1,cv2.LINE_AA,3)
        return img

def add_arm(sc,K,caps,crad,i,upper=True):
    d,l,n,H=K['d'][i],K['l'][i],K['n'][i],K['H'][i]; lat=K['lat'][i]
    sh,el,wr=K['sh'][i],K['el'][i],K['wr'][i]
    if upper: sc.prism(sh,el,lat,.034,.030,.034,.030,WHITE,split=4)
    sc.prism(el,wr,lat,.032,.028,.028,.026,WHITE,split=4)
    for p in ((sh,el,wr) if upper else (wr,)): sc.prism(p-lat*.022,p+lat*.022,np.array([0,0,1.]),.027,.027,.027,.027,DARK,split=1)
    W=lambda x,y,z: H+d*x+l*y+n*z
    # wrist servo and jaw carrier
    sc.prism(wr,W(-.098,.006,-.006),l,.030,.028,.040,.034,WHITE,split=2)
    sc.prism(W(-.105,.0,-.006),W(-.070,.0,-.006),l,.050,.030,.050,.030,WHITE,split=2)
    sc.prism(W(-.102,.0,.012),W(-.078,.0,.012),l,.024,.012,.024,.012,DARK,split=1)
    for k in (0,1,2,3):
        a,b=caps[i,k]; tip=k in (0,2)
        sc.prism(a,b,l,1.7*crad[k,0],2.2*crad[k,0],1.7*crad[k,1],2.3*crad[k,1],WHITE,stripe=GREEN if tip else None,split=4 if tip else 2)

def add_base(sc,ztab,off):
    o=np.array([0,-.045,0])+off; x=np.array([1.,0,0]); y=np.array([0,1.,0])
    P=lambda a,b,c: o+x*a+y*b+np.array([0,0,c])
    sc.prism(P(0,0,ztab),P(0,0,ztab+.025),x,.11,.095,.11,.095,WHITE,split=1)
    sc.prism(P(0,0,ztab+.025),P(0,0,.062),x,.062,.05,.062,.05,WHITE,split=2)
    sc.prism(P(0,0,.062),P(0,0,.095),x,.048,.038,.048,.038,WHITE,split=1)
    sc.prism(P(.028,0,ztab+.03),P(.036,0,.04),y,.04,.004,.04,.004,DARK,split=1)

def add_rope(sc,X,vr,bead,col):
    for k in range(len(X)-1): sc.capsule(X[k],X[k+1],vr[k],vr[k+1],col)
    j=np.nonzero(bead)[0]
    if len(j):   # the black bead: a short thick piece around its particles
        c=X[j].mean(0); ax=unit(X[min(j[-1]+1,len(X)-1)]-X[max(j[0]-1,0)])
        sc.capsule(c-ax*.0045,c+ax*.0045,.0088,.0088,(34,32,34))

PAPER=np.array([[314,161],[72,275],[440,433],[547,209]],np.int32)   # fixed camera: paper in the image

def clean_background(res):
    """first frame with the gripper, forearm and rope painted out; also returns the painted mask"""
    img=res['img']; m=np.zeros((480,640),np.uint8)
    sc=Scene(res['cam']); add_arm(sc,res['K'],res['caps'],res['crad'],0,upper=False)
    for z,kind,g,col in sc.items: cv2.fillConvexPoly(m,g,255,8,3)
    m=cv2.dilate(m,np.ones((9,9),np.uint8))
    m|=cv2.dilate((res['mask']>0).astype(np.uint8)*255,np.ones((13,13),np.uint8))
    out=cv2.inpaint(img,m,5,cv2.INPAINT_TELEA)
    # paper is smooth: fill its holes with a colour plane fitted to the free paper
    pm=np.zeros((480,640),np.uint8); cv2.fillConvexPoly(pm,PAPER,255)
    free=np.argwhere((cv2.erode(pm,np.ones((7,7),np.uint8))>0)&(m==0)); hole=np.argwhere((pm>0)&(m>0))
    if len(free)>500 and len(hole):
        A=lambda p:np.c_[p[:,0],p[:,1],np.ones(len(p))]
        sol=np.linalg.lstsq(A(free[::7]),img[tuple(free[::7].T)].astype(float),rcond=None)[0]
        noise=np.random.default_rng(0).normal(0,2.,(len(hole),1))
        out[tuple(hole.T)]=np.clip(A(hole)@sol+noise,0,255).astype(np.uint8)
    return out,(m>0)&(pm==0)

def look_at(pos,tgt,f):
    fw=unit(tgt-pos); rt=unit(np.cross(fw,[0,0,1.])); R=np.array([rt,np.cross(fw,rt),fw])
    return sim.Cam(R,-R@pos,f)

def granite(res,ztab,size=1200):
    """1 mm/px granite texture: random feathered patches of the near part of the table, seen from above"""
    cam=res['cam']; c=cam.on_plane(np.array([[130.,445.]]),ztab)[0]
    g=np.arange(-.035,.035,.001); X,Y=np.meshgrid(c[0]+g,c[1]+g)
    uv,_=cam.project(np.stack([X,Y,np.full_like(X,ztab)],-1)); uv=uv.astype(np.float32)
    patch=cv2.remap(res['img'],uv[...,0],uv[...,1],cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT).astype(np.float32)
    n=len(g); w=np.outer(np.hanning(n),np.hanning(n))[...,None]+1e-3
    acc=np.zeros((size+n,size+n,3),np.float32); den=np.zeros((size+n,size+n,1),np.float32)
    rng=np.random.default_rng(1); mean=patch.mean((0,1))
    for y in range(0,size,n//3):
        for x in range(0,size,n//3):
            p=np.rot90(patch,rng.integers(4))
            acc[y:y+n,x:x+n]+=w*p; den[y:y+n,x:x+n]+=w
    out=acc/np.maximum(den,1e-6)
    return np.clip((out-mean)*1.5+mean,0,255).astype(np.uint8)[:size,:size]

def novel_background(res,bg,painted,cam2,ztab):
    cam=res['cam']
    # image area that is flat table (below the wall, right of the arm base)
    table=np.zeros((480,640),np.uint8)
    cv2.fillPoly(table,[np.array([[0,200],[140,180],[220,112],[325,90],[640,130],[640,480],[0,480]])],255)
    qs=np.array([[325.,90],[638,129]]); wall=cam.on_plane(qs,ztab)
    e=unit(wall[1]-wall[0]); nw=unit(np.cross([0,0,1.],e)); 
    if nw@(cam.pos-wall[0])<0: nw=-nw
    yy,xx=np.mgrid[0:480,0:640]; q=np.c_[xx.ravel(),yy.ravel()].astype(float)
    D=cam2.rays(q); o=cam2.pos
    out=np.zeros((480*640,3),np.uint8); out[:]=(196,198,200)
    def sample(P,valid):
        uv,z=cam.project(P); uv=uv.astype(np.float32)
        ok=valid&(z>.05)&(uv[:,0]>=0)&(uv[:,0]<639)&(uv[:,1]>=0)&(uv[:,1]<479)
        col=cv2.remap(bg,uv[:,0].reshape(480,640),uv[:,1].reshape(480,640),cv2.INTER_LINEAR).reshape(-1,3)
        return col,ok,uv
    # table plane
    tt=(ztab-o[2])/np.where(np.abs(D[:,2])<1e-6,-1e-6,D[:,2]); P=o+tt[:,None]*D
    front=(tt>0)&((P-wall[0])@nw>0)
    col,ok,uv=sample(P,front)
    table[painted]=0
    ok[ok]=table[uv[ok,1].astype(int),uv[ok,0].astype(int)]>0
    tex=granite(res,ztab)
    ij=np.floor((P[:,:2]+2)*1000).astype(np.int64)%1200
    out[front]=tex[ij[front,1],ij[front,0]]
    alpha=cv2.GaussianBlur(cv2.erode(ok.reshape(480,640).astype(np.float32),np.ones((9,9),np.uint8)),(31,31),9).reshape(-1,1)
    alpha=alpha*ok[:,None]
    out=(alpha*col+(1-alpha)*out).astype(np.uint8)
    # back wall: splash board, then painted wall above
    den=D@nw; tw=((wall[0]-o)@nw)/np.where(np.abs(den)<1e-9,1e-9,den); Q=o+tw[:,None]*D
    hit=(tw>0)&(~front|(tw<tt))&(Q[:,2]>=ztab)
    top=ztab+.095
    low=hit&(Q[:,2]<top)
    a=np.floor((Q-wall[0])@e*1000).astype(np.int64)%1200; b=np.floor((Q[:,2]-ztab)*1000).astype(np.int64)%1200
    out[low]=(tex[b[low],a[low]]*.92).astype(np.uint8)
    out[hit&~low]=(200,202,204)
    return out.reshape(480,640,3)

class Writer:
    def __init__(self,path):
        self.w=imageio_ffmpeg.write_frames(path,(640,480),fps=10,pix_fmt_in='bgr24',codec='libx264',
              output_params=['-threads','1','-crf','21'],macro_block_size=8); self.w.send(None)
    def add(self,f): self.w.send(np.ascontiguousarray(f))
    def close(self): self.w.close()

def render(res,OUT,P):
    X,vr,bead,K=res['X'],res['vr'],res['bead'],res['K']
    cam=res['cam']; ztab=sim.CAL['zp']+P['dzt']; off=np.array([P['dx'],P['dy'],0])
    bg,painted=clean_background(res)
    hsv=cv2.cvtColor(res['img'],cv2.COLOR_BGR2HSV)
    sel=(res['mask']>0)&(hsv[...,2]>110)
    col=tuple(float(v)*1.08 for v in np.percentile(res['img'][sel],70,axis=0)) if sel.sum()>50 else (135,205,215)
    centre=np.array([.03,-.28,ztab+.03])
    v=cam.pos-centre; az=np.arctan2(v[1],v[0])+np.radians(68); el=np.radians(40); dist=.56
    cam2=look_at(centre+dist*np.array([np.cos(el)*np.cos(az),np.cos(el)*np.sin(az),np.sin(el)]),centre,560.)
    bg2=novel_background(res,bg,painted,cam2,ztab)
    # where the gripper hid the arm base in the first frame, show the modelled base instead of a smear
    base=Scene(cam); add_base(base,ztab,off); drawn=base.draw(bg.copy())
    hid=painted.copy(); hid[210:]=False; hid[:,190:]=False
    bg=bg.copy(); bg[hid]=drawn[hid]
    # other bare-table pixels behind the gripper: granite laid on the table plane
    area=np.zeros((480,640),np.uint8)
    cv2.fillPoly(area,[np.array([[150,200],[150,175],[235,105],[325,90],[640,130],[640,480],[150,480]])],1)
    ys,xs=np.nonzero(painted&(area>0))
    if len(ys):
        P3=cam.on_plane(np.c_[xs,ys].astype(float),ztab)
        ij=np.floor((P3[:,:2]+2)*1000).astype(np.int64)%1200
        tex=cv2.GaussianBlur(granite(res,ztab),(0,0),.8)
        fill=bg.copy(); fill[ys,xs]=tex[ij[:,1],ij[:,0]]
        soft=cv2.GaussianBlur((painted&(area>0)).astype(np.float32),(7,7),2)[...,None]
        bg=(soft*fill+(1-soft)*bg).astype(np.uint8)
    w1=Writer(os.path.join(OUT,'camera.mp4')); w2=Writer(os.path.join(OUT,'novel.mp4'))
    for i in range(len(X)):
        for w,c,b,novel in ((w1,cam,bg,False),(w2,cam2,bg2,True)):
            sc=Scene(c)
            if novel: add_base(sc,ztab,off)
            add_arm(sc,K,res['caps'],res['crad'],i)
            add_rope(sc,X[i],vr,bead,col)
            w.add(sc.draw(b.copy()))
    w1.close(); w2.close()
