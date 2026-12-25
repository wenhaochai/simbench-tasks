"""Pictures of the simulated scene: a small ray caster for convex bodies and flat surfaces (no OpenGL needed).
Colours of the static scene and of the door front are looked up in first.png; what the first frame does not show
(oven interior, inner side of the door, robot) has constant colours."""
import numpy as np,cv2,mujoco,subprocess,time
from scipy.spatial import ConvexHull
import core,robot_parts as rp
f32=np.float32
LIGHTS=[((-1.65,2.05,2.6),.165),((-1.8,-2.,2.2),.065),((.3,3.35,2.5),.12)]          # lamp positions (S frame) and share of the light they give on the table
#         albedo (BGR), diffuse gain, specular, gloss
MAT=dict(black=((13,14,13),.9,13,9),pad=((13,14,14),.9,12,8),silver=((124,122,117),1.,34,14),silver2=((140,138,133),1.,34,14),dark=((95,92,88),1.,30,20),
 brown=((15,18,38),1.,42,30),gold=((44,72,90),1.,38,10),led_l=((190,235,30),0,0,1),led_r=((255,190,40),0,0,1),screw=((78,76,74),1.,30,20),rubber=((20,20,20),.8,20,10),
 door=((128,134,134),1.,8,8),button=((112,122,132),1.,8,8),hook=((17,16,16),.9,20,10),skin=((150,148,146),1.,20,10))
def norm(v): return v/np.sqrt(np.einsum('...i,...i->...',v,v))[...,None]
class View:
    def __init__(s,R,C,F,cx,cy,W=640,H=480,ss=2):
        s.R,s.C,s.F,s.cx,s.cy,s.W,s.H,s.ss=np.asarray(R),np.asarray(C),F,cx,cy,W,H,ss;s.w,s.h=W*ss,H*ss
    def px(s,X,sh=(0,0)):
        q=(X-s.C)@s.R.T;return q[...,:2]/q[...,2:]*s.F+[s.cx+sh[0],s.cy+sh[1]]
    def rays(s,ys,xs,sh=(0,0)):
        a=((xs+.5)/s.ss-.5-s.cx-sh[0])/s.F;b=((ys+.5)/s.ss-.5-s.cy-sh[1])/s.F
        return (a[:,None]*s.R[0].astype(f32)+b[:,None]*s.R[1].astype(f32)+s.R[2].astype(f32)).astype(f32)
    def region(s,X,sh=(0,0)):
        """pixels covered by the hull of X"""
        z=(X-s.C)@s.R[2]
        if z.max()<.04: return None
        if z.min()<.03:
            i=np.where(z>.03)[0];o=np.where(z<=.03)[0];a,b=np.repeat(i,len(o)),np.tile(o,len(i));t=((z[a]-.03)/(z[a]-z[b]))[:,None];X=np.r_[X[i],X[a]+t*(X[b]-X[a])]
        q=(np.clip(s.px(X,sh),-3000,4000)+.5)*s.ss-.5;q=cv2.convexHull(q.astype(f32))[:,0]
        x0,y0=np.maximum(np.floor(q.min(0)).astype(int)-1,0);x1,y1=np.ceil(q.max(0)).astype(int)+2;x1,y1=min(x1,s.w),min(y1,s.h)
        if x1<=x0 or y1<=y0: return None
        im=np.zeros((y1-y0,x1-x0),np.uint8);cv2.fillConvexPoly(im,np.round((q-[x0,y0])*16).astype(np.int32),1,cv2.LINE_8,4);y,x=np.nonzero(im);return (y+y0,x+x0) if len(y) else None
class Body:
    """convex body: vertices, faces, material; smooth = width (m) over which neighbouring faces blend (round look)"""
    def __init__(s,X,mat,smooth=.0012,tex=None):
        h=ConvexHull(X);e=np.unique(h.equations.round(6),axis=0);s.V=X[h.vertices];s.n,s.d=e[:,:3].astype(f32),e[:,3].astype(f32);s.mat,s.smooth,s.tex=mat,smooth,tex
class Canvas:
    """one picture being drawn: depth and colour. cache: drawings of bodies that have not moved since the frame before"""
    def __init__(s,view,cache=None): s.v=view;s.z=np.full((view.h,view.w),np.inf,f32);s.c=np.zeros((view.h,view.w,3),f32);s.cache=cache
    def body(s,b,A,t,sh=(0,0),extra=0.):
        cut=True
        if s.cache is not None:
            pose=np.r_[(A*.1).ravel(),t,np.asarray(sh)*.0015,extra];old=s.cache.get(id(b))     # tolerance: about .1 px
            if old is not None and np.abs(old[0]-pose).max()<1.2e-4:
                if len(old)<2: s.cache[id(b)]=old=(old[0],s.draw(b,A,t,sh,False))
                if old[1] is None: return
                ys,xs,z,c=old[1];ok=z<s.z[ys,xs];ys,xs=ys[ok],xs[ok];s.z[ys,xs]=z[ok];s.c[ys,xs]=c[ok];return
            s.cache[id(b)]=(pose,)
        r=s.draw(b,A,t,sh,True)
        if r is not None: ys,xs,z,c=r;s.z[ys,xs]=z;s.c[ys,xs]=c
    def draw(s,b,A,t,sh,cut):
        v=s.v;r=v.region(b.V@A.T+t,sh)
        if r is None: return
        ys,xs=r;dirs=v.rays(ys,xs,sh);o=((v.C-t)@A).astype(f32);D=dirs@A.astype(f32);bb=b.n@o+b.d;fr=bb>1e-6
        if not fr.any(): return
        n,bb=b.n[fr],bb[fr];u=D@(-n/bb[:,None]).T;m=u.min(1);ok=(m>1e-3)&(m<50)          # 1/u: distance at which the ray passes a face; the last of the faces towards the camera is the entry
        z=1/np.where(ok,m,1)
        if cut: ok&=z<s.z[ys,xs]
        if not ok.any(): return
        ys,xs,z,u,D=ys[ok],xs[ok],z[ok],u[ok],D[ok];x=o+z[:,None]*D;q=(1-u*z[:,None])*(bb/b.smooth);w=1/(1+q*q);N=norm((w*w)@n)@A.T.astype(f32)
        return ys,xs,z,(b.tex(x,N) if b.tex else shade(b.mat,N,-norm(dirs[ok])))
KEY=norm(np.array([[-.55,.45,1.],[-.45,-.6,.9],[.3,.35,1.]])).astype(f32);KW=(.34,.16,.16)
def shade(mat,N,V):
    al,g,sp,gl=MAT[mat];al=np.array(al,f32)
    if g==0: return np.broadcast_to(al,N.shape)
    L=.42+.14*N[:,2]+sum(w*np.maximum(N@k,0) for k,w in zip(KEY,KW));S=sum(w*np.maximum(np.einsum('ij,ij->i',N,norm(V+k)),0)**gl for k,w in zip(KEY[:2],(1.,.5)))
    return al*(L*g)[:,None]+(sp*S)[:,None]*np.array([1.05,1.,.95],f32)
# ---- textures
def pushpull(im,w):
    """fill where w=0 from ever coarser averages"""
    P=[(im*w[...,None],w)]
    while min(P[-1][1].shape)>2: a,b=P[-1];h=(max(b.shape[1]//2,1),max(b.shape[0]//2,1));P.append((cv2.resize(a,h,interpolation=cv2.INTER_AREA),cv2.resize(b,h,interpolation=cv2.INTER_AREA)))
    a,b=P[-1];cur=a.sum((0,1))/max(b.sum(),1e-6)*np.ones_like(a)
    for a,b in P[-2::-1]:
        up=cv2.GaussianBlur(cv2.resize(cur,(b.shape[1],b.shape[0]),interpolation=cv2.INTER_LINEAR),(0,0),1.2);k=np.clip(b*1.,0,1)[...,None];cur=a+(1-k)*up
    return cur
class Plane:
    """textured rectangle o + a*u + b*v (metres), texture resolution res"""
    def __init__(s,o,u,v,la,lb,res): s.o,s.u,s.v,s.la,s.lb,s.res=np.array(o,float),np.array(u,float),np.array(v,float),la,lb,res;s.n=np.cross(s.u,s.v);s.shape=(int((lb[1]-lb[0])/res),int((la[1]-la[0])/res));s.tex=None
    def grid(s): a,b=np.meshgrid(s.la[0]+(np.arange(s.shape[1])+.5)*s.res,s.lb[0]+(np.arange(s.shape[0])+.5)*s.res);return s.o+a[...,None]*s.u+b[...,None]*s.v
    def uv(s,X): d=X-s.o;return ((d@s.u-s.la[0])/s.res-.5).astype(f32),((d@s.v-s.lb[0])/s.res-.5).astype(f32)
    def hit(s,C,dirs):
        with np.errstate(divide='ignore',invalid='ignore'): z=((s.o-C)@s.n)/(dirs@s.n)
        X=C+z[:,None]*dirs;d=X-s.o;a,b=d@s.u,d@s.v;return np.where((z>.02)&(a>=s.la[0])&(a<=s.la[1])&(b>=s.lb[0])&(b<=s.lb[1]),z,np.inf)
def sample(img,x,y,inter=cv2.INTER_LINEAR,border=cv2.BORDER_REPLICATE): return cv2.remap(img,np.asarray(x,f32).reshape(-1,1) if np.ndim(x)==1 else x,np.asarray(y,f32).reshape(-1,1) if np.ndim(y)==1 else y,inter,borderMode=border)
def look(img,x,y,**k):
    """sample at a long list of points (cv2.remap wants less than 32767 rows)"""
    n=len(x);w=1024;p=(-n)%w;q=sample(img,np.r_[x,np.zeros(p,x.dtype)].astype(f32).reshape(-1,w),np.r_[y,np.zeros(p,y.dtype)].astype(f32).reshape(-1,w),**k);return q.reshape(-1,*img.shape[2:])[:n]
SR=.006;SX,SY=(-.1,1.5),(-1.1,1.1);SN=(int((SY[1]-SY[0])/SR),int((SX[1]-SX[0])/SR))
def shadows(hulls):
    """share of the lamp light that reaches each table cell"""
    out=np.ones(SN,f32)
    for (P,a) in LIGHTS:
        acc=np.zeros(SN,f32);P=np.array(P)
        for off in ((.22,.08),(-.14,.2),(-.08,-.24)):
            im=np.zeros(SN,np.uint8);p=P+[*off,0]
            for X in hulls:
                q=X[:,:2]+X[:,2:]*(X[:,:2]-p[:2])/np.maximum(p[2]-X[:,2:],.1);q=np.stack([(q[:,0]-SX[0])/SR-.5,(q[:,1]-SY[0])/SR-.5],1)
                q=cv2.convexHull(np.clip(q,-2000,2000).astype(f32))[:,0];cv2.fillConvexPoly(im,np.round(q*8).astype(np.int32),1,cv2.LINE_8,3)
            acc+=im
        out-=a*cv2.GaussianBlur(acc/3,(0,0),2.2)
    # contact darkening right under low parts
    im=np.zeros(SN,np.uint8)
    for X in hulls:
        if X[:,2].min()<.05: q=np.stack([(X[:,0]-SX[0])/SR-.5,(X[:,1]-SY[0])/SR-.5],1);cv2.fillConvexPoly(im,np.round(cv2.convexHull(np.clip(q,-2000,2000).astype(f32))[:,0]*8).astype(np.int32),1,cv2.LINE_8,3)
    return out*(1-.16*cv2.GaussianBlur(im.astype(f32),(0,0),3.))
# ---- robot: the bodies of the simulation plus small details that touch nothing
def details(s):
    c=lambda a,b,r,m:(np.array(rp.cap(a,b,r)),m)
    L=[(rp.cyl([-25.5,-8,-33],[-27.2,-8.5,-33],7.),'led_r' if s==0 else 'led_l'),(rp.cyl([-25.5,-8,-33],[-27.7,-8.6,-33],4.2),'silver'),(rp.cyl([0,2.5,-41],[0,2.5,-39.5],27.9),'dark'),(rp.cyl([0,2.5,-75],[0,2.5,-73],28.2),'dark')]
    L+=[(rp.cyl([-20,-9,25],[-46,-9,25],3.6),'silver'),(rp.cyl([-36,-9,25],[-41,-9,25],5.),'silver'),(rp.cyl([-43,-9,25],[-47,-9,25],5.2),'silver'),c([-30,-9,22],[-36,-11,-2],1.5,'rubber'),c([-36,-11,-2],[-36,-10,-30],1.5,'rubber'),c([-36,-10,-30],[-37,-5,-62],1.6,'rubber'),c([-30,-3,-68],[-40,-3,-76],5,'silver')] if s==0 else [c([-29,-6,-2],[-40,-6,-8],1.8,'rubber'),c([-40,-6,-8],[-45,-3,-28],1.8,'rubber'),c([-45,-2,-28],[-43,-3,-62],4.2,'rubber'),c([-43,-3,-62],[-41,-4,-72],5,'silver')]
    for x in (-10,10):
        for q in (1,12): L.append((rp.slope((x-2,x+2),(q-2,q+2),(-2.6,-1.6)),'screw'))
    L+=[(rp.slope((-13.5,13.5),(-6,18),(-2,1)),'silver2'),(rp.slope((-6,6),(-6,-1),(-2.8,-1)),'dark'),(rp.slope((-7,7),(74,108),(-2.2,1)),'silver2'),(rp.slope((-2,2),(79,83),(-3,-2)),'screw'),(rp.slope((-2,2),(99,103),(-3,-2)),'screw')]
    L+=[(rp.slope((x-2.3,x+2.3),(70,75),(-1.5,1)),'screw') for x in (-14,14)]
    for a in np.arange(3)*2*np.pi/3+.4: p=np.array([22*np.cos(a),0,-122+22*np.sin(a)]);L.append((rp.cyl(p+[0,39.5,0],p+[0,40.6,0],2.2),'dark'))
    return L
def finger_look(n,sd):
    """finer look of the finger bars (the simulated bodies are their hulls); frame of the piece"""
    L=rp.L1
    if n=='bar1': return [(rp.box((-2.7,2.7),(-6.5,6.5),(2,L-2),.8),'black'),(rp.cyl([0,-9.5,0],[0,9.5,0],4.6),'pad'),(rp.cyl([0,-9.5,L],[0,9.5,L],4.4),'pad'),(rp.cyl([0,-10.3,L],[0,-9.4,L],2),'screw')]
    if n=='bar2': return [(rp.box((-2.,2.4),(-6,6),(2,L-2),.8),'black'),(rp.cyl([0,-9,0],[0,9,0],3.6),'pad'),(rp.cyl([0,-9,L],[0,9,L],3.4),'pad'),(rp.cyl([0,-9.8,L],[0,-8.9,L],1.6),'screw')]
    return [(np.r_[rp.box((-4.5,4.5),(-7,7),(-3,2)),rp.box((-4,4),(-9,8),(14,16))],'black'),(np.r_[rp.box((-6.5,6.5),(-11,9),(13,17)),rp.box((-3.5,3.5),(-14,6),(28,30.5))],'pad')]
class Scene:
    def __init__(s,m,qpos,v,img,door_mask,sway,rob):
        s.m,s.Q,s.img,s.sway=m,qpos,img.astype(f32),sway;s.d=mujoco.MjData(m);s.n=len(qpos);s.R0,s.t0=core.oven_pose(v);s.swq=[m.joint(f'{a}_sway{i}').qposadr[0] for a in core.SIDE for i in (0,1)]
        s.cam=View(core.CAMR,core.CAMC,core.F,core.CX,core.CY);s.parts=[]
        for g in range(m.ngeom):
            n=m.geom(g).name
            if m.geom_type[g]!=mujoco.mjtGeom.mjGEOM_MESH or m.geom_group[g]==4 or not n.startswith(core.SIDE): continue
            f=n.split('_')
            if f[-1] in('bar1','bar2','tip') and len(f)==3:
                k=core.SIDE.index(f[0]);sd=1 if f[1][1]=='p' else -1;H0=core.hand0(k);o=rp.pivot(sd)+dict(bar1=np.zeros(3),bar2=np.array([sd*6.,0,-3]),tip=np.array([0,0,rp.L1]))[f[2]];b=m.geom_bodyid[g]
                for X,mt in finger_look(f[2],sd): s.parts.append(('b',b,Body(((X+o)*rp.mm*core.MIR[k])@H0[:3,:3].T+H0[:3,3],mt,.0008)))
                continue
            i=m.geom_dataid[g];X=m.mesh_vert[m.mesh_vertadr[i]:m.mesh_vertadr[i]+m.mesh_vertnum[i]].astype(float);mt=m.material(m.geom_matid[g]).name
            s.parts.append(('g',g,Body(X,mt,.0012 if mt in('silver','silver2') and ('wristcam' in n or 'bracket' in n) else .0025)))
        for k in (0,1):
            b=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,f'{core.SIDE[k]}6');H0=core.hand0(k)
            for X,mt in details(k): s.parts.append(('b',b,Body((X*rp.mm*core.MIR[k])@H0[:3,:3].T+H0[:3,3],mt,.001)))
        h=np.array([core.HX,core.HY,0]);s.hinge=h;s.doorb=Body(core.DOOR,'door',.0012,s.door_tex);s.th=0.;s.lamp=0.;s.caches={}
        o=core.OVEN_BTN if hasattr(core,'OVEN_BTN') else None
        bx,bz=core.BTN;P=np.array([[x,y,z] for x in (bx-.027,bx+.027) for y in (0,.012) for z in (bz-.012,bz+.012)]);s.btn=Body(np.r_[P],'button',.002,s.btn_tex);s.by0=core.PAR['btn_y0']
        wd=core.WD-.012;th=core.TH;hk=lambda z:[Body(rp.box((wd-.004,wd+.004),(th-.002,th+.033),(z+.001,z+.007),.001),'hook',.0008),Body(rp.box((wd-.004,wd+.004),(th+.026,th+.033),(z-.010,z+.007),.001),'hook',.0008)];s.hooks=hk(.182)+hk(.101)
        s.adr={k:m.joint(k).qposadr[0] for k in ('door','button','catch','oven')};s.planes();s.first(door_mask)
    # -- state of one frame
    def pose(s,i,view_sway=True):
        q=s.Q[i].copy()
        if view_sway: q[s.swq]=0
        s.d.qpos[:]=q;mujoco.mj_kinematics(s.m,s.d);d=s.d;s.R,s.t=d.body('oven').xmat.reshape(3,3).copy(),d.body('oven').xpos.copy();s.th=q[s.adr['door']];s.by=q[s.adr['button']]+s.by0;s.lamp=1. if (s.th>np.radians(.6) or q[s.adr['catch']]<-.0025) else 0.
        s.rob=[(b,d.geom_xmat[g].reshape(3,3).copy(),d.geom_xpos[g].copy()) if k=='g' else (b,d.xmat[g].reshape(3,3).copy(),d.xpos[g].copy()) for k,g,b in s.parts]
        s.Ad=s.R@core.rotz(-s.th);s.td=s.R@s.hinge+s.t-s.Ad@s.hinge
    def photo(s,X): q=s.cam.px(X);return look(s.img,q[:,0],q[:,1],inter=cv2.INTER_CUBIC)
    WTH=np.radians([0,15,31,38,44,50,58,66]);WC=np.array([(0,0,0),(8,12,7),(19,24,17),(27,31,25),(42,43,36),(52,48,45),(75,71,70),(92,86,86)],f32)   # what the pane reflects when the door turns
    def door_tex(s,x,N):
        """front: first.png; the rest plain; the pane also reflects the room and lets the oven light through"""
        n=(N@s.Ad).astype(f32);deg=np.degrees(s.th);k=np.clip(deg/25,0,1);w=np.clip((-n[:,1]-(.03+.27*k))/(.10+.4*k),0,1)[:,None];inner=n[:,1]>.6
        side=np.clip(n[:,:1],0,1);c=(np.array([128,136,136],f32)*(1-side)+np.array([100,112,122],f32)*side)*(.86+.10*N[:,2:])
        a=inner&(x[:,0]>.03)&(x[:,0]<.33)&(x[:,2]>.045)&(x[:,2]<.24);c[a]=np.array([118,116,116],f32);a=inner&(x[:,0]>.056)&(x[:,0]<.293)&(x[:,2]>.082)&(x[:,2]<.213);c[a]=np.array([58,60,60],f32)
        fr=w[:,0]>0;u=x[fr]
        if fr.any():
            p=s.photo(u@s.R0.T+s.t0)*np.array([np.interp(deg,(0,55,60,66),g) for g in ((1,1.19,1.19,.97),(1,1.12,1.12,.87),(1,1.02,1.02,.77))],f32);w0=core.WINDOW;e=-.003 if deg>40 else .003
            win=(u[:,0]>w0[0,0]+e)&(u[:,0]<w0[1,0]-e)&(u[:,2]>w0[2,2]+e)&(u[:,2]<w0[0,2]-e);b=.85*np.clip((deg-40)/20,0,1);p[win]=p[win]*(1-b)+np.array([22,27,20],f32)*b+np.array([np.interp(s.th,s.WTH,s.WC[:,j]) for j in range(3)],f32)
            if s.lamp and win.any() and s.th<.8:
                X=u[win]@s.Ad.T+s.td;D=(X-s.eye).astype(f32);z,sid,D,q,Do=s.trace(s.eye,D,s.R,s.t);inn=sid>=2+s.first_cav;g=np.tile(np.array([[56,68,94]],f32),(len(D),1));g[inn]=s.oven_col(sid[inn],q+z[inn,None]*Do[inn],None);p[win]+=g*np.array([.03,.08,.19],f32)*(1-s.th/.9)*(np.minimum(np.minimum(u[win,0]-w0[0,0],w0[1,0]-u[win,0]),np.minimum(u[win,2]-w0[2,2],w0[0,2]-u[win,2]))[:,None]>.009)
            c[fr]=c[fr]*(1-w[fr])+p*w[fr]
        return np.clip(c,0,255)
    def btn_tex(s,x,N):
        c=np.empty_like(x);fr=(N@s.R)[:,1]<-.4;c[fr]=s.photo(x[fr]@s.R0.T+s.t0+(s.R0@[0,s.by0,0]))*(1-.25*np.clip((s.by-s.by0)/.02,0,1));c[~fr]=np.array([80,88,95],f32);return np.clip(c,0,255).astype(f32)
    # -- static surfaces
    def planes(s):
        W,D,H,TH,ZB=core.W,core.D,core.H,core.TH,core.ZB;s.table=Plane([0,0,0],[1,0,0],[0,1,0],(-.6,1.6),(-1.6,3.6),.003)
        # back edge of the table: where the curtain starts, left of the oven
        d=s.cam.rays(np.array([163*2]),np.array([110*2]))[0];z=-s.cam.C[2]/d[2];s.xc=float(s.cam.C[0]+z*d[0]);s.curtain=Plane([s.xc,0,0],[0,1,0],[0,0,1],(-2.2,3.6),(0,1.6),.003)
        x0,x1,z0,z1=.034,.3155,.043,.226;f=TH+.012;b=D-.012;s.first_cav=9;s.cav=(x0,x1,z0,z1,f,b);ox=core.WD+.003
        s.ov=[('rim',[0,f,0],'x','z',(0,W-.004),(ZB,H)),('top',[0,0,H],'x','y',(0,ox),(TH+.0005,D)),('top',[0,0,H],'x','y',(ox,W),(0,D)),('panel',[0,0,0],'x','z',(ox,W),(ZB,H)),('pside',[ox,0,0],'y','z',(0,f),(ZB,H)),('left',[0,0,0],'y','z',(f,D),(ZB,H)),('right',[W,0,0],'y','z',(0,D),(ZB,H)),('back',[0,D,0],'x','z',(0,W),(ZB,H)),('under',[0,0,ZB],'x','y',(0,W),(f,D)),
          ('c_back',[0,b,0],'x','z',(x0,x1),(z0,z1)),('c_floor',[0,0,z0],'x','y',(x0,x1),(f,b)),('c_ceil',[0,0,z1],'x','y',(x0,x1),(f,b)),('c_left',[x0,0,0],'y','z',(f,b),(z0,z1)),('c_right',[x1,0,0],'y','z',(f,b),(z0,z1))]
    def static(s,view,R,t,sh=(0,0)):
        """nearest static surface: depth, surface id (0 table, 1 curtain, 2+ oven), oven-frame point"""
        ys,xs=[a.ravel() for a in np.mgrid[:view.h,:view.w]];return s.trace(view.C,view.rays(ys,xs,sh).astype(f32),R,t)
    def trace(s,C,D,R,t):
        z=np.minimum(s.table.hit(C,D),1e9).astype(f32);sid=np.where(z<1e8,0,-1).astype(np.int8);zc=s.curtain.hit(C,D);a=zc<z;z[a]=zc[a];sid[a]=1
        o=(C-t)@R;Do=(D@R.astype(f32));ax=dict(x=0,y=1,z=2)
        for i,(n,p,u,v,la,lb) in enumerate(s.ov):
            u,v=ax[u],ax[v];w=3-u-v
            with np.errstate(divide='ignore',invalid='ignore'): q=(p[w]-o[w])/Do[:,w]
            A,B=o[u]+q*Do[:,u],o[v]+q*Do[:,v];ok=(q>.02)&(q<z)&(A>la[0])&(A<la[1])&(B>lb[0])&(B<lb[1])
            if n=='rim': c=s.cav;ok&=~((A>c[0])&(A<c[1])&(B>c[2])&(B<c[3]))
            if n in('c_floor','c_ceil','c_left','c_right','c_back'): pass
            z[ok]=q[ok];sid[ok]=2+i
        return z,sid,D,o,Do
    def oven_col(s,sid,x,photo_ok):
        """colours of the oven surfaces at oven-frame points x"""
        c=np.zeros((len(sid),3),f32);nm=[p[0] for p in s.ov];q=s.photo(x@s.R0.T+s.t0) if photo_ok is not None else None;x0,x1,z0,z1,f,b=s.cav;k=lambda n:sid==2+nm.index(n);W,H=core.W,core.H
        for n,base in (('top',(150,160,152)),('panel',(110,120,130)),('left',(125,132,128)),('right',(112,120,118)),('back',(90,90,90)),('under',(40,42,42)),('pside',(50,53,56))):
            m=np.isin(sid,[2+i for i,q_ in enumerate(nm) if q_==n]);c[m]=base
            if n in('top','panel') and q is not None: c[m]=q[m]
            if n=='right': u=x[m];s_=((u[:,1]>.12)&(u[:,1]<.23)&(u[:,2]>.14)&(u[:,2]<.21)&((u[:,2]/.008)%1<.4));v=c[m];v[s_]*=.55;v*=(.86+.5*u[:,2:]);c[m]=v
        m=k('rim');u=x[m];g=np.clip((u[:,2]-.03)/.2,0,1)[:,None];v=(np.array([92,95,103],f32)*(1-g)+np.array([122,119,120],f32)*g)*np.where(u[:,:1]<.04,.74,1);sl=(abs(u[:,0]-.350)<.0042)&((abs(u[:,2]-.180)<.013)|(abs(u[:,2]-.099)<.012));v[sl]=(13,13,17)
        e=np.minimum(np.minimum(u[:,0]-x0+.003,x1+.003-u[:,0]),np.minimum(u[:,2]-z0+.003,z1+.003-u[:,2]))>0;v[e]=v[e]*.9+np.array([4,10,20],f32);v[u[:,2]>H-.004]*=.55;v[u[:,0]>core.WD-.0005]*=.6;v[(u[:,0]<.036)&(u[:,2]>H-.018)]=(34,38,36);c[m]=v
        warm=lambda a,g:np.asarray(a,f32)*g[:,None]
        m=k('c_back');u=x[m];c[m]=warm((64,76,108),.78+.5*np.clip((x1-u[:,0])/(x1-x0),0,1)**1.5+.10*np.clip((z1-u[:,2])/.18,0,1))
        m=k('c_left');u=x[m];c[m]=warm((90,108,148),1.08-.38*(u[:,1]-f)/(b-f))
        m=k('c_right');u=x[m];v=warm((78,90,119),.95+.1*(u[:,2]-z0)/.18);l=(u[:,1]<f+.03)&(u[:,1]>f+.008)&(u[:,2]>.150);v[l]=(195,228,240);c[m]=v
        m=k('c_ceil');c[m]=(58,68,95)
        m=k('c_floor');u=x[m];cx,cy=(x0+x1)/2-.004,(f+b)/2;r=np.hypot(u[:,0]-cx,u[:,1]-cy);w=np.clip((u[:,1]-f)/(b-f),0,1)[:,None];v=np.array([98,106,138],f32)*(1-w)+np.array([66,78,110],f32)*w;pl=r<.126;v[pl]=warm((76,92,130),.92+.16*np.clip((b-u[pl,1])/(b-f),0,1)+0*r[pl]);G=np.exp(-((r-.0855)/.0052)**2)[:,None]*.42+np.exp(-((r-.126)/.004)**2)[:,None]*.12;v=v*(1-G);hb=np.exp(-((r-.017)/.004)**2)*(.6+.4*np.sin(3*np.arctan2(u[:,1]-cy,u[:,0]-cx)+.6));v+=hb[:,None]*np.array([45,50,48],f32);c[m]=v
        return c
    def first(s,door_mask):
        """read the static scene out of the first frame"""
        s.pose(0);W,H=640,480;cam1=View(core.CAMR,core.CAMC,core.F,core.CX,core.CY,ss=1);s.hull0=s.hulls();s.S0=shadows(s.hull0)
        rob=np.zeros((H,W),np.uint8)
        for b,A,t in s.rob:
            r=cam1.region(b.V@A.T+t)
            if r is not None: rob[r]=1
        dk=(((s.img.max(2)<70)|(s.img[...,2]>s.img[...,0]*1.25))&(cv2.dilate(rob,np.ones((25,25)))>0)).astype(np.uint8);rob=cv2.dilate(rob|cv2.dilate(cv2.morphologyEx(dk,cv2.MORPH_OPEN,np.ones((3,3))),np.ones((5,5))),np.ones((13,13)))   # what the model of the robot misses
        door=cv2.dilate((door_mask|(s.region_mask(cam1,core.DOOR@s.R0.T+s.t0))).astype(np.uint8),np.ones((5,5)));z,sid,D,o,Do=s.static(cam1,s.R0,s.t0);sid=sid.reshape(H,W);ovm=cv2.dilate((sid>=2).astype(np.uint8),np.ones((9,9)))|door
        s.dmask=door_mask;ok={0:(sid==0)&(ovm==0)&(rob==0),1:(sid==1)&(ovm==0)&(rob==0)}
        for i,p in ((0,s.table),(1,s.curtain)):
            G=p.grid();q=cam1.px(G);zz=(G-cam1.C)@cam1.R[2];x,y=q[...,0].astype(f32),q[...,1].astype(f32);inn=(zz>.05)&(x>1)&(x<W-2)&(y>1)&(y<H-2);im=s.img
            w=cv2.remap(cv2.erode(ok[i].astype(np.uint8),np.ones((3,3))).astype(f32),np.where(inn,x,-9),np.where(inn,y,-9),cv2.INTER_NEAREST,borderValue=0);T=cv2.remap(im,np.where(inn,x,-9),np.where(inn,y,-9),cv2.INTER_LINEAR,borderValue=0)
            if i==0: T=T/np.maximum(s.table_light(s.S0,G.reshape(-1,3)).reshape(w.shape),.4)[...,None]
            T=pushpull(T,w);h=(1-cv2.GaussianBlur(w,(0,0),3))[...,None]
            if i==0: u=(G.reshape(-1,3)-s.t0)@s.R0;d=np.maximum(np.maximum(-u[:,0],u[:,0]-core.W),np.maximum(core.TH-u[:,1],u[:,1]-core.D));T=T*(1-h*(.38*np.exp(-np.maximum(d,0)/.022)).reshape(*w.shape,1))   # dark under and close to the oven
            else: y=G[...,1:2];T=T*(1+h*(.03*np.sin(41*y+3*np.sin(9*y))+.022*np.sin(97*y+2*np.sin(23*y)+4*G[...,2:3])+.012*np.sin(211*y)))      # folds where the frame does not show the curtain
            p.tex=np.clip(T,0,255)
        v=s.cam;s.z0,s.sid0,D,o,Do=s.static(v,s.R0,s.t0);X=v.C+s.z0[:,None]*D;x=o+s.z0[:,None]*Do;sid=s.sid0;s.tab0=X
        big=cv2.resize(s.img,(v.w,v.h),interpolation=cv2.INTER_CUBIC).reshape(-1,3);up=lambda a:cv2.GaussianBlur(cv2.resize(a.astype(f32),(v.w,v.h),interpolation=cv2.INTER_LINEAR),(0,0),2.5).reshape(-1,1)
        t=sid==0;L=np.ones(len(sid),f32);L[t]=s.table_light(s.S0,X[t]);big/=np.maximum(L,.4)[:,None];syn=s.surf(sid,X,x,True)
        a=np.clip(up(rob),0,1);a[sid>=2]=0;hid=np.clip(up(door)*1.0,0,1)*(sid!=1)[:,None];keep=np.isin(sid,[2+i for i,p in enumerate(s.ov) if p[0] in('top','panel')]);hid[keep]=0;a=np.maximum(a,np.where(sid[:,None]>=2,(hid>.02)|np.isin(sid,[2+i for i,p in enumerate(s.ov) if p[0] not in('top','panel')])[:,None],hid)).astype(f32)
        s.plate=(big*(1-a)+syn*a).reshape(v.h,v.w,3)
        g=s.cam.ss*4;s.cx,s.cy=np.meshgrid(np.arange(0,v.w,4),np.arange(0,v.h,4));s.lowX=X.reshape(v.h,v.w,3)[::4,::4].reshape(-1,3);s.isT=(sid==0).reshape(v.h,v.w).astype(f32)
    def coarse(s): s.caches={};s.cam=View(core.CAMR,core.CAMC,core.F,core.CX,core.CY,ss=1);s.nv=None;s.first(s.dmask)
    def region_mask(s,view,X):
        m=np.zeros((view.h,view.w),bool);r=view.region(X)
        if r is not None: m[r]=True
        return m
    def table_light(s,S,X): return look(S,(X[:,0]-SX[0])/SR-.5,(X[:,1]-SY[0])/SR-.5)
    def surf(s,sid,X,x,photo=False):
        """synthetic colour of static points: unshadowed table, curtain, oven"""
        c=np.zeros((len(sid),3),f32);t=sid==0;c[t]=look(s.table.tex,*s.table.uv(X[t]));t=sid==1;c[t]=look(s.curtain.tex,*s.curtain.uv(X[t]));t=sid>=2
        if t.any(): c[t]=s.oven_col(sid[t],x[t],np.ones(t.sum(),bool))
        c[sid<0]=(112,112,114);return c
    def hulls(s): return [b.V@A.T+t for b,A,t in s.rob if len(b.V)>24 or b.mat!='screw']+[s.doorb.V@s.Ad.T+s.td]
    def glow(s,X):
        """warm light of the oven lamp on the table in front of the open door"""
        k=s.lamp*np.clip(np.degrees(s.th)/40,0,1);u=(X-s.t)@s.R;g=np.exp(-((u[:,0]-.2)/.17)**2-((u[:,1]+.03)/.16)**2)*(u[:,1]<.03);return 1+k*g[:,None]*np.array([-.22,-.17,-.06],f32)
    def camera(s,i):
        s.pose(i);v=s.cam;sh=s.sway[i];k=v.ss;M=np.array([[1,0,sh[0]*k],[0,1,sh[1]*k]],f32);moved=np.abs(s.t-s.t0).max()>.0012 or np.abs(s.R-s.R0).max()>.004;S=shadows(s.hulls())
        L=(s.table_light(S,s.lowX)[:,None]*s.glow(s.lowX)).reshape(*s.cx.shape,3);L=cv2.resize(L,(v.w,v.h),interpolation=cv2.INTER_LINEAR);cv=Canvas(v)
        if moved: z,sid,D,o,Do=s.static(v,s.R,s.t);c=s.surf(sid,v.C+z[:,None]*D,o+z[:,None]*Do).reshape(v.h,v.w,3);isT=(sid==0).reshape(v.h,v.w).astype(f32);z=z.reshape(v.h,v.w)
        else: c,isT,z=s.plate,s.isT,s.z0.reshape(v.h,v.w)
        c=c*(1+isT[...,None]*(L-1));cv.c=cv2.warpAffine(c,M,(v.w,v.h),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE);cv.z=cv2.warpAffine(z,M,(v.w,v.h),flags=cv2.INTER_NEAREST,borderMode=cv2.BORDER_REPLICATE);s.dynamic(cv,sh);return s.finish(cv)
    def dynamic(s,cv,sh=(0,0)):
        s.eye=cv.v.C;cv.cache=s.caches.setdefault(id(cv.v),{});cv.body(s.btn,s.R,s.t+s.R@[0,s.by,0],sh);cv.body(s.doorb,s.Ad,s.td,sh,s.lamp)
        for h in s.hooks: cv.body(h,s.Ad,s.td,sh)
        for b,A,t in sorted(s.rob,key=lambda r:np.linalg.norm(r[2]-cv.v.C)): cv.body(b,A,t)
    def finish(s,cv): v=cv.v;return np.clip(cv2.resize(cv.c,(v.W,v.H),interpolation=cv2.INTER_AREA)+.5,0,255).astype(np.uint8)
    def novel_view(s,C=(-.25,-.74,.82),T=(.53,.05,.08),F=500.): C,T=np.array(C,float),np.array(T,float);f=norm(T-C);r=norm(np.cross(f,[0,0,1.]));return View(np.stack([r,np.cross(f,r),f]),C,F,319.5,239.5,ss=s.cam.ss)
    def novel(s,i,v):
        s.pose(i,False);key=(np.abs(s.t-s.t0).max()>.0012 or np.abs(s.R-s.R0).max()>.004)
        if key or getattr(s,'nv',None) is None:
            z,sid,D,o,Do=s.static(v,s.R,s.t);X=v.C+z[:,None]*D;c=s.surf(sid,X,o+z[:,None]*Do);st=(c.reshape(v.h,v.w,3),z.reshape(v.h,v.w),(sid==0).reshape(v.h,v.w,1).astype(f32),X.reshape(v.h,v.w,3)[::4,::4].reshape(-1,3))
            if not key: s.nv=st
        else: st=s.nv
        S=shadows(s.hulls()+[np.array([[a,b,c] for a in (0,core.W) for b in (core.TH,core.D) for c in (0,core.H)])@s.R.T+s.t]);L=(s.table_light(S,st[3])[:,None]*s.glow(st[3])).reshape(*s.cx.shape,3);cv=Canvas(v);cv.c=st[0]*(1+st[2]*(cv2.resize(L,(v.w,v.h))-1));cv.z=st[1].copy();s.dynamic(cv);return s.finish(cv)
class Writer:
    def __init__(s,path,fps=10,size=(640,480)):
        import imageio_ffmpeg;s.p=subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(),'-y','-loglevel','error','-f','rawvideo','-pix_fmt','bgr24','-s','%dx%d'%size,'-r',str(fps),'-i','-','-an','-c:v','libx264','-threads','1','-preset','veryfast','-crf','17','-pix_fmt','yuv420p',str(path)],stdin=subprocess.PIPE)
    def add(s,f): s.p.stdin.write(f.tobytes())
    def close(s): s.p.stdin.close();s.p.wait()
