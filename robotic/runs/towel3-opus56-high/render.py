"""Rendering of the simulated scene: silhouettes for masks.npz and the two videos."""
import numpy as np,cv2,ctypes,os
import robot as rb,armgeo,towel as tw
HERE=os.path.dirname(os.path.abspath(__file__));P_=lambda a:a.ctypes.data_as(ctypes.c_void_p)
# lamp (fitted to the shadows of the arms in the dev videos): centre, radius of the area light, darkness of the shadow
LAMP=np.array([.692,-.605,1.189]);LAMP_R=.10;A_TABLE=.52
# cable between wrist camera and fore arm, only drawn: elastic rod with fixed ends (plug: hand frame, zip tie: frame of link 3)
# in the bracket frame / frame of link 3: plug (3), direction (3), tie (3), direction (3), length, log(weight/stiffness), natural curvature at plug (3) and tie (3)
CABLE=dict(left=np.array([0.0749, 0.0347, 0.2542, 0.7811, -0.6619, 0.081, -0.0949, 0.0074, 0.2003, -0.0966, 0.2209, -0.0263, 0.4153, 2.2943, -1.271, 8.3123, -24.4771, 6.0753, -14.7371, -76.9169]),
           right=np.array([0.1688, 0.0068, 0.2571, -0.3193, 0.2196, 0.1029, -0.0781, -0.0051, 0.1978, -0.9979, -0.4714, 0.0355, 0.4123, 5.9939, 104.2504, 16.3271, -82.717, -62.327, 38.775, -9.6561]))
# small wire loop under the wrist, frame of link 5: start, tip, end
LOOP=dict(left=np.array([[123,17,129],[132,11,104],[113,-14,114]])/1e3,right=np.array([[123, -3, 129], [94, 26, 96], [62, 13, 119]])/1e3)
CR=.0040
BRACKET=dict(left=0.,right=-0.169)  # roll of the camera bracket (with cable plug) relative to the jaws
def _rod_system(n=24,k=3.):
    # unknown nodes 2..n-2, clamped 0,1,n-1,n; bending + stretch springs, unit EI/h^3
    B=np.diff(np.eye(n+1),2,axis=0);G=np.diff(np.eye(n+1),axis=0);K=B.T@B+k*G.T@G;f=np.arange(2,n-1);c=np.array([0,1,n-1,n]);return n,k,np.linalg.inv(K[np.ix_(f,f)]),K[np.ix_(f,c)],G[:,f],f,c,B[:,f]
ROD=_rod_system()
def rod(p0,d0,p1,d1,L,g,k0,k1,it=60):
    """relaxation of an elastic cable (bending, weight, fixed length) from a smooth curve between the clamped ends"""
    n,k,Ki,Kc,G,f,c,B=ROD;h=L/n;u=np.linspace(0,1,n+1)[:,None];x=(2*u**3-3*u**2+1)*p0+(u**3-2*u**2+u)*d0*L+(-2*u**3+3*u**2)*p1+(u**3-u**2)*d1*L
    x[0],x[1],x[-2],x[-1]=p0,p0+h*d0,p1-h*d1,p1;s=u[1:-1];b0=-Kc@x[c]+B.T@(h*h*(k0*(1-s)**2+k1*s**2));b0[:,2]-=g*h**4
    for _ in range(it):e=np.diff(x,axis=0);e*=h/(np.linalg.norm(e,axis=1)[:,None]+1e-9);x[f]=Ki@(b0+k*(G.T@e))
    return x
def tube(C,r,n):
    """vertices and normals of a tube around the curve C"""
    D=np.gradient(C,axis=0);D/=np.linalg.norm(D,axis=1)[:,None]+1e-9;a=np.cross(D,[.3,.5,.81]);a/=np.linalg.norm(a,axis=1)[:,None]+1e-9;b=np.cross(D,a);t=np.arange(n)*2*np.pi/n;N=np.cos(t)[None,:,None]*a[:,None]+np.sin(t)[None,:,None]*b[:,None];return (C[:,None]+r*N).reshape(-1,3),N.reshape(-1,3)
class Arms:
    """both arms as one triangle mesh, posed from the joint angles"""
    def __init__(s):
        s.parts=armgeo.parts();s.off=np.cumsum([0]+[len(v) for _,_,_,v,_ in s.parts]);s.v=np.vstack([p[3] for p in s.parts]);nv=len(s.v)
        F=np.vstack([p[4]+o for p,o in zip(s.parts,s.off)]);m=np.concatenate([np.full(len(p[4]),p[2]) for p in s.parts]);s.cn=corner_normals(s.v,F)
        s.fl=np.concatenate([np.full(len(p[4]),i) for i,p in enumerate(s.parts)]);s.nf=len(F)
        n,k=8,48;m2=14;s.nk=(n,k,m2);c=[]
        for i in [*range(k-1),*range(k,k+m2-1)]:
            for j in range(n):a0,a1,b0,b1=i*n+j,i*n+(j+1)%n,(i+1)*n+j,(i+1)*n+(j+1)%n;c+=[(a0,a1,b1),(a0,b1,b0)]
        s.cf=np.array(c);one=np.vstack([F,s.cf+nv]);mo=np.r_[m,np.full(len(c),armgeo.RUBBER)];nvc=nv+n*(k+m2)
        s.F=np.vstack([one,one+nvc]).astype(np.int32);s.mat=np.r_[mo,mo]+1;s.nvc=nvc
    def cable(s,R,T,arm):
        n,k,m=s.nk;p=CABLE[arm];d=lambda v:v/np.linalg.norm(v)
        C=rod(R[7]@p[:3]+T[7],R[7]@d(p[3:6]),R[3]@p[6:9]+T[3],R[3]@d(p[9:12]),p[12],np.exp(p[13]),R[7]@p[14:17],R[3]@p[17:20]);u=np.linspace(0,len(C)-1,k-8);C=np.stack([np.interp(u,np.arange(len(C)),C[:,j]) for j in range(3)],1)
        q=R[3]@np.array([-.235,0,.2065])+T[3];C=np.vstack([C,C[-1]+(q-C[-1])*np.linspace(0,1,9)[1:,None]])
        A,B,E=LOOP[arm];u=np.linspace(0,1,m)[:,None];W=((1-u)**2*A+2*u*(1-u)*(2*B-.5*(A+E))+u**2*E)@R[5].T+T[5];a,b=tube(C,CR,n),tube(W,.0018,n);return np.vstack([a[0],b[0]]),np.vstack([a[1],b[1]])
    def world(s,pose,i,normals=False):
        V=[];N=[]
        for arm in('left','right'):
            (R,T),g=pose[arm];R,T=R[i],T[i];w=np.empty_like(s.v)
            c,sn=np.cos(BRACKET[arm]),np.sin(BRACKET[arm]);Rb=np.array([[1,0,0],[0,c,-sn],[0,sn,c]]);R=np.concatenate([R,(R[6]@Rb)[None]]);z6=np.array([0,0,armgeo.Z6]);T=np.concatenate([T,(T[6]+R[6]@(z6-Rb@z6))[None]])  # frame 7: bracket
            for (l,sg,_,v,_),o in zip(s.parts,s.off):w[o:o+len(v)]=(v+[0,rb.jaw_y(g[i],sg) if sg else 0,0])@R[l].T+T[l]
            c,cn=s.cable(R,T,arm);V+=[w,c]
            if normals:
                L=np.array([p[0] for p in s.parts])[s.fl];N+=[np.einsum('nij,ncj->nci',R[L],s.cn),cn[s.cf]]
        return (np.vstack(V),np.vstack(N)) if normals else np.vstack(V)
def corner_normals(v,F,crease=.82):
    """per-corner normals, smooth across edges below the crease angle"""
    n=np.cross(v[F[:,1]]-v[F[:,0]],v[F[:,2]]-v[F[:,0]]);A=np.linalg.norm(n,axis=1)[:,None]+1e-20;u=n/A;out=np.repeat(u[:,None],3,1);adj={}
    key=[tuple(q) for q in np.round(v,5).tolist()]
    for t,f in enumerate(F):
        for c in f:adj.setdefault(key[c],[]).append(t)
    for t,f in enumerate(F):
        for c in range(3):
            a=np.array(adj[key[f[c]]]);a=a[u[a]@u[t]>crease];w=n[a].sum(0);out[t,c]=w/(np.linalg.norm(w)+1e-20)
    return out
def raster(uv,z,F,W,H,s=1,bc=False):
    p=np.c_[(uv+.5)*s-.5,z].astype(np.float32);p=np.ascontiguousarray(p);F=np.ascontiguousarray(F,np.int32);tid=np.full((H*s,W*s),-1,np.int32);zb=np.full((H*s,W*s),1e9,np.float32);b=np.zeros((H*s,W*s,2),np.float32) if bc else None
    tw.lib().raster(P_(p),len(F),P_(F),W*s,H*s,P_(tid),P_(zb),P_(b) if bc else None,0);return tid,zb,b
def masks(out,tri,arms,pose):
    """visible part of the towel: z-buffer of towel and arms in the recorded camera"""
    M=np.zeros((len(out),480,640),bool)
    for i,x in enumerate(out):
        uv,z=rb.project(x);t,zt,_=raster(uv,z,tri,640,480);uv,z=rb.project(arms.world(pose,i));_,za,_=raster(uv,z,arms.F,640,480);M[i]=(t>=0)&(zt<za)
    return M
class CSh(ctypes.Structure):_fields_=[(n,ctypes.c_int) for n in('W','H','nl','mw','mh')]+[(n,ctypes.c_float) for n in('x0','y0','cell','zt','bias','a_table','a_towel','amb','d0')]+[('eye',ctypes.c_float*3)]
#            b    g    r   spec exp
ALB=np.array([[0,0,0,0,1],[26,27,24,44,16],[288,249,230,14,20],[205,205,205,90,30],[30,30,28,38,12],[150,180,225,10,10],[80,255,80,0,1],[120,120,120,20,10]],np.float32)
class View:
    """a camera: recorded one (with lens distortion) or a free pinhole camera"""
    def __init__(s,eye=None,target=None,f=560.,W=640,H=480,ss=2):
        s.W,s.H,s.ss=W,H,ss;s.free=eye is not None;gx,gy=np.meshgrid((np.arange(W*ss)+.5)/ss-.5,(np.arange(H*ss)+.5)/ss-.5)
        if s.free:
            s.eye=np.array(eye,float);d=np.array(target,float)-s.eye;d/=np.linalg.norm(d);r=np.cross(d,[0,0,1.]);r/=np.linalg.norm(r);s.R=np.stack([r,np.cross(d,r),d]);s.f=f
            D=np.stack([(gx-W/2)/f,(gy-H/2)/f,np.ones_like(gx)],-1)@s.R
        else:
            s.eye=rb.CAM_T;s.R=rb.CR;q=np.c_[gx.ravel(),gy.ravel()];D=(rb.unproject(q,rb.TABLE_Z)-s.eye).reshape(H*ss,W*ss,3)
        t=(rb.TABLE_Z-s.eye[2])/np.where(D[...,2]<-1e-4,D[...,2],-1e-4);h=s.eye+D*t[...,None];s.sky=(D[...,2]>=-1e-4);h[s.sky]=[0,0,-99];s.D=D;s.hit=h.astype(np.float32)
    def project(s,x):
        if not s.free:return rb.project(x)
        y=(x-s.eye)@s.R.T;z=np.maximum(y[...,2],.02);return np.stack([s.f*y[...,0]/z+s.W/2,s.f*y[...,1]/z+s.H/2],-1),np.where(y[...,2]>.03,y[...,2],0)
class Lamp:
    def __init__(s,n=18):
        a=np.arange(n)*2.39996;r=LAMP_R*np.sqrt((np.arange(n)+.5)/n);s.L=(LAMP+np.c_[r*np.cos(a),r*np.sin(a),0*a]).astype(np.float32);s.x0,s.y0,s.c=-.45,-1.35,.005;s.w,s.h=int(1.7/s.c),int(2.15/s.c);s.x0,s.y0=-.45,-1.35
    def maps(s,V,F):
        M=np.empty((len(s.L),s.h,s.w),np.float32)
        for l,L in enumerate(s.L):
            w=L[2]-V[:,2];ok=w>.05;w=np.where(ok,w,1);k=(L[2]-rb.TABLE_Z)/w;uv=np.stack([(L[0]+(V[:,0]-L[0])*k-s.x0)/s.c,(L[1]+(V[:,1]-L[1])*k-s.y0)/s.c],-1);M[l]=raster(uv,np.where(ok,w,0),F,s.w,s.h)[1]
        return M
def cam_table(first,mask,arms,pose,lamp):
    """background of the recorded camera without towel, arms and their shadows: a fitted picture of the empty table, matched to first.png"""
    pl=cv2.imread(os.path.join(HERE,'table.png')).astype(np.float32);f=first.astype(np.float32);v=View(ss=1);V=arms.world(pose,0);sm=lamp.maps(V,arms.F);S=shadow_table(View(),lamp,sm)
    uv,z=rb.project(V);cov=raster(uv,z,arms.F,640,480)[0]>=0;bad=cv2.dilate(((mask>0)|cov).astype(np.uint8),np.ones((15,15)))>0;pred=pl*(1-A_TABLE*S[...,None])
    ok=~bad&(np.abs(f-pred).max(-1)<45);w=ok.astype(np.float32);bl=lambda a:cv2.GaussianBlur(a,(0,0),45);g=(bl(np.where(ok[...,None],np.log(np.maximum(f,8)/np.maximum(pred,8)),0).astype(np.float32))/(bl(w)+.02)[...,None]);g=np.exp(np.clip(g,-.25,.25))
    out=pl*g;free=(~bad)&(cv2.dilate(S.astype(np.float32),np.ones((25,25)))<.02)&(np.abs(f-out).max(-1)<np.where(np.arange(480)[:,None]<130,200,40));k=cv2.GaussianBlur(cv2.erode(free.astype(np.float32),np.ones((9,9))),(0,0),3)[...,None]
    out=out*(1-k)+f*k;yy=np.arange(480)[:,None]*np.ones(640);d=(~bad)&(np.abs(f-out).max(-1)>38)&(yy>418)&(cv2.dilate(S.astype(np.float32),np.ones((9,9)))<.02);d=cv2.dilate(d.astype(np.uint8),np.ones((5,5))).astype(np.float32);d=cv2.GaussianBlur(d*(~bad),(0,0),1.)[...,None]
    return np.clip(out*(1-d)+f/(1-A_TABLE*S[...,None])*d,0,255).astype(np.float32),S
def shadow_table(v,lamp,sm):
    H,W=v.H*v.ss,v.W*v.ss;tid=np.full((H,W),-1,np.int32);o=np.empty((H,W,3),np.float32);one=np.ones((H,W,3),np.float32);_shade(v,lamp,sm,tid,np.zeros((H,W,2),np.float32),None,None,None,None,one,one,o,1.);return cv2.resize((1-o[...,1])/.98,(v.W,v.H),interpolation=cv2.INTER_AREA)
def _shade(v,lamp,sm,tid,bc,pos,nrm,uv,mat,tt,tab,out,a_table=A_TABLE,amb=.52,a_towel=.85):
    n=LAMP-np.array([.5,-.27,0]);d0=n[2]/np.linalg.norm(n);s=CSh(v.W*v.ss,v.H*v.ss,len(lamp.L),lamp.w,lamp.h,lamp.x0,lamp.y0,lamp.c,rb.TABLE_Z,.004,a_table,a_towel,amb,d0,(ctypes.c_float*3)(*v.eye))
    q=lambda a:None if a is None else P_(a);tw.lib().shade(ctypes.byref(s),P_(tid),P_(bc),q(pos),q(nrm),q(uv),q(mat),P_(ALB),P_(tt),tt.shape[1],tt.shape[0],P_(tab),P_(v.hit),P_(lamp.L),P_(sm),P_(out))
def table_map(B):
    """top view of the table from the recorded view (1.5 mm/px), lamp reflections removed; used for the other viewpoint"""
    c=.0015;xs=np.arange(-.10,1.30,c);ys=np.arange(.75,-1.30,-c);X,Y=np.meshgrid(xs,ys);uv,_=rb.project(np.stack([X,Y,np.full_like(X,rb.TABLE_Z)],-1));B=B.copy();lum=B.min(-1);hot=cv2.dilate((cv2.GaussianBlur(lum,(0,0),3)>205).astype(np.uint8),np.ones((25,25))).astype(np.float32)
    w=1-hot;w[455:]=0;sm=cv2.GaussianBlur(B*w[...,None],(0,0),28)/(cv2.GaussianBlur(w,(0,0),28)[...,None]+1e-4);h=cv2.GaussianBlur(hot,(0,0),5)[...,None];B=B*(1-h)+sm*h
    m=cv2.remap(B,uv[...,0].astype(np.float32),uv[...,1].astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    r=(uv[...,0]>8)&(uv[...,0]<632)&(uv[...,1]>8)&(uv[...,1]<440);far=np.array([176,180,182],np.float32)
    d=cv2.distanceTransform(r.astype(np.uint8),cv2.DIST_L2,5);a=np.clip(d/90,0,1)[...,None];med=np.median(m[r],0);m=np.where(r[...,None],m,med)*a+(med*.5+far*.5)*(1-a)
    # flatten the brightness of the lamp cone a little and redraw the joint across the whole table
    x0=np.array([[314.5,2],[327,250]]);w0=rb.unproject(x0,rb.TABLE_Z)[:,:2];t=(xs-w0[0,0])/(w0[1,0]-w0[0,0]);yj=w0[0,1]+t*(w0[1,1]-w0[0,1])
    J=np.exp(-((ys[:,None]-yj[None])/.0016)**2)*(~r);m=m*(1-.55*J[...,None]);return m.astype(np.float32),(xs[0],ys[0],c)
def novel_table(v,m,geo):
    x0,y0,c=geo;h=v.hit;u=((h[...,0]-x0)/c).astype(np.float32);w=((y0-h[...,1])/c).astype(np.float32);T=cv2.remap(m,u,w,cv2.INTER_AREA if 0 else cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    dist=np.linalg.norm(h[...,:2]-[.5,-.27],axis=-1);wall=np.array([150,153,156],np.float32);k=np.clip((dist-1.1)/1.6,0,1);k=np.where(v.sky,1,k)[...,None];T=T*(1-k)+wall*k*(.9)
    # soft reflection of the lamp for this viewpoint
    n=np.array([0,0,1.]);D=v.D/np.linalg.norm(v.D,axis=-1)[...,None];Rf=D-2*(D@n)[...,None]*n;L=LAMP-h;L=L/np.linalg.norm(L,axis=-1)[...,None];sp=np.clip((Rf*L).sum(-1),0,1);T=T+(np.where(v.sky,0,105*sp**260+30*sp**30))[...,None]
    return np.ascontiguousarray(T.astype(np.float32))
def smooth_normals(x,tri):
    n=np.cross(x[tri[:,1]]-x[tri[:,0]],x[tri[:,2]]-x[tri[:,0]]);N=np.zeros_like(x)
    for c in range(3):
        for k in range(3):N[:,k]+=np.bincount(tri[:,c],n[:,k],len(x))
    return N/(np.linalg.norm(N,axis=1)[:,None]+1e-20)
def finish(img,z,tow,v):
    """crease darkening from the depth buffer, camera softness, down-sampling"""
    s=v.ss;m=tow.astype(np.float32);zz=np.where(tow,z,0).astype(np.float32);near=cv2.GaussianBlur(zz,(0,0),2.5*s)/(cv2.GaussianBlur(m,(0,0),2.5*s)+1e-4);d=np.where(tow,np.clip((zz-near)/.010,0,1),0);img=img*(1-.30*d)[...,None].astype(np.float32)
    img=cv2.GaussianBlur(img,(0,0),.45*s);return np.clip(cv2.resize(img,(v.W,v.H),interpolation=cv2.INTER_AREA),0,255).astype(np.uint8)
def rail():
    """aluminium rail and bench edge under the arm bases (static, only for the other viewpoint)"""
    o=[];
    for g in(armgeo.box(-.115,-.055,-.86,.30,-.030,-.001),armgeo.box(-.10,.055,-.06,.06,-.03,-.002),armgeo.box(-.115,.04,-.625,-.505,-.03,-.002)):o.append(armgeo._sub(*g,.08))
    v=np.vstack([a for a,_ in o]);k=np.cumsum([0]+[len(a) for a,_ in o]);F=np.vstack([f+j for (_,f),j in zip(o,k)]);return v,F.astype(np.int32),corner_normals(v,F)
class Movie:
    def __init__(s,path,W=640,H=480,fps=10):
        import imageio_ffmpeg;s.w=imageio_ffmpeg.write_frames(path,(W,H),fps=fps,codec='libx264',pix_fmt_in='bgr24',output_params=['-crf','17','-preset','fast','-threads','1'],macro_block_size=1);s.w.send(None)
    def add(s,f):s.w.send(np.ascontiguousarray(f))
    def close(s):s.w.close()
def movies(outdir,first,mask,out,tri,motion,arms,ss=2,frames=None,ret=False):
    pose=motion.at(motion.t);lamp=Lamp();first=first.astype(np.float32);nt=len(tri);uvt=np.ascontiguousarray(rb.project(out[0])[0][tri].astype(np.float32))
    B,_=cam_table(first,mask,arms,pose,lamp);cam=View(ss=ss);nov=View(eye=(1.02,.42,.52),target=(.44,-.25,.0),f=560.,ss=ss)
    tabs=[np.ascontiguousarray(cv2.resize(B,(640*ss,480*ss),interpolation=cv2.INTER_LINEAR)),None];tm,geo=table_map(B);tabs[1]=novel_table(nov,tm,geo)
    # towel texture = first frame, clean of the arms (they do not cover the towel there); border slightly inset
    inner=cv2.erode((mask>127).astype(np.uint8),np.ones((3,3)));lab=cv2.inpaint(first.astype(np.uint8),((cv2.dilate(inner,np.ones((9,9)))>0)&(inner==0)).astype(np.uint8),3,cv2.INPAINT_TELEA).astype(np.float32)
    rv,rF,rn=rail();idx=range(len(out)) if frames is None else frames;W=[Movie(os.path.join(outdir,n)) for n in('camera.mp4','novel.mp4')] if not ret else None;res=[]
    for i in idx:
        x=out[i];V,cn=arms.world(pose,i,True);n=smooth_normals(x,tri);pair=[]
        for j,v in enumerate((cam,nov)):
            VV=np.vstack([x,V,rv] if j else [x,V]);FF=np.vstack([tri,arms.F+len(x)]+([rF+len(x)+len(V)] if j else [])).astype(np.int32);mat=np.concatenate([np.zeros(nt),arms.mat]+([np.full(len(rF),armgeo.BLACK+1)] if j else [])).astype(np.int32)
            nr=np.ascontiguousarray(np.vstack([n[tri],cn]+([rn] if j else [])).astype(np.float32));pos=np.ascontiguousarray(VV[FF].astype(np.float32))
            if j==0:sm=lamp.maps(VV,FF)
            uv,z=v.project(VV);tid,zb,bc=raster(uv,z,FF,640,480,ss,True);o=np.empty((480*ss,640*ss,3),np.float32);uvc=np.zeros((len(FF),3,2),np.float32);uvc[:nt]=uvt
            _shade(v,lamp,sm,tid,bc,pos,nr,uvc,mat,lab,tabs[j],o)
            pair.append(finish(o,zb,(tid>=0)&(tid<nt),v))
        if ret:res.append(pair)
        else:[w.add(f) for w,f in zip(W,pair)]
    if ret:return res
    [w.close() for w in W]
