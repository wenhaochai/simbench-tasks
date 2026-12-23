"""Pictures of the simulated states: camera.mp4 (recorded camera) and novel.mp4 (other viewpoint).
Surfaces that the first frame shows (table, wall, oven, door front) take their colour from that frame by projection;
robot, cavity, door sides and lights are shaded procedurally. Geometry and motion come only from the simulation."""
import os,numpy as np,cv2,mujoco,imageio_ffmpeg
import scene,sim as S
from raster import raster,hull_mesh
from scipy.spatial.transform import Rotation as Ro
H,W=480,640;SS=2
MAT=dict(black=([24,23,22],.75,.25,30,0),silver=([150,150,146],.75,.35,40,.45),bright=([168,170,170],.8,.25,40,.15),brown=([15,17,38],.8,.75,45,.12),gold=([64,102,134],.75,.4,25,.3),
 dark=([60,60,60],.8,.1,20,0),screw=([110,110,110],.8,.6,30,.3),ledG=([225,255,90],0,0,1,0),ledB=([255,215,110],0,0,1,0),cream=([150,160,163],.9,.08,30,0),inner=([140,142,148],.9,.05,20,0),hook=([20,20,20],.8,.2,20,0))
def smooth_normals(V,F,N,crease=.72):
    area=np.linalg.norm(np.cross(V[F[:,1]]-V[F[:,0]],V[F[:,2]]-V[F[:,0]]),axis=1);C=np.zeros((len(F),3,3));fv=[[] for _ in V]
    for i,f in enumerate(F):
        for a in f:fv[a].append(i)
    for i,f in enumerate(F):
        for j,a in enumerate(f):
            q=np.array(fv[a]);q=q[N[q]@N[i]>crease];n=(N[q]*area[q,None]).sum(0);C[i,j]=n/(np.linalg.norm(n)+1e-12)
    return C
def tri_pack(V,mat,cr=.72):
    F,N=hull_mesh(np.asarray(V));return V[F],smooth_normals(V,F,N,cr),mat
class View:
    def __init__(s,cam,ss=SS):s.c=np.array(cam,float);s.R,s.p=scene.cam_Rt(s.c);s.ss=ss;s.w,s.h=W*ss,H*ss
    def proj(s,X):
        Y=(X-s.p)@s.R.T;z=np.where(np.abs(Y[...,2])<1e-6,1e-6,Y[...,2]);return np.stack([(s.c[0]*Y[...,0]/z+s.c[1]+.5)*s.ss-.5,(s.c[0]*Y[...,1]/z+s.c[2]+.5)*s.ss-.5],-1),Y[...,2]
    def draw(s,T,zbuf=None,cull=True):
        q,z=s.proj(T);return raster(q,z,s.w,s.h,zbuf,cull)
LIGHT=np.array([-.25,.12,.95]);LIGHT/=np.linalg.norm(LIGHT)
def shade(col,kd,ks,sp,me,N,X,eye,up):
    """vectorised: diffuse from an overhead light + sky ambient, Blinn highlight, simple reflected-sky term for metal"""
    V=eye-X;V/=np.linalg.norm(V,axis=1)[:,None];N=np.where(((N*V).sum(1)<0)[:,None],-N,N);Lh=LIGHT+V;Lh/=np.linalg.norm(Lh,axis=1)[:,None]
    d=np.clip(N@LIGHT,0,1);a=.42+.18*(N@up);h=np.clip((N*Lh).sum(1),0,1)**sp;r=2*(N*V).sum(1)[:,None]*N-V;env=.35+.9*np.clip(r@up,0,1)**1.5+.25*np.clip(-r[:,0],0,1)
    dif=a+.62*d;k=np.where(kd==0,1.,(1-me)*dif+me*env*1.05);return col*k[:,None]+(ks*h*235)[:,None]
def sample(img,uv):
    n=len(uv);w=4096;p=np.zeros((-(-max(n,1)//w)*w,2),np.float32);p[:n]=uv;p=p.reshape(-1,w,2);return cv2.remap(img,p[...,0].copy(),p[...,1].copy(),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE).reshape(-1,3)[:n]
def fill(img,mask,scale=8,sig=1.2):
    """replace masked pixels by a smooth continuation of their surroundings"""
    m=(mask>0).astype(np.float32);I=img.astype(np.float32);w=1-m;num,den=I*w[...,None],w;out=None
    acc=np.zeros_like(I);aw=np.zeros_like(m)
    for s in(3,8,20,50,120):
        n=cv2.GaussianBlur(num,(0,0),s);d=cv2.GaussianBlur(den,(0,0),s);v=np.clip(d*4,0,1)*(1-aw);acc+=n/np.maximum(d,1e-6)[...,None]*v[...,None];aw+=v
    out=acc/np.maximum(aw,1e-6)[...,None];soft=cv2.GaussianBlur(m,(0,0),1.5)[...,None];soft=np.maximum(soft,m[...,None]);return I*(1-soft)+out*soft
class World:
    def __init__(s,m,meshes,first,mk,pose,st0):
        s.m=m;s.pose=pose;s.O,s.F=scene.frame(pose);s.up=s.F[:,2];s.cam=View(scene.CAM);s.first=first
        s.bid={n:mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,b) for n,(b,_,_,_) in meshes.items()};s.meshes=meshes
        s.robot={n:tri_pack(V,('ledG' if n[:4]=='left' else 'ledB') if mat=='led' else mat,.2 if kind=='cyl' and 0 else .72) for n,(b,kind,mat,V) in meshes.items()}
        s.robot.update(s.extras())
        # photo without robot, and without robot and oven
        M=np.zeros((H,W),np.uint8)
        for n in s.robot:
            q,z=scene.project(s.place(n,st0)[0].reshape(-1,3))
            if z.min()>.05:cv2.fillConvexPoly(M,cv2.convexHull(np.clip(q,-3000,3000).astype(np.int32)),255)
        g=first.astype(int);dark=((g.max(2)<75)).astype(np.uint8);dark[:285]=0;near=cv2.dilate(M,np.ones((45,45),np.uint8));M|=(dark*255)&near
        M=cv2.dilate(M,np.ones((13,13),np.uint8));M[:270]=0;s.robmask=M;s.clean=fill(first,M)
        rng=np.random.default_rng(0);s.clean+=(cv2.GaussianBlur(rng.normal(0,1.6,(H,W,3)).astype(np.float32),(0,0),.7)*(M>0)[...,None]);s.clean=np.clip(s.clean,0,255).astype(np.float32)
        ov=np.zeros((H,W),np.uint8);q=scene.project(s.O+np.array([[u,v,z] for u in(-.004,scene.Wt+.012) for v in(.008,-.36) for z in(-.012,scene.Hd+.012)])@s.F.T)[0];cv2.fillConvexPoly(ov,cv2.convexHull(q.astype(np.int32)),1);s.oven=ov
        q=scene.project(s.O+np.array([[u,-.36,0] for u in(-.3,.9)])@s.F.T)[0];yb=int(np.clip(q[:,1].mean(),120,200));s.yb=yb
        tm=ov.copy();tm[:yb+3]=1;s.table=cv2.GaussianBlur(fill(s.clean,tm),(0,0),1.2);wm=ov.copy();wm[yb-6:]=1;wm[:,:0]=0;s.wall=fill(s.clean,wm)
        s.static()
    def extras(s):
        """small unactuated details without collision: the cables and the pins at the hand"""
        E={}
        for a,ym in(('left',1),('right',-1)):
            P=np.array([[-.100,-.030,-.026],[-.118,-.034,-.036],[-.128,-.028,-.037],[-.133,-.018,-.030]]) if a=='left' else np.array([[-.100,.026,-.026],[-.125,.020,-.040],[-.150,.012,-.046]])
            for i in range(len(P)-1):n=f'{a}_wire{i}';E[n]=tri_pack(scene.cyl(P[i],P[i+1],.0022,n=10),'black');s.bid[n]=s.bid[a+'_barrel']
            if a=='right':n='right_pin';E[n]=tri_pack(scene.cyl([-.150,.010,-.024],[-.153,.012,-.052],.005,n=14),'silver');s.bid[n]=s.bid[a+'_barrel']
        return E
    def place(s,n,st):
        T,N,mat=s.robot[n];b=s.bid[n];A=st['xmat'][b].T;return T@A+st['xpos'][b],N@A,mat
    def loc(s,X):return s.O+np.asarray(X,float)@s.F.T
    def quad(s,P,nx=1,ny=1):
        P=np.asarray(P,float);o=[];g=lambda a,b:(1-a)*(1-b)*P[0]+a*(1-b)*P[1]+a*b*P[2]+(1-a)*b*P[3]
        for i in range(nx):
            for j in range(ny):
                a0,a1,b0,b1=i/nx,(i+1)/nx,j/ny,(j+1)/ny;q=[g(a0,b0),g(a1,b0),g(a1,b1),g(a0,b1)];o+=[[q[0],q[1],q[2]],[q[0],q[2],q[3]]]
        return s.loc(np.array(o))
    def static(s):
        """static triangles with a surface tag; coloured per fragment by colour()"""
        Wt,Hd,t=scene.Wt,scene.Hd,scene.Td;Wd=scene.Wd;D=.335;u0,u1,z0,z1=.037,.313,.042,.2145;v=-t;d=-.27;L=[]
        q=lambda tag,P,nx=1,ny=1:L.append((tag,s.quad(P,nx,ny)))
        s.vw=-.62;q('table',[[-4,1.6,0],[12,1.6,0],[12,s.vw,0],[-4,s.vw,0]],64,16);q('wall',[[-4,s.vw,0],[12,s.vw,0],[12,s.vw,4],[-4,s.vw,4]],32,8)
        q('front',[[Wd,0,0],[Wt,0,0],[Wt,0,Hd],[Wd,0,Hd]],2,2);q('top',[[0,-t,Hd],[Wt,-t,Hd],[Wt,-D,Hd],[0,-D,Hd]],4,4);q('top',[[Wd,0,Hd],[Wt,0,Hd],[Wt,-t,Hd],[Wd,-t,Hd]])
        q('sideR',[[Wt,0,0],[Wt,-D,0],[Wt,-D,Hd],[Wt,0,Hd]]);q('sideL',[[0,-t,0],[0,-D,0],[0,-D,Hd],[0,-t,Hd]]);q('back',[[0,-D,0],[Wt,-D,0],[Wt,-D,Hd],[0,-D,Hd]]);q('seam',[[Wd,0,0],[Wd,-t,0],[Wd,-t,Hd],[Wd,0,Hd]])
        for P in([[0,v,0],[Wd,v,0],[Wd,v,z0],[0,v,z0]],[[0,v,z1],[Wd,v,z1],[Wd,v,Hd],[0,v,Hd]],[[0,v,z0],[u0,v,z0],[u0,v,z1],[0,v,z1]],[[u1,v,z0],[Wd,v,z0],[Wd,v,z1],[u1,v,z1]]):q('rim',P,2,2)
        q('cfloor',[[u0,v,z0],[u1,v,z0],[u1,d,z0],[u0,d,z0]]);q('cwall',[[u0,d,z0],[u1,d,z0],[u1,d,z1],[u0,d,z1]]);q('cwall',[[u0,v,z0],[u0,d,z0],[u0,d,z1],[u0,v,z1]]);q('cright',[[u1,v,z0],[u1,d,z0],[u1,d,z1],[u1,v,z1]]);q('cwall',[[u0,v,z1],[u1,v,z1],[u1,d,z1],[u0,d,z1]])
        for a,b in(((.338,.163),(.349,.185)),((.3425,.0865),(.3535,.110))):q('slot',[[a[0],v+.0006,a[1]],[b[0],v+.0006,a[1]],[b[0],v+.0006,b[1]],[a[0],v+.0006,b[1]]])
        s.st=L;s.stT=np.concatenate([T for _,T in L]);s.stag=np.concatenate([np.full(len(T),i) for i,(_,T) in enumerate(L)])
    def static_layer(s,view):
        P,K,B,Z=view.draw(s.stT,None,False);X=(s.stT[K]*B[...,None]).sum(1);l=(X-s.O)@s.F;C=np.zeros((len(P),3),np.float32);tag=np.array([t for t,_ in s.st])[s.stag[K]];uv=scene.project(X)[0]
        rng=np.random.default_rng(1)
        for t in np.unique(tag):
            i=tag==t;x=l[i];q=uv[i]
            if t in('table','wall'):
                I=s.table if t=='table' else s.wall
                if t=='wall':q[:,1]=np.minimum(q[:,1],s.yb-6)
                else:q[:,1]=np.maximum(q[:,1],s.yb+4)
                out=np.hypot(np.maximum(np.maximum(-q[:,0],q[:,0]-W),0),np.maximum(np.maximum(-q[:,1],q[:,1]-H),0));q=np.stack([np.clip(q[:,0],2,W-3),np.clip(q[:,1],2,H-3)],1)
                far=np.clip(out/60,0,1)[:,None];c=sample(I,q)*(1-far)+far*sample(cv2.GaussianBlur(I,(0,0),70),q)
                if t=='table': # contact shadow of the oven
                    du=np.maximum(np.maximum(-x[:,0],x[:,0]-scene.Wt),0);dv=np.maximum(np.maximum(x[:,1],-.335-x[:,1]),0);r=np.hypot(du,dv);c=c*(1-.38*np.exp(-r/.018)-.1*np.exp(-r/.08))[:,None]
            elif t in('front','top'):c=sample(s.clean,q)
            elif t=='sideR':c=np.array([128,134,136])*(1-.25*np.clip(-x[:,1]/.33,0,1))[:,None]
            elif t in('sideL','back'):c=np.array([132,138,139])*(.86+.14*x[:,2]/scene.Hd)[:,None]
            elif t=='seam':c=np.tile([112.,114,117],(len(x),1))
            elif t=='rim':c=np.array([122,117,120])*(.86+.2*x[:,2]/scene.Hd)[:,None]
            elif t=='slot':c=np.tile([14.,12,12],(len(x),1))
            else:c=s.cavity(t,x)
            C[i]=c
        I=np.tile(np.float32([128,130,132]),(view.h*view.w,1));I[P]=C;zb=np.full(view.h*view.w,np.inf);zb[P]=Z;tg=np.zeros(view.h*view.w,bool);tg[P]=np.isin(tag,['rim','slot','cfloor','cwall','cright','seam']);tb=np.zeros(view.h*view.w,bool);tb[P]=tag=='table'
        XT=np.zeros((view.h*view.w,3),np.float32);XT[P]=l;return I.reshape(view.h,view.w,3),zb,tg.reshape(view.h,view.w),tb.reshape(view.h,view.w),XT.reshape(view.h,view.w,3)
    def cavity(s,t,x):
        b=np.array([74.,88,124]);g=np.array([112.,134,184])
        if t=='cfloor':
            u,v=x[:,0]-.176,x[:,1]+.147;r=np.hypot(u,v);k=np.clip(.75+.30*(x[:,1]+.27)/.25,.6,1.08);c=(b*1.14)[None]*k[:,None]
            for r0,w,a in((.082,.0035,.42),(.1175,.0018,.13)):c=c*(1-a*np.exp(-((r-r0)/w)**2))[:,None]
            c=c*(1+.1*np.exp(-((r-.110)/.006)**2))[:,None];hub=np.exp(-((r)/.012)**2);c=c+hub[:,None]*np.array([40,45,50]);return np.clip(c,0,255)
        if t=='cright':
            y=(x[:,2]-.04)/.175;c=b[None]*(.95+.25*y)[:,None];lamp=np.clip((.055+x[:,1]+0)/.008,0,1)*np.clip((x[:,2]-.145)/.02,0,1)*np.clip((-.024-x[:,1])/.004,0,1);return c*(1-lamp[:,None])+lamp[:,None]*np.array([215,238,250])
        left=np.clip(1-(x[:,0]-.037)/.09,0,1);return np.clip((b*.98)[None]*(1-left[:,None])+(g*.86)[None]*left[:,None],0,255)*(.9+.15*np.clip((x[:,2]-.04)/.17,0,1))[:,None]
    # --- door -------------------------------------------------------------------------------------------------------------
    def door_tris(s,st):
        o,A=S.door_frame(s.m,st);Wd,Hd,t=scene.Wd,scene.Hd,scene.Td;c=.0045;h=np.array([scene.HS,scene.HD,0]);T=[];G=[]
        def q(tag,P):
            P=np.array(P,float)-h;T.extend([[P[0],P[1],P[2]],[P[0],P[2],P[3]]]);G.extend([tag]*2)
        q('df',[[c,0,c],[Wd-c,0,c],[Wd-c,0,Hd-c],[c,0,Hd-c]])
        for a,b in(((c,c),(Wd-c,c)),((Wd-c,c),(Wd-c,Hd-c)),((Wd-c,Hd-c),(c,Hd-c)),((c,Hd-c),(c,c))):
            f=lambda p:(0 if p[0]<=c else Wd,0 if p[1]<=c else Hd);A0,B0=f(a),f(b);q('de',[[a[0],0,a[1]],[b[0],0,b[1]],[B0[0],c,B0[1]],[A0[0],c,A0[1]]]);q('ds',[[A0[0],c,A0[1]],[B0[0],c,B0[1]],[B0[0],t,B0[1]],[A0[0],t,A0[1]]])
        q('db',[[0,t,0],[Wd,t,0],[Wd,t,Hd],[0,t,Hd]]);q('dw',[[.05,t+.0005,.055],[.30,t+.0005,.055],[.30,t+.0005,.195],[.05,t+.0005,.195]])
        for z in(.176,.098):
            for P in([[Wd-.012,t,z-.004],[Wd-.012,t+.022,z-.004],[Wd-.012,t+.022,z+.005],[Wd-.012,t,z+.005]],[[Wd-.012,t+.016,z-.010],[Wd-.012,t+.022,z-.010],[Wd-.012,t+.022,z+.005],[Wd-.012,t+.016,z+.005]],[[Wd-.017,t,z+.005],[Wd-.012,t,z+.005],[Wd-.012,t+.022,z+.005],[Wd-.017,t+.022,z+.005]]):q('hook',P)
        T=np.array(T);return o+T@A.T,T+h,G,A
    def door_colour(s,tag,x,X,A,eye,th,light):
        """x: local (right, inward, up). The front takes the colours the first frame shows on the shut door"""
        Lc=s.loc(x*[1,-1,1]);op=np.clip(np.degrees(th)/66,0,1);n=len(x);C=np.zeros((n,3),np.float32)
        for t in set(tag):
            i=tag==t;xx=x[i]
            if t in('df','de'):
                xx=xx.copy();xx[:,1]=0;xx[:,0]=np.clip(xx[:,0],.004,scene.Wd-.004);xx[:,2]=np.clip(xx[:,2],.004,scene.Hd-.004);c=sample(s.clean,scene.project(s.loc(xx*[1,-1,1]))[0]).astype(np.float32)
                w=np.clip(np.minimum(np.minimum(xx[:,0]-.0595,.2915-xx[:,0]),np.minimum(xx[:,2]-.066,.1853-xx[:,2]))/.003,0,1)[:,None]
                if light>0:
                    r=np.hypot((xx[:,0]-.176)/.085,(xx[:,2]-.115)/.04);ring=np.exp(-((r-1)/.09)**2);near=np.exp(-np.degrees(th)/14);c=c*(1-w)+w*(c*(1-.35*light*near)+light*near*np.array([17,25,47])*(1-.35*ring[:,None]))
                oo=min(1,op*2);c=c*(1-.08*op)*(1-.35*w*oo)+w*oo*np.array([34,38,41])+(1-w)*op*np.array([5,2,-3])
                if t=='de':c=c*(.90 if op>.02 else 1)
            elif t=='ds':
                nrm=np.zeros((i.sum(),3));e=1e-4;top=xx[:,2]>scene.Hd-e;fr=xx[:,0]>scene.Wd-e;c=np.where(top[:,None],np.array([152,157,158])-18*op,np.where(fr[:,None],np.array([126,130,131])-12*op,[96,100,100])).astype(np.float32)
                if op<.02:
                    q=sample(s.clean,scene.project(Lc[i])[0]);c=np.where(top[:,None],q,c)
            elif t=='db':c=np.tile([118.,120,124],(i.sum(),1))
            elif t=='dw':c=np.tile([38.,36,36],(i.sum(),1))
            else:c=np.tile([22.,22,24],(i.sum(),1))
            C[i]=c
        return C
    def dynamic_layer(s,view,st,zb,light,door=True):
        T=[];N=[];M=[];names=list(s.robot)
        for n in names:
            t,nn,mat=s.place(n,st);q,z=view.proj(t.reshape(-1,3))
            if z.max()<.05 or ((q[:,0].max()<0) or q[:,0].min()>view.w or q[:,1].min()>view.h or q[:,1].max()<0):continue
            T.append(t);N.append(nn);M+= [mat]*len(t)
        dT,dL,dG,A=s.door_tris(st);nr=len(M);dT=dT if door else dT[:0];T=np.concatenate(T+[dT]) if T else dT;q,z=view.proj(T)
        a,b,c=q[:,0],q[:,1],q[:,2];ar=(b[:,0]-a[:,0])*(c[:,1]-a[:,1])-(b[:,1]-a[:,1])*(c[:,0]-a[:,0]);keep=np.ones(len(T),bool);keep[:nr]=ar[:nr]<0;ix=np.nonzero(keep)[0]
        P,K,B,Z=raster(q[ix],z[ix],view.w,view.h,zb,False);K=ix[K];X=(T[K]*B[...,None]).sum(1);C=np.zeros((len(P),3),np.float32);r=K<nr
        if r.any():
            Nn=(np.concatenate(N)[K[r]]*B[r][...,None]).sum(1);Nn/=np.linalg.norm(Nn,axis=1)[:,None]+1e-9;u,inv=np.unique(np.array(M),return_inverse=True);mk=inv[K[r]];g=lambda j:np.array([MAT[q][j] for q in u],float)[mk]
            C[r]=shade(g(0),g(1),g(2),g(3),g(4),Nn,X[r],view.p,s.up)
        d=~r
        if d.any():C[d]=s.door_colour(np.array(dG)[K[d]-nr],(dL[K[d]-nr]*B[d][...,None]).sum(1),X[d],A,view.p,st['door'],light)
        I=np.zeros((view.h*view.w,3),np.float32);a=np.zeros(view.h*view.w,np.float32);I[P]=np.clip(C,0,255);a[P]=1;return I.reshape(view.h,view.w,3),a.reshape(view.h,view.w)
    def shut_picture(s,light):
        """recorded view with the door shut: first frame without robot, and the glow of the lamp behind the window"""
        if light<.01:return s.clean
        if not hasattr(s,'win'):
            v,u=np.mgrid[0:H,0:W];d=np.stack([(u-s.cam.c[1])/s.cam.c[0],(v-s.cam.c[2])/s.cam.c[0],np.ones_like(u,float)],-1)@s.cam.R;n=s.F[:,1];t=((s.O-s.cam.p)@n)/(d@n);x=(s.cam.p+d*t[...,None]-s.O)@s.F
            w=np.clip(np.minimum(np.minimum(x[...,0]-.0595,.2915-x[...,0]),np.minimum(x[...,2]-.066,.1853-x[...,2]))/.003,0,1);r=np.hypot((x[...,0]-.176)/.085,(x[...,2]-.115)/.04);s.win=(w[...,None],1-.35*np.exp(-((r-1)/.09)**2)[...,None])
        w,ring=s.win;return s.clean*(1-.35*light*w)+w*light*np.array([17,25,47])*ring
    def shadow(s,view,st,sig):
        """soft shadow of robot and open door on the table under the overhead light"""
        M=np.zeros((view.h//view.ss,view.w//view.ss),np.uint8);n=s.up;L=LIGHT/(LIGHT@n);k=1/view.ss
        def cast(X,v):
            h=((X-s.O)@n)[:,None];X=X-h*L;q,z=view.proj(X)
            if z.min()>.05:cv2.fillConvexPoly(M,cv2.convexHull((np.clip(q*k,-4000,4000)*16).astype(np.int32)),v,cv2.LINE_8,4)
        for nme in s.robot:
            if 'screw' in nme or 'wire' in nme:continue
            cast(s.place(nme,st)[0].reshape(-1,3),255)
        if st['door']>.03:cast(S.door_quad(s.m,st),255)
        return cv2.GaussianBlur(M.astype(np.float32)/255,(0,0),sig)
def novel_view(w):
    """from the hinge side, higher and further back"""
    tgt=w.loc([.22,.12,.09]);eye=w.loc([-.40,.62,.62]);f=tgt-eye;f/=np.linalg.norm(f);r=np.cross(f,w.up);r/=np.linalg.norm(r);d=np.cross(f,r);R=np.stack([r,d,f]);return View([455,320,240,*Ro.from_matrix(R@scene.BASE.T).as_rotvec(),*eye])
def render(m,meshes,sim,first,mk,pose,OUT,frames=None):
    w=World(m,meshes,first,mk,pose,sim[0]);views={'camera':w.cam,'novel':novel_view(w)};lay={}
    down=lambda I:cv2.resize(I,(W,H),interpolation=cv2.INTER_AREA)
    for n,v in views.items():
        I,zb,cav,tab,XT=w.static_layer(v)
        if n=='camera':
            a=down(cav.astype(np.float32))[...,None];base=w.clean*(1-a)+down(I*cav[...,None])/np.maximum(a,1e-3)*a;q=scene.project(scene.closed_corners(pose))[0];g=np.zeros((H,W),np.uint8);cv2.fillConvexPoly(g,cv2.convexHull(np.round(q).astype(np.int32)),1);g=cv2.dilate(g,np.ones((5,5),np.uint8));g=(down(tab.astype(np.float32))*g)[...,None];base=base*(1-g)+down(I)*g
        else:base=down(I)
        x=XT[::SS,::SS];tb=down(tab.astype(np.float32));glow=tb*np.exp(-np.maximum(x[...,1]-.02,0)/.22)*np.clip((x[...,0]-.0)/.12,0,1)*np.clip((.50-x[...,0])/.14,0,1);lay[n]=(base,zb,tb[...,None],cv2.GaussianBlur(glow,(0,0),5)[...,None])
    wr={n:imageio_ffmpeg.write_frames(os.path.join(OUT,n+'.mp4'),(W,H),fps=10,quality=8,macro_block_size=16,output_params=['-threads','1']) for n in views} if frames is None else {}
    for q in wr.values():q.send(None)
    s0={n:w.shadow(v,sim[0],11) for n,v in views.items()};outs=[];light=0.
    for i,st in enumerate(sim):
        on=1. if (not st['caught'] or st['button']>.004) else 0.;light+=.6*(on-light)
        if frames is not None and i not in frames:continue
        for n,v in views.items():
            base,zb,tb,gl=lay[n];shut=n=='camera' and st['door']<.004;I,a=w.dynamic_layer(v,st,zb,light,not shut)
            if shut:base=w.shut_picture(light)
            a1=down(a)[...,None];I=down(I*a[...,None])
            op=np.clip(np.degrees(st['door'])/40,0,1);sh=w.shadow(v,st,11)[...,None];ref=s0[n][...,None]*0
            B=base*(1-.24*tb*np.clip(sh-ref,0,1));B=B*(1-gl*op*np.array([.40,.31,.13]))
            F=np.clip(B*(1-a1)+I,0,255).astype(np.uint8)
            if n in wr:wr[n].send(F[...,::-1].copy())
            else:outs.append(F)
    for q in wr.values():q.close()
    return outs
