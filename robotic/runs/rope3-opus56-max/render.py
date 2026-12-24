"""camera.mp4 / novel.mp4. The static scene is rebuilt from IN/first.png only: counter, paper and walls are planes that get
the picture projected on them; what the arm and the rope hide in it is filled with synthesised granite / paper / wall.
Arm, rope and bead are drawn by MuJoCo (or, without OpenGL, by a small painter on the CPU)."""
import os,io,numpy as np,cv2
from scene import *
from silhouette import fk,box,PARTS,W,H,rotm
from physics import FIX_F,MOV_F,finger,mat2quat,vec
WHITE='.93 .92 .95 1'; CREAM='.90 .90 .87 1'; BLACK='.05 .05 .055 1'; GREEN='.33 .50 .07 1'; ROPE='.72 .71 .50 1'; TUFT='.74 .735 .57 1'; BEAD='.17 .17 .165 1'; PCB='.05 .36 .22 1'; STEEL='.45 .42 .40 1'
def wedge(F,hw): return ('mesh',finger(F,0))
TRI_F=np.array([[.0099,-.1056,-.0053],[.0304,-.0575,-.0095],[.0159,-.052,-.0101]]); TRI_M=np.array([[-.0111,-.0792,.0053],[-.0074,-.0291,.0096],[.0063,-.0305,.0095]])
# visual arm: body, type, size / vertices, position, euler, colour
ARM=[
 ('Base','box',(.028,.052,.006),(-.0,.012,.006),(0,0,0),CREAM),('Base','box',(.026,.030,.024),(0,-.034,.036),(0,0,0),CREAM),('Base','box',(.030,.014,.020),(0,.020,.045),(0,0,0),CREAM),('Base','box',(.012,.022,.012),(.0,-.010,.030),(0,0,0),BLACK),
 ('Base','box',(.012,.012,.007),(-.036,-.030,.007),(0,0,0),PCB),('Base','box',(.012,.012,.007),(-.036,.040,.007),(0,0,0),PCB),
 ('Rotation_Pitch','box',(.026,.016,.022),(0,.068,.028),(0,0,0),WHITE),('Rotation_Pitch','box',(.0125,.0225,.018),(0,.1025,.0306),(0,0,0),BLACK),
 ('Upper_Arm','box',(.005,.066,.017),(-.0215,.056,.012),(0.24,0,0),WHITE),('Upper_Arm','box',(.005,.066,.017),(.0215,.056,.012),(0.24,0,0),WHITE),('Upper_Arm','box',(.022,.032,.010),(0,.055,.014),(0.24,0,0),WHITE),('Upper_Arm','box',(.0125,.0225,.018),(0,.106,.026),(0,0,0),BLACK),
 ('Lower_Arm','box',(.005,.016,.072),(-.0215,.001,.066),(0,0,0),WHITE),('Lower_Arm','box',(.005,.016,.072),(.0215,.001,.066),(0,0,0),WHITE),('Lower_Arm','box',(.022,.010,.034),(0,.001,.060),(0,0,0),WHITE),('Lower_Arm','box',(.0125,.018,.0225),(0,.002,.122),(0,0,0),BLACK),
 ('Wrist','box',(.0225,.0225,.0125),(0,-.030,0),(0,0,0),BLACK),('Wrist','box',(.0245,.026,.003),(0,-.028,-.0145),(0,0,0),WHITE),('Wrist','box',(.0245,.003,.0155),(0,-.0535,0),(0,0,0),WHITE),('Wrist','box',(.003,.026,.0155),(.0245,-.028,0),(0,0,0),WHITE),('Wrist','box',(.003,.026,.0155),(-.0245,-.028,0),(0,0,0),WHITE),
 ('Fixed_Jaw','box',(.0385,.0022,.0155),(-.0035,-.0022,0),(0,0,0),WHITE),('Fixed_Jaw','box',(.0140,.0215,.0150),(.0205,-.0235,0),(0,0,0),WHITE),('Fixed_Jaw','mesh',np.vstack([box([.0205,-.045,0],[.0140,.0005,.0150]),box([.0230,-.0560,0],[.0098,.0005,.0098])]),(0,0,0),(0,0,0),WHITE),
 ('Fixed_Jaw','box',(.0205,.0180,.0115),(-.0165,-.0235,.0035),(0,0,0),BLACK),('Fixed_Jaw','mesh',finger(FIX_F,0),(0,0,0),(0,0,0),WHITE),('Fixed_Jaw','tri',TRI_F,None,None,GREEN),('Fixed_Jaw','tri',TRI_F*[1,1,-1],None,None,GREEN),
 ('Moving_Jaw','cylinder',(.0112,.0026),(0,0,.0150),(0,0,0),WHITE),('Moving_Jaw','mesh',np.vstack([box([0,-.004,.0150],[.0112,.004,.0026]),box([.0005,-.0215,.0135],[.0088,.0005,.0040])]),(0,0,0),(0,0,0),WHITE),('Moving_Jaw','mesh',np.vstack([box([.0005,-.0205,.0060],[.0088,.0005,.0115]),box([.0003,-.0295,0],[.0084,.0005,.0095])]),(0,0,0),(0,0,0),WHITE),
 ('Moving_Jaw','mesh',finger(MOV_F,0),(0,0,0),(0,0,0),WHITE),('Moving_Jaw','tri',TRI_M,None,None,GREEN),('Moving_Jaw','tri',TRI_M*[1,1,-1],None,None,GREEN),
]+[('Moving_Jaw','cylinder',(.0019,.0004),(.0062*np.cos(a),.0062*np.sin(a),.0178),(0,0,0),STEEL) for a in (.785,2.356,3.927,5.498)]+[('Rotation_Pitch','cylinder',(.0014,.0004),(x,y,.0502),(0,0,0),STEEL) for x in (-.012,-.004,.004,.012) for y in (.061,.074)]
STATIC=('Base',)
def undist_map(s):
    """remap tables from a centred pinhole picture (focal s*f) to the recorded camera"""
    g=np.mgrid[0:H,0:W]; r=rays(np.stack([g[1].ravel(),g[0].ravel()],1))@Rcw.T; x,y=r[:,0],r[:,1]; f=C['f']*s; w2=int(np.ceil(np.abs(x).max()*f*2/8+2)*8); h2=int(np.ceil(np.abs(y).max()*f*2/8+2)*8)
    return (x*f+w2/2-.5).reshape(H,W).astype(np.float32),(y*f+h2/2-.5).reshape(H,W).astype(np.float32),w2,h2
# ---------------------------------------------------------------- static scene from the first frame
RES=.00125; X0,X1,Y0,Y1=-.62,.62,-.80,.42
def tex_uv(P): return (P[...,0]-X0)/RES,(Y1-P[...,1])/RES
def plane_quads():
    """walls behind the counter from their edges in the picture (static camera, static scene)"""
    a,b,c=[on_plane(np.array([p],float),np.zeros(1))[0] for p in ((203,127),(323,92),(640,131))]; return a,b,c
def quilt(src,ok,shape,rng,n=56,ov=14):
    """granite texture from random patches of the visible counter"""
    out=np.zeros(shape+(3,),np.float32); wt=np.zeros(shape+(1,),np.float32); I=cv2.integral(ok.astype(np.uint8)); s=I[n:,n:]-I[:-n,n:]-I[n:,:-n]+I[:-n,:-n]; ys,xs=np.nonzero(s==n*n)
    if not len(ys): m=np.median(src[ok],0) if ok.any() else np.array([120,125,130]); out[:]=m; return out
    r=np.minimum(np.arange(n)+1,n-np.arange(n))/ov; r=np.clip(r,0,1)**2; w=np.outer(r,r)[...,None].astype(np.float32)
    for y in range(-ov,shape[0],n-ov):
        for x in range(-ov,shape[1],n-ov):
            k=rng.integers(len(ys)); p=src[ys[k]:ys[k]+n,xs[k]:xs[k]+n]; p=p[:,::-1] if rng.random()<.5 else p; y0,x0=max(y,0),max(x,0); y1,x1=min(y+n,shape[0]),min(x+n,shape[1]); a=(slice(y0-y,y1-y),slice(x0-x,x1-x)); out[y0:y1,x0:x1]+=p[a]*w[a]; wt[y0:y1,x0:x1]+=w[a]
    return out/np.maximum(wt,1e-6)
class Static:
    """clean plate and textures"""
    def __init__(s,img,mask,armmask,basemask):
        rng=np.random.default_rng(0); hole=(cv2.dilate(armmask.astype(np.uint8),np.ones((13,13),np.uint8))>0)|(cv2.dilate(mask.astype(np.uint8),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(31,31)))>0); h,w=int((Y1-Y0)/RES),int((X1-X0)/RES)
        g=np.mgrid[0:h,0:w]; P=np.stack([X0+(g[1]+.5)*RES,Y1-(g[0]+.5)*RES,np.zeros((h,w))],-1).reshape(-1,3); uv,z=project(P); uv=uv.reshape(h,w,2).astype(np.float32); z=z.reshape(h,w)
        bad=(hole|basemask).astype(np.uint8); T=cv2.remap(img,uv[...,0],uv[...,1],cv2.INTER_LINEAR).astype(np.float32); a,b,c=plane_quads()
        def side(p,q): n=np.array([-(q-p)[1],(q-p)[0]]); d=((P[:,:2]-p[:2])@n).reshape(h,w); e=((EYE-p)[:2]@n); return d*np.sign(e)>0
        front=side(a,b)&side(b,c); ok=(uv[...,0]>2)&(uv[...,0]<W-3)&(uv[...,1]>2)&(uv[...,1]<H-3)&(z>.05)&front&(cv2.remap(bad,uv[...,0],uv[...,1],cv2.INTER_NEAREST,borderValue=1)==0)
        pp=np.array(C['paper'])[:,:2]; pu=np.stack(tex_uv(np.c_[pp,np.zeros(4)]),1); pm=np.zeros((h,w),np.uint8); cv2.fillConvexPoly(pm,np.round(pu).astype(np.int32),1); pin=cv2.erode(pm,np.ones((5,5),np.uint8))>0; pout=cv2.dilate(pm,np.ones((13,13),np.uint8))>0
        blue=lambda t:(t[...,0]>t[...,2]*1.5)&(t[...,0]>70); near=ok&~pout&(z<.42)&~cv2.dilate(blue(T).astype(np.uint8),np.ones((9,9),np.uint8)).astype(bool)
        G=quilt(T,near,(h,w),rng); fill=np.where(ok[...,None],T,G)
        # paper: hidden parts take the colour of the same ruled line
        M=cv2.getPerspectiveTransform(np.float32([[0,0],[260,0],[260,350],[0,350]]),pu.astype(np.float32)); pr=cv2.warpPerspective(T,M,(260,350),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP); pk=cv2.warpPerspective(ok.astype(np.uint8),M,(260,350),flags=cv2.INTER_NEAREST|cv2.WARP_INVERSE_MAP)>0
        line=np.array([np.median(pr[i][pk[i]],0) if pk[i].sum()>20 else [np.nan]*3 for i in range(350)]); med=np.nanmedian(line,0); line=np.where(np.isnan(line),med,line); pr=np.where(pk[...,None],pr,line[:,None]); s.paper=pr
        back=cv2.warpPerspective(pr.astype(np.float32),M,(w,h),flags=cv2.INTER_LINEAR); fill=np.where((pin&~ok)[...,None],back,fill); s.table=np.clip(fill,0,255).astype(np.uint8); s.corners=(a,b,c)
        # clean plate in the picture
        plate=img.astype(np.float32); vv,uu=np.nonzero(hole); r=rays(np.stack([uu,vv],1)); t=-EYE[2]/np.where(r[:,2]<-1e-4,r[:,2],-1e-4); Q=EYE+r*t[:,None]
        def sd(p,q): n=np.array([-(q-p)[1],(q-p)[0]]); return ((Q[:,:2]-p[:2])@n)*np.sign((EYE-p)[:2]@n)>0
        on=(r[:,2]<-1e-4)&sd(a,b)&sd(b,c); small=cv2.resize(img,(W//4,H//4),interpolation=cv2.INTER_AREA); wallhole=hole.copy(); tab=np.zeros((H,W),bool); tab[vv[on],uu[on]]=True
        wm=cv2.resize((wallhole|basemask).astype(np.uint8),(W//4,H//4),interpolation=cv2.INTER_NEAREST); inp=cv2.resize(cv2.GaussianBlur(cv2.inpaint(small,wm,9,cv2.INPAINT_TELEA),(0,0),3),(W,H),interpolation=cv2.INTER_CUBIC).astype(np.float32)
        # wall: smooth colour fitted to the visible bright wall; the granite strip behind the counter is filled from its neighbours
        gy,gx=np.mgrid[0:H,0:W]; ra=rays(np.stack([gx.ravel(),gy.ravel()],1)); ta=-EYE[2]/np.where(ra[:,2]<-1e-4,ra[:,2],-1e-4); QA=EYE+ra*ta[:,None]
        sa=lambda p,q:((QA[:,:2]-p[:2])@np.array([-(q-p)[1],(q-p)[0]]))*np.sign((EYE-p)[:2]@np.array([-(q-p)[1],(q-p)[0]]))>0
        table=((ra[:,2]<-1e-4)&sa(a,b)&sa(b,c)).reshape(H,W); e_=np.linspace(0,1,40)[:,None]; c_=c+(c-b)*1.2; l_=b+(c_-b)*e_; V_,z_=project(np.vstack([l_,(l_+[0,0,.115])[::-1]])); strip=np.zeros((H,W),np.uint8); cv2.fillPoly(strip,[np.int32(np.clip(V_,-3000,3000))],1); strip=strip>0
        seen=~cv2.dilate((hole|basemask).astype(np.uint8),np.ones((9,9),np.uint8)).astype(bool)&~table&~strip&(img.min(2)>150)&(gy<140)
        if seen.sum()>800:
            f3=lambda x,y:np.stack([np.ones(len(x)),x/W,y/H],1).astype(float); fit_,*_r=np.linalg.lstsq(f3(gx[seen],gy[seen]),img[seen].astype(float),rcond=None); w_=hole&~table&~strip; inp[w_]=np.clip(f3(gx[w_],gy[w_])@fit_,120,235)
        plate[hole]=inp[hole]+rng.normal(0,1.2,(hole.sum(),3)); x,y=tex_uv(Q[on]); f_=cv2.remap(s.table,x.astype(np.float32)[None],y.astype(np.float32)[None],cv2.INTER_AREA if 0 else cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)[0].astype(np.float32); plate[vv[on],uu[on]]=f_
        al=cv2.GaussianBlur((cv2.erode(hole.astype(np.uint8),np.ones((5,5),np.uint8))).astype(np.float32),(0,0),2)[...,None]; al=np.where(cv2.dilate((mask|armmask).astype(np.uint8),np.ones((5,5),np.uint8))[...,None]>0,1,al); s.plate=np.clip(plate*al+img*(1-al),0,255); s.hole=hole
# ---------------------------------------------------------------- moving things
def rope_shapes(X,K,sr=2):
    """smooth tube through the nodes, two loops per knot, frayed ends: list of (type, a, b, radius, colour)"""
    from scipy.interpolate import CubicSpline
    s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(X,axis=0),axis=1))]; cs=CubicSpline(s,X); n=len(X)-1; out=[]; k=[i for i,a in enumerate(K) if a=='k']; a0,b0=s[k[0]],s[k[-1]+1]; t=np.linspace(a0,b0,72); Y=cs(t)
    for i in range(len(t)-1): out.append(('capsule',Y[i],Y[i+1],.0028,ROPE))
    for j in k:
        c=(X[j]+X[j+1])/2; d=X[j+1]-X[j]; d/=np.linalg.norm(d); u=np.cross(d,[0,0,1.]); u=u/np.linalg.norm(u) if np.linalg.norm(u)>.1 else np.array([1.,0,0]); v=np.cross(d,u)
        for sg in (-1,1):
            ph=np.linspace(0,2*np.pi,11); R=c+np.outer(np.cos(ph),u)*.0046+np.outer(np.sin(ph),v)*.0044+np.outer(.0026*sg+.0018*np.sin(ph+sg),d)
            for i in range(10): out.append(('capsule',R[i],R[i+1],.0027,ROPE))
    rng=np.random.default_rng(3)
    for e,m in ((0,k[0]),(n,k[-1]+1)):
        a,b=X[m],X[e]; d=b-a; L=np.linalg.norm(d); d/=L; u=np.cross(d,[.3,.5,.8]); u/=np.linalg.norm(u); v=np.cross(d,u); out.append(('capsule',a,a+d*L*.75,.0046,TUFT))
        for i in range(12): ph=i*2.4; q=np.sqrt((i+.5)/12)*.0052; o=u*np.cos(ph)*q+v*np.sin(ph)*q; out.append(('capsule',a+d*L*.35+o*.5,b+o+d*(.003*rng.random()),.0017,TUFT))
    return out
def bead_mesh(P):
    """hexagonal nut with a round hole"""
    n=24; t=np.arange(n)*2*np.pi/n; ro=P['bead_ro']/np.cos((t+np.pi/6)%(np.pi/3)-np.pi/6); ro=np.minimum(ro,P['bead_ro']*1.09); ri=P['hole']*.96; w=P['bead_w']; V=[]
    for x,r in ((-w,ro),(w,ro),(-w,np.full(n,ri)),(w,np.full(n,ri))): V+=[[x,a*np.cos(b),a*np.sin(b)] for a,b in zip(r,t)]
    F=[]
    for i in range(n):
        j=(i+1)%n; a,b,c,d=i,j,n+i,n+j; F+=[[a,b,d],[a,d,c]]; e,f,g,h=2*n+i,2*n+j,3*n+i,3*n+j; F+=[[e,h,f],[e,g,h],[a,e,f],[a,f,b],[c,d,h],[c,h,g]]
    return np.array(V),np.array(F)
class GL:
    def __init__(s,P,K,st,X):
        import mujoco; s.mj=mujoco; s.K=K; s.mx,s.my,s.w2,s.h2=undist_map(1.25); bv,bf=bead_mesh(P); a,b,c=st.corners; assets={}; A='';G='';n=0
        for body,ty,sz,pos,eu,col in ARM: pass
        def geoms(name):
            o=''; nonlocal A,n
            for body,ty,sz,pos,eu,col in ARM:
                if body!=name: continue
                grp=4 if body in STATIC else 1
                if ty=='mesh': A+=f'<mesh name="m{n}" vertex="{vec(sz)}"/>'; o+=f'<geom type="mesh" mesh="m{n}" rgba="{col}" group="{grp}"/>'
                elif ty=='tri':
                    d=np.cross(sz[1]-sz[0],sz[2]-sz[0]); d/=np.linalg.norm(d); A+=f'<mesh name="m{n}" vertex="{vec(np.vstack([sz-d*.0004,sz+d*.0004]))}"/>'; o+=f'<geom type="mesh" mesh="m{n}" rgba="{col}" group="{grp}"/>'
                else: o+=f'<geom type="{ty}" size="{vec(sz)}" pos="{vec(pos)}" euler="{vec(eu)}" rgba="{col}" group="{grp}"/>'
                n+=1
            return o
        arm='';end='';ax={0:'1 0 0',1:'0 1 0',2:'0 0 1'}
        for name,pos,q,x in CHAIN: arm+=f'<body name="{name}" pos="{vec(pos)}" quat="{vec(q)}"><inertial pos="0 0 0" mass="1" diaginertia=".01 .01 .01"/><joint axis="{ax[x]}"/>'+geoms(name); end+='</body>'
        s.nr=len(rope_shapes(X,K)); rope=''.join(f'<geom name="r{i}" type="capsule" size=".003 .004" rgba="{q[4]}" group="1"/>' for i,q in enumerate(rope_shapes(X,K)))
        ok,png=cv2.imencode('.png',st.table); assets['table.png']=png.tobytes(); up=.115
        def wall(p,q,z0,z1,nm,col): d=q-p; L=np.linalg.norm(d[:2]); u=np.array([d[0],d[1],0])/L; nn=np.cross(u,[0,0,1]); m=(p+q)/2; nn=nn if (EYE-m)@nn>0 else -nn; m=m-nn*.01; return f'<geom name="{nm}" type="box" size="{L/2:.4f} .01 {(z1-z0)/2:.4f}" pos="{m[0]:.4f} {m[1]:.4f} {(z0+z1)/2:.4f}" euler="0 0 {np.arctan2(u[1],u[0]):.5f}" {col} group="3"/>'
        a2=a+(a-b)*2.5; c2=c+(c-b)*1.2; gr=cv2.imencode('.png',st.table[:260,:520])[1].tobytes(); assets['gr.png']=gr
        walls=wall(a2,b,0,.7,'wl','rgba=".80 .80 .84 1"')+wall(b,c2,0,up,'bs','material="granite"')+wall(b,c2,up,.7,'wb','rgba=".83 .83 .87 1"')
        A+='<texture type="skybox" builtin="gradient" rgb1=".84 .84 .88" rgb2=".72 .72 .75" width="64" height="64"/>'+f'<mesh name="bead" vertex="{vec(bv)}" face="{" ".join(map(str,bf.ravel()))}" inertia="shell"/><texture name="table" type="2d" file="table.png"/><material name="table" texture="table" texrepeat="1 1" texuniform="false" specular="0.15" shininess=".3" reflectance="0"/><texture name="gr" type="2d" file="gr.png"/><material name="granite" texture="gr" texrepeat="2 1" specular=".1"/><material name="gray" rgba=".62 .62 .62 1" specular="0"/>'
        fovy=np.rad2deg(2*np.arctan(s.h2/2/(C['f']*1.25))); R=Rcw; e2=np.array([-.34,-.78,.44]); t2=np.array([.03,-.20,.04]); z=(e2-t2)/np.linalg.norm(e2-t2); x=np.cross([0,0,1],z); x/=np.linalg.norm(x); y=np.cross(z,x)
        xml=f'''<mujoco><compiler angle="radian"/><visual><global offwidth="{s.w2}" offheight="{max(s.h2,720)}"/><quality shadowsize="4096" offsamples="4"/><headlight ambient=".52 .52 .53" diffuse=".22 .22 .22" specular="0 0 0"/><map znear=".01" zfar="6" shadowclip="1"/></visual><statistic center="0 -.25 .1" extent="1"/>
<asset>{A}</asset><worldbody><light pos="-.02 -.36 1.5" dir="0 .06 -1" directional="false" diffuse=".46 .46 .45" specular=".12 .12 .12" castshadow="true" cutoff="70" exponent="1"/>
<geom name="table" type="plane" size="{(X1-X0)/2} {(Y1-Y0)/2} .1" pos="{(X0+X1)/2} {(Y0+Y1)/2} 0" material="table" group="2"/><geom name="gray" type="plane" size="2 2 .1" pos="0 0 -.0002" material="gray" group="5"/>{walls}
<body name="base" pos="{vec(twb)}" quat="{vec(mat2quat(Rwb))}">{geoms('Base')}{arm+end}</body>{rope}<geom name="bead" type="mesh" mesh="bead" rgba="{BEAD}" group="1"/>
<camera name="real" pos="{vec(EYE)}" xyaxes="{vec(R[0])} {vec(-R[1])}" fovy="{fovy:.6f}"/><camera name="novel" pos="{vec(e2)}" xyaxes="{vec(x)} {vec(y)}" fovy="42"/></worldbody></mujoco>'''
        s.m=mujoco.MjModel.from_xml_string(xml,assets); s.d=mujoco.MjData(s.m); s.rid=np.array([s.m.geom(f'r{i}').id for i in range(s.nr)]); s.bid=s.m.geom('bead').id; s.r=mujoco.Renderer(s.m,s.h2,s.w2); s.n=mujoco.Renderer(s.m,600,800); s.opt={}; s.bg=None
        for nm,g in (('cam',(1,5)),('empty',(5,)),('base',(1,4,5)),('novel',(1,2,3,4))):
            o=mujoco.MjvOption(); o.geomgroup[:]=0; o.geomgroup[list(g)]=1; s.opt[nm]=o
        s.m.geom_sameframe[:]=0; s.bq=s.m.geom_quat[s.bid].copy(); s.bp=s.m.geom_pos[s.bid].copy(); s.gray0=None; s.P=P; s.st=st
    def pose(s,X,B,q):
        m,d=s.m,s.d; d.qpos[:]=q
        for g,(ty,a,b,r,c) in zip(s.rid,rope_shapes(X,s.K)):
            v=b-a; L=np.linalg.norm(v)+1e-9; m.geom_pos[g]=(a+b)/2; m.geom_size[g,:2]=r,L/2; z=np.array([0,0,1.]); w=np.cross(z,v/L); c_=v[2]/L; qq=np.r_[1+c_,w]; qq=np.array([0,1.,0,0]) if c_<-.99999 else qq/np.linalg.norm(qq); m.geom_quat[g]=qq; m.geom_rbound[g]=r+L
        Rb=quat2mat(B[3:]); m.geom_pos[s.bid]=B[:3]+Rb@s.bp; qn=np.zeros(4); s.mj.mju_mulQuat(qn,B[3:],s.bq); m.geom_quat[s.bid]=qn; s.mj.mj_kinematics(m,d); s.mj.mj_camlight(m,d)
    def shot(s,r,cam,opt,seg=False):
        r.update_scene(s.d,camera=cam,scene_option=s.opt[opt])
        if seg: r.enable_segmentation_rendering(); a=r.render(); r.disable_segmentation_rendering(); return a[...,0]
        return r.render()[...,::-1].astype(np.float32)
    def layers(s,opt='cam'):
        """picture of the moving things, their coverage and the shadow they throw, all in the recorded camera"""
        if s.gray0 is None: s.gray0=np.maximum(s.shot(s.r,'real','empty'),1)
        rgb=s.shot(s.r,'real',opt); sg=s.shot(s.r,'real',opt,True); obj=((sg>=0)&(sg!=s.m.geom('gray').id)).astype(np.float32); vis=(sg==s.m.geom('gray').id).astype(np.float32); ratio=np.clip((rgb/s.gray0).mean(2),.2,1.05)
        vis=cv2.erode(vis,np.ones((3,3),np.uint8)); ratio=cv2.GaussianBlur(ratio*vis,(0,0),1.6)/np.maximum(cv2.GaussianBlur(vis,(0,0),1.6),1e-3); ratio=np.where(cv2.GaussianBlur(vis,(0,0),1.6)>.05,ratio,1.); ratio=1-.62*(1-cv2.GaussianBlur(ratio,(0,0),4.5))
        f=lambda a:cv2.remap(a.astype(np.float32),s.mx,s.my,cv2.INTER_LINEAR); return f(rgb),f(cv2.GaussianBlur(obj,(3,3),0)),f(ratio)
    def novel(s): return cv2.resize(s.shot(s.n,'novel','novel'),(W,H),interpolation=cv2.INTER_AREA)
def arm_mask(q,which):
    """pixels covered by the drawn arm parts"""
    M=np.zeros((H,W),np.uint8); k=fk(q)
    for body,ty,sz,pos,eu,col in ARM:
        if (body in STATIC)!=(which=='base'): continue
        if ty in('mesh','tri'): V=np.asarray(sz)
        else: h=sz if ty=='box' else (sz[0],sz[0],sz[1]); V=box(pos,h,rotm(eu[0],0))
        R,p=k[body]; X=V@R.T+p; u,z=project(X)
        if (z>.03).all(): cv2.fillConvexPoly(M,cv2.convexHull(u.astype(np.float32)).round().astype(np.int32),1)
    return M>0
def _plate(self,X,B,q):
    """clean picture without arm and rope; parts of the arm's base that the arm hid are drawn"""
    st=self.st; p=st.plate.copy(); b=arm_mask(q,'base')&st.hole
    if b.any():
        self.pose(X,B,q); rgb=self.base_picture(); p[b]=rgb[b]
    return p
GL.plate=_plate
def _base_picture(s):
    m=s.m; g=s.opt['base'].geomgroup.copy(); s.opt['base'].geomgroup[:]=0; s.opt['base'].geomgroup[4]=1; s.opt['base'].geomgroup[5]=1; a=s.shot(s.r,'real','base'); s.opt['base'].geomgroup[:]=g; return cv2.remap(a,s.mx,s.my,cv2.INTER_LINEAR)
GL.base_picture=_base_picture
class Painter:
    """the same scene without OpenGL: flat shaded polygons and thick lines sorted by distance"""
    def __init__(s,P,K,st):
        from scipy.spatial import ConvexHull
        s.P=P; s.K=K; s.st=st; s.parts=[]; s.bv,s.bf=bead_mesh(P)
        for body,ty,sz,pos,eu,col in ARM:
            V=np.asarray(sz,float) if ty in('mesh','tri') else box(pos,sz if ty=='box' else (sz[0],sz[0],sz[1]),rotm(eu[0],0)); c=255*np.array([float(a) for a in col.split()[2::-1]])
            if ty=='tri': F=[np.array([0,1,2])]
            else:
                h=ConvexHull(V); g={}
                for f,e in zip(h.simplices,h.equations): g.setdefault(tuple(e.round(3)),set()).update(f)
                F=[]
                for e,f in g.items():            # merge the triangles of one flat side
                    f=np.array(sorted(f)); n=np.array(e[:3]); u=np.cross(n,[.3,.5,.8]); u/=np.linalg.norm(u); w=np.cross(n,u); d=V[f]-V[f].mean(0); F.append(f[np.argsort(np.arctan2(d@w,d@u))])
            s.parts.append((body,V,F,c))
        e=np.array([-.34,-.78,.44]); t=np.array([.03,-.20,.04]); z=(t-e)/np.linalg.norm(t-e); x=np.cross(z,[0,0,1]); x/=np.linalg.norm(x); s.nR=np.array([x,np.cross(z,x),z]); s.nE=e; s.nf=H/2/np.tan(np.deg2rad(21)); s.back=s.novel_back()
    def novel_project(s,X):
        Y=(np.asarray(X)-s.nE)@s.nR.T; z=np.maximum(Y[:,2],1e-3); return np.c_[Y[:,0]/z*s.nf+W/2,Y[:,1]/z*s.nf+H/2],Y[:,2]
    def novel_back(s):
        c=np.array([[X0,Y0,0],[X1,Y0,0],[X1,Y1,0],[X0,Y1,0]]); a=np.array([[.0,-.45,0],[.2,-.45,0],[.2,-.1,0],[0,-.1,0]]); u,_=s.novel_project(a); M=cv2.getPerspectiveTransform(np.float32(np.stack(tex_uv(a),1)),np.float32(u)); im=cv2.warpPerspective(s.st.table,M,(W,H),flags=cv2.INTER_AREA,borderMode=cv2.BORDER_REFLECT)
        p,q,r=s.st.corners; up=np.array([0,0,1.])
        for a_,b_,z0,z1,col in ((p+(p-q)*2.5,q,0,.7,(214,204,204)),(q,r+(r-q)*1.2,0,.115,(120,128,132)),(q,r+(r-q)*1.2,.115,.7,(222,212,212))):
            n=60; e=np.linspace(0,1,n)[:,None]; l=a_+(b_-a_)*e; V=np.vstack([l+up*z0,(l+up*z1)[::-1]]); u,z=s.novel_project(V); ok=z>.05
            if ok.sum()>2: cv2.fillPoly(im,[np.int32(np.clip(u[ok],-4000,4000))],col,cv2.LINE_AA)
        return im.astype(np.float32)
    def pose(s,X,B,q):
        k=fk(q); s.prim=[]; L=np.array([.1,-.3,.95])
        for body,V,F,c in s.parts:
            R,p=k[body]; Y=V@R.T+p; m=Y.mean(0)
            for f in F:
                P_=Y[f]; n=np.cross(P_[1]-P_[0],P_[2]-P_[0]); n/=np.linalg.norm(n)+1e-12; n=n if len(F)==1 or n@(P_.mean(0)-m)>0 else -n; s.prim.append(('f',P_,c*(.62+.38*(abs(n@L) if len(F)==1 else max(0,n@L))),n if len(F)>1 else None,body))
        Rb=quat2mat(B[3:]); Y=s.bv@Rb.T+B[:3]; b=255*np.array([.14,.135,.13])
        for f in s.bf: P_=Y[f]; n=np.cross(P_[1]-P_[0],P_[2]-P_[0]); n/=np.linalg.norm(n)+1e-12; s.prim.append(('f',P_,b*(.6+.6*max(0,n@L)),None,'bead'))
        s.rope=rope_shapes(X,s.K)
        for ty,a,b_,r,c in s.rope: s.prim.append(('l',np.array([a,b_]),255*np.array([float(x) for x in c.split()[2::-1]]),r,'rope'))
        s.node=X
    def draw(s,im,pr,eye,f,static):
        A=np.zeros((H,W),np.uint8); o=sorted((p for p in s.prim if static or p[4] not in STATIC),key=lambda p:-np.linalg.norm(p[1].mean(0)-eye))
        for ty,V,c,n,body in o:
            if ty=='f' and n is not None and n@(V.mean(0)-eye)>0: continue
            u,z=pr(V)
            if (z<.03).any() or np.abs(u).max()>5000: continue
            if ty=='f': q=np.int32(np.round(u*16)); cv2.fillConvexPoly(im,q,c.tolist(),cv2.LINE_AA,4); cv2.fillConvexPoly(A,q,255,cv2.LINE_AA,4)
            else:
                w=max(1,int(round(2*n*f/z.mean()))); a,b=[tuple(np.int32(np.round(x*16)).tolist()) for x in u]; cv2.line(im,a,b,(c*.80).tolist(),w,cv2.LINE_AA,4); cv2.line(im,a,b,c.tolist(),max(1,int(w*.55)),cv2.LINE_AA,4); cv2.line(A,a,b,255,w,cv2.LINE_AA,4)
        return im,A.astype(np.float32)/255
    def shadow(s,pr,f):
        S=np.zeros((H,W),np.float32); Q=s.node.copy(); Q[:,1]-=Q[:,2]*.06; Q[:,2]=0; u,z=pr(Q)
        for i in range(len(u)-1): cv2.line(S,tuple(np.int32(u[i]).tolist()),tuple(np.int32(u[i+1]).tolist()),1.,max(1,int(.009*f/max(z[i],.05))),cv2.LINE_AA)
        return 1-.28*cv2.GaussianBlur(S,(0,0),5)
    def layers(s): im,a=s.draw(np.full((H,W,3),110,np.float32),project,EYE,C['f'],False); return im,a,s.shadow(project,C['f'])
    def novel(s): im,_=s.draw(s.back*s.shadow(s.novel_project,s.nf)[...,None],s.novel_project,s.nE,s.nf,True); return im
    def plate(s,X,B,q):
        st=s.st; p=st.plate.copy(); b=arm_mask(q,'base')&st.hole
        if b.any(): s.pose(X,B,q); pr=s.prim; s.prim=[a for a in pr if a[4] in STATIC]; im,_=s.draw(p.copy(),project,EYE,C['f'],True); s.prim=pr; p[b]=im[b]
        return p
