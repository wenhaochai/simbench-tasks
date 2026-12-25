"""camera.mp4 (recorded view) and novel.mp4 (other viewpoint). Everything drawn here comes from the simulation state;
the unmoving scene is the first frame with robot and band painted out, projected onto the calibrated table, wall and pillars."""
import os,numpy as np,cv2
import robot_shape
W,H=640,480
RGB=lambda r,g,b:np.array([b,g,r],float)
COL=dict(purple=RGB(108,90,246),black=RGB(38,42,48),dark=RGB(30,24,80),metal=RGB(205,208,214),white=RGB(235,240,240),red=RGB(205,70,45),cblack=RGB(28,28,32),green=RGB(40,215,125))
LIGHT=np.array([-.25,-.12,.96]);LIGHT/=np.linalg.norm(LIGHT)

def tube(P,r,n=7,m=8):
    """round tube through way points (Catmull-Rom)"""
    P=np.asarray(P,float);Q=np.vstack([2*P[0]-P[1],P,2*P[-1]-P[-2]]);C=[]
    for i in range(1,len(Q)-2):
        t=np.linspace(0,1,m,endpoint=i==len(Q)-3)[:,None];a,b,c,d=Q[i-1:i+3];C.append(.5*(2*b+(c-a)*t+(2*a-5*b+4*c-d)*t**2+(3*b-a-3*c+d)*t**3))
    C=np.vstack(C);T=np.gradient(C,axis=0);T/=np.linalg.norm(T,axis=1)[:,None]+1e-12;u=np.cross(T,[.3,.2,.93]);u/=np.linalg.norm(u,axis=1)[:,None]+1e-12;v=np.cross(T,u);a=np.linspace(0,2*np.pi,n+1)[:-1]
    return robot_shape.loft(C[:,None]+r*(np.cos(a)[None,:,None]*u[:,None]+np.sin(a)[None,:,None]*v[:,None]))

def cables(A):
    """list of (colour, vertices, triangles) in world coordinates"""
    out=[]
    for pts,r,cols in robot_shape.cables():
        P=np.array([(A[l]@np.r_[np.array(p)*1e-3,1])[:3] for l,*p in pts])
        d=np.gradient(P,axis=0);s=np.cross(d,[0,0,1.]);s/=np.linalg.norm(s,axis=1)[:,None]+1e-9
        for k,c in enumerate(cols): out.append((c,*tube(P+s*(k-(len(cols)-1)/2)*2*r*1e-3,r*1e-3)))
    return out

def clean_plate(first,mask,robot):
    """first frame without band and robot; the gaps are filled from the surrounding table"""
    hsv=cv2.cvtColor(first,cv2.COLOR_BGR2HSV);pur=((hsv[...,0]>108)&(hsv[...,0]<145)&(hsv[...,1]>70)&(hsv[...,2]>60)).astype(np.uint8)
    r=cv2.dilate((robot|(pur>0)).astype(np.uint8),np.ones((3,3),np.uint8));n,lab,st,_=cv2.connectedComponentsWithStats(r);keep=np.zeros(n,bool)
    for i in range(1,n): keep[i]=(robot&(lab==i)).any()
    r=cv2.dilate(cv2.morphologyEx(keep[lab].astype(np.uint8),cv2.MORPH_CLOSE,np.ones((9,9),np.uint8)),np.ones((7,7),np.uint8));b=cv2.dilate(mask.astype(np.uint8),np.ones((7,7),np.uint8))
    m=((r|b)>0).astype(np.uint8);out=cv2.inpaint(first,m,5,cv2.INPAINT_TELEA)
    blur=cv2.GaussianBlur(out,(0,0),5);mm=cv2.GaussianBlur((cv2.erode(m,np.ones((3,3),np.uint8))>0).astype(np.float32),(0,0),1.2)[...,None]
    rng=np.random.default_rng(0);return np.clip(out*(1-mm)+(blur+rng.normal(0,1.2,out.shape))*mm,0,255).astype(np.uint8),m>0

class Scene:
    def __init__(s,S,raster):
        s.S=S;s.C=S['C'];s.G=S['G'];s.raster=raster;C,G=s.C,s.G
        rp=np.zeros((H,W),bool);_,ib,_=raster(C.project(G.robot(S['A'][0])),G.rT,W,H);rp=ib>=0
        s.plate,s.hid=clean_plate(S['first'],S['mask'],rp)
        # plate without the pillars, as texture of table and wall for the novel view
        hsv=cv2.cvtColor(s.plate,cv2.COLOR_BGR2HSV);g=((hsv[...,0]>55)&(hsv[...,0]<95)&(hsv[...,1]>90)).astype(np.uint8);s.tex=cv2.inpaint(s.plate,cv2.dilate(g,np.ones((7,7),np.uint8)),5,cv2.INPAINT_TELEA)
        s.bg_board();s.col=np.array([COL[p[1]] for p in G.parts])[G.rid]
        s.dec=s.decals()
    def bg_board(s):
        """fine grid of table and wall quads in board coordinates"""
        C=s.C;zt=C.zt
        def grid(o,u,v,nu,nv):
            a,b=np.meshgrid(np.linspace(0,1,nu+1),np.linspace(0,1,nv+1),indexing='ij');V=np.asarray(o)+a[...,None]*np.asarray(u)+b[...,None]*np.asarray(v);i,j=np.meshgrid(np.arange(nu),np.arange(nv),indexing='ij');k=(i*(nv+1)+j).ravel()
            return V.reshape(-1,3),np.vstack([np.stack([k,k+1,k+nv+2],1),np.stack([k,k+nv+2,k+nv+1],1)])
        s.board=grid((-.14,C.yl,zt),(C.xw+.14,0,0),(0,C.yr-C.yl,0),60,50);s.wood=grid((-.5,-.75,zt-.004),(1.35,0,0),(0,1.5,0),60,60);s.wall=grid((C.xw,C.yl,zt),(0,0,.17),(0,C.yr-C.yl,0),30,50)
        s.side=grid((C.xw+.004,C.yl,zt),(0,0,.17),(0,C.yr-C.yl,0),4,4)
    def decals(s):
        """the three screw plates (partly hidden at the start by arm or band): board coordinates"""
        C=s.C;p=C.p;d=p[33];zt=C.zt;V=[];T=[];c=[];o=0
        def add(m,col):
            nonlocal o
            V.append(m[0]);T.append(m[1]+o);c.append(np.tile(col,(len(m[1]),1)));o+=len(m[0])
        q=lambda x0,x1,y0,y1,z:(np.array([(x0,y0,z),(x1,y0,z),(x1,y1,z),(x0,y1,z)]),np.array([(0,1,2),(0,2,3)]))
        a=np.linspace(0,2*np.pi,15)[:-1]
        for x,y0 in ((p[38],p[39]),(p[34],p[35]),(p[36],p[37])):
            if x==p[38]: add(q(x-.012,x+.0095,y0-.0105,y0+3*d+.0105,zt+.0002),RGB(14,20,26));add(q(x-.012,x+.0085,y0-.0098,y0+3*d+.0098,zt+.0003),RGB(27,38,45))
            for j in range(4):
                for r,z,k in ((.0033,.0004,RGB(20,26,30)),(.0027,.0005,RGB(205,212,212)),(.0013,.0006,RGB(90,96,100))):
                    v=np.c_[x+r*np.cos(a),y0+j*d+r*np.sin(a),np.full(14,zt+z)];add((v,np.array([(0,i,i+1) for i in range(1,13)])),k)
        return np.vstack(V),np.vstack(T),np.vstack(c)
    def shade(s,V,T,col,eye,spec=0.,smooth=0,amb=0.):
        """Lambert + sky light, both sides"""
        a,b,c=V[T[:,0]],V[T[:,1]],V[T[:,2]];n=np.cross(b-a,c-a);n/=np.linalg.norm(n,axis=1)[:,None]+1e-15;n=s.smoothed(V,T,n,smooth) if smooth else n;v=eye-(a+b+c)/3;v/=np.linalg.norm(v,axis=1)[:,None];n*=np.where((n*v).sum(1)<0,-1,1)[:,None]
        d=np.clip(n@LIGHT,0,1);sky=.5+.5*n[:,2];h=LIGHT+v;h/=np.linalg.norm(h,axis=1)[:,None];sp=np.clip((n*h).sum(1),0,1)**30
        return col*(amb+(1-amb)*(.36+.26*sky+.46*d))[:,None]+255*spec*sp[:,None]
    def smoothed(s,V,T,n,k):
        """face normals averaged over the neighbourhood (hides the facets of the strip)"""
        for _ in range(k):
            m=np.zeros_like(V)
            for j in range(3): np.add.at(m,T[:,j],n)
            n=m[T].sum(1);n/=np.linalg.norm(n,axis=1)[:,None]+1e-15
        return n
    def shadow(s,Vs):
        """soft shadow factor on the table, board grid 2 mm: list of (vertices board, triangles)"""
        C=s.C;n0,n1=360,300;x0,y0=-.2,-.3;M=np.zeros((n0,n1),np.float32);hs=np.zeros((n0,n1),np.float32)
        V=np.vstack([v for v,_ in Vs]);o=np.cumsum([0]+[len(v) for v,_ in Vs]);T=np.vstack([t+k for (_,t),k in zip(Vs,o)]);h=V[:,2]-C.zt;sx,sy=-LIGHT[0]/LIGHT[2],-LIGHT[1]/LIGHT[2]
        P=np.c_[(V[:,1]+sy*h-y0)/.002,(V[:,0]+sx*h-x0)/.002,1+np.maximum(h,0)];zb,ib,_=s.raster(P,T,n1,n0);on=ib>=0;h=np.where(on,zb-1,0)
        out=np.ones((n0,n1),np.float32)
        for lo,hi,sg,k in ((-1,.012,1.0,.42),(.012,.04,3.5,.34),(.04,.1,8,.28),(.1,9,16,.22)): out*=1-k*cv2.GaussianBlur((on&(h>lo)&(h<=hi)).astype(np.float32),(0,0),sg)
        return out,x0,y0
    def shadow_at(s,sh,Xb):
        M,x0,y0=sh;return cv2.remap(M,((Xb[...,1]-y0)/.002).astype(np.float32),((Xb[...,0]-x0)/.002).astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=1.)
    def band_mesh(s,X):
        """the strip plus a few loose threads at its edges (drawing only, never in the masks)"""
        bV,bT,n=s.G.band_solid(X);N,R=s.G.P['N'],s.G.P['R'];G=X.reshape(N,R,3);rng=np.random.default_rng(3);m=70;k=rng.integers(0,N,m);e=rng.integers(0,2,m);r=np.where(e,R-1,0);u=rng.random(m)[:,None]
        a=G[k,r];b=G[(k+1)%N,r];o=a*(1-u)+b*u;w=a-G[k,np.where(e,R-2,1)];w/=np.linalg.norm(w,axis=1)[:,None]+1e-12;t=b-a;t/=np.linalg.norm(t,axis=1)[:,None]+1e-12;nn=np.cross(t,w)
        L=rng.gamma(2.,.0009,m)[:,None];d=w+t*rng.normal(0,.9,(m,1))+nn*rng.normal(0,.5,(m,1));d/=np.linalg.norm(d,axis=1)[:,None];tip=o+d*L;tip[:,2]=np.maximum(tip[:,2],s.C.zt+.0003);h=.00045
        V=s.C.board(np.stack([o-t*h,o+t*h,tip+t*h*.4,tip-t*h*.4],1).reshape(-1,3));i=4*np.arange(m)[:,None]+len(bV);return np.vstack([bV,V]),np.vstack([bT,np.vstack([i+[0,1,2],i+[0,2,3]])])
    def tableXY(s,ss):
        """board coordinates of the table point behind every pixel of the camera view (cached)"""
        if not hasattr(s,'_t') or s._t[0]!=ss:
            import start
            u,v=np.meshgrid(np.arange(W*ss),np.arange(H*ss));uv=np.stack([(u.ravel()-(ss-1)/2)/ss,(v.ravel()-(ss-1)/2)/ss],1);Xb=start.Unproject(s.C).plane(uv,0).reshape(H*ss,W*ss,3);s._t=(ss,Xb,(Xb[...,0]<s.C.xw))
        return s._t[1:]
    def moving(s,f):
        """moving triangles of frame f in world coordinates with base colours"""
        X,A=s.S['X'][f],s.S['A'][f];G=s.G;bV,bT=s.band_mesh(X);rV=G.robot(A);V=[bV,rV];T=[bT,G.rT+len(bV)];c=[np.tile(COL['white'],(len(bT),1)),s.col];sp=[np.zeros(len(bT)),np.full(len(G.rT),.10)];o=len(bV)+len(rV)
        for col,v,t in cables(A): V.append(v);T.append(t+o);o+=len(v);c.append(np.tile(COL[col],(len(t),1)));sp.append(np.full(len(t),.15))
        return np.vstack(V),np.vstack(T),np.vstack(c),np.concatenate(sp),len(bT),(bV,bT),(rV,G.rT)
    def lit(s,V,T,c,sp,nb,eye):
        L=s.shade(V,T,c,eye)+0;q=s.shade(V,T,c*0,eye,1.)*sp[:,None];L=L+q
        b=s.shade(V,T[:nb],np.tile(RGB(236,248,250),(nb,1)),eye,0.,3,.35);L[:nb]=np.clip(b*1.08,0,254);return L
    def camera(s,f,ss=2):
        C,G=s.C,s.G;V,T,c,sp,nb,B,Rm=s.moving(f);L=s.lit(V,T,c,sp,nb,C.cam)
        dV=C.board(s.dec[0]);PV=C.project(G.pV);A=np.vstack([C.project(V),PV,C.project(dV)]);Tt=np.vstack([T,G.pT+len(V),s.dec[1]+len(V)+len(PV)]);A[:,:2]=A[:,:2]*ss+(ss-1)/2
        zb,ib,_=s.raster(A,Tt,W*ss,H*ss);nT=len(T);nP=len(G.pT)
        if not hasattr(s,'_bg'): s._bg=cv2.resize(s.plate,(W*ss,H*ss),interpolation=cv2.INTER_CUBIC).astype(np.float32)
        im=s._bg.copy();d=(ib>=nT+nP)&np.repeat(np.repeat(s.hid,ss,0),ss,1);im[d]=s.dec[2][ib[d]-nT-nP]
        Xb,tab=s.tableXY(ss);sh=s.shadow([(B[0]@C.Rb,B[1]),(Rm[0]@C.Rb,Rm[1])]);k=s.shadow_at(sh,Xb);k0=s.shadow0(ss,Xb);tb=tab&(((ib<0)|d));im[tb]*=np.minimum(k/k0,1.6)[tb][:,None]
        m=(ib>=0)&(ib<nT);im[m]=L[ib[m]]
        im=cv2.resize(np.clip(im,0,255).astype(np.uint8),(W,H),interpolation=cv2.INTER_AREA);return im
    def shadow0(s,ss,Xb):
        """shadows that are already in the first frame"""
        if not hasattr(s,'_s0'): s._s0=np.maximum(s.shadow_at(s.shadow([(s.G.band_solid(s.S['X'][0])[0]@s.C.Rb,s.G.band_solid(s.S['X'][0])[1])]),Xb),.55);s._s0[:]=1
        return s._s0
    # ---- free viewpoint
    def novel_setup(s,eye,tgt,f=620):
        """eye, tgt in board coordinates"""
        z=np.asarray(tgt,float)-eye;z/=np.linalg.norm(z);x=np.cross(z,[0,0,1.]);x/=np.linalg.norm(x);y=np.cross(z,x);s.nR=np.stack([x,y,z]);s.ne=np.asarray(eye,float);s.nf=f
    def nproj(s,Xb):
        Y=(Xb-s.ne)@s.nR.T;z=np.maximum(Y[:,2],1e-6);return np.c_[W/2+Y[:,0]/z*s.nf,H/2+Y[:,1]/z*s.nf,Y[:,2]]
    def static_novel(s,ss):
        C=s.C;V=[];T=[];kind=[];o=0
        for k,(v,t) in enumerate((s.wood,s.board,s.wall,s.side)): V.append(v);T.append(t+o);o+=len(v);kind+=[k]*len(t)
        s.sV=np.vstack(V);s.sT=np.vstack(T);s.sk=np.array(kind);P=s.nproj(s.sV);P[:,:2]=P[:,:2]*ss+(ss-1)/2;zb,ib,bb=s.raster(P,s.sT,W*ss,H*ss);on=ib>=0
        X=np.zeros((H*ss,W*ss,3));t=s.sT[ib[on]];X[on]=(s.sV[t]*bb[on][:,:,None]).sum(1);k=np.full(ib.shape,-1);k[on]=s.sk[ib[on]]
        im=np.full((H*ss,W*ss,3),RGB(196,198,200),np.float32);q=C.project(C.board(X));u=q[...,0].astype(np.float32);v=q[...,1].astype(np.float32);inside=(u>1)&(v>1)&(u<W-2)&(v<H-2)&(q[...,2]>.05)
        tex=cv2.remap(s.tex,u,v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
        dark=RGB(38,50,58);gr=.5+.5*np.sin(X[...,0]*420+3*np.sin(X[...,1]*9))*np.sin(X[...,0]*131+X[...,1]*4);wood=RGB(214,192,160)*(1-.07*gr[...,None])
        im[k==0]=wood[k==0];ed=np.minimum(np.minimum(u,W-1-u),np.minimum(v,H-1-v))/25
        w=np.clip(ed,0,1)*inside;w=w[...,None]
        board=(tex*w+dark*(1-w));im[(k==1)|(k==2)]=board[(k==1)|(k==2)]
        im[k==3]=RGB(30,38,44)
        fac=np.where(k==2,1.15,1.);im*=fac[...,None];s.nim=im;s.nz=zb;s.nX=X;s.nk=k
    def novel(s,f,ss=2):
        C,G=s.C,s.G
        if not hasattr(s,'nim'): s.static_novel(ss)
        V,T,c,sp,nb,B,Rm=s.moving(f);Vb=V@C.Rb;eyew=C.board(s.ne[None])[0];L=s.lit(V,T,c,sp,nb,eyew)
        pV=G.pV;pc=s.shade(pV,G.pT,np.tile(COL['green'],(len(G.pT),1)),eyew,.08);P=np.vstack([s.nproj(Vb),s.nproj(pV@C.Rb),s.nproj(s.dec[0])]);Tt=np.vstack([T,G.pT+len(V),s.dec[1]+len(V)+len(pV)]);L=np.vstack([L,pc,s.dec[2]]);P[:,:2]=P[:,:2]*ss+(ss-1)/2
        zb,ib,_=s.raster(P,Tt,W*ss,H*ss);im=s.nim.copy();sh=s.shadow([(B[0]@C.Rb,B[1]),(Rm[0]@C.Rb,Rm[1]),(pV@C.Rb,G.pT)]);t=s.nk<=1;im[t]*=s.shadow_at(sh,s.nX)[t][:,None]
        m=(ib>=0)&(zb<s.nz);im[m]=L[ib[m]];return cv2.resize(np.clip(im,0,255).astype(np.uint8),(W,H),interpolation=cv2.INTER_AREA)

def writer(path):
    import imageio_ffmpeg
    w=imageio_ffmpeg.write_frames(path,(W,H),fps=10,codec='libx264',pix_fmt_in='bgr24',pix_fmt_out='yuv420p',quality=None,output_params=['-crf','16','-preset','medium','-threads','1'],macro_block_size=1);w.send(None);return w

def videos(S,OUT,raster):
    s=Scene(S,raster);s.novel_setup((.02,-.50,.34),(.235,.0,.03));a=writer(os.path.join(OUT,'camera.mp4'));b=writer(os.path.join(OUT,'novel.mp4'))
    for f in range(len(S['X'])): a.send(np.ascontiguousarray(s.camera(f)));b.send(np.ascontiguousarray(s.novel(f)))
    a.close();b.close()
