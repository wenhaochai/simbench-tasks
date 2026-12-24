"""camera.mp4 / novel.mp4. Everything is drawn from the simulated state; the still background and the box faces are taken from IN/first.png."""
import numpy as np, cv2, os, time
import camera, robotgeom as G, rt
from simcore import clean_start
from camera import SG
def samp(img,x,y,border=cv2.BORDER_REPLICATE):
    n=len(x); w=512; h=-(-n//w); a=np.zeros(h*w,np.float32); b=a.copy(); a[:n]=x; b[:n]=y; return cv2.remap(img,a.reshape(h,w),b.reshape(h,w),cv2.INTER_LINEAR,borderMode=border).reshape(h*w,-1)[:n].astype(np.float32)
LIGHT=np.array([.25,.15,.95]); LIGHT/=np.linalg.norm(LIGHT)
TAPE=(222,128,72)  # blue marks on the table (BGR), table coordinates in m
def hand_geoms(r,k):
    ib=r['name'].index('box'); o=[]
    for i in range(ib+1,len(r['name'])): o.append((int(r['type'][i]),r['gx'][k,i],r['gm'][k,i].reshape(3,3),r['size'][i],G.TIP if 'tip' in r['name'][i] else G.BLK if r['name'][i]!='palm' else G.DARK))
    return o
class Plate:
    """clean still image of the scene without robot and box, made from the first frame only"""
    def __init__(s,P,cam,first,mask,robot0):
        s.cam=cam; s.zt=P['zt']; im=first.copy(); h,w=im.shape[:2]; g=im.max(2)
        D,I=rt.cast(cam,robot0); R=(I>=0).astype(np.uint8); R=cv2.dilate(R,np.ones((25,25),np.uint8)); zone=np.zeros_like(R); zone[40:300,262:425]=1; blue=cv2.morphologyEx(((im[...,0].astype(int)-im[...,2]>26)&(g>45)&(g<235)).astype(np.uint8),cv2.MORPH_OPEN,np.ones((5,3),np.uint8)); blue[215:]=0; R=R&(1-blue); bright=((g>70)&(zone>0)&(blue==0)).astype(np.uint8);  # blue: lit folds of the curtain, not the white robot
        n,lab=cv2.connectedComponents(bright|(R&zone)); keep=np.unique(lab[(R>0)&(zone>0)]); R=np.where(np.isin(lab,keep[keep>0]),1,0).astype(np.uint8)
        edge=np.polyval(P['edge'],np.arange(w)); Y,X=np.mgrid[:h,:w]; above=Y<edge[None]-1; below=~above
        R=cv2.dilate(R,np.ones((9,9),np.uint8)); out=im.astype(np.float32)
        hz=np.zeros_like(R); hz[195:272,244:418]=1; R=np.maximum(R,hz)  # loose cables around the hand
        cur=(R>0)&above  # curtain: continue the folds from above the robot, matched to the brightness of the row
        top=np.median(im[8:52],0).astype(np.float32); rowl=np.array([np.median(im[y,190:258].astype(np.float32),0) for y in range(h)]); ref=rowl[8:52].mean(0)+4; fac=np.clip(rowl/ref,.15,1.5); fac=cv2.GaussianBlur(fac.reshape(h,1,3),(1,41),0).reshape(h,3); yt=np.nonzero(cur.any(1))[0]; ton=np.clip((np.arange(h)-(yt[0] if len(yt) else 0)-4)/70.,0,1)[:,None,None]**.7  # full folds at the upper rim, toned down further below
        fill=np.minimum(top[None]*fac[:,None]*(1-ton)+np.clip(top[None]*fac[:,None],0,90)*ton,90+165*(1-ton)); gr=fill.mean(2,keepdims=True); fill=(gr*.45+fill*.55)*.9*ton+fill*(1-ton)
        # make the fill meet the real curtain left and right of the gap
        D=np.zeros((h,2,3),np.float32); X0=np.zeros(h,int); X1=np.zeros(h,int); rows=np.nonzero(cur.any(1))[0]
        for y in rows:
            x=np.nonzero(cur[y])[0]; X0[y],X1[y]=x[0],x[-1]; q=im[max(y-2,0):y+3].astype(np.float32)
            for i,(a_,b_) in enumerate(((max(x[0]-7,0),max(x[0]-1,1)),(min(x[-1]+2,w-2),min(x[-1]+8,w)))): D[y,i]=np.clip(np.median(q[:,a_:b_].reshape(-1,3),0),0,90)-np.median(fill[y,a_:b_],0)
        if len(rows)>8:
            y0,y1=rows[0],rows[-1]+1; Ds=cv2.GaussianBlur(D[y0:y1].reshape(y1-y0,6),(1,31),0).reshape(-1,2,3); XX=np.arange(w)
            for y in range(y0,y1):
                u=np.clip((XX-X0[y])/max(X1[y]-X0[y],1),0,1); wl=np.clip(1-u*2.2,0,1)[:,None]; wr=np.clip(1-(1-u)*2.2,0,1)[:,None]; fill[y]=np.clip(fill[y]+Ds[y-y0,0]*wl+Ds[y-y0,1]*wr,0,95+160*(1-ton[y,0,0]))
        soft=cv2.GaussianBlur(cur.astype(np.float32),(0,0),1.6)[...,None]; soft=np.where(cur[...,None],np.maximum(soft,.5)*2-1,0); soft=np.clip(soft*1.6,0,1); base=cv2.inpaint(im,cur.astype(np.uint8),3,cv2.INPAINT_TELEA).astype(np.float32); out=np.where(cur[...,None],fill*soft+np.minimum(base,95+160*(1-ton))*(1-soft),out)
        tab=((R>0)&below); B=cv2.dilate((mask>0).astype(np.uint8),np.ones((3,3),np.uint8)); 
        sh=cv2.dilate((mask>0).astype(np.uint8),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(45,31))); tp=(im[...,0].astype(int)-im[...,2]>45)&(Y>330); tabm=tab|(B>0)
        clean=below&~tabm&(sh==0)&(X>215)&(X<455)&(g>120)&~tp&(Y<470); A=np.stack([np.ones(h*w),(X.ravel()-330)/200,(Y.ravel()-380)/100,((X.ravel()-330)/200)**2,((Y.ravel()-380)/100)**2,((X.ravel()-330)/200)*((Y.ravel()-380)/100)],1); cl=clean.ravel(); C=np.linalg.lstsq(A[cl][::7],im.reshape(-1,3)[cl][::7].astype(float),rcond=None)[0]; smooth=(A@C).reshape(h,w,3); w_=cv2.GaussianBlur((tabm|((sh>0)&~tp)).astype(np.float32),(0,0),2.0)[...,None]; w_=np.where(tabm[...,None],1,w_*(~tp)[...,None]); out=out*(1-w_)+smooth*w_
        # redraw the tape marks where the box hid them
        tpx=np.zeros((h,w),np.uint8)
        for q in P['tape']: x,_=cam.project(np.c_[np.array(q),np.full(len(q),s.zt)]); cv2.fillConvexPoly(tpx,np.round(x*16).astype(np.int32),255,cv2.LINE_AA,4)
        vis=tp&~tabm&(X>270)&(X<390); col=np.median(im[vis],0) if vis.sum()>50 else np.array(TAPE,float); al=(tpx/255.)[...,None]*(cv2.GaussianBlur(tabm.astype(np.float32),(0,0),.8)[...,None]); out=out*(1-al)+col*al; s.img=np.clip(out,0,255).astype(np.uint8); s.tablecol=smooth
class BoxLook:
    def __init__(s,P,cam,first,r):
        ib=r['name'].index('box'); s.half=np.array(P['box'])/2; p,R=r['gx'][0,ib],r['gm'][0,ib].reshape(3,3); s.tex={}; s.base={}; seen=[]
        for ax in range(3):
            for sg in (-1,1):
                n=np.zeros(3); n[ax]=sg; c=p+R@(n*s.half)
                if (R@n)@(cam.C-c)<=0: continue
                u,v=[i for i in range(3) if i!=ax]; hu,hv=s.half[u],s.half[v]; Q=[]
                for a,b in ((-1,-1),(1,-1),(1,1),(-1,1)): x=n*s.half; x[u]=a*hu; x[v]=b*hv; Q.append(p+R@x)
                q,_=cam.project(np.array(Q)); W,H=int(hu*2*1600),int(hv*2*1600); M=cv2.getPerspectiveTransform((q*.97+q.mean(0)*.03).astype(np.float32),np.float32([[0,0],[W,0],[W,H],[0,H]])); t=cv2.warpPerspective(first,M,(W,H),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE).astype(np.float32); c0=np.median(t.reshape(-1,3),0); s.tex[ax,sg]=t; s.base[ax,sg]=c0; seen.append((R@n,c0))
        nn=np.array([a for a,_ in seen]); lum=np.array([c.mean() for _,c in seen]); up=nn[:,2].argmax(); s.c=np.mean([c for _,c in seen],0); s.top=lum[up]; s.side=np.mean(np.delete(lum,up)) if len(lum)>1 else lum[up]*.85; s.dirs=nn; s.lum=lum
    def shade(s,n): # luminance of a cardboard face with world normal n: up is brightest, faces turned away from the lamps are darker
        return s.side+(s.top-s.side)*np.clip(n[2],-.45,1)+.05*s.top*n[0]
    def color(s,X,p,R):
        q=(X-p)@R; a=np.abs(q)/s.half; ax=a.argmax(1); sg=np.sign(q[np.arange(len(q)),ax]).astype(int); out=np.zeros((len(q),3),np.float32)
        for k in range(3):
            for g in (-1,1):
                m=(ax==k)&(sg==g)
                if not m.any(): continue
                n=np.zeros(3); n[k]=g; L=s.shade(R@n); u,v=[i for i in range(3) if i!=k]; U=(q[m,u]/s.half[u]+1)/2; V=(q[m,v]/s.half[v]+1)/2
                if (k,g) in s.tex: t=s.tex[k,g]; H,W=t.shape[:2]; c=samp(t,U*(W-1),V*(H-1)); c=c*(L/s.base[k,g].mean())
                else:
                    c=np.tile(s.c*(L/s.c.mean()),(m.sum(),1)); 
                    if k!=1 or g<0: # folded flaps on the faces that start hidden
                        d=np.minimum(np.abs(V-.5*U-.0),np.abs(V-.5*(1-U))) if k==2 else np.abs(U-.5); d2=np.where((V>.24)&(V<.27)&(U>.24)&(U<.76),0,1); d=np.where((U>.25)&(U<.75),1,d) if k==2 else d; f=np.minimum(np.clip(d/.012,.72,1),np.clip(d2+.75,.75,1)); c=c*f[:,None]
                e=np.minimum(np.minimum(U,1-U)*s.half[u],np.minimum(V,1-V)*s.half[v])*2; c=c*np.clip(.86+e/.0035*.14,.86,1)[:,None]; out[m]=c
        return out
def robot_color(col,N,v):
    d=np.clip(N@LIGHT,-1,1); f=np.clip(-(N*v).sum(1),0,1); w=col.max(1)>200; dark=col.max(1)<100; s=np.where(w,.80+.20*np.clip(d*.6+.55,0,1)*1.05,np.where(dark,.55+.75*np.clip(d,0,1)+.0*f,.62+.42*np.clip(d*.6+.5,0,1))); s=s*np.where(w,.80+.20*np.clip(f*2.2,0,1),.75+.25*np.clip(f*1.6,0,1)); h=-v+LIGHT; h/=np.linalg.norm(h,axis=1)[:,None]; sp=np.clip((N*h).sum(1),0,1)**24*np.where(dark,38,np.where(w,10,45)); return np.clip(col*s[:,None]+sp[:,None],0,255)
def shadow(cam,zt,shape,boxX,hand):
    """soft contact shadows on the table: outline of the bodies pressed down on it, blurred with height"""
    S=np.zeros(shape,np.float32)
    def add(X,hgt,k):
        nonlocal S
        q,z=cam.project(np.c_[X[:,:2]+(X[:,2:3]-zt)*np.array([[.10,.10]]),np.full(len(X),zt)]); 
        if z.min()<.05: return
        T=np.zeros(shape,np.float32); cv2.fillConvexPoly(T,np.round(cv2.convexHull(q.astype(np.float32))[:,0]*16).astype(np.int32),1.,shift=4); sg=2.5+hgt*110; S=np.maximum(S,cv2.GaussianBlur(T,(0,0),min(sg,16))*k/(1+hgt*7))
    add(boxX,max(boxX[:,2].min()-zt,0),.34)
    if hand is not None: add(hand,max(np.percentile(hand[:,2],20)-zt,0),.22)
    return S
def frame(cam,back,geoms,look,r,k,P,ss=2):
    c2=camera.Cam(cam.f*ss,[0,0,0],cam.C,cam.w*ss,cam.h*ss,(cam.cx+.5)*ss-.5,(cam.cy+.5)*ss-.5); c2.R=cam.R; ib=r['name'].index('box'); bp,bR=r['gx'][k,ib],r['gm'][k,ib].reshape(3,3); g=geoms+[(6,bp,bR,look.half,(0,0,0))]
    D,I=rt.cast(c2,g); yx,ids,X,N,v=rt.normals(c2,D,I,g); im=np.zeros((c2.h,c2.w,3),np.float32); al=(I>=0).astype(np.float32); col=np.array([x[4] for x in g],np.float32)[ids]; m=ids==len(g)-1; C=robot_color(col,N,v)
    if m.any(): C[m]=look.color(X[m],bp,bR)
    im[yx[:,0],yx[:,1]]=C; im=cv2.resize(im,(cam.w,cam.h),interpolation=cv2.INTER_AREA); al=cv2.resize(al,(cam.w,cam.h),interpolation=cv2.INTER_AREA)[...,None]
    hx=np.concatenate([SG*camera.extent(q[0],q[3])@q[2].T+q[1] for q in geoms[-20:]]); S=shadow(cam,P['zt'],(cam.h,cam.w),SG*look.half@bR.T+bp,hx); b=back['img']*(1-(S*back['table'])[...,None]); return np.clip(b*(1-al)+im,0,255).astype(np.uint8)
def novel_back(P,plate,cam,cn):
    """other view: table plane and curtain plane textured from the clean first frame"""
    Y,X=np.mgrid[:cn.h,:cn.w]; d=cn.rays(np.c_[X.ravel(),Y.ravel()].astype(float)); o=cn.C; zt=P['zt']; t=(zt-o[2])/np.where(np.abs(d[:,2])<1e-9,-1e-9,d[:,2]); A=o+t[:,None]*d; out=np.zeros((cn.h*cn.w,3),np.float32); out[:]=(20,14,14)
    def tex(Xw): q,z=cam.project(Xw); return samp(plate.img,q[:,0],q[:,1]),q,z
    tab=(t>0)&(A[:,0]>-.093)&(A[:,0]<.95)&(A[:,1]>-.41)&(A[:,1]<.36); wood=(t>0)&(A[:,1]<=-.425)&(A[:,1]>-1.1)&(A[:,0]>-.08)&(A[:,0]<.95)
    # curtain behind the robot
    xc=-.75; tc=(xc-o[0])/np.where(np.abs(d[:,0])<1e-9,-1e-9,d[:,0]); Cx=o+tc[:,None]*d; cur=(tc>0)&(Cx[:,2]>-.8)&(Cx[:,2]<2.6); u=(Cx[:,1]*430+320)%560+40; vv=np.clip(150-(Cx[:,2]-.5)*120,5,235); base=samp(plate.img,np.where(u>430,860-u,u),np.minimum(vv,235)); out[cur]=np.clip(base[cur],0,95)
    fl=(t>0); tf=(-.65-o[2])/np.where(np.abs(d[:,2])<1e-9,-1e-9,d[:,2]); F=o+tf[:,None]*d; f=(tf>0)&((F[:,0]>xc)); out[f]=(34,32,32)
    c,q,z=tex(A); ins=(q[:,0]>1)&(q[:,0]<cam.w-2)&(q[:,1]>1)&(q[:,1]<cam.h-2); wc=np.median(plate.img[330:380,30:90].reshape(-1,3),0); tc_=np.median(plate.img[440:470,230:270].reshape(-1,3),0)
    out[wood]=np.where((ins&(q[:,0]>20)&(q[:,1]<430))[wood][:,None],c[wood],wc); out[tab]=np.where(ins[tab][:,None],c[tab],tc_)
    # front and side faces of the table top
    for ax,val,lo,hi in ((0,.95,-.41,.36),(1,.36,-.093,.95)):
        ts=(val-o[ax])/np.where(np.abs(d[:,ax])<1e-9,-1e-9,d[:,ax]); S=o+ts[:,None]*d; j=1-ax; e=(ts>0)&(S[:,j]>lo)&(S[:,j]<hi)&(S[:,2]<zt)&(S[:,2]>zt-.035); out[e]=(165,168,170)
    return dict(img=cv2.GaussianBlur(out.reshape(cn.h,cn.w,3),(3,3),0),table=tab.reshape(cn.h,cn.w).astype(np.float32))
def novel_cam(): 
    C=np.array([1.02,.98,.92]); tgt=np.array([.42,-.02,.27]); f=tgt-C; f/=np.linalg.norm(f); x=np.cross(f,[0,0,1]); x/=np.linalg.norm(x); y=np.cross(f,x); c=camera.Cam(560,[0,0,0],C); c.R=np.stack([x,y,f]); return c
def writer(path,w=640,h=480):
    import imageio_ffmpeg; g=imageio_ffmpeg.write_frames(path,(w,h),fps=10,codec='libx264',quality=None,macro_block_size=1,output_params=['-crf','17','-preset','veryfast','-threads','1']); g.send(None); return g
def run(P,rob,r,cam,first,mask,OUT,frames=None,ss=2,end=None):
    """end: wall-clock time by which the videos must be complete. On a slow machine first the anti-aliasing goes, then pictures are repeated."""
    d=clean_start(rob); t=d['t']-d['t'][0]; n=len(t); J=np.stack([np.interp(np.clip(t-P['lag'],0,t[-1]),t,d['joints'][:,i]) for i in range(7)],1); look=BoxLook(P,cam,first,r); g0=G.arm(J[0])+hand_geoms(r,0); pl=Plate(P,cam,first,mask,g0+G.arm(P['home'])); Y=np.mgrid[:cam.h,:cam.w][0]; edge=np.polyval(P['edge'],np.arange(cam.w)); bk=dict(img=pl.img.astype(np.float32),table=((Y>edge[None]+1)&(np.mgrid[:cam.h,:cam.w][1]>150-(Y-360)*.6)).astype(np.float32)); cn=novel_cam(); bn=novel_back(P,pl,cam,cn); fr=range(n) if frames is None else frames; res=[]
    if frames is None: w1,w2=writer(f'{OUT}/camera.mp4'),writer(f'{OUT}/novel.mp4')
    cost={2:0.,1:0.}; cnt=0; every=1; a=b=None
    for j,k in enumerate(fr):
        if end is not None and cnt>=4:
            need=cost[ss]*(n-j); left=end-time.time()
            if ss>1 and need>left: ss=1; cnt=0; every=1
            elif ss==1: every=max(1,int(np.ceil(need/max(left,1.))))
        if a is None or j%every==0 or j==n-1:
            t1=time.time(); g=G.arm(J[k])+hand_geoms(r,k); a=frame(cam,bk,g,look,r,k,P,ss); b=frame(cn,bn,g,look,r,k,P,ss); dt=time.time()-t1; cost[ss]=dt if cnt==0 else .8*cost[ss]+.2*dt; cnt+=1
        if frames is None: w1.send(a[...,::-1].copy()); w2.send(b[...,::-1].copy())
        else: res.append((a,b))
    if frames is None: w1.close(); w2.close()
    return res,pl
