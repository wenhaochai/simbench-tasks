"""Start surface of the peas in the box, measured in the first frame. The scoop's shadow edge on the peas works like
structured light (lamp, scoop pose and camera are known, so each edge pixel gives a height), and the line where the
peas meet the visible box walls gives the height there. A smooth height map is fitted through these points."""
import numpy as np,cv2
from scipy.optimize import lsq_linear
from scene import *
GX,GY=9,7                      # grid nodes along x and y of the box (box frame)
gx=np.linspace(-BOX['a'],BOX['a'],GX);gy=np.linspace(-BOX['b'],BOX['b'],GY)
def rays(uv,z):
    d=np.stack([(uv[...,0]-W_/2)/F_,(uv[...,1]-H_/2)/F_,np.ones(uv.shape[:-1])],-1)@RC;return EYE+d*((z-EYE[2])/d[...,2])[...,None]
def shadowed(P,tri):
    """does the segment from P to the lamp hit one of the triangles"""
    o=P.reshape(-1,3);d=LIGHT-o;out=np.zeros(len(o),bool)
    for a,b,c in tri:
        e1,e2=b-a,c-a;h=np.cross(d,e2);det=h@e1;s=o-a;u=(s*h).sum(1)/det;q=np.cross(s,e1);v=(d*q).sum(1)/det;t=(q@e2)/det
        out|=(u>=0)&(v>=0)&(u+v<=1)&(t>1e-6)&(t<1)
    return out.reshape(P.shape[:-1])
def basis(P):
    """bilinear weights of the grid nodes at points P (box frame)"""
    i=np.clip((P[:,0]-gx[0])/(gx[1]-gx[0]),0,GX-1.001);j=np.clip((P[:,1]-gy[0])/(gy[1]-gy[0]),0,GY-1.001);a,b=i.astype(int),j.astype(int);f,g=i-a,j-b
    B=np.zeros((len(P),GX*GY));n=np.arange(len(P))
    for da,db,w in((0,0,(1-f)*(1-g)),(1,0,f*(1-g)),(0,1,(1-f)*g),(1,1,f*g)):B[n,(a+da)*GY+b+db]+=w
    return B
def shadow_points(img,scoop):
    """(x, y, height, sigma) in the box frame from the edge of the scoop's shadow on the peas"""
    W,H=260,300;bl=cv2.GaussianBlur(img,(0,0),1.5)[:H,:W].astype(float);R=(bl[...,2]/255)**2.2;yy,xx=np.mgrid[:H,:W].astype(float);uv=np.stack([xx,yy],-1)
    tri=[[p[0],p[i],p[i+1]] for p in scoop for i in range(1,len(p)-1)];hs=np.arange(.004,.0801,.004)
    top=np.round(project(place(np.c_[ring(BOX['a']-.004,BOX['b']-.004,BOX['r']),np.full(20,BOX['zr'])],BOX_POSE))[0]).astype(np.int32)
    inside=np.zeros((H,W),np.uint8);cv2.fillPoly(inside,[top],1)
    occ=np.zeros((H,W),np.uint8)
    for p in scoop:cv2.fillPoly(occ,[np.round(project(p)[0]).astype(np.int32)],1)
    occ=cv2.dilate(occ,np.ones((9,9),np.uint8));pea=(bl[...,0]<.62*bl[...,2])   # peas are more yellow than the plastic
    ok=(inside>0)&(occ==0)&pea
    if ok.sum()<500:return np.zeros((0,4))
    D=[]
    for h in hs:
        S=shadowed(rays(uv,np.full((H,W),h)),tri).astype(np.uint8);D.append(cv2.distanceTransform(1-S,cv2.DIST_L2,5)-cv2.distanceTransform(S,cv2.DIST_L2,5))
    D=np.array(D);always=(D[2:15]<-6).all(0)&ok;never=(D>8).all(0)&ok
    if always.sum()<60 or never.sum()<100:return np.zeros((0,4))
    a,b=np.median(R[always]),np.median(R[never])
    if b<1.5*a:return np.zeros((0,4))
    dark=(R<np.sqrt(a*b)).astype(np.uint8);dark=cv2.morphologyEx(cv2.morphologyEx(dark,cv2.MORPH_OPEN,np.ones((5,5),np.uint8)),cv2.MORPH_CLOSE,np.ones((7,7),np.uint8))
    e=(cv2.dilate(dark,np.ones((3,3),np.uint8))!=cv2.erode(dark,np.ones((3,3),np.uint8)))&(cv2.erode(ok.astype(np.uint8),np.ones((5,5),np.uint8))>0);out=[]
    for v,u in zip(*np.where(e)):
        d=D[:,v,u];k=np.where((d[:-1]<0)!=(d[1:]<0))[0]
        if len(k)!=1:continue
        k=k[0];sl=(d[k+1]-d[k])/(hs[k+1]-hs[k])
        if abs(sl)<420:continue            # px per metre of height: too flat an angle to measure
        z=hs[k]-d[k]/sl;P=rays(np.array([u,v],float),z);l=local(P[None],BOX_POSE)[0]
        if abs(l[0])<BOX['a']-.008 and abs(l[1])<BOX['b']-.008:out.append((*l,z,.003+1.5/abs(sl)))
    return np.array(out).reshape(-1,4)
def wall_points(img,scoop):
    """heights where the peas end on the two inner walls the camera sees (y = -b side and x = -a side)"""
    bl=cv2.GaussianBlur(img,(0,0),1.).astype(float);q=bl[...,0]/np.maximum(bl[...,2],1)
    occ=np.zeros((H_,W_),np.uint8);out=[]
    for p in scoop:cv2.fillPoly(occ,[np.round(project(p)[0]).astype(np.int32)],1)
    occ=cv2.dilate(occ,np.ones((11,11),np.uint8));zz=np.arange(-.01,BOX['zr']-.004,.0005);k0=(BOX['zr']-zz)/(BOX['zr']-BOX['zb'])
    q=q.astype(np.float32);R=bl[...,2].astype(np.float32);see=lambda A,uv:cv2.remap(A,uv[:,:1],uv[:,1:],cv2.INTER_LINEAR)[:,0]
    def line(L):
        uv=project(place(np.c_[L,zz],BOX_POSE))[0].astype(np.float32);i=np.round(uv).astype(int)
        return None if (i[:,0]<3).any() or (i[:,1]<3).any() or occ[i[:,1],i[:,0]].any() else uv
    for s in np.linspace(-.85,.85,60):      # side wall: grey plastic above, yellow peas below
        L=np.c_[np.full(len(zz),s*(BOX['a']-BOX['ta'])),-(BOX['b']-.0015-BOX['tb']*k0)];uv=line(L)
        if uv is None:continue
        v=see(q,uv);lo,hi=np.median(v[:16]),np.median(v[-16:])
        if hi-lo<.12:continue
        m=v>(lo+hi)/2;c=np.array([(~m[:j]).sum()+m[j:].sum() for j in range(len(m)+1)]);j=min(c.argmax(),len(m)-1)
        if c[j]>=.9*len(m):out.append((*L[j],zz[j]-.001,.003))
    for y in np.arange(-.06,.043,.003):     # back wall: in the shade, the peas in front of it are lit
        L=np.c_[-(BOX['a']-.0015-BOX['ta']*k0),np.full(len(zz),y)];uv=line(L)
        if uv is None:continue
        v=see(R,uv);w=np.median(v[zz>.054]);m=(v>1.2*w);j=len(m)-1
        while j>5 and not m[j-5:j+1].all():j-=1
        if 5<j<len(m)-20:out.append((*L[j],zz[j]-.001,.003))
    return np.array(out).reshape(-1,4)
def surface(img,scoop,level=.039,lam=1.,full=False):
    """node heights (GX, GY)"""
    O=np.concatenate([shadow_points(img,scoop),wall_points(img,scoop)]);n=GX*GY;I=lambda i,j:i*GY+j;reg=[];rhs=[]
    def add(ix,w,b=0.):
        r=np.zeros(n)
        for k,c in ix:r[k]+=c*w
        reg.append(r);rhs.append(b*w)
    dx,dy=gx[1]-gx[0],gy[1]-gy[0];wc=lam*.012   # curvature prior, slope prior, level prior
    for i in range(GX):
        for j in range(GY):
            if 0<i<GX-1:add([(I(i-1,j),1),(I(i,j),-2),(I(i+1,j),1)],wc/dx**2)
            if 0<j<GY-1:add([(I(i,j-1),1),(I(i,j),-2),(I(i,j+1),1)],wc/dy**2)
            if i<GX-1:add([(I(i,j),-1),(I(i+1,j),1)],.25*lam/dx*.6)
            if j<GY-1:add([(I(i,j),-1),(I(i,j+1),1)],.25*lam/dy*.6)
            add([(I(i,j),1)],12.*lam,level)
    A=np.array(reg);b=np.array(rhs);w=np.ones(len(O))
    # neighbouring pixels are not independent: every 12 mm cell counts as one or two measurements
    if len(O):
        cell=np.round(O[:,:2]/.012).astype(int);_,iv,c=np.unique(cell,axis=0,return_inverse=True,return_counts=True);iv=iv.ravel();dens=np.sqrt(2./np.maximum(c[iv],2))
        B=basis(O[:,:2])
    for _ in range(8):
        if len(O):
            k=(dens*np.sqrt(w)/O[:,3])[:,None];M=np.concatenate([A,B*k]);y=np.concatenate([b,O[:,2]*k[:,0]])
        else:M,y=A,b
        h=np.linalg.lstsq(M,y,rcond=None)[0]
        if len(O):res=(B@h-O[:,2])/O[:,3];w=1/(1+(res/2)**2)
    h=np.clip(h,-.02,BOX['zr']+.01).reshape(GX,GY)
    return (h,O) if full else h
def height(h,P):return basis(P)@np.asarray(h).ravel()
