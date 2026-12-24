"""Small z-buffer polygon renderer (cv2 fills + plane depth), and the visual model of robot, cubes, room."""
import numpy as np, cv2, json, os
from robot import HERE, PAR, chain, jaw_angle, rx
RED,BLUE,BLACK,GREY=(28,14,205),(165,62,18),(30,30,28),(60,62,60)   # BGR
SH=json.load(open(os.path.join(HERE,'shapes.json')))
L=np.array([-.55,.25,.8]);L=L/np.linalg.norm(L)
def tris(p):
    """ear clipping of a simple 2D polygon"""
    p=np.asarray(p,float);idx=list(range(len(p)));out=[]
    ar=lambda a,b,c:(b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])
    if sum(ar((0,0),p[i],p[(i+1)%len(p)]) for i in idx)<0: idx=idx[::-1]
    while len(idx)>3:
        for k in range(len(idx)):
            a,b,c=idx[k-1],idx[k],idx[(k+1)%len(idx)]
            if ar(p[a],p[b],p[c])<=1e-12: continue
            if any(ar(p[a],p[b],p[j])>=0 and ar(p[b],p[c],p[j])>=0 and ar(p[c],p[a],p[j])>=0 for j in idx if j not in(a,b,c)): continue
            out.append((a,b,c));idx.pop(k);break
        else: break
    return out+[tuple(idx)]
def prism(pts,x0,x1,col):
    """outline in (y,z) extruded from x0 to x1 (scalars or per-vertex) -> list of (polygon, colour, normal)"""
    p=np.asarray(pts,float);n=len(p);x0=np.broadcast_to(x0,n);x1=np.broadcast_to(x1,n)
    a=np.c_[x0,p];b=np.c_[x1,p];F=[]
    for t in tris(p): F+=[a[list(t)],b[list(t)]]
    for i in range(n): j=(i+1)%n;F.append(np.array([a[i],a[j],b[j],b[i]]))
    c=np.vstack([a,b]).mean(0);out=[]
    for f in F:
        m=np.cross(f[1]-f[0],f[-1]-f[0]);l=np.linalg.norm(m)
        if l<1e-12: continue
        out.append((f,col,m/l))
    return out
def box(lo,hi,col):
    lo,hi=np.array(lo,float),np.array(hi,float);return prism([(lo[1],lo[2]),(hi[1],lo[2]),(hi[1],hi[2]),(lo[1],hi[2])],lo[0],hi[0],col)
def disc(y,z,r,x0,x1,col,n=20):
    a=np.linspace(0,2*np.pi,n,endpoint=False);return prism(np.c_[y+r*np.cos(a),z+r*np.sin(a)],x0,x1,col)
def robot_model():
    S=SH;P={}
    taper=lambda k,near,far:[(near+(far-near)*np.clip((-z-.10)/.065,0,1)) for y,z in S[k]]
    P['grip']=(prism(S['back'],-.011,-.003,RED)+prism(S['body'],-.013,.010,BLUE)
      +prism(S['finger'],-.011,-.003,BLUE)+prism(S['shelf'],-.016,.006,BLUE)+prism(S['motor'],-.012,.002,GREY))
    jx=lambda k,a,b:[a+(b-a)*np.clip(-z/.08,0,1) for y,z in S[k]]
    P['jaw']=prism(S['jaw'],.006,.014,RED)+prism(S['jawpad'],.0055,.0142,BLUE)+disc(-.0055,-.001,.0115,0,.01,RED)
    for y,z in S['screws']: P['jaw']+=disc(y,z,.0016,-.0012,.002,(120,150,165),8)
    P['wrist']=(prism(S['wrist'],-.022,.004,RED)+prism(S['neck'],-.024,-.014,RED)+prism(S['wmotor'],-.0232,-.02,BLACK)+prism(S['wblue'],.006,.026,BLUE)
      +prism(S['wblack'],-.012,.012,GREY)+disc(*S['disc'][0],.0152,-.0273,-.018,RED))
    for a in range(4): P['wrist']+=disc(.0075*np.cos(a*1.571+.78),.0016+.0075*np.sin(a*1.571+.78),.0017,-.0277,-.026,(16,8,95),8)
    A_=[(.0085,.012),(.0085,.096),(-.0167,.096),(-.0167,.012)]
    P['lower']=(prism(S['block'],-.024,.004,RED)+prism(S['ring'],-.026,.026,BLUE)+prism(A_,-.018,.018,RED)
      +prism([(.0085,.0),(.0085,.096),(.0115,.096),(.0115,.0)],-.0182,.0182,BLUE)+disc(0,0,.017,-.026,.026,RED)+prism([(.016,-.012),(.016,.022),(-.016,.022),(-.016,-.012)],-.013,.013,GREY))
    P['upper']=(prism([(.014,.0),(.014,.116),(-.008,.116),(-.008,.0)],-.02,.02,RED)
      +disc(0,0,.020,-.027,.027,RED)+disc(0,.116,.018,-.03,.03,BLUE))
    P['shoulder']=box([-.028,-.052,.066],[.028,.012,.13],RED)+box([-.03,-.03,.05],[.03,.03,.066],BLUE)
    P['base']=box([-.036,-.075,0],[.036,.045,.05],BLUE)+box([-.05,-.05,0],[.05,.05,.012],RED)
    return P
MODEL=robot_model()
CABLE=np.c_[np.linspace(-.022,-.012,10),np.array(SH['cable'])]
CUBE=box([-.5]*3,[.5]*3,(10,5,198)); BCUBE=box([-.5]*3,[.5]*3,(26,27,27))
def robot_faces(h,jaw):
    T=chain(h);R,p=T['grip'];T['jaw']=(R@rx(jaw),p+R@np.array(PAR['pivot']));out=[]
    for k,fs in MODEL.items():
        R,p=T[k];out+=[(f@R.T+p,c,R@n) for f,c,n in fs]
    R,p=T['wrist'];return out,CABLE@R.T+p
def cube_faces(R,p,s,model=CUBE): return [(f*s@R.T+p,c,R@n) for f,c,n in model]
def shade(n,view,col,tone):
    n=n if n@view<0 else -n                     # face the camera
    return tuple(float(min(255,c*tone*(.62+.30*max(0,n@L)+.16*max(0,n[2])))+6*max(0,n[2])) for c in col)
class Frame:
    def __init__(s,cam,bg=None,ss=1,W=640,H=480):
        s.cam,s.ss,s.W,s.H=cam,ss,W*ss,H*ss;s.z=np.full((s.H,s.W),np.inf,np.float32);s.id=np.zeros((s.H,s.W),np.uint8)
        s.im=None if bg is None else bg.copy()
    def poly(s,X,col,n,oid,tone=1.):
        Y=s.cam.cam(X)
        if (Y[:,2]<.02).any():                   # clip to the near plane
            q=[]
            for i in range(len(Y)):
                a,b=Y[i-1],Y[i]
                if (a[2]<.02)!=(b[2]<.02): q.append(a+(b-a)*(.02-a[2])/(b[2]-a[2]))
                if b[2]>=.02:q.append(b)
            if len(q)<3:return
            Y=np.array(q)
        u=(s.cam.cx+.5+s.cam.f*Y[:,0]/Y[:,2])*s.ss-.5;v=(s.cam.cy+.5+s.cam.f*Y[:,1]/Y[:,2])*s.ss-.5
        x0,x1=max(0,int(np.floor(u.min()))),min(s.W-1,int(np.ceil(u.max())));y0,y1=max(0,int(np.floor(v.min()))),min(s.H-1,int(np.ceil(v.max())))
        if x0>x1 or y0>y1:return
        m=np.zeros((y1-y0+1,x1-x0+1),np.uint8);cv2.fillPoly(m,[np.round(np.clip(np.c_[u-x0,v-y0],-20000,20000)*16).astype(np.int32)],1,shift=4)
        nn=s.cam.R@n;d=nn@Y[0]                  # plane nn.Y=d -> 1/z
        gx=(np.arange(x0,x1+1)+.5)/s.ss-.5;gy=(np.arange(y0,y1+1)+.5)/s.ss-.5
        if abs(d)<1e-7:return
        iz=(nn[0]*(gx-s.cam.cx)/s.cam.f)[None]+(nn[1]*(gy-s.cam.cy)/s.cam.f)[:,None]+nn[2];iz=iz/d
        iz=np.clip(iz,1/Y[:,2].max(),1/Y[:,2].min());z=(1/iz).astype(np.float32)
        Z=s.z[y0:y1+1,x0:x1+1];ok=(m>0)&(z<Z);Z[ok]=z[ok];s.id[y0:y1+1,x0:x1+1][ok]=oid
        if s.im is not None: s.im[y0:y1+1,x0:x1+1][ok]=shade(n,X[0]-s.cam.pos,col,tone)
    def add(s,faces,oid,tone=1.):
        for f,c,n in faces: s.poly(f,c,n,oid,tone)
    def tube(s,P,w,col):
        """cable: line pieces, depth tested at their middle"""
        q=np.concatenate([P[:1],P,P[-1:]]);out=[]
        for i in range(1,len(q)-2):
            for t in np.linspace(0,1,6,endpoint=False):
                a,b,c,d=q[i-1:i+3];out.append(.5*(2*b+(c-a)*t+(2*a-5*b+4*c-d)*t*t+(3*b-a-3*c+d)*t**3))
        out=np.array(out+[P[-1]]);Y=s.cam.cam(out)
        if (Y[:,2]<.03).any():return
        uv=((s.cam.proj(out)+.5)*s.ss-.5)
        for i in range(len(out)-1):
            z=Y[i:i+2,2].mean();m=np.zeros((s.H,s.W),np.uint8) if 0 else None
            a,b=uv[i],uv[i+1];lo=np.floor(np.minimum(a,b)-6*s.ss).astype(int);hi=np.ceil(np.maximum(a,b)+6*s.ss).astype(int)
            lo=np.maximum(lo,0);hi=np.minimum(hi,[s.W-1,s.H-1])
            if (hi<=lo).any():continue
            m=np.zeros((hi[1]-lo[1]+1,hi[0]-lo[0]+1),np.uint8);cv2.line(m,tuple(int(k) for k in np.round((a-lo)*16)),tuple(int(k) for k in np.round((b-lo)*16)),1,max(1,int(round(s.cam.f/z*w*s.ss))),shift=4)
            Z=s.z[lo[1]:hi[1]+1,lo[0]:hi[0]+1];ok=(m>0)&(z<Z);Z[ok]=z;s.id[lo[1]:hi[1]+1,lo[0]:hi[0]+1][ok]=1
            if s.im is not None:s.im[lo[1]:hi[1]+1,lo[0]:hi[0]+1][ok]=col if i%9 else tuple(c*1.6 for c in col)
