"""Drawing: robot arms, brushes, table and beads. Used for the occlusion of the masks and for the two videos.
All moving parts are rigid meshes in a link frame, so their vertices are computed for all frames at once."""
import os, json, ctypes
import numpy as np, cv2
import sim
from sim import LIB, _p, CAL, ZT, SIDES
F32=np.float32; cf=ctypes.c_float; PI=np.pi
# ---------------------------------------------------------------- primitives: vertices, triangles
def box(c,h):
    s=np.array([[x,y,z] for x in(-1,1) for y in(-1,1) for z in(-1,1)],float); F=[(0,1,3),(0,3,2),(4,6,7),(4,7,5),(0,4,5),(0,5,1),(2,3,7),(2,7,6),(0,2,6),(0,6,4),(1,5,7),(1,7,3)]
    return np.array(c,float)+s*np.array(h),np.array(F)
def cyl(p0,p1,r0,r1=None,n=16):
    p0,p1=np.array(p0,float),np.array(p1,float); r1=r0 if r1 is None else r1; w=p1-p0; w/=np.linalg.norm(w)+1e-12; a=np.cross(w,[1,0,0] if abs(w[0])<.8 else [0,1,0]); a/=np.linalg.norm(a); b=np.cross(w,a)
    t=np.arange(n)*2*PI/n; d=np.cos(t)[:,None]*a+np.sin(t)[:,None]*b; i=np.arange(n); j=(i+1)%n
    return np.vstack([p0+r0*d,p1+r1*d,p0,p1]),np.vstack([np.c_[i,j,n+j],np.c_[i,n+j,n+i],np.c_[j,i,np.full(n,2*n)],np.c_[n+i,n+j,np.full(n,2*n+1)]])
def prism(P,Q):
    """closed outline P (k,3) and its shifted copy Q"""
    k=len(P); i=np.arange(k); j=(i+1)%k
    return np.vstack([P,Q,P.mean(0),Q.mean(0)]),np.vstack([np.c_[i,j,k+j],np.c_[i,k+j,k+i],np.c_[j,i,np.full(k,2*k)],np.c_[k+i,k+j,np.full(k,2*k+1)]])
# ---------------------------------------------------------------- robot
# dimensions in the hand frame (z: approach, y: finger opening), fitted to the robot silhouette in the dev videos
G=dict(tube_r=.036,tube_z0=-.056,tube_z1=.058,wing_y=.075,wing_z=.066,wing_hz=.015,wing_tip=.5,wing_x=.014,fin_x=.013,fin_y=.024,fin_z1=.122,yel_x=.013,yel_y=.015,yel_z1=.158,
       mnt_x0=-.035,mnt_x1=-.12,mnt_z=.03,mnt_hz=.022,mnt_y=.012,wrist_r=.036,fore_r=.04,upper_r=.05,neck=.0125,neck_z=.155,ox=0.,oy=.002,pl_x=0.,pl_t=.006,pl_y0=.02,pl_y1=.078,pl_z0=.062,pl_z1=.1)
_g=os.path.join(os.path.dirname(os.path.abspath(__file__)),'robot_dims.json')
_d=json.load(open(_g)) if os.path.exists(_g) else {}; G={s_:dict(G,**_d.get(s_,{})) for s_ in SIDES}
BLACK=(.065,.075,.095); GREY=(.11,.12,.14); PLATE=(.20,.215,.25); YEL=(.96,.87,.27); WHITE=(.97,.97,.98); WOOD=(1.035,1.015,.955); STEEL=dict(right=(.76,.85,.92),left=(.86,.92,.95))
BRISTLE=dict(right=(1.,.985,.985),left=(.995,.94,.80))
LIGHT=np.array([.12,.22,1.]); LIGHT=LIGHT/np.linalg.norm(LIGHT); GLOSS=np.array([-.55,.25,.80]); GLOSS=GLOSS/np.linalg.norm(GLOSS)
def robot_parts(side,g,p,static):
    """list of (link, vertices, triangles, colour); links: 0 base, 1 upper arm, 2 forearm, 5 hand"""
    o=np.array([g['ox'],g['oy'],0]); L=[]; add=lambda link,m,c:L.append((link,m[0],m[1],c))
    add(5,cyl(o+[0,0,g['tube_z0']],o+[0,0,g['tube_z1']],g['tube_r'],n=24),BLACK); add(5,cyl(o+[0,0,g['tube_z1']-.012],o+[0,0,g['tube_z1']+.002],g['tube_r']*1.06,n=24),GREY)
    for s in (1,-1):   # tapered wings of the gripper
        y0,y1,z,h,t=s*g['tube_r']*.5,s*g['wing_y'],g['wing_z'],g['wing_hz'],g['wing_tip']; P=o+np.array([[-g['wing_x'],y0,z-h],[-g['wing_x'],y1,z-h*t],[-g['wing_x'],y1,z+h*t],[-g['wing_x'],y0,z+h]]); add(5,prism(P,P+[2*g['wing_x'],0,0]),GREY)
        add(5,box(o+[g['pl_x'],s*(g['pl_y0']+g['pl_y1'])/2,(g['pl_z0']+g['pl_z1'])/2],[g['pl_t'],(g['pl_y1']-g['pl_y0'])/2,(g['pl_z1']-g['pl_z0'])/2]),PLATE)      # finger plate
    add(5,box(o+[0,0,(g['wing_z']+g['fin_z1'])/2],[g['fin_x'],g['fin_y'],(g['fin_z1']-g['wing_z'])/2]),BLACK)
    z0=g['fin_z1']-.004; Y=o*.5+np.array([[-g['yel_x'],-1.25*g['yel_y'],z0],[-g['yel_x'],1.25*g['yel_y'],z0],[-g['yel_x'],g['yel_y'],g['yel_z1']],[-g['yel_x'],-g['yel_y'],g['yel_z1']]]); add(5,prism(Y,Y+[2*g['yel_x'],0,0]),YEL)
    add(5,box(o+[(g['mnt_x0']+g['mnt_x1'])/2,0,g['mnt_z']],[(g['mnt_x0']-g['mnt_x1'])/2,g['mnt_y'],g['mnt_hz']]),WHITE)
    # wooden handle between ferrule and grip
    H1,H2,B1,B2,T1,T2=CAL['brush_'+side]; S1,S2=CAL['shoulder_'+side]; n=np.cross(H2-H1,(T1+T2-B1-B2)/2); n/=np.linalg.norm(n); n=n*sim.CAL_N[side]; C0,C1=(H1+H2)/2+n*p['thick']/2,(S1+S2)/2+n*p['thick']/2; u=(H2-H1)/np.linalg.norm(H2-H1); w=np.linalg.norm(H2-H1)/2; N0=np.array([0,0,min(g['neck_z'],g['yel_z1']-.01)])
    s=np.array([0,.12,.25,.42,.62,.82,1.]); f=np.maximum(np.array([.93,.74,.53,.38,.29,.25,0])*w,g['neck']); a=np.vstack([C0,C1+s[:,None]*(N0-C1)]); f=np.r_[w*.98,f][:,None]
    P=np.vstack([a+f*u,(a-f*u)[::-1]]); add(5,prism(P-.45*p['thick']*n,P+.45*p['thick']*n),WOOD)
    q=np.array([sim.DH_A[3],-np.sin(sim.DH_AL[3])*sim.DH_D[3],np.cos(sim.DH_AL[3])*sim.DH_D[3]])      # wrist centre in the forearm frame
    add(5,cyl([0,0,-sim.DH_D[5]],o+[0,0,g['tube_z0']],g['wrist_r']),BLACK); add(2,cyl([0,0,0],q,g['fore_r'],g['wrist_r']),BLACK); add(2,cyl([0,0,-.05],[0,0,.05],.052),GREY)
    add(1,cyl([0,0,0],[sim.DH_A[2],0,0],g['upper_r']),GREY); add(1,cyl([0,0,-.06],[0,0,.06],.055),GREY)
    if static: add(0,cyl([0,0,0],[0,0,sim.DH_D[0]+.03],.06,.05),GREY); add(0,box([0,0,-.004],[.075,.1,.006]),BLACK)
    return L
class Scene:
    """vertices (frames, n, 3) of both arms and both brushes for the chosen frames, with triangles and colours"""
    def __init__(s,rob,p,r=None,frames=None,static=False,g=G):
        n=len(rob['t']); s.idx=np.arange(n) if frames is None else np.asarray(frames); V,F,C=[],[],[]; k=0; s.nrob=0
        for side in SIDES:
            T=sim.fk(sim.joint_track(rob,side)+np.r_[0,CAL['joint_zero_'+side],0])[s.idx]; A=np.eye(4)
            if side=='left': A[:3,:3]=CAL['left_base_R']; A[:3,3]=CAL['left_base_t']
            T=A@T; R,h=sim.hand_poses(rob,side); fr={0:(np.broadcast_to(A[:3,:3],(len(s.idx),3,3)),np.broadcast_to(A[:3,3],(len(s.idx),3))),1:(T[:,1,:3,:3],T[:,1,:3,3]),2:(T[:,2,:3,:3],T[:,2,:3,3]),5:(R[s.idx],h[s.idx]+[0,0,p['dz_'+side[0].upper()]])}
            for l,v,f,c in robot_parts(side,g[side],p,static): V.append(np.einsum('fij,vj->fvi',fr[l][0],v)+fr[l][1][:,None]); F.append(f+k); C.append(np.tile(np.array(c),(len(f),1))); k+=len(v)
        s.nrob=sum(map(len,F))
        if r is not None:
            nw,nr=p['cols'],p['rows']; rng=np.random.default_rng(5); uf=np.array([0,.16,.45,.56,.88,1])[:,None,None]; ub=np.linspace(0,1,5)[:,None,None]
            for a,side in enumerate(SIDES):
                H,B,E,Z=[r[q][s.idx][:,a].reshape(len(s.idx),nr,nw,3)[:,(0,-1)][:,:,None] for q in('top','root','tip','rest')]      # visible face, back face
                c=B+.5*(Z-B); fer=H+(B-H)*uf; bri=(1-ub)**2*B+2*ub*(1-ub)*c+ub*ub*E; d=bri[:,0]-bri[:,1]; d/=np.linalg.norm(d,axis=-1,keepdims=True)+1e-9; bri[:,0]+=(.5*d+[0,0,1])*ub**.7*p['cover']      # upper bristles lie on the lower ones
                g_=np.concatenate([fer,bri],2); nl=g_.shape[2]; V.append(g_.reshape(len(s.idx),-1,3)); ix=k+np.arange(2*nl*nw).reshape(2,nl,nw); k+=2*nl*nw
                def quad(a_,b_,c_,d_,col): F.append(np.concatenate([np.stack([a_,b_,d_],-1).reshape(-1,3),np.stack([a_,d_,c_],-1).reshape(-1,3)])); q=np.broadcast_to(col,a_.shape+(3,)).reshape(-1,3); C.append(np.concatenate([q,q]))
                hair=np.clip(1+rng.normal(0,.045,nw-1),.86,1.08)[:,None]*np.array(BRISTLE[side]); band=np.array([.62,1,.74,1,.62])[:,None,None]*np.array(STEEL[side])
                for q in ix:
                    quad(q[:5,:-1],q[:5,1:],q[1:6,:-1],q[1:6,1:],band); quad(q[6:-1,:-1],q[6:-1,1:],q[7:,:-1],q[7:,1:],hair)
                for e in (0,-1): quad(ix[0,:5,e],ix[1,:5,e],ix[0,1:6,e],ix[1,1:6,e],np.array(STEEL[side])*.8); quad(ix[0,6:-1,e],ix[1,6:-1,e],ix[0,7:,e],ix[1,7:,e],np.array(BRISTLE[side])*.95)
                quad(ix[0,-1,:-1],ix[0,-1,1:],ix[1,-1,:-1],ix[1,-1,1:],hair*.92); quad(ix[0,0,:-1],ix[0,0,1:],ix[1,0,:-1],ix[1,0,1:],np.array(STEEL[side])*.8)
        s.V=np.concatenate(V,1); s.F=np.ascontiguousarray(np.concatenate(F),np.int32); s.C=np.concatenate(C)
    def px(s,cam={}): uv,z=sim.project(s.V,**cam); return np.ascontiguousarray(np.concatenate([uv,z[...,None]],-1),F32)
    def colours(s,j,amb):
        """flat shading at frame j"""
        v=s.V[j]; a=v[s.F[:,0]]; n=np.cross(v[s.F[:,1]]-a,v[s.F[:,2]]-a); n/=np.linalg.norm(n,axis=1,keepdims=True)+1e-12
        return np.ascontiguousarray(np.clip(s.C*(amb+(1-amb)*np.abs(n@LIGHT))[:,None]+.12*(np.abs(n@GLOSS)**6)[:,None]*(np.arange(len(n))<s.nrob)[:,None],0,1),F32)
class Canvas:
    def __init__(s,w,h,S): s.w,s.h,s.S=w,h,S; s.W,s.H=w*S,h*S; s.z=np.empty((s.H,s.W),F32); s.id=np.empty((s.H,s.W),np.int32); s.rgb=np.empty((s.H,s.W,3),F32); s.c=np.empty((h,w),F32); s.u8=np.empty((h,w,3),np.uint8)
    def begin(s,bg=None,sh=None): LIB.begin(s.W,s.H,_p(s.z),_p(s.id),_p(s.rgb),None if bg is None else _p(bg),None if sh is None else _p(sh))
    def mesh(s,px,F,col,tid): LIB.draw_mesh(s.W,s.H,_p(s.z),_p(s.rgb),_p(s.id),len(F),_p(px),_p(F),None if col is None else _p(col),tid,cf(s.S))
    def spheres(s,sp,col,tid,L=(0,0,-1),amb=.5,spec=0.): L=np.array(L,F32); LIB.draw_spheres(s.W,s.H,_p(s.z),_p(s.rgb),_p(s.id),len(sp),_p(sp),None if col is None else _p(col),tid,_p(L),cf(amb),cf(spec),cf(s.S))
    def cover(s,tid): LIB.cover(s.w,s.h,s.S,_p(s.id),tid,_p(s.c)); return s.c
    def picture(s): LIB.resolve(s.w,s.h,s.S,_p(s.rgb),_p(s.u8)); return s.u8
def sphere_px(X,rad,cam={}):
    uv,z=sim.project(X,**cam); K=cam.get('K',CAL['K']); return np.ascontiguousarray(np.c_[uv,z,K[0]*rad/z,K[1]*rad/z,rad],F32)
# ---------------------------------------------------------------- masks
def visible_beads(rob,r,p,frames=None,S=3,thr=.5):
    """bead mask of each frame: beads seen by the camera, minus what the arms and brushes hide"""
    sc=Scene(rob,p,r,frames); P=sc.px(); cv=Canvas(224,224,S); out=np.zeros((len(sc.idx),224,224),bool)
    for j,i in enumerate(sc.idx): cv.begin(); cv.spheres(sphere_px(r['x'][i],r['rad']*p['r_vis']),None,1); cv.mesh(P[j],sc.F,None,2); out[j]=cv.cover(1)>=thr
    return out
def clean_mask(rob,mask,p):
    """drop red spots of the first mask that lie on a brush or an arm (reflections on the metal)"""
    q={k:[] for k in ('top','root','rest')}
    for s in SIDES:
        R,h=sim.hand_poses(rob,s)
        for k,Q in zip(q,sim.tines(s,p)): q[k].append(Q@R[0].T+h[0])
    r={k:np.stack(v)[None] for k,v in q.items()}; r['tip']=r['rest']; sc=Scene(rob,p,r,[0]); cv=Canvas(224,224,1); cv.begin(); cv.mesh(sc.px()[0],sc.F,None,2)
    b=cv2.dilate((cv.id==2).astype(np.uint8),np.ones((5,5)))>0; n,l=cv2.connectedComponents(mask.astype(np.uint8)); out=mask.copy(); big=np.bincount(l.ravel())[1:].argmax()+1 if n>1 else 0
    for k in range(1,n):
        if k!=big and b[l==k].mean()>.5: out[l==k]=False
    return out
# ---------------------------------------------------------------- static picture for the videos
FRAME=np.array([(75.6,43.4),(146.6,41.0),(158.6,133.0),(62.6,136.0)])      # drawn black frame, px
MARKS=np.array([(51,17.3),(167,14.6),(6.6,181.5),(202.4,178.6)]); MARK_H=np.array([(2.9,2.4),(3.1,2.4),(4.2,5.6),(5.,5.9)])      # yellow markers
def background(first,mask,brush):
    """first.png without beads and brushes: smooth table colour, frame lines and markers redrawn where hidden"""
    F=first.astype(F32); H,W=mask.shape; hole=cv2.dilate((mask>0).astype(np.uint8),np.ones((7,7)))|cv2.dilate(brush.astype(np.uint8),np.ones((11,11)))
    hsv=cv2.cvtColor(first,cv2.COLOR_BGR2HSV); teal=(hsv[...,0]>78)&(hsv[...,0]<108)&(hsv[...,1]>95); y,x=np.mgrid[:H,:W]
    ok=teal&(hole==0)&(y>8)&(y<184)&(x>1)&(x<W-2); u,v=x/W*2-1,y/H*2-1; A=np.stack([u**i*v**j for i in range(4) for j in range(4-i)],-1); C=np.linalg.lstsq(A[ok],F[ok],rcond=None)[0]
    lo,hi=np.percentile(F[ok],[1,99],axis=0); poly=np.clip(A@C,lo,hi).astype(F32); num=np.zeros_like(F); den=np.zeros((H,W,1),F32); w=ok.astype(F32); res=(F-poly)*w[...,None]
    for sg,q in ((3,1.),(8,.05),(20,.002)): num+=q*cv2.GaussianBlur(res,(0,0),sg); den+=q*cv2.GaussianBlur(w,(0,0),sg)[...,None]
    fill=np.clip(poly+num/(den+1e-4),lo,hi); a=cv2.GaussianBlur(hole.astype(F32),(0,0),.8)[...,None]; out=F*(1-a)+fill*a
    S=8; L=np.zeros((H*S,W*S),np.uint8); cv2.polylines(L,[(FRAME*S).round().astype(np.int32).reshape(-1,1,2)],True,255,7,cv2.LINE_AA); l=cv2.resize(L,(W,H),interpolation=cv2.INTER_AREA).astype(F32)[...,None]/255*a
    out=out*(1-.75*l)+np.array([60,45,15],F32)*.75*l
    for c,h in zip(MARKS,MARK_H):
        if hole[int(np.clip(c[1],0,H-1)),int(np.clip(c[0],0,W-1))]:
            M=np.zeros((H*S,W*S),np.uint8); cv2.fillPoly(M,[((c+np.array([(-1,-1),(.7,-1),(1,1),(-.7,1)])*h)*S).astype(np.int32)],255); q=cv2.resize(M,(W,H),interpolation=cv2.INTER_AREA).astype(F32)[...,None]/255*a; out=out*(1-q)+np.array([125,240,235],F32)*q
    return np.clip(out,0,255).astype(np.uint8)
def shadow_px(V,cam={}):
    """points of V projected along the light onto the table, in px"""
    q=V-(np.maximum(V[...,2:]-ZT,0)/LIGHT[2])*LIGHT; q[...,2]=ZT; uv,z=sim.project(q,**cam); return np.ascontiguousarray(np.concatenate([uv,z[...,None]],-1),F32)
def bead_colours(first,mask,n):
    c=np.median(first[mask>0],0)[::-1]/255.; rng=np.random.default_rng(3); return np.ascontiguousarray(np.clip(c*rng.uniform(.88,1.10,(n,1))+rng.normal(0,.012,(n,3)),0,1),F32)
class Keep:
    """collects frames instead of writing a file (used for tests)"""
    def __init__(s): s.f=[]
    def send(s,b): s.f.append(b.copy())
    def close(s): pass
class Writer:
    def __init__(s,path,w,h,fps):
        import imageio_ffmpeg as f; s.g=f.write_frames(path,(w,h),fps=fps,codec='libx264',pix_fmt_in='rgb24',pix_fmt_out='yuv420p',macro_block_size=1,output_params=['-crf','15','-preset','veryfast','-threads','1']); s.g.send(None)
    def send(s,b): s.g.send(b.tobytes())
    def close(s): s.g.close()
def first_background(rob,r,p,first,mask):
    sc=Scene(rob,p,r,[0]); c=Canvas(224,224,1); c.begin(); c.mesh(sc.px()[0],sc.F,None,2); return background(first,mask,c.id==2)
def render_camera(rob,r,p,first,mask,path,fps,S=3,frames=None,bg=None):
    """the scene as the recorded camera sees it, 224x224"""
    W=224; sc=Scene(rob,p,r,frames); P=sc.px(); Q=shadow_px(sc.V); cv=Canvas(W,W,S); sm=Canvas(W,W,1); g=Keep() if path is None else Writer(path,W,W,fps); bg=first_background(rob,r,p,first,mask) if bg is None else bg
    bg=np.ascontiguousarray(np.clip(cv2.resize(bg,None,fx=S,fy=S,interpolation=cv2.INTER_CUBIC)[...,::-1],0,255),F32)/255; bg=np.ascontiguousarray(bg); col=bead_colours(first,mask,len(r['rad'])); L=CAL['cam_R']@np.array([.25,.2,.95])
    for j,i in enumerate(sc.idx):
        low=sc.V[j][sc.F[:,0],2]<.16; sm.begin(); sm.mesh(Q[j],np.ascontiguousarray(sc.F[low]),None,1); sh=cv2.GaussianBlur((sm.id==1).astype(F32),(0,0),4.); s=sphere_px(r['x'][i],r['rad']*p['r_vis'])
        cv.begin(bg,np.ascontiguousarray(cv2.resize(sh,(W*S,W*S),interpolation=cv2.INTER_LINEAR)*F32(.12))); k=sh[np.clip(s[:,1].astype(int),0,W-1),np.clip(s[:,0].astype(int),0,W-1)][:,None]
        cv.spheres(s,np.ascontiguousarray(np.minimum(col*1.03,1)*(1-.15*k),F32),1,L,.88,.05); cv.mesh(P[j],sc.F,sc.colours(j,.92),2); g.send(cv.picture())
    g.close(); return g
def look_at(eye,at,f,W,H):
    eye,at=np.array(eye,float),np.array(at,float); z=at-eye; z/=np.linalg.norm(z); x=np.cross(z,[0,0,1.]); x/=np.linalg.norm(x); R=np.stack([x,np.cross(z,x),z]); return dict(R=R,t=-R@eye,K=np.array([f,f,W/2,H/2,0,0]))
def render_novel(rob,r,p,first,mask,path,fps,W=640,H=480,S=2,frames=None,bg=None):
    """the same run seen from the other side of the table"""
    cam=look_at((.93,-.16,.52),(.24,.33,.02),500,W,H); sc=Scene(rob,p,r,frames,static=True); P=sc.px(cam); Q=shadow_px(sc.V,cam); cv=Canvas(W,H,S); sm=Canvas(W,H,1); g=Keep() if path is None else Writer(path,W,H,fps)
    # table texture seen from above, taken from the first frame
    bg=first_background(rob,r,p,first,mask) if bg is None else bg; m=.0015; x0,x1,y0,y1=-.12,.72,-.32,.92; gx=np.arange(x0,x1,m); gy=np.arange(y0,y1,m); Y,X=np.meshgrid(gy,gx); uv,z=sim.project(np.stack([X,Y,np.full_like(X,ZT)],-1))
    tex=cv2.remap(bg,np.clip(uv[...,0]-.5,1,222).astype(F32),np.clip(uv[...,1]-.5,9,182).astype(F32),cv2.INTER_CUBIC).astype(F32); far=(uv[...,0]<1)|(uv[...,0]>222)|(uv[...,1]>182)|(uv[...,1]<9); ft=cv2.GaussianBlur(tex,(0,0),12); a=cv2.GaussianBlur(far.astype(F32),(0,0),4)[...,None]; tex=tex*(1-a)+ft*a
    q=np.array([[x0,y0],[x1,y0],[x1,y1],[x0,y1]]); C,_=sim.project(np.c_[q,np.full(4,ZT)],**cam); M=cv2.getPerspectiveTransform(np.float32([[0,0],[0,len(gx)],[len(gy),len(gx)],[len(gy),0]]),np.float32(C*S))
    base=np.broadcast_to(np.linspace(.80,.62,H*S)[:,None,None]*np.array([.93,.94,.97]),(H*S,W*S,3)).astype(F32).copy(); e3=np.concatenate([np.c_[q,np.full(4,ZT)],np.c_[q,np.full(4,ZT-.03)]])
    for i,j in ((0,1),(1,2),(2,3),(3,0)): cv2.fillConvexPoly(base,(sim.project(e3[[i,j,j+4,i+4]],**cam)[0]*S).round().astype(np.int32),(.86,.87,.88))      # table edge
    T=cv2.warpPerspective(tex,M,(W*S,H*S),flags=cv2.INTER_LINEAR)[...,::-1]/255; k=cv2.warpPerspective(np.ones(tex.shape[:2],F32),M,(W*S,H*S)); base=np.ascontiguousarray(base*(1-k[...,None])+T*k[...,None],F32); k=cv2.resize(k,(W,H),interpolation=cv2.INTER_AREA); col=bead_colours(first,mask,len(r['rad'])); L=cam['R']@np.array([.25,.2,.95])
    for j,i in enumerate(sc.idx):
        low=sc.V[j][sc.F[:,0],2]<.6; X=r['x'][i]; sm.begin(); sm.mesh(Q[j],np.ascontiguousarray(sc.F[low]),None,1); sh=cv2.GaussianBlur((sm.id==1).astype(F32),(0,0),4.)*F32(.30)
        d=sphere_px(np.c_[X[:,:2]-.4*(X[:,2:]-ZT)*[.5,1.],np.full(len(X),ZT)],r['rad']*1.1,cam); d[:,4]*=.7; sm.begin(); sm.spheres(d,None,1); sh=np.maximum(sh,cv2.blur((sm.id==1).astype(F32),(3,3))*F32(.4))*k
        cv.begin(base,np.ascontiguousarray(cv2.resize(sh,(W*S,H*S),interpolation=cv2.INTER_LINEAR))); cv.spheres(sphere_px(X,r['rad'],cam),col,1,L,.42,.35); cv.mesh(P[j],sc.F,sc.colours(j,.66),2); g.send(cv.picture())
    g.close(); return g
