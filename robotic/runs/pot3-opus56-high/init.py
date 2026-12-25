"""Start pose of the pot (x, y, yaw on the stove/counter) fitted to the first-frame mask (and image for the yaw)."""
import numpy as np, cv2
from scipy.optimize import least_squares
from geom import *
def edge(m):
    m=np.pad(m,1); a=np.argwhere(m[:,1:]!=m[:,:-1]); b=np.argwhere(m[1:]!=m[:-1])
    return np.concatenate([np.c_[a[:,1]+.5,a[:,0]],np.c_[b[:,1],b[:,0]+.5]])-1.
def hull(p): return p[cv2.convexHull(p.astype(np.float32),returnPoints=False)[:,0]]
def sd(a,q):
    e=np.roll(a,-1,0)-a; L=(e**2).sum(1)+1e-12; w=q[:,None]-a; t=np.clip((w*e).sum(2)/L,0,1)
    d=np.linalg.norm(w-t[...,None]*e,axis=2).min(1); c=e[:,0]*w[...,1]-e[:,1]*w[...,0]
    return np.where((c>=0).all(1)|(c<=0).all(1),-d,d)
def Rz(a): c,s=np.cos(a),np.sin(a); return np.array([[c,-s,0],[s,c,0],[0,0,1.]])
def level(P,x,y=3.):
    if SINK[0]+.3<x<SINK[1]-.3 and SINK[2]+.3<y<SINK[3]-.3: return P['z']['sink']
    return P['z']['stove'] if x<STOVE[1]+.4 and y>STOVE[2]-.3 else P['z']['counter']
def parts(P):
    q=P['pot']; R,H,Rb,cr=q['R'],q['H'],q['Rb'],q['cr']; rb,z1,z2=q['band']; Lh,w1,w2=q['handle']; h1,h2=q['hz']
    th=np.linspace(0,2*np.pi,48,endpoint=False); C=np.c_[np.cos(th),np.sin(th)]; ring=lambda r,z:np.c_[C*r,np.full(48,z)]
    h=np.array([[r,w*s,z] for r,w in ((rb*.95,w1),(rb+Lh,w2)) for s in (-1,1) for z in (h1,h2)])
    return [np.concatenate([ring(Rb-cr,0),ring(Rb-.3*cr,.3*cr),ring(Rb,cr),ring(R,H)]),np.concatenate([ring(rb,z1),ring(rb,z2)]),h,h*[-1,-1,1]]
def fit_pose(P,mask,occ=None):
    """occ: pixels where something (the robot) hides the pot; silhouette edges there and at the image border are not pot outline"""
    c=P['cam']; cam=Cam(c['f'],c['r'],c['cx'],c['cy'],c['R'],c['pos']); m=mask>0; q0=edge(m)
    u=cv2.resize(m.astype(np.uint8),None,fx=4,fy=4,interpolation=cv2.INTER_NEAREST); S=(cv2.distanceTransform(1-u,cv2.DIST_L2,5)-cv2.distanceTransform(u,cv2.DIST_L2,5))/4
    from scipy.ndimage import map_coordinates
    sdt=lambda p: map_coordinates(S,[(p[:,1]+.5)*4-.5,(p[:,0]+.5)*4-.5],order=1,mode='nearest')
    st=occluder_static(P); front=raster(cam,st.V,st.F,1)[1]>=0; hid=np.zeros(m.shape,bool) if occ is None else occ.astype(bool)
    pts=parts(P); C0=np.argwhere(m).mean(0)[::-1]
    def dens(h,n): a=np.r_[h,h[:1]]; L=np.r_[0,np.cumsum(np.linalg.norm(np.diff(a,axis=0),axis=1))]; t=np.linspace(0,L[-1],n,endpoint=False); return np.c_[np.interp(t,L,a[:,0]),np.interp(t,L,a[:,1])]
    d=cam.R.T@np.array([(C0[0]-cam.cx)/cam.f,(C0[1]-cam.cy)/cam.f/cam.r,1]); best=[]
    def run(z,hid):
        X=cam.pos+d*((.33+z)-cam.pos[2])/d[2]; H,W=m.shape; best=[]; K=cv2.distanceTransform((~np.pad(hid,1,constant_values=True)).astype(np.uint8),cv2.DIST_L2,5)
        near=map_coordinates(K,[q0[:,1]+1,q0[:,0]+1],order=1,mode='nearest'); q=q0[near>1.6]; q=q if len(q)>25 else q0
        free=lambda p: map_coordinates(K,[p[:,1]+1,p[:,0]+1],order=1,mode='constant',cval=0)>1.2
        def res(v):
            hs=[hull(cam.proj(p@Rz(v[2]).T+[v[0],v[1],z])[0]) for p in pts]; o=[]
            for h,n,w in zip(hs,(40,30,16,16),(1,1,1.5,1.5)): e=dens(h,n); o.append(np.maximum(sdt(e),0)*w*free(e))
            return np.r_[np.min([sd(h,q) for h in hs],0),np.concatenate(o)]
        for a in np.arange(0,np.pi,np.pi/10):
            r=least_squares(res,[X[0],X[1],a],loss='soft_l1',f_scale=.7,diff_step=1e-5,max_nfev=30,x_scale=[.1,.1,.2]); best.append((r.cost,r.x))
        best.sort(key=lambda b:b[0]); return best
    lv=[P['z']['stove'],P['z']['counter']]; X=cam.pos+d*((.33+lv[1])-cam.pos[2])/d[2]; z=level(P,X[0],X[1]); z=lv[0] if z==lv[0] else lv[1]; best=run(z,hid); zz=level(P,*best[0][1][:2])
    if zz in lv and zz!=z: z=zz; best=run(z,hid)
    elif zz not in lv or best[0][0]>40:                                      # perhaps the pot already stands in the sink
        b2=run(P['z']['sink'],hid|front)
        if level(P,*b2[0][1][:2])==P['z']['sink'] and b2[0][0]/max(1,(~front&m).sum())**.5<best[0][0]/m.sum()**.5: best,z=b2,P['z']['sink']
    return best,z
def start_pose(P,mask,first,occ=None):
    """x, y, yaw. z level. The silhouette leaves the yaw open while a handle points at the camera. Then the shaded right end
    of the handle, a sharp dark step in the brightness along the wooden band, gives the yaw."""
    b,z=fit_pose(P,mask,occ); c0=b[0][0]; cam=Cam(*[P['cam'][k] for k in ('f','r','cx','cy','R','pos')]); x,y,a0=b[0][1]
    rel=np.array([np.angle(np.exp(2j*(v[2]-a0)))/2 for c,v in b if c<c0+4])
    if np.ptp(rel)<np.radians(8): return x,y,a0,z
    rb=P['pot']['band'][0]+.01; view=np.arctan2(cam.pos[1]-y,cam.pos[0]-x); phi=np.arange(view-1.3,view+1.3,.02); g=first.astype(np.float32).mean(2); S=0
    for h in np.linspace(.48,.57,4):
        p,_=cam.proj(np.c_[rb*np.cos(phi)+x,rb*np.sin(phi)+y,np.full(len(phi),h+z)]); S=S+cv2.remap(g,p[None,:,0].astype(np.float32),p[None,:,1].astype(np.float32),cv2.INTER_LINEAR)[0]/4
    best=(0,a0)
    for a in np.arange(a0+rel.min()-.12,a0+rel.max()+.12,.02):
        e=a+.25; e=view+np.angle(np.exp(2j*(e-view)))/2                       # dark end of the handle that faces the camera
        at=lambda u,v:np.interp(e+np.linspace(u,v,6),phi,S).mean()
        if abs(e-view)<1.1: best=max(best,(at(-.28,-.08)-at(-.02,.06)+.3*(at(.12,.2)-at(-.02,.06)),a))
    return x,y,(best[1] if best[0]>10 else a0),z
