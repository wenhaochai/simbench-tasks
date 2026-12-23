"""Geometry of the scene (metres, base frame of the arm), camera, kinematics of the arm. All constants were calibrated on the dev videos."""
import numpy as np, cv2
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation as Ro
import json, os
HERE = os.path.dirname(os.path.abspath(__file__))
C = json.load(open(os.path.join(HERE, 'scene.json')))
CAM = np.array(C['cam']); SCOOP = np.array(C['scoop']); LIGHT = np.array(C['light']); ZT = C['zt']
BOX = C['box']; TRAY = C['tray']

# ---- arm (YAM): link offsets and joint axes
LINK = np.array([[.02,0,.104],[-.264,0,0],[.245,0,.06],[.074,0,0],[.085,0,0],[.085,0,0]])
AX = [('z',1),('y',1),('y',-1),('y',-1),('z',-1),('x',1)]
def _rot(ax, a):
    v = np.zeros((len(a),3)); v[:,'xyz'.index(ax)] = a
    return Ro.from_rotvec(v).as_matrix()
def fk(q):
    """hand position (n,3), hand rotation (n,3,3), joint positions (n,7,3)"""
    R = np.repeat(np.eye(3)[None], len(q), 0); x = np.zeros((len(q),3)); P = [x]
    for j,(a,s) in enumerate(AX):
        R = R@_rot(a, s*q[:,j]); x = x + R@LINK[j]; P.append(x)
    return x, R, np.stack(P,1)

# ---- camera: x_cam = R (X - c), radial distortion k1
def cam_vec(c=CAM):
    return np.r_[Ro.from_rotvec(c[:3]).as_matrix().ravel(), c[3:6], c[6], c[7], 320., 240.]
def project(X, c=CAM):
    Y = (X-c[3:6])@Ro.from_rotvec(c[:3]).as_matrix().T
    u = Y[...,:2]/Y[...,2:]
    return u*(1+c[7]*(u**2).sum(-1,keepdims=True))*c[6]+[320,240]

# ---- containers: rounded rectangle at the rim and at the floor, joined by walls
def ring(l, w, rad, ns):
    if ns == 0: return np.array([[-l,-w],[-l,w],[l,w],[l,-w]])/2
    P = []
    for sx,sy,a0 in ((-1,-1,180),(1,-1,270),(1,1,0),(-1,1,90)):
        for a in np.radians(a0+np.linspace(0,90,ns+1)):
            P.append([sx*(l/2-rad)+rad*np.cos(a), sy*(w/2-rad)+rad*np.sin(a)])
    return np.array(P)
def container(cx, cy, yaw, rl, rw, rrad, zr, fl, fw, frad, zf, ns, sid):
    c, s = np.cos(yaw), np.sin(yaw); M = np.array([[c,-s],[s,c]])
    A = ring(rl,rw,rrad,ns)@M.T+[cx,cy]; B = ring(fl,fw,frad,ns)@M.T+[cx,cy]; n = len(A)
    A = np.c_[A,np.full(n,zr)]; B = np.c_[B,np.full(n,zf)]; T = []; S = []
    for i in range(n):
        j = (i+1)%n
        T += [[A[i],B[i],B[j]],[A[i],B[j],A[j]]]; S += [sid+1+i]*2
    for i in range(1,n-1): T.append([B[0],B[i],B[i+1]]); S.append(sid)
    return np.array(T), S
def scoop_tris():
    L,T,R_,V,B = SCOOP
    return np.array([[L,T,V],[T,R_,V],[R_,B,V],[B,L,V]])
def box_tris(b=BOX):
    return container(b['cx'],b['cy'],b['yaw'],b['l'],b['w'],0,b['zr'],b['fl'],b['fw'],0,b['zf'],0,100)
def tray_tris(pose):
    t = TRAY
    return container(*pose,t['l'],t['w'],t['rr'],t['zr'],t['fl'],t['fw'],t['fr'],t['zf'],3,200)
def table_tris():
    a,b = np.array([[-1.,-1.5,ZT],[2,-1.5,ZT],[2,1.5,ZT]]), np.array([[-1.,-1.5,ZT],[2,1.5,ZT],[-1,1.5,ZT]])
    return np.array([a,b]), [1,1]

def tray_pose(region):
    """tray position: move the tray (outline known in its own frame) until it covers the tray part of region.png"""
    m = region.copy(); m[:,:200] = 0
    P = np.array(TRAY['outline']); D0 = np.array(TRAY['pose'])
    if m.sum() < 1000: return D0
    ys,xs = np.nonzero(m); cen = np.array([xs.mean(),ys.mean()])
    def poly(p):
        c,s = np.cos(p[2]),np.sin(p[2]); X = P@np.array([[c,s],[-s,c]])+p[:2]
        return project(np.c_[X,np.full(len(X),TRAY['zr'])])
    dt = cv2.distanceTransform(m.astype(np.uint8),cv2.DIST_L2,5)-cv2.distanceTransform((~m).astype(np.uint8),cv2.DIST_L2,5)
    def cost(q):
        u = poly(D0+q*[.01,.01,.05])
        v = cv2.remap(dt.astype(np.float32),u[:,0].astype(np.float32),u[:,1].astype(np.float32),cv2.INTER_LINEAR,borderValue=-50)
        return float((np.abs(v)).mean())
    best = min((minimize(cost,[a,b,0],method='Nelder-Mead',options=dict(xatol=1e-3,fatol=1e-4)) for a in (-1,0,1) for b in (-1,0,1)),key=lambda r:r.fun)
    return D0+best.x*[.01,.01,.05]

# ---- start level of the peas: a smooth height field, fitted to the shadow of the scoop in the first frame
def level(x, y, H, a=.20, w=.05, h0=.037):
    """height of the pea surface: h0 at the back and the left wall (seen in the image), rising by H towards the front middle"""
    b = BOX; c,s = np.cos(b['yaw']),np.sin(b['yaw']); u = (x-b['cx'])*c+(y-b['cy'])*s; v = -(x-b['cx'])*s+(y-b['cy'])*c
    ss = lambda t: np.clip(t,0,1)**2*(3-2*np.clip(t,0,1))
    return h0+H*ss((u+b['fl']/2)/a)*ss((v+b['fw']/2)/w)
def _pixel_rays(u, cam):
    d = (u-[cam[14],cam[15]])/cam[12]; e = d.copy()
    for _ in range(6): e = d/(1+cam[13]*(e**2).sum(1,keepdims=True))
    return np.c_[e,np.ones(len(e))]@cam[:9].reshape(3,3)
def fit_level(img, mask, q0, grid=np.arange(-.01,.0401,.0025), full=False, **kw):
    hx,hR,_ = fk(q0[None]); T = hx[0]+scoop_tris()@hR[0].T
    g = cv2.GaussianBlur(cv2.cvtColor(img,cv2.COLOR_BGR2GRAY),(0,0),2).astype(float)
    m = cv2.erode(mask.astype(np.uint8),np.ones((5,5))); ys,xs = np.nonzero(m); k = slice(None,None,3); ys,xs = ys[k],xs[k]
    cam = cam_vec(); d = _pixel_rays(np.c_[xs,ys].astype(float),cam); o = CAM[3:6]; val = g[ys,xs]; best = []
    for H in grid:
        z = np.full(len(d),.04)
        for _ in range(8):
            X = o+d*((z-o[2])/d[:,2])[:,None]; z = .5*z+.5*level(X[:,0],X[:,1],H,**kw)
        X = o+d*((z-o[2])/d[:,2])[:,None]; D = LIGHT-X; sh = np.zeros(len(X),bool)
        for a,b,c in T:                                   # ray pea -> light against the scoop faces
            e1,e2 = b-a,c-a; h = np.cross(D,e2); det = h@e1; f = X-a; u = (f*h).sum(1)/det; qq = np.cross(f,e1); v = (D*qq).sum(1)/det; t = qq@e2/det
            sh |= (u>=0)&(v>=0)&(u+v<=1)&(t>0)&(t<1)
        best.append(-np.corrcoef(sh,val)[0,1] if sh.any() and (~sh).any() else -1)
    best = np.array(best); return (grid,best) if full else (grid[best.argmax()],best.max())
