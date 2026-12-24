"""Pictures of the simulated scene: own rasterizer, table and towel textures from first.png, robot from simple solids, soft shadows.
Nothing here changes the simulation; it only draws the simulated cloth and the bodies."""
import ctypes, numpy as np, cv2
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve
from scipy.interpolate import CubicSpline
import robot
F, I = ctypes.c_float, ctypes.c_int
_p = lambda a, t: a.ctypes.data_as(ctypes.POINTER(t))

# ---------------------------------------------------------------- solids (vertices, triangles) in the zero-pose base frame of an arm
def loft(R):
    """closed solid through rings of equally many points"""
    R = [np.asarray(r,float) for r in R]; k = len(R[0]); V = np.concatenate(R+[R[0].mean(0)[None],R[-1].mean(0)[None]]); T = []; a, b = len(R)*k, len(R)*k+1
    for i in range(len(R)-1):
        for j in range(k): q = (j+1)%k; T += [(i*k+j,i*k+q,(i+1)*k+q),(i*k+j,(i+1)*k+q,(i+1)*k+j)]
    for j in range(k): q = (j+1)%k; T += [(a,q,j),(b,(len(R)-1)*k+j,(len(R)-1)*k+q)]
    return V, np.array(T)
def rect(x, y0, y1, z0, z1, r):
    """rounded rectangle in the plane x"""
    a = np.linspace(0,np.pi/2,4); c = []
    for cy, cz, o in ((y1-r,z1-r,0),(y0+r,z1-r,1),(y0+r,z0+r,2),(y1-r,z0+r,3)): c += [(x,cy+r*np.cos(t+o*np.pi/2),cz+r*np.sin(t+o*np.pi/2)) for t in a]
    return c
def box(x0, x1, y0, y1, z0, z1, r=.004): return loft([rect(x0,y0+r,y1-r,z0+r,z1-r,r),rect(x0+r,y0,y1,z0,z1,r),rect(x1-r,y0,y1,z0,z1,r),rect(x1,y0+r,y1-r,z0+r,z1-r,r)])
def prism(P, y0, y1, r=.003):
    """polygon (x,z) extruded along y with bevelled edges"""
    P = np.asarray(P,float); c = P.mean(0); Q = c+(P-c)*(1-r/np.linalg.norm(P-c,axis=1).max()); f = lambda A, y: [(a,y,b) for a,b in A]
    return loft([f(Q,y0),f(P,y0+r),f(P,y1-r),f(Q,y1)])
def cyl(c, ax, r, h0, h1, n=22):
    t = np.linspace(0,2*np.pi,n,endpoint=False); e = np.eye(3); u, v = e[(ax+1)%3], e[(ax+2)%3]; c = np.asarray(c,float); g = lambda h, q: [c+e[ax]*h+q*(np.cos(a)*u+np.sin(a)*v) for a in t]
    b = min(.004,r/3); return loft([g(h0,r-b),g(h0+b,r),g(h1-b,r),g(h1,r-b)])
def bar(a, b, w, t):
    """straight bar from a to b in the (x,z) plane, width w, y range t"""
    a, b = np.array(a,float), np.array(b,float); d = (b-a)/np.linalg.norm(b-a); n = np.array([-d[1],d[0]])*w/2; return prism([a-n-d*w/2,b-n+d*w/2,b+n+d*w/2,a+n-d*w/2], *t, r=.0015)
def tube(C, r, n=8):
    C = np.asarray(C,float); T = np.gradient(C,axis=0); T /= np.linalg.norm(T,axis=1,keepdims=True)+1e-12; u = np.cross(T[0],[0,0,1.]) + 1e-6; R = []; a = np.linspace(0,2*np.pi,n,endpoint=False)[:,None]
    for c, t in zip(C,T): u = u-(u@t)*t; u /= np.linalg.norm(u)+1e-12; w = np.cross(t,u); R.append(c+r*(np.cos(a)*u+np.sin(a)*w))
    return np.array(R)

BLACK, DARK, WHITE, GREY, SILVER, LAMP = (26,26,27), (52,50,48), (240,236,234), (225,220,216), (205,206,206), (120,300,110)
def arm_parts():
    """(body, mesh, colour, gloss); body 0 base, 1..6 links, 7 and 8 fingers"""
    s = [(np.cos(t)*.036-.247, np.sin(t)*.036+.104) for t in np.linspace(np.pi,2*np.pi,14)]; Y = lambda x, w, z0, z1, r, c: rect(x,c-w,c+w,z0,z1,r)
    P = [(0, box(-.060,.075,-.062,.062,0,.055,.008), BLACK, .3), (0, box(-.105,-.065,-.29,.29,0,.040,.003), BLACK, .3), (1, cyl((0,0,0),2,.043,.05,.075), BLACK, .3), (1, box(-.043,.048,-.038,.038,.068,.146,.012), BLACK, .3),
         (2, cyl((.02,0,.104),1,.043,-.05,.05), BLACK, .3), (2, box(-.225,.0,-.029,.029,.074,.134,.012), GREY, .3), (2, cyl((-.244,0,.104),1,.043,-.04,.04), DARK, .3),
         (3, prism(s+[(-.213,.200),(-.222,.215),(-.268,.215),(-.280,.200)],-.026,.042,.010), BLACK, .35), (3, box(-.285,-.222,-.050,-.028,.070,.190,.006), BLACK, .3),
         (3, loft([Y(-.222,.016,.146,.200,.010,-.002),Y(-.212,.022,.142,.207,.014,-.002),Y(-.15,.022,.142,.211,.016,-.003),Y(-.09,.021,.140,.209,.016,-.005),Y(-.04,.020,.134,.202,.015,-.006),Y(-.008,.018,.129,.193,.013,-.007),Y(.0,.013,.134,.188,.010,-.007)]), WHITE, .25),
         (4, box(-.012,.034,-.031,.031,.133,.196,.010), BLACK, .4), (5, box(.030,.074,-.030,.030,.136,.200,.008), BLACK, .4), (5, box(.030,.074,-.033,.033,.198,.272,.010), BLACK, .5), (4, box(-.010,.030,-.028,.028,.194,.226,.004), BLACK, .4),
         (6, cyl((0,0,.164),0,.034,.070,.142), BLACK, .4), (6, box(.146,.186,-.076,.076,.126,.198,.004), BLACK, .3), (6, box(.120,.150,-.040,.040,.130,.200,.006), BLACK, .3),
         (6, prism([(.098,.196),(.150,.196),(.166,.236),(.150,.244)],-.026,.026,.002), DARK, .3), (6, box(.140,.182,-.046,.046,.212,.258,.010), SILVER, .7), (6, box(.180,.186,-.030,.030,.220,.250,.002), BLACK, .6), (6, box(.139,.146,.034,.0385,.172,.180,.001), LAMP, 0), (6, box(.139,.146,-.0385,-.034,.172,.180,.001), LAMP, 0), (5, box(.071,.0755,-.026,-.018,.206,.212,.001), LAMP, 0)]
    for b, s in ((7,1),(8,-1)):   # hollow triangular fingers
        y = lambda a, c: tuple(sorted((s*a,s*c)))
        P += [(b, bar((.182,.188),(.243,.1675),.008,y(.0005,.017)), BLACK, .3), (b, bar((.187,.123),(.243,.1645),.008,y(.0005,.017)), BLACK, .3), (b, bar((.184,.186),(.188,.126),.009,y(.0005,.020)), BLACK, .3)]
    return P
CABLE = np.array([[[.104,.033,.254],[.143,.106,.198],[.050,.133,.149],[.010,.110,.195],[-.070,-.001,.191],[-.154,.004,.188]],      # camera cable: 4 points on link 6, 2 on the forearm,
    [[.022,.022,.016],[.032,.011,-.026],[-.006,.014,-.012],[.015,-.015,-.022],[.017,-.015,.004],[.017,-.002,.007]],                      # and their shift per radian of the wrist joints 4..6
    [[.005,-.002,.000],[.004,.020,.019],[.012,-.001,.007],[-.027,-.017,.004],[-.007,-.008,.001],[-.006,-.002,-.001]],
    [[-.015,.023,-.037],[.008,.013,-.012],[.001,-.072,-.010],[-.033,-.003,-.011],[.002,.033,.007],[.010,-.004,-.001]]])
def cable(P, s, n=43):
    """the loose cable between camera and forearm as a smooth curve (picture only: it does not touch the towel)"""
    A, B = P[6], P[3]; RA, RB = A[:9].reshape(3,3), B[:9].reshape(3,3); R = RB.T@RA; q = np.array([np.arctan2(R[2,0],R[0,0]), -np.arcsin(np.clip(R[1,0],-1,1)), np.arctan2(-R[1,2],R[1,1])])
    j = np.clip(q*[1,s,s]-[-.1358,-.1137,-.4241],-.7,.7); X = (CABLE[0]+j[0]*CABLE[1]+j[1]*CABLE[2]+j[2]*CABLE[3])*[1,s,1]; W = np.concatenate([X[:4]@RA.T+A[9:], X[4:]@RB.T+B[9:]])
    d = np.r_[0,np.cumsum(np.linalg.norm(np.diff(W,axis=0),axis=1)**.5)]; return CubicSpline(d,W)(np.linspace(0,d[-1],n))

# ---------------------------------------------------------------- light: directions as slopes (x,y per unit height, towards the light) and weights
def _disk(c, r, w, n, ph=0.):
    k = np.arange(n); a = k*2.39996+ph; q = np.sqrt((k+.5)/n)*r; return np.stack([c[0]+q*np.cos(a), c[1]+q*np.sin(a), np.full(n,w/n)],1)
LIGHT = np.concatenate([_disk((.45,-.30),.16,.42,7), _disk((1.4,-.2),.25,.14,3,1.)])
class Shadows:
    res = .008; org = np.array([-.55,-1.25]); size = (230,240)   # height maps on the table, seen from each light direction
    def __init__(s, L): s.L = L; s.maps = []
    def build(s, V, T):
        s.maps = []
        for lx, ly, w in LIGHT:
            p = np.stack([(V[:,0]-V[:,2]*lx-s.org[0])/s.res, (V[:,1]-V[:,2]*ly-s.org[1])/s.res, V[:,2]+1], 1).astype(np.float32); m = np.zeros(s.size[::-1],np.float32); i = np.zeros(s.size[::-1],np.int32)
            s.L.raster(s.size[0],s.size[1],_p(p,F),len(T),_p(T,I),0,_p(m,F),_p(i,I),None); s.maps.append(m)
    def table(s):
        """fraction of the light that is blocked at the table"""
        o = sum(w*(m > 1.012) for m, (_,_,w) in zip(s.maps,LIGHT)).astype(np.float32); return cv2.GaussianBlur(o,(0,0),1.3)
    def at(s, X, N, bias):
        """direct light (cosine and shadow) at points with normals, 1 = flat and free"""
        d = np.zeros(len(X)); 
        for m, (lx,ly,w) in zip(s.maps,LIGHT):
            u = (X[:,0]-X[:,2]*lx-s.org[0])/s.res; v = (X[:,1]-X[:,2]*ly-s.org[1])/s.res; i = np.clip(np.rint(u).astype(int),0,s.size[0]-1); j = np.clip(np.rint(v).astype(int),0,s.size[1]-1)
            d += w*np.maximum(0,N[:,0]*lx+N[:,1]*ly+N[:,2])*(m[j,i] < X[:,2]+1+bias)
        return d

# ---------------------------------------------------------------- pictures of the empty table, from first.png only
SEAM = ((313.,0.),(340.5,465.))
def fill(im, bad, other=None):
    """smooth (harmonic) continuation of the table into the bad pixels"""
    s = 4; h, w = bad.shape; ok = (~(bad if other is None else bad|other)).astype(np.float32); A = cv2.resize(ok,(w//s,h//s),interpolation=cv2.INTER_AREA); S = cv2.resize(im*ok[...,None],(w//s,h//s),interpolation=cv2.INTER_AREA)/np.maximum(A,1e-6)[...,None]
    hole = A < .6; n = int(hole.sum()); idx = -np.ones(hole.shape,int); idx[hole] = np.arange(n); jy, jx = np.nonzero(hole); r, c, v = [], [], []; b = np.zeros((n,3)); dg = np.zeros(n)
    for dy, dx in ((0,1),(0,-1),(1,0),(-1,0)):
        y, x = jy+dy, jx+dx; q = (y >= 0)&(y < h//s)&(x >= 0)&(x < w//s); k = np.arange(n)[q]; y, x = y[q], x[q]; dg[k] += 1; o = hole[y,x]; r.append(k[o]); c.append(idx[y[o],x[o]]); v.append(-np.ones(o.sum())); np.add.at(b,k[~o],S[y[~o],x[~o]])
    M = sp.csc_matrix((np.concatenate(v+[dg+1e-9]),(np.concatenate(r+[np.arange(n)]),np.concatenate(c+[np.arange(n)]))),(n,n)); S[hole] = np.stack([spsolve(M,b[:,k]) for k in range(3)],1)
    B = cv2.GaussianBlur(cv2.resize(S,(w,h),interpolation=cv2.INTER_CUBIC),(0,0),2.); a = cv2.GaussianBlur(bad.astype(np.float32),(0,0),1.5)[...,None]; a = np.where(bad[...,None],1,a*0); return B*a+im*(1-a)
def seam_mask(w=3.5):
    y, x = np.mgrid[0:480,0:640]; d = abs(x-(SEAM[0][0]+(SEAM[1][0]-SEAM[0][0])*(y-SEAM[0][1])/(SEAM[1][1]-SEAM[0][1]))); return d, d < w

class Scene:
    def __init__(s, L, cam, im, mask, cloth0, tri, poses0):
        s.L, s.cam = L, cam; s.tri = tri; s.N = len(cloth0); s.sh = Shadows(L); parts = arm_parts(); s.body, V, N, C, G = [], [], [], [], []
        for a in range(2):   # flat shaded: three vertices per triangle
            for b in range(9):
                q = [(m, col, g) for k, m, col, g in parts if k == b]; v = np.concatenate([m[0][m[1]].reshape(-1,3) for m,_,_ in q]); t = v.reshape(-1,3,3); c = np.concatenate([np.repeat(m[0].mean(0)[None],len(m[1]),0) for m,_,_ in q]); n = np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0])
                n /= np.linalg.norm(n,axis=1,keepdims=True)+1e-15; n *= np.where((n*(t.mean(1)-c)).sum(1) < 0,-1,1)[:,None]; s.body.append((a*9+b, len(v))); V.append(v); N.append(np.repeat(n,3,0))
                C.append(np.concatenate([np.repeat(np.array(col,float)[None],3*len(m[1]),0) for m,col,_ in q])); G.append(np.concatenate([np.full(3*len(m[1]),g) for m,_,g in q]))
        s.V, s.Nr, s.C, s.G = V, N, np.concatenate(C), np.concatenate(G); s.nr = len(s.C)
        k, n = 43, 8; j = np.arange(n); s.ctri = np.concatenate([np.stack([np.stack([i*n+j,i*n+(j+1)%n,(i+1)*n+(j+1)%n],1),np.stack([i*n+j,(i+1)*n+(j+1)%n,(i+1)*n+j],1)],1).reshape(-1,3) for i in range(k-1)])
        nt = len(tri); s.T = np.ascontiguousarray(np.concatenate([tri, s.N+np.arange(s.nr).reshape(-1,3), s.N+s.nr+s.ctri, s.N+s.nr+k*n+s.ctri]).astype(np.int32)); s.nv = s.N+s.nr+2*k*n; s.ncl = nt
        s.uv = np.full((s.nv,2),-1.,np.float32); s.uv[:s.N] = cam.project(cloth0)[:,:2]
        # towel texture: the first frame, continued a little beyond the edge of the towel
        m = cv2.erode(mask.astype(np.uint8),np.ones((3,3),np.uint8)); _, lab = cv2.distanceTransformWithLabels(1-m,cv2.DIST_L2,5,labelType=cv2.DIST_LABEL_PIXEL); yx = np.argwhere(m > 0); lut = np.zeros((lab.max()+1,2),int); lut[lab[m > 0]] = yx; q = lut[lab]; s.tex = np.ascontiguousarray(im[q[...,0],q[...,1]].astype(np.float32))
        # empty table
        P = s.points(cloth0, poses0); zb = np.zeros((480,640),np.float32); ib = np.full((480,640),-1,np.int32); e = s.first_link; T = s.T[e:]; L.raster(640,480,_p(cam.project(P),F),len(T),_p(np.ascontiguousarray(T),I),0,_p(zb,F),_p(ib,I),None)
        s.sh.build(P, s.T); g = np.stack(np.meshgrid(np.arange(640),np.arange(480)),-1).astype(float); X = cam.unproject(g,0.); s.map = s.lookup(X); sh0 = cv2.remap(s.sh.table(),s.map,None,cv2.INTER_LINEAR,borderValue=0)
        im = im.astype(np.float32); gray = im.mean(-1); y, x = np.mgrid[0:480,0:640]; K = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,2*r+1)); dil = lambda m, r: cv2.dilate(m.astype(np.uint8),K(r)) > 0
        towel = dil(mask,7); dark = (gray < 125)&(y > 190)&(y < 455)&((x < 150)|(x > 500)); arm = dil(ib >= 0,8)|dil(dark,6)
        shadow = dil(sh0 > .03,4)&((x < 200)|(x > 455))&(y > 190); d, sm = seam_mask(); static = (y > 457)|((y > 436)&((x < 68)|(x > 592))); every = towel|arm|shadow|dil(((gray < 118)&((y > 415)|(y < 22))),4)|(y > 446)|sm; bad = (towel|arm|shadow)&~static
        def seam(p, where):   # draw the joint of the table again where it was hidden
            return np.where(where[...,None], p*(1-.42*np.exp(-(d/1.1)**2))[...,None], p)
        loop = (y > 424)&(x > 200)&(x < 280); s.plate = seam(fill(im, bad|(sm&(y < 458)), every), sm&(y < 458)).astype(np.float32)
        blob = ((x-395)/85.)**2+((y-300)/85.)**2 < 1; edge = ((y < 14)&(x > 425)&(x < 520))|((y < 22)&(x > 615)); s.clean = seam(fill(im, every|(y > 436)|loop|blob|edge), sm).astype(np.float32); s.im = im
    def lookup(s, X): return np.stack([(X[...,0]-Shadows.org[0])/Shadows.res,(X[...,1]-Shadows.org[1])/Shadows.res],-1).astype(np.float32)
    @property
    def first_link(s): return s.ncl + s.body[0][1]//3   # the base of the left arm stands still: it stays in the picture of the table
    def points(s, cloth, poses, normals=False):
        """all vertices in the world: towel, robot, cables"""
        P, Q = [cloth], []
        for (b, _), v, n in zip(s.body, s.V, s.Nr):
            R = poses[b,:9].reshape(3,3); P.append(v@R.T+poses[b,9:]); 
            if normals: Q.append(n@R.T)
        s.tubes = [tube(cable(poses[a*9:a*9+9], -1 if a == 0 else 1), .0042) for a in range(2)]; P += [t.reshape(-1,3) for t in s.tubes]; P = np.concatenate(P)
        return (P, np.concatenate(Q)) if normals else P
    def cloth_normals(s, X):
        t = X[s.tri]; n = np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]); N = np.stack([np.bincount(s.tri.ravel(),np.repeat(n[:,k],3),s.N) for k in range(3)],1); return N/(np.linalg.norm(N,axis=1,keepdims=True)+1e-15)
    def prepare(s, cloth, poses):
        """geometry and light of one frame, the same for all cameras"""
        P, Nr = s.points(cloth, poses, True); s.sh.build(P, s.T); s.P, s.Nrob = P, Nr; s.block = s.sh.table(); D = LIGHT[:,2].sum(); s.amb = 1-D
        Nc = s.cloth_normals(cloth); s.Nc = Nc; up = np.where(Nc[:,2:] < 0,-1,1)*Nc; s.lc = s.amb*(.45+.55*up[:,2]) + s.sh.at(cloth, up, .010); a = s.N+s.nr; Xr = P[s.N:a]; s.lr = .66+.10*Nr[:,2] + .27/D*s.sh.at(Xr+Nr*.012, Nr, .02)
        s.Nt = np.concatenate([(t-t.mean(1,keepdims=True)).reshape(-1,3)/.0042 for t in s.tubes]); s.lt = .66+.10*s.Nt[:,2] + .27/D*s.sh.at(P[a:]+s.Nt*.012, s.Nt, .02)
    def draw(s, cam, bg, base):
        """one picture"""
        W, H = cam.size; s.zb = zb = np.zeros((2*H,2*W),np.float32); ib = np.full((2*H,2*W),-1,np.int32); bc = np.zeros((2*H,2*W,2),np.float32); pv = cam.project(s.P); pv[:,:2] = pv[:,:2]*2+.5
        s.L.raster(2*W,2*H,_p(pv,F),len(s.T),_p(s.T,I),0,_p(zb,F),_p(ib,I),_p(bc,F))
        if not base:   # bases are part of the background picture
            o = s.ncl; q = s.body[0][1]//3; r = sum(n for b, n in s.body[:9])//3; ib[(ib >= o)&(ib < o+q)] = -1; ib[(ib >= o+r)&(ib < o+r+q)] = -1
        vc = np.zeros((s.nv,3),np.float32); vc[:s.N] = s.lc[:,None]; a = s.N+s.nr; X = s.P[s.N:]; Nn = np.concatenate([s.Nrob,s.Nt]); l = np.concatenate([s.lr,s.lt]); C = np.concatenate([s.C,np.tile(np.array(BLACK,float)*1.15,(len(s.Nt),1))]); G = np.concatenate([s.G,np.full(len(s.Nt),.5)])
        v = cam.C-X; v /= np.linalg.norm(v,axis=1,keepdims=True); sp_ = np.zeros(len(X))
        for lx, ly, w in ((.45,-.3,1.),(1.4,-.2,.5)): h = v+np.array([lx,ly,1.])/np.sqrt(1+lx*lx+ly*ly); h /= np.linalg.norm(h,axis=1,keepdims=True); sp_ += w*np.maximum(0,(Nn*h).sum(1))**24
        vc[s.N:] = C*(l*1.02)[:,None] + (G*sp_*95)[:,None]; out = np.zeros((H,W,3),np.float32); bg = np.ascontiguousarray(bg,np.float32)
        s.L.resolve(W,H,_p(s.T,I),_p(ib,I),_p(bc,F),_p(vc,F),_p(s.uv,F),_p(s.tex,F),640,480,_p(bg,F),_p(out,F)); return out
    def visible(s, cloth, poses):
        """part of the towel that the camera sees (the drawn robot hides the rest)"""
        zb = np.zeros((480,640),np.float32); ib = np.full((480,640),-1,np.int32); s.L.raster(640,480,_p(s.cam.project(s.points(cloth,poses)),F),len(s.T),_p(s.T,I),0,_p(zb,F),_p(ib,I),None); return (ib >= 0)&(ib < s.ncl)
    def camera_view(s):
        return s.draw(s.cam, s.plate*(1-cv2.remap(s.block,s.map,None,cv2.INTER_LINEAR,borderValue=0))[...,None], False)

    def novel_setup(s, cam):
        g = np.stack(np.meshgrid(np.arange(cam.size[0]),np.arange(cam.size[1])),-1).astype(float); X = cam.unproject(g,0.); s.ncam = cam; s.nmap = s.lookup(X); uv = s.cam.project(X).astype(np.float32)
        e = np.clip(np.stack([uv[...,0],uv[...,1]],-1),0,[639,479]).astype(np.float32); T = cv2.remap(s.clean,e,None,cv2.INTER_LINEAR); far = np.hypot(uv[...,0]-e[...,0],uv[...,1]-e[...,1]); mean = np.median(s.clean[30:430,30:610].reshape(-1,3),0); a = np.clip(far/70.,0,1)[...,None]; a = np.where((uv[...,2:] > 0),a,1); B = T*(1-a)+mean*a
        v = cam.C-X; sl = v[...,:2]/np.maximum(v[...,2:],1e-3); shine = sum(w*np.exp(-(((sl+[lx,ly])**2).sum(-1))/(2*.09**2)) for lx, ly, w in ((.42,-.18,120.),(1.6,-.15,60.))); s.nplate = (B+shine[...,None]).astype(np.float32)
    def novel_view(s):
        """the same moment from the other side of the table"""
        return s.draw(s.ncam, np.minimum(s.nplate,255)*(1-cv2.remap(s.block,s.nmap,None,cv2.INTER_LINEAR,borderValue=0))[...,None], True)

def look_at(C, T, f, size=(640,480)):
    C, T = np.array(C,float), np.array(T,float); z = T-C; z /= np.linalg.norm(z); x = np.cross(z,[0,0,1.]); x /= np.linalg.norm(x); return dict(R=np.stack([x,np.cross(z,x),z]), C=C, f=f, c=[size[0]/2,size[1]/2], size=size)
NOVEL = look_at((1.10,.14,.66), (.29,-.28,.02), 520.)

class Writer:
    def __init__(s, path, size=(640,480), fps=10):
        import imageio_ffmpeg
        s.w = imageio_ffmpeg.write_frames(path, size, pix_fmt_in='bgr24', fps=fps, codec='libx264', quality=None, macro_block_size=1, output_params=['-crf','17','-preset','veryfast','-threads','1']); s.w.send(None)
    def add(s, im): s.w.send(np.ascontiguousarray(np.clip(im+.5,0,255).astype(np.uint8)))
    def close(s): s.w.close()
