"""Videos: camera.mp4 (recorded camera) and novel.mp4 (another viewpoint). Everything is drawn from the simulated state;
the look of the static scene comes from first.png of the same run (projected on the static geometry)."""
import numpy as np, cv2, os, subprocess, ctypes
import scene, sim
SS = 2                                   # supersampling
def lookat(c, t, f, W=640, H=480):
    c,t = np.array(c,float),np.array(t,float); z = (t-c)/np.linalg.norm(t-c); x = np.cross(z,[0,0,1]); x /= np.linalg.norm(x)
    return np.r_[np.stack([x,np.cross(z,x),z]).ravel(), c, f, 0., W/2, H/2]
def bar(a, b, w, h, up=(0,0,1), taper=1.):
    """box from a to b, width w, height h -> 12 triangles"""
    a,b,up = np.array(a,float),np.array(b,float),np.array(up,float); d = (b-a)/np.linalg.norm(b-a); s = np.cross(up,d); s /= np.linalg.norm(s); u = np.cross(d,s)
    P = np.array([p+s*i*w/2*k+u*j*h/2*k for p,k in ((a,1),(b,taper)) for i,j in ((-1,-1),(1,-1),(1,1),(-1,1))])
    q = [(0,1,2,3),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)]
    return np.array([[P[i] for i in t] for f in q for t in ((f[0],f[1],f[2]),(f[0],f[2],f[3]))])
def tube(a, b, r, n=10):
    a,b = np.array(a,float),np.array(b,float); d = (b-a)/np.linalg.norm(b-a); s = np.cross(d,[.3,.2,.9]); s /= np.linalg.norm(s); u = np.cross(d,s)
    g = np.linspace(0,2*np.pi,n+1)[:-1]; o = r*(np.cos(g)[:,None]*s+np.sin(g)[:,None]*u); T = []
    for i in range(n):
        j = (i+1)%n; T += [[a+o[i],a+o[j],b+o[j]],[a+o[i],b+o[j],b+o[i]],[a,a+o[i],a+o[j]],[b,b+o[i],b+o[j]]]
    return np.array(T)
WHITE,DARK,GREY,SCOOPC = (172,178,184),(30,28,27),(150,152,155),(62,68,56)     # BGR
def hand_parts():
    L,T,R_,V,B = scene.SCOOP; m = np.array([B[0],B[1],B[2]])
    return [(bar(m+[.002,0,-.004],m+[-.012,0,.004],.030,.018),WHITE),(bar(m+[-.010,0,.004],m+[-.045,0,.028],.024,.014),WHITE),
            (bar(m+[-.045,0,.028],m+[-.085,0,.032],.030,.030),WHITE),(bar([-.075,0,0],[-.115,0,0],.10,.045),DARK),(bar([-.115,0,0],[-.17,0,0],.075,.07),DARK)]
def robot(hx, hR, P):
    tr,col = [],[]
    def put(t,c): tr.append(t); col.append(np.repeat([c],len(t),0))
    st = scene.scoop_tris(); m = scene.SCOOP[[0,1,2,4]].mean(0)*.7+scene.SCOOP[3]*.3
    put(hx+st@hR.T, SCOOPC); put(hx+(m+(st-m)*1.05)@hR.T, SCOOPC)          # inner and outer side of the shell
    for t,c in hand_parts(): put(hx+t@hR.T, c)
    put(tube(P[0]+[0,0,scene.ZT*0],P[1],.045),DARK); put(tube(P[1],P[2],.03),DARK); put(tube(P[2],P[3],.028),DARK); put(tube(P[3],P[4],.03),DARK); put(tube(P[4],P[5],.03),DARK)
    return np.concatenate(tr), np.concatenate(col).astype(np.float32)
def carton():
    c = scene.C['carton']; cx,cy,yaw,l,w,h = c; a = np.array([np.cos(yaw),np.sin(yaw),0])
    o = np.array([cx,cy,scene.ZT+h/2]); return bar(o-a*l/2,o+a*l/2,w,h)

class View:
    def __init__(s, cam, W=640*SS, H=480*SS):
        c = np.array(cam,float); c[12] *= SS; c[14] = c[14]*SS+(SS-1)/2; c[15] = c[15]*SS+(SS-1)/2; s.c = c; s.W,s.H = W,H
        yy,xx = np.mgrid[0:H,0:W]; s.d = scene._pixel_rays(np.c_[xx.ravel(),yy.ravel()].astype(float),c).reshape(H,W,3).astype(np.float32); s.o = c[9:12].astype(np.float32)
    def cast(s, tris, X, r): return sim.raster(s.c,s.W,s.H,tris,X,r)
    def points(s, z): return cv2.merge([cv2.multiply(s.d[...,i],np.minimum(z,50))+s.o[i] for i in range(3)])
class Light:
    """shadow map from the lamp"""
    def __init__(s, N=900):
        s.N = N; s.c = lookat(scene.LIGHT,[.33,.08,0.],N*3.4,N,N)
    def map(s, tris, X=np.zeros((0,3)), r=np.zeros(0)):
        z,_,_ = sim.raster(s.c,s.N,s.N,tris,X,r); return z
    def lit(s, z, P):
        P = np.ascontiguousarray(P,np.float32); o = np.zeros(P.shape[:2],np.float32)
        sim.E.shadow(s.N,sim._d(sim.A(s.c)),sim._f(z),o.size,sim._f(P),ctypes.c_float(.006),sim._f(o)); return o

def ring_top(A, B, nw):
    """rim surface between the inner wall A and the outer wall B (both start with nw wall triangles)"""
    T = []
    for i in range(0,nw,2): a0,b0,a1,b1 = A[i][0],B[i][0],A[i+1][2],B[i+1][2]; T += [[a0,b0,b1],[a0,b1,a1]]
    return np.array(T)
class Static:
    """box, tray, carton, table; colours from the first frame where the recorded camera sees them, else a flat colour"""
    def __init__(s, img, mask0, S):
        t = scene.TRAY; b = dict(scene.BOX); cc,ss = np.cos(b['yaw']),np.sin(b['yaw'])
        for k in ('l','w','fl','fw'): b[k] += .005
        b['zf'] = scene.ZT+.0005; B1 = scene.box_tris(b)[0]
        T1 = scene.container(*S['pose'],t['l']+.004,t['w']+.004,t['rr']+.002,t['zr'],t['fl']+.004,t['fw']+.004,t['fr']+.002,t['zf']-.002,3,200)[0]
        g = [(scene.box_tris()[0],(176,186,196)),(B1,(176,186,196)),(ring_top(scene.box_tris()[0],B1,8),(215,222,228)),(T1,(35,30,175)),(ring_top(scene.tray_tris(S['pose'])[0],T1,32),(45,40,190)),(scene.tray_tris(S['pose'])[0],(35,30,175)),(carton(),(88,120,150)),(scene.table_tris()[0],(128,160,190))]
        s.tr = np.concatenate([a for a,_ in g]); s.col = np.concatenate([np.repeat([c],len(a),0) for a,c in g]).astype(np.float32); s.nt = len(s.tr)
        s.table = s.nt-2
        s.v0 = View(scene.cam_vec()); hx,hR,P = scene.fk(S['q'][:1]); R0,_ = robot(hx[0],hR[0],P[0])
        z,i,n = s.v0.cast(s.tr,np.zeros((0,3)),np.zeros(0)); s.z0 = z
        # part of first.png hidden by the scoop and the arm: painted from around it / by the model
        _,ir,_ = s.v0.cast(R0,np.zeros((0,3)),np.zeros(0)); hid = cv2.dilate((ir>=0).astype(np.uint8),np.ones((9,9)))
        big = cv2.resize(img,(s.v0.W,s.v0.H),interpolation=cv2.INTER_CUBIC); s.dark = np.zeros(3)
        small = cv2.resize(hid,(640,480),interpolation=cv2.INTER_NEAREST); fill = cv2.resize(cv2.inpaint(img,small,5,cv2.INPAINT_TELEA),(s.v0.W,s.v0.H))
        shade = .55+.45*np.abs(n@np.array([-.1,.25,.96],np.float32))
        boxpix = (i>=0)&(i<len(g[0][0])); boxall = (i>=0)&(i<sum(len(a) for a,_ in g[:3]))
        model = s.col[np.clip(i,0,s.nt-1)]*shade[...,None]
        hidb = hid>0
        s.tex = np.where((hidb&~boxall)[...,None],fill,big).astype(np.float32); s.tex[hidb&boxall] = model[hidb&boxall]
        wood = (i>=s.table)&~hidb; s.col[s.table:] = np.median(big[wood&(big[...,2]>110)&(big[...,0]>60)],0)/.98 if wood.any() else s.col[-1]
        # peas of the first frame on the box walls / floor are replaced by simulated ones: keep only wall-like pixels inside the box
        hsv = cv2.cvtColor(big,cv2.COLOR_BGR2HSV); pea = (hsv[...,1]>75)&boxpix&(n[...,2]>-2); pea = cv2.dilate(pea.astype(np.uint8),np.ones((7,7)))>0
        s.tex[pea&boxpix] = model[pea&boxpix]
    def colour(s, P, idm, n):
        """colour of static surface points P"""
        k = np.clip(idm,0,s.nt-1); base = s.col[k]*(.55+.45*np.abs(n@np.array([-.1,.25,.96],np.float32)))[...,None]*np.where(idm>=s.table,1.,.85)[...,None].astype(np.float32)
        off = ((idm>=s.table)&((P[...,0]>.62)|(P[...,0]<.1)|(P[...,1]<-.16)|(P[...,1]>.62)))|(idm<0); base[off] = (38,40,40)
        c = s.v0.c; Y = (P.reshape(-1,3)-c[9:12].astype(np.float32))@c[:9].reshape(3,3).T.astype(np.float32); zc = np.maximum(Y[:,2],1e-3)
        a = Y[:,0]/zc; b = Y[:,1]/zc; q = 1+c[13]*np.minimum(a*a+b*b,4); u = (a*q*c[12]+c[14]).reshape(idm.shape).astype(np.float32); v = (b*q*c[12]+c[15]).reshape(idm.shape).astype(np.float32)
        z = cv2.remap(s.z0,u,v,cv2.INTER_NEAREST,borderValue=0); ok = (np.abs(z-Y[:,2].reshape(idm.shape))<.012)&(u>2)&(v>2)&(u<s.v0.W-3)&(v<s.v0.H-3)&(Y[:,2].reshape(idm.shape)>.03)
        t = cv2.remap(s.tex,u,v,cv2.INTER_LINEAR); w = cv2.GaussianBlur(ok.astype(np.float32),(0,0),1.5)*ok
        return base*(1-w[...,None])+t*w[...,None]

def writer(fn):
    import imageio_ffmpeg
    return subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(),'-y','-loglevel','error','-f','rawvideo','-pix_fmt','bgr24','-s','640x480','-r','10','-i','-','-c:v','libx264','-preset','fast','-threads','1','-pix_fmt','yuv420p','-crf','18',fn],stdin=subprocess.PIPE)
NOVEL = lookat([.62,.80,.50],[.31,.10,.05],690)
def render(IN, OUT, S, frames=None, sink=None):
    img = cv2.imread(os.path.join(IN,'first.png')); mask = cv2.imread(os.path.join(IN,'mask_peas.png'),0)>0
    st = Static(img,mask,S); hx,hR,P = scene.fk(S['q']); rng = np.random.default_rng(1)
    # one simulated sphere stands for about two real peas: draw it as two smaller peas of the same total volume (looks only)
    ax = rng.normal(size=(len(S['r']),3)); ax[:,2] *= .5; ax /= np.linalg.norm(ax,axis=1)[:,None]; off = (ax*S['r'][:,None]*.5).astype(np.float32)
    r = np.r_[S['r'],S['r']]*.8; n = len(r); X = lambda f: np.concatenate([S['x'][f]+off,S['x'][f]-off])
    pc = img[mask].astype(np.float32); lum = pc.mean(1); bright = pc[lum>np.percentile(lum,45)]
    tint = bright[rng.integers(0,len(bright),n)]; tint = .5*tint+.5*bright.mean(0); tint *= rng.uniform(.88,1.08,(n,1)); tint = tint.astype(np.float32)*1.22
    lamp = Light(); views = [('camera',st.v0),('novel',View(NOVEL))]; cache = {}
    for name,v in views:
        z,i,nn = v.cast(st.tr,np.zeros((0,3)),np.zeros(0)); cache[name] = st.colour(v.points(z),i,nn)
        if name == 'camera': cache[name] = st.tex.copy()
    out = {name:(sink if sink is not None else writer(os.path.join(OUT,name+'.mp4'))) for name,_ in views}
    ldir = (scene.LIGHT-np.array([.33,.08,0])); ldir = (ldir/np.linalg.norm(ldir)).astype(np.float32); ns = st.nt
    fixed = st.tr[:st.table]                    # casts shadows on the peas; its shadow on the table is already in first.png
    for f in (range(len(S['x'])) if frames is None else frames):
        T,C = robot(hx[f],hR[f],P[f]); xf = X(f); dyn = lamp.map(T); allz = lamp.map(np.concatenate([T,fixed]),xf,r)
        for name,v in views:
            z,idm,nn = v.cast(np.concatenate([st.tr,T]),xf,r); Q = v.points(z); dl = np.maximum(nn@ldir,0); im = cache[name].copy()
            l1 = cv2.blur(lamp.lit(dyn,Q),(5,5)); l2 = cv2.blur(lamp.lit(allz,Q),(3,3))
            static = (idm>=0)&(idm<ns)|(idm==-1); im *= np.where(static,.52+.48*l1,1)[...,None]
            rob = idm>=ns; sh = (.55+.35*np.abs(nn@np.array([.45,.2,.87],np.float32))+.35*dl*l2)[...,None]; k = idm[rob]-ns; im[rob] = C[k]*sh[rob]
            pea = idm<=-2; k = -idm[pea]-2; amb = .60+.14*nn[...,2]; im[pea] = tint[k]*(amb+.40*dl*l2)[pea][:,None]
            o = np.clip(cv2.resize(im,(640,480),interpolation=cv2.INTER_AREA),0,255).astype(np.uint8)
            if sink is not None: sink.append((name,f,o))
            else: out[name].stdin.write(o.tobytes())
    if sink is None:
        for p in out.values(): p.stdin.close(); p.wait()
