"""camera.mp4 (recorded view) and novel.mp4 (other view)."""
import numpy as np, cv2, imageio_ffmpeg
from scene import *
from render import *
SS = 2
def writer(path):
    w = imageio_ffmpeg.write_frames(path, (640,480), fps=10, codec='libx264', quality=8, macro_block_size=8, output_params=['-threads','1','-preset','fast']); w.send(None); return w
def grow(m, k): return cv2.dilate(m.astype(np.uint8), np.ones((k,k), np.uint8)) > 0
def plate(p, img, P0, R0):
    """empty room: first frame with robot and box filled in from what is beside them"""
    r = Raster(Camera.real(p)); draw(r, box_parts(p)+robot_parts(p), P0, R0, p); draw_strap(r, p, P0, R0); lower_strap(r, p, P0, R0)
    f = img.astype(np.float32); h = cv2.cvtColor(img, cv2.COLOR_BGR2HSV); b0 = Raster(r.c); draw(b0, box_parts(p), P0, R0, p); box = grow(b0.id > 0, 7)
    rob = grow(r.id == ROBOT, 15); z = np.zeros_like(rob); z[60:372,395:600] = True
    dark = ((img.max(2) < 85) | ((h[...,0] < 15) & (h[...,1] > 110)) | (h[...,0] > 172) & (h[...,1] > 110)) & z; dark[348:, 540:] = False
    rob = (rob | grow(dark, 7)); yy = np.arange(480)[:,None]; xx = np.arange(640)[None]
    edge = np.interp(np.arange(640), [0,175,250,310,400,560,640], [331,325,320,320,335,362,378])   # back edge of the table
    table = yy > edge[None]; out = f.copy()
    hole = rob & ~table                                        # wall: column by column from above, so its vertical lines go on
    # model: wall columns keep the colour they have above the arm, plus the fall-off seen beside it; then match the rim
    ref = [cv2.GaussianBlur(f[:,a:b].mean(1)[:,None], (1,31), 0)[:,0] for a, b in ((385,398),(608,636))]
    for r_, e_ in zip(ref, (330, 366)): r_[e_-14:] = r_[e_-15]
    mod = np.zeros_like(f)
    for x in range(380, 640): gr = ref[0] if x < 412 else ref[1]; mod[:,x] = f[15:60,x][~rob[15:60,x]].mean(0) if (~rob[15:60,x]).sum() > 5 else f[8,x]; mod[:,x] += gr-gr[15:60].mean(0)
    known = (~rob & ~table & (xx >= 380) & ~grow(rob, 3)).astype(np.float32); dif = (f-mod)*known[...,None]; fill = np.zeros_like(f); wt = np.zeros((480,640,1), np.float32)
    for sg in (6, 14, 30, 60):
        k = cv2.GaussianBlur(known, (0,0), sg)[...,None]; v = cv2.GaussianBlur(dif, (0,0), sg)/np.maximum(k, 1e-4); a = np.clip(k*6, 0, 1)*(1-wt); fill += a*v; wt += a
    fill = cv2.GaussianBlur(fill/np.maximum(wt, 1e-3), (0,0), 4); out[hole] = (mod+fill)[hole]
    hole = rob & table; ty = f[430:470, 420:560].mean((0,1))
    for x in np.where(hole.any(0))[0]:
        b = np.where(hole[:,x])[0]; c = f[min(b[-1]+4,479):min(b[-1]+14,480),x].mean(0); l = f[340:350,330:380].mean((0,1)); u = ((b[-1]-b)/60.).clip(0,1)[:,None]; out[b,x] = c*(1-u*.4)+l*u*.4
    hole = box & ~table; w = f[190:290,205:260].mean(1)        # wall behind the box
    prof = np.vstack([np.interp(np.arange(480), np.r_[20,np.arange(190,290)], np.r_[f[20:30,190:260,k].mean(), w[:,k]]) for k in range(3)]).T
    for y in np.where(hole.any(1))[0]: out[y,hole[y]] = prof[y]*(.985+.015*(xx[0,hole[y]]/200.))[:,None]
    refl = grow(box, 3) & table; m = (table & (xx < 235) & (yy < 420)); 
    for y in range(int(edge[:240].min()), 480):                # table under and in front of the box, without its reflection
        s = np.where(m[y] | (table[y] & (xx[0] < 235)))[0]
        if len(s): v = f[y,240:300].mean(0)*(.36+.64*(s/235.))[:,None]; u = np.clip((s-200)/35., 0, 1)[:,None]*(y > 345); out[y,s] = v*(1-u)+f[y,s]*u
    n = np.random.default_rng(0).normal(0, 1.2, (480,640,1)); a = (rob | box | (table & (xx < 235)))[...,None]
    out = np.where(a, out+n, out); s = cv2.GaussianBlur(out, (0,0), 3); band = grow(a[...,0], 5) & ~cv2.erode(a[...,0].astype(np.uint8), np.ones((5,5))).astype(bool)
    out[band & ~(abs(yy-edge[None]) < 4)] = s[band & ~(abs(yy-edge[None]) < 4)]; return np.clip(out, 0, 255), table
def texture(p, img, pose, P0, R0):
    """colour of a box point = colour of first.png where that point was seen at the start (straps filled in)"""
    cam = Camera.real(p); r = Raster(cam); draw(r, box_parts(p), P0, R0, p); base = r.id.copy(); draw_strap(r, p, P0, R0); lower_strap(r, p, P0, R0)
    h = cv2.cvtColor(img, cv2.COLOR_BGR2HSV); st = np.zeros((480,640), bool)
    o, Rb = box_pose(p, pose); near = np.zeros((480,640), np.uint8)
    for z in (p['hz'], p['zT']-(p['dT']-p['hz'])):
        c = np.array([p['W']/2+p['hx'], p['rec'], z]); q = cam.proj((c+np.array([(-.006,.002,.010),(-.006,-.05,.012),(.012,-.05,-.022),(.012,.002,-.010),(.0,0,.012)]))@Rb.T+o)
        cv2.fillConvexPoly(near, cv2.convexHull(q.astype(np.int32)), 1)
    near = grow(near, 9); hs = h.astype(int); white = near & (((hs[...,1] < 34) & (hs[...,2] > 95)) | (hs[...,2] > 185)); white = grow(white, 5) & (cv2.erode((base > 0).astype(np.uint8), np.ones((7,7)), borderValue=1) > 0)
    t = cv2.inpaint(img, white.astype(np.uint8), 5, cv2.INPAINT_TELEA).astype(np.float32)
    # pixels outside the box take the nearest colour of the box
    keep = np.zeros((480,640), np.uint8); keep[(base == BOX) | (base == DOOR)] = 1; keep = cv2.erode(cv2.morphologyEx(keep, cv2.MORPH_CLOSE, np.ones((5,5), np.uint8)), np.ones((9,9), np.uint8), borderValue=1); keep[grow(r.id == ROBOT, 3)] = 0
    _, lab = cv2.distanceTransformWithLabels(1-keep, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL); ys, xs = np.nonzero(keep); lut = np.zeros(lab.max()+1, int); lut[lab[ys,xs]] = np.arange(len(ys)); t = t[ys[lut[lab]], xs[lut[lab]]]
    H = np.array([0, p['HY'], p['HZ']])
    def f(b, X):
        Xb = X+H if b == 'door' else X; q = cam.proj(Xb@Rb.T+o).astype(np.float32)
        if b == 'box' and len(X):                                # side panel: mirror the part left of the picture
            sd = X[:,0] < 1e-3; e = cam.proj(np.array([[0,0,p['H']/2]])@Rb.T+o)[0,0]-9; q[sd,0] = np.where(q[sd,0] > e, q[sd,0], e-np.abs((e-q[sd,0]) % (2*(e-1))-0)*1.); q[sd,0] = np.where(q[sd,0] < 1, 2-q[sd,0], q[sd,0])
        n = len(q); k = -(-n//1024)*1024; q = np.pad(q, ((0,k-n),(0,0)), mode='edge')      # remap wants a 2-D map
        return cv2.remap(t, q[:,0].reshape(-1,1024), q[:,1].reshape(-1,1024), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101).reshape(-1,3)[:n]
    return f
def reflect(ras, parts, p, P, R, tex, table, k):
    """mirror image of box and robot in the glossy table"""
    m = Raster(ras.c, np.zeros_like(ras.img)); S = np.diag([1,1,-1.]); zt = p['zt']
    for q in parts:
        if q.two and q.id == ROBOT: continue
        i = IDX.get(q.body); pos, mat = (np.zeros(3), np.eye(3)) if i is None else (P[i], R[i]); W = (q.V@mat.T+pos)
        for f in q.faces:
            V = W[list(f)].copy()
            V[:,2] = 2*zt-V[:,2]
            tx = None if not q.tex else (lambda X, b=q.body, pos=pos, mat=mat: tex(b, (np.c_[X[:,:2], 2*zt-X[:,2]]-pos)@mat))
            m.face(V, q.col, q.id, tx, shade=False)
    w = (m.id > 0) & table; I = cv2.GaussianBlur(np.where(w[...,None], m.img, ras.img), (0,0), 3*SS); w2 = cv2.GaussianBlur(w.astype(np.float32), (0,0), 2*SS)[...,None]*table[...,None]
    ras.img = ras.img*(1-.6*w2)+I*np.array([.29,.27,.17], np.float32)*k*w2
def down(I): return np.clip(cv2.resize(I, (640,480), interpolation=cv2.INTER_AREA), 0, 255).astype(np.uint8)
def room(p, cam):
    """novel view: table, wall and shelf as simple shapes"""
    r = Raster(cam, np.zeros((cam.h, cam.w, 3))); zt = p['zt']; col = lambda c, id=9: dict(col=c, id=id)
    def wall(a, b, c):
        light = lambda X: np.array(c)*(1.12-.16*np.hypot(X[:,0]+.2, X[:,1]-.6)-.10*np.clip(X[:,2], -1, 1.2))[:,None]
        a, b = np.array(a,float), np.array(b,float); n = 14
        for i in range(n):
            for j in range(6):
                u, v, z0, z1 = a+(b-a)*i/n, a+(b-a)*(i+1)/n, -.9+.35*j, -.9+.35*(j+1); r.face(np.array([(*u,z0),(*v,z0),(*v,z1),(*u,z1)]), c, 8, light, shade=False)
    wall((-1.6,-.62), (1.4,-.62), (205,188,176)); wall((1.4,-.62), (1.4,1.5), (190,176,166)); wall((-1.6,1.5), (-1.6,-.62), (190,176,166))
    r.face(np.array([(-1.6,-.62,-.9),(1.4,-.62,-.9),(1.4,1.5,-.9),(-1.6,1.5,-.9)],float), (90,105,120), 8, shade=False)
    T = [(-.40,.55),(-.42,-.30),(-.30,-.42),(.30,-.50),(.62,-.46),(.68,-.30),(.68,.55)]
    r.face(np.array([(x,y,zt-.0005) for x,y in T]), (40,36,34), 7, shade=False); n = len(T)
    for i in range(n): (a,b),(c,d) = T[i], T[(i+1)%n]; r.face(np.array([(a,b,zt-.0005),(c,d,zt-.0005),(c,d,zt-.03),(a,b,zt-.03)]), (26,24,23), 6)
    return r
def write(p, pose, img, P, R, out):
    global SS
    SS = 2 if len(P) <= 320 else 1                              # keep long runs inside the time limit
    tex = texture(p, img, pose, P[0], R[0]); bg, table = plate(p, img, P[0], R[0]); parts = box_parts(p)+robot_parts(p)
    cam = Camera.real(p, SS); BG = cv2.resize(bg.astype(np.float32), None, fx=SS, fy=SS, interpolation=cv2.INTER_LINEAR); TB = cv2.resize(table.astype(np.uint8), None, fx=SS, fy=SS, interpolation=cv2.INTER_NEAREST) > 0
    w = writer(f'{out}/camera.mp4')
    for i in range(len(P)):
        r = Raster(cam, BG); reflect(r, parts, p, P[i], R[i], tex, TB, 1.)
        draw(r, parts, P[i], R[i], p, tex); draw_strap(r, p, P[i], R[i]); lower_strap(r, p, P[i], R[i]); w.send(down(r.img)[...,::-1].tobytes())
    w.close()
    nv = Camera.look((-.33,.50,.30), (.10,.03,.0), 520, SS); base = room(p, nv); w = writer(f'{out}/novel.mp4')
    for i in range(len(P)):
        r = Raster(nv, base.img); r.iz = base.iz.copy(); r.id = base.id.copy(); reflect(r, parts, p, P[i], R[i], tex, base.id == 7, .8)
        draw(r, parts, P[i], R[i], p, tex); draw_strap(r, p, P[i], R[i]); lower_strap(r, p, P[i], R[i]); w.send(down(r.img)[...,::-1].tobytes())
    w.close()
