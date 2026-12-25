"""video rendering: numpy rasteriser, soft shadows from an overcast 'dome', background from the given first frame"""
import numpy as np, cv2, os, imageio_ffmpeg
import raster as R, scene as S
CAPB = np.array([232, 225, 217.]); WALL = np.array([152, 152, 146.]); LIP = np.array([203, 211, 211.])

def cup_parts():
    (Vo, Fo), (Vi, Fi) = S.cup_mesh(56); L = []; n = 56; zc = Vo[Fo].mean(1); H = S.CUP[3]; rad = np.hypot(zc[:, 0], zc[:, 1])
    col = np.tile(WALL, (len(Fo), 1)); base = np.zeros(len(Fo)); base[:] = 0
    lip = zc[:, 2] < .0037; rim = (zc[:, 2] > H-.0070) & (rad > S.CUP[2]-.0022); cap = (zc[:, 2] > H-.0070) & (rad <= S.CUP[2]-.0022)
    kind = np.where(lip, 1, np.where(rim, 2, np.where(cap, 3, 0)))
    return (Vo, Fo, R.corner_normals(Vo, Fo, .8), kind), (Vi, Fi, R.corner_normals(Vi, Fi, .8), np.full(len(Fi), 4))

class Renderer:
    def __init__(s, first, mask, poses0, L0, g0):
        s.cup = cup_parts(); s.rob = S.robot()
        for p in s.rob:
            if 'N' not in p: p['N'] = R.corner_normals(p['V'], p['F'], .8)
        K = []
        for el, n in ((80, 3), (58, 6), (36, 8)):
            for a in np.linspace(0, 2*np.pi, n, endpoint=False)+el: K.append((np.cos(a)*np.cos(np.radians(el)), np.sin(a)*np.cos(np.radians(el)), np.sin(np.radians(el))))
        s.dirs = np.array(K); s.w = s.dirs[:, 2]/s.dirs[:, 2].sum()
        s.x0, s.y0, s.res, s.nx, s.ny = -.30, -.55, .005, 240, 230
        s.plate(first, mask, poses0, L0, g0)
    # --- shadows: share of the dome hidden from a horizontal plane at height z
    def dome(s, hulls, z, blur):
        A = np.zeros((s.nx, s.ny), np.float32)
        for d, w in zip(s.dirs, s.w):
            m = np.zeros((s.nx, s.ny), np.float32)
            for V, a in hulls:
                if V[:, 2].max() <= z+.004: continue
                h = np.maximum(V[:, 2]-z, 0); p = np.c_[(V[:, 1]-d[1]/d[2]*h-s.y0)/s.res, (V[:, 0]-d[0]/d[2]*h-s.x0)/s.res]; p = np.clip(p, -2000, 2000).astype(np.float32)
                q = cv2.convexHull(p.reshape(-1, 1, 2)); 
                if a > .99: cv2.fillConvexPoly(m, np.round(q*8).astype(np.int32), 1., shift=3)
                else: t = np.zeros_like(m); cv2.fillConvexPoly(t, np.round(q*8).astype(np.int32), a, shift=3); m = np.maximum(m, t)
            A += w*m
        return cv2.GaussianBlur(A, (0, 0), blur)
    def look(s, A, x, y):
        x = np.asarray(x); y = np.asarray(y); sh = x.shape; n = x.size; w = 1024; p = -n % w # cv2.remap wants 2-D maps below 32768
        f = lambda a, o: np.pad(((a.ravel()-o)/s.res).astype(np.float32), (0, p), mode='edge').reshape(-1, w)
        return cv2.remap(A, f(y, s.y0), f(x, s.x0), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).ravel()[:n].reshape(sh)
    def hulls(s, poses, f, cups=(0, 1, 2)):
        H = [(p['wv'], 1.) for p in s.rob if p['frame'] != 0 and len(p['V']) > 8 and np.ptp(p['V'], axis=0).max() > .012]
        T = np.linspace(0, 2*np.pi, 16, endpoint=False); Rl, _, Rt, Hc, _ = S.CUP; ring = np.vstack([np.c_[Rl*np.cos(T), Rl*np.sin(T), 0*T], np.c_[Rt*np.cos(T), Rt*np.sin(T), 0*T+Hc]])
        return H, [(S.tf(S.pose(poses[c]), ring), .45) for c in cups]
    def place(s, L, g):
        f = S.frames(L, g)
        for p in s.rob: p['wv'] = S.tf(f[p['frame']], p['V'])
        return f
    # --- clean background
    def plate(s, first, mask, poses0, L0, g0):
        f = s.place(L0, g0); H, W = first.shape[:2]; im = first.astype(np.float32); m = mask > 127; y, x = np.mgrid[0:H, 0:W]
        r = S.CAM.rays(np.stack([x, y], -1).astype(float)); z0 = S.FLOOR[0]; t = (z0-S.CAM.C[2])/r[..., 2]; P = S.CAM.C+r*t[..., None]; s.fx, s.fy = P[..., 0], P[..., 1]
        im /= (1-.45*s.look(s.dome(s.hulls(poses0, f)[1], z0, 2.2), s.fx, s.fy))[..., None] # undo the soft shadow of the starting cups
        big = cv2.dilate(m.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))) > 0; tape = im.max(2) < 88; tape = cv2.dilate((tape & ~m).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0; hole = (big & ~tape) | m
        # smooth part: diffusion from the border; fine part: cloth taken from beside the cups
        k = np.where(hole | tape, 0, 1).astype(np.float32); lo = im.copy(); acc = np.zeros_like(im); wt = np.zeros_like(k)
        for sg in (4, 10, 24, 60, 120): b = cv2.GaussianBlur(k, (0, 0), sg)+1e-6; c = cv2.GaussianBlur(im*k[..., None], (0, 0), sg)/b[..., None]; a = np.clip(b*4, 0, 1)**2*(1-wt); acc += c*a[..., None]; wt += a
        smooth = acc/np.maximum(wt, 1e-6)[..., None]; fine = im-cv2.GaussianBlur(im, (0, 0), 5); y, x = np.mgrid[0:H, 0:W]; best = None
        ys, xs = np.nonzero(hole)
        for dx in range(-420, 421, 10):
            for dy in (-60, -30, 0, 30, 60):
                xx, yy = xs+dx, ys+dy
                if xx.min() < 6 or xx.max() > W-7 or yy.min() < 6 or yy.max() > H-7: continue
                bad = (hole | tape)[yy, xx].mean()+.02*np.abs(smooth[yy, xx]-smooth[ys, xs]).mean()/10
                if best is None or bad < best[0]: best = (bad, dx, dy)
        out = im.copy(); fl = smooth.copy()
        if best is not None: fl[ys, xs] += fine[np.clip(ys+best[2], 0, H-1), np.clip(xs+best[1], 0, W-1)]*(~(hole | tape))[np.clip(ys+best[2], 0, H-1), np.clip(xs+best[1], 0, W-1)][:, None]
        a = cv2.GaussianBlur(hole.astype(np.float32), (0, 0), 1.5); a = np.where(m, 1, np.where(tape, 0, a))[..., None]; out = out*(1-a)+fl*a
        s.bg = np.clip(out, 0, 255)
        s.floor_shape = (H, W)
    def novel(s, cam):
        big = S.Camera(cam.f*3, cam.cx*3+1, cam.cy*3+1, 0, np.zeros(3), cam.t, W=cam.W*3, H=cam.H*3); big.R, big.C = cam.R, cam.C; g = s.novel_(big)[0].reshape(cam.H, 3, cam.W, 3, 3).mean((1, 3)); return (g, *s.novel_(cam)[1:])
    def novel_(s, cam):
        """background of another viewpoint: the floor plane carries the clean first frame, continued with cloth and tiles"""
        y, x = np.mgrid[0:cam.H, 0:cam.W]; r = cam.rays(np.stack([x, y], -1).astype(float)); down = r[..., 2] < -.02; t = np.where(down, (S.FLOOR[0]-cam.C[2])/np.where(down, r[..., 2], -1), 50.); P = cam.C+r*t[..., None]; X, Y = P[..., 0], P[..., 1]
        u, z = S.CAM.project(np.stack([X, Y, 0*X+S.FLOOR[0]], -1)); im = s.bg.astype(np.float32); H, W = s.floor_shape
        base = np.zeros((H, W), bool); base[:32, 212:448] = True # the robot's foot in the picture: replaced by its solid
        ok = (z > .1) & (u[..., 0] > 1) & (u[..., 0] < W-2) & (u[..., 1] > 1) & (u[..., 1] < H-2)
        ui = np.clip(np.nan_to_num(u), 0, [W-1, H-1]).astype(int); ok &= ~base[ui[..., 1], ui[..., 0]]
        inside = cv2.remap(im, u[..., 0].astype(np.float32), u[..., 1].astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        # clean cloth patch in world metres, mirrored over the rest of the table
        q0x, q1x, q0y, q1y = .06, .34, -.30, -.02; tri = lambda a, lo, hi: lo+np.abs((a-lo) % (2*(hi-lo))-(hi-lo))
        mx, my = tri(X, q0x, q1x), tri(Y, q0y, q1y); v, _ = S.CAM.project(np.stack([mx, my, 0*mx+S.FLOOR[0]], -1)); cloth = cv2.remap(im, v[..., 0].astype(np.float32), v[..., 1].astype(np.float32), cv2.INTER_LINEAR)
        # table edge through two points of the picture; beyond it tiles
        e = [S.CAM.C+q*((S.FLOOR[0]-S.CAM.C[2])/q[2]) for q in S.CAM.rays(np.array([[548., 5], [617., 470]]))]; ye = e[0][1]+(X-e[0][0])*(e[1][1]-e[0][1])/(e[1][0]-e[0][0]); tile = Y > ye
        g = np.minimum(np.abs((X+.03) % .16-.08), np.abs((Y-ye) % .16-.08)); tc = np.where((g < .0016)[..., None], np.array([70, 68, 72.]), np.array([146, 152, 160.])); out = np.where(tile[..., None], tc, cloth)
        a = cv2.GaussianBlur(cv2.erode(ok.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(np.float32), (0, 0), 3)[..., None]*ok[..., None]; out = out*(1-a)+inside*a
        far = np.clip((t-1.6)/1.6, 0, 1)[..., None]; return out*(1-far)+np.array([150, 150, 148.])*far, X, Y
    # --- one frame
    def frame(s, view, poses, L, g, ss=2):
        cam, bg, X, Y = view[:4]; f = s.place(L, g); rob, cups = s.hulls(poses, f); W, H = cam.W, cam.H; shade = 1-.45*s.look(s.floor_occ(rob, cups), X, Y)
        out = bg*shade[..., None]
        PV = []; PN = []; ID = []; k = 0; info = []
        def put(V, F, N, T, tag):
            PV.append(V[F]); PN.append(N@T[:3, :3].T); info.append(tag)
        for p in s.rob:
            if p['frame'] == 0 and not view[4]: continue
            put(p['wv'], p['F'], p['N'], f[p['frame']], (np.tile(np.array(p['col'], float), (len(p['F']), 1)), np.full(len(p['F']), p['spec']), np.full(len(p['F']), -1), np.zeros(len(p['F']), int)))
        for V, F in S.cables(f)+[S.lead(f)]:
            n = len(F); put(V, F, np.repeat(np.cross(V[F[:, 1]]-V[F[:, 0]], V[F[:, 2]]-V[F[:, 0]])[:, None], 3, 1), np.eye(4), (np.tile([40, 41, 40.], (n, 1)), np.full(n, .2), np.full(n, -1), np.zeros(n, int)))
        for c in range(3):
            T = S.pose(poses[c])
            for V, F, N, kind in s.cup: put(S.tf(T, V), F, N, T, (np.zeros((len(F), 3)), np.zeros(len(F)), np.full(len(F), c), kind))
        PV = np.concatenate(PV); PN = np.concatenate(PN); col, spec, who, kind = [np.concatenate(q) for q in zip(*info)]
        u, z = cam.project(PV); u = u*ss+(ss-1)/2; lo = np.floor(np.clip(u[z.min(1) > .02].reshape(-1, 2).min(0), 0, [W*ss-1, H*ss-1])/ss).astype(int)*ss; hi = np.ceil((np.clip(u[z.min(1) > .02].reshape(-1, 2).max(0), 0, [W*ss-1, H*ss-1])+1)/ss).astype(int)*ss; w, h = hi-lo
        if w < 2 or h < 2: return np.clip(out, 0, 255).astype(np.uint8)
        D, I, B = R.zbuffer(u-lo, z, w, h, cull=True); hit = np.nonzero(I.ravel() >= 0)[0]
        if len(hit) == 0: return np.clip(out, 0, 255).astype(np.uint8)
        T = I.ravel()[hit]; b = B[hit].astype(np.float32); b0 = 1-b.sum(1); bw = np.c_[b0, b][..., None]; N = (PN[T].astype(np.float32)*bw).sum(1); N /= np.linalg.norm(N, axis=1, keepdims=True)+1e-9; P = (PV[T].astype(np.float32)*bw).sum(1)
        C = np.zeros((len(T), 3), np.float32); vdir = cam.C-P; vdir /= np.linalg.norm(vdir, axis=1, keepdims=True); r = who[T] < 0
        nz = N[:, 2]; refl = 2*(N*vdir).sum(1, keepdims=True)*N-vdir
        # robot: dark plastic under a bright ceiling
        lum = .62+.55*np.clip(nz, 0, 1)+.12*(N*vdir).sum(1); hl = sum(k_*np.clip(refl@(np.array(l_)/np.linalg.norm(l_)), 0, 1)**q_ for l_, q_, k_ in (((-.5, .3, 1), 14, 30), ((.6, -.5, 1), 24, 34)))
        C[r] = (col[T]*lum[:, None]+(spec[T]*hl)[:, None])[r]
        # cups: diffuse white, brighter when they face up; dimmed by what is above them
        kd = kind[T]
        for c in range(3):
            q = who[T] == c
            if not q.any(): continue
            top = S.tf(S.pose(poses[c]), np.array([[0, 0, S.CUP[3]]]))[0]; A = s.dome(rob+[cups[j] for j in range(3) if j != c], top[2], 1.5); o = s.look(A, P[q, 0], P[q, 1]); kk = kd[q]; n_ = nz[q]
            hgt = np.clip((P[q]-poses[c][:3])@S.pose(poses[c])[:3, 2]/S.CUP[3], 0, 1); face = np.abs((N[q]*vdir[q]).sum(1))
            wl = WALL*(1+.48*np.clip(n_-.10, -.3, .7)+.10*(1-face)**2)[:, None]+(1-hgt[:, None])**6*18; ct = np.where((kk == 1)[:, None], LIP, np.where((kk == 2)[:, None], np.array([212, 217, 213.])*(.80+.20*np.clip(n_, 0, 1))[:, None], np.where((kk == 3)[:, None], CAPB, np.where((kk == 4)[:, None], WALL*.80, wl)))) 
            flat = np.where(kk == 3, .80, np.where(kk == 2, .55, .33)); C[q] = ct*(1-flat*np.clip(o, 0, 1))[:, None]
        im = np.zeros((w*h, 4), np.float32); im[hit, :3] = C; im[hit, 3] = 1; im = im.reshape(h//ss, ss, w//ss, ss, 4).mean((1, 3)) if ss > 1 else im.reshape(h, w, 4)
        x0, y0 = lo//ss; reg = out[y0:y0+h//ss, x0:x0+w//ss]; reg *= 1-im[..., 3:]; reg += im[..., :3]
        return np.clip(out, 0, 255).astype(np.uint8)
    def floor_occ(s, rob, cups): return s.dome(rob+cups, S.FLOOR[0], 2.2)

def writer(path, w, h, fps=10):
    g = imageio_ffmpeg.write_frames(path, (w, h), fps=fps, codec='libx264', pix_fmt_in='bgr24', pix_fmt_out='yuv420p', quality=None, output_params=['-crf', '16', '-preset', 'fast', '-threads', '1'], macro_block_size=1); g.send(None); return g
NOVEL = dict(eye=(.98, -.60, .62), at=(.27, .055, .125), f=690)
SHUTTER = np.array([-.009, 0, .009])
def videos(first, mask, sub, L, grip, dst):
    """sub (n,3,3,7), L (n,3,7,4,4), grip (n,3): state at three moments inside each exposure, for motion blur"""
    r = Renderer(first, mask, sub[0, 1], L[0, 1], grip[0, 1]); cam = S.CAM; nc = S.Camera.look(NOVEL['eye'], NOVEL['at'], NOVEL['f'])
    views = [('camera', (cam, r.bg, r.fx, r.fy, False)), ('novel', (nc, *r.novel(nc), True))]; w = [writer(os.path.join(dst, n+'.mp4'), 640, 480) for n, _ in views]; last = None; im = None
    for k in range(len(sub)):
        key = np.r_[sub[k].ravel(), L[k].ravel(), grip[k].ravel()]
        if last is None or np.abs(key-last).max() > 1e-5: im = shot(r, views, sub[k], L[k], grip[k]); last = key
        for q, i in zip(w, im): q.send(np.ascontiguousarray(i).tobytes())
    for q in w: q.close()
def shot(r, views, p, L, g):
    tip = np.array([[0, 0, .14, 1.], [0, 0, 0, 1]]); u = [S.CAM.project((tip@L[a, 6].T)[:, :3])[0] for a in (0, 2)]; a = r.frame(views[0][1], p[1], L[1], g[1])
    if np.abs(u[1]-u[0]).max() > 2.5: a = (a*.5+.25*r.frame(views[0][1], p[0], L[0], g[0], 1)+.25*r.frame(views[0][1], p[2], L[2], g[2], 1)).round().astype(np.uint8)
    return a, r.frame(views[1][1], p[1], L[1], g[1])
