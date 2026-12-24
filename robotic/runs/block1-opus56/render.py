"""Small software renderer (z-buffer, smooth shading) for the robot, block, table and curtain."""
import numpy as np, cv2, imageio_ffmpeg
from physics import hexpts, half_gap, tip_drop
from vision import Cam, visible_faces, block_world, photo_cost, hull_cov

SS = 2; N = 224*SS
WHITE, METAL, DARK, BOLT, STRIP = (252, 252, 247), (228, 232, 230), (30, 27, 27), (190, 190, 188), (178, 178, 176)  # BGR

# ---------- meshes: (vertices, faces, vertex normals, colour) ----------
def grid(nu, nv):
    i = np.arange(nu)[:, None]; j = np.arange(nv-1)[None]; a = i*nv+j; b = ((i+1) % nu)*nv+j
    return np.concatenate([np.stack([a, b, b+1], -1).reshape(-1, 3), np.stack([a, b+1, a+1], -1).reshape(-1, 3)])

def revolve(p0, p1, prof, col, nu=28):
    """prof: list of (distance along the axis, radius)"""
    p0, p1 = np.array(p0, float), np.array(p1, float); L = np.linalg.norm(p1-p0); w = (p1-p0)/L
    u = np.cross(w, [0, 1, 0] if abs(w[1]) < .8 else [1, 0, 0]); u /= np.linalg.norm(u); v = np.cross(w, u)
    a = np.arange(nu)*2*np.pi/nu; ring = np.cos(a)[:, None]*u+np.sin(a)[:, None]*v
    pr = np.array(prof, float); d = np.gradient(pr, axis=0); d /= np.linalg.norm(d, axis=1, keepdims=True)+1e-9
    V = p0+pr[None, :, :1]*w+pr[None, :, 1:]*ring[:, None]; Nn = ring[:, None]*d[None, :, :1]-w*d[None, :, 1:]
    return V.reshape(-1, 3), grid(nu, len(pr)), Nn.reshape(-1, 3), col

def capsule(p0, p1, r, col, r1=None, nu=28):
    L = np.linalg.norm(np.subtract(p1, p0)); r1 = r if r1 is None else r1; a = np.linspace(0, np.pi/2, 7)
    prof = [(-r*np.cos(x), r*np.sin(x)+1e-4) for x in a]+[(L+r1*np.sin(x), r1*np.cos(x)+1e-4) for x in a]
    return revolve(p0, p1, prof, col, nu)

def cylinder(p0, p1, r, col, b=.03):
    L = np.linalg.norm(np.subtract(p1, p0))
    return revolve(p0, p1, [(0, 1e-4), (0, r-b), (0, r-b), (b, r), (b, r), (L-b, r), (L-b, r), (L, r-b), (L, r-b), (L, 1e-4)], col, 36)

def extrude(poly, y0, y1, col):
    """polygon in (x, z), extruded in y, flat normals"""
    p = np.array(poly, float); n = len(p); V, Fc, Nn = [], [], []; c = p.mean(0)
    for y, s in ((y0, -1), (y1, 1)):
        k = len(V); V += [[c[0], y, c[1]]]+[[a, y, b] for a, b in p]; Nn += [[0, s, 0]]*(n+1); Fc += [[k, k+1+i, k+1+(i+1) % n] for i in range(n)]
    for i in range(n):
        a, b = p[i], p[(i+1) % n]; q = np.array([b[1]-a[1], 0, -(b[0]-a[0])]); q /= np.linalg.norm(q)+1e-9
        if q[0]*(a[0]+b[0]-2*c[0])+q[2]*(a[1]+b[1]-2*c[1]) < 0: q = -q
        k = len(V); V += [[a[0], y0, a[1]], [b[0], y0, b[1]], [b[0], y1, b[1]], [a[0], y1, a[1]]]; Nn += [q]*4; Fc += [[k, k+1, k+2], [k, k+2, k+3]]
    return np.array(V), np.array(Fc), np.array(Nn, float), col

def box(x0, x1, y0, y1, z0, z1, col): return extrude([[x0, z0], [x1, z0], [x1, z1], [x0, z1]], y0, y1, col)

def rounded_body():
    r = [(.33, .97), (.42, 1.0), (.48, 1.07), (.515, 1.2), (.525, 1.38), (.515, 1.52), (.50, 1.66), (.46, 1.78), (.43, 1.81)]
    return [(x+.02, z) for x, z in r]+[(-x+.02, z) for x, z in r[::-1]]

def sph(c, r, col): return capsule(np.array(c)-[0, .004, 0], np.array(c)+[0, .004, 0], r, col, nu=12)

def robot(T, hg, P):
    """meshes in the table frame. T = recorded row, hg = the two simulated half openings."""
    g = float(np.clip(T[6], 0, 8.5)); base = np.array(T[:3]); M = []; tip = P['zt']+tip_drop(g, P); yf = P['yf']; a = np.clip((g-3.5)/4.5, -.6, 1.1)
    for s, h in ((-1, hg[0]), (1, hg[1])):
        x = lambda q0, q1: sorted((s*q0, s*q1))
        M.append(box(*x(h, h+.035), yf, yf+.03, tip+.0, tip+.55, STRIP))
        M.append(box(*x(h+.002, h+.13), yf+.02, yf+P['fw'], tip-.02, tip+.62, DARK))
        bi = (.30+.20*a, .60+.10*a); bo = (.445+.19*a, .76+.10*a)
        M.append(extrude([[s*h+s*.02, bi[1]-.12], [s*(bi[0]+.05), bi[1]-.06], [s*(bo[0]+.05), bo[1]-.02], [s*(bo[0]+.10+.10*a), bo[1]+.27], [s*.40, bo[1]+.35], [s*.2, bi[1]+.2]], .20, .42, DARK))
        for b in (bi, bo): M.append(sph([s*b[0]+.02, .15, b[1]], .036, BOLT))
    M.append(box(-.40, .44, -.02, .42, .80, .99, DARK))
    M.append(extrude(rounded_body(), -.12, .52, WHITE))
    for x, z in ((-.315, 1.65), (-.39, 1.47), (-.39, 1.13), (.355, 1.65), (.43, 1.47), (.425, 1.13)): M.append(sph([x, -.118, z], .017, (120, 120, 120)))
    ax = np.array([.01, .19, 0.])
    M.append(capsule([-.52, .2, 1.16], [-.55-.17*max(a, .1), .2, 1.02-.05*(1-a)], .018, (150, 150, 145)))
    M.append(cylinder(ax+[0, 0, 1.83], ax+[0, 0, 2.15], .325, METAL)); M.append(cylinder(ax+[0, 0, 2.16], ax+[0, 0, 2.55], .325, METAL))
    M.append(cylinder(ax+[0, 0, 1.79], ax+[0, 0, 1.84], .335, (60, 60, 60)))
    M.append(capsule(ax+[-.3, -.1, 2.16], ax+[-.47, -.1, 2.16], .03, STRIP)); M.append(sph(ax+[-.49, -.1, 2.16], .06, STRIP))
    # xArm6 wrist, forearm and upper arm from the inverse kinematics (base at the robot origin)
    M.append(revolve(ax+[0, 0, 2.52], ax+[0, 0, 3.24], [(0, 1e-4), (0, .37), (0, .37), (.05, .40), (.50, .41), (.62, .37), (.68, .22), (.69, 1e-4)], WHITE, 36))
    M = [(V+base, F, n, c) for V, F, n, c in M]
    w = base+ax+[0, 0, 2.86]; d = np.array([-w[0], -w[1], 0]); rad = np.linalg.norm(d); d /= rad
    e1 = w+d*1.0+[0, 0, .10]; sh = np.array([0, 0, P['zt']+2.67]); L1, L2 = 2.9, 3.45
    v = sh-e1; D = min(np.linalg.norm(v), L1+L2-.05); v /= np.linalg.norm(v); up = np.array([0, 0, 1])-v*v[2]; up /= np.linalg.norm(up)
    ca = np.clip((L2**2+D**2-L1**2)/(2*L2*D), -1, 1); el = e1+L2*(ca*v+np.sqrt(1-ca**2)*up)
    M += [capsule(w, e1, .37, WHITE), capsule(e1, el, .52, WHITE), capsule(el, sh, .52, WHITE), cylinder([0, 0, P['zt']], sh+[0, 0, .3], .6, WHITE)]
    return M

LIGHT = np.array([.15, -.62, .77]); LIGHT /= np.linalg.norm(LIGHT)

def raster(M, cam, mirror=None, pre=None):
    """z-buffer. returns colour, alpha; pre = (labels already coloured flat) as meshes with normals None"""
    C = np.zeros((N, N, 3), np.float32); Z = np.full((N, N), 1e9, np.float32); I = np.zeros((N, N), np.int16)
    for idx, (V, F, nr, col) in enumerate(M):
        if nr is None: sh = np.ones((len(V), 3))*np.array(col)
        else:
            lam = nr@LIGHT; k = np.clip(.62+.62*np.clip(lam, 0, 1)+.10*np.clip(-nr[:, 1], 0, 1), 0, 1.02)
            if col is METAL:
                q = (cam.view(V[None]+0)[0, :, 0]*0+nr@cam.R[0]); k = .80+.24*np.exp(-((q+.05)/.22)**2)-.28*np.exp(-((q-.62)/.2)**2)-.25*np.exp(-((q+.7)/.18)**2)
            sh = np.clip(k[:, None]*np.array(col), 0, 255)
        W = V
        if mirror is not None: W = V*[1, 1, -1]+[0, 0, 2*mirror]
        q = cam.view(W); ok = q[:, 2] > .3; qz = np.maximum(q[:, 2], .3)
        P2 = np.stack([(cam.cx+.5+cam.fx*q[:, 0]/qz)*SS-.5, (cam.cy+.5+cam.fy*q[:, 1]/qz)*SS-.5], 1); iz = 1/qz
        T = P2[F]; keep = ok[F].all(1)&(T.max(1) > 0).all(1)&(T.min(1) < N).all(1)
        ar = (T[:, 1, 0]-T[:, 0, 0])*(T[:, 2, 1]-T[:, 0, 1])-(T[:, 2, 0]-T[:, 0, 0])*(T[:, 1, 1]-T[:, 0, 1])
        for f, tr, A in zip(F[keep&(abs(ar) > 1e-6)], T[keep&(abs(ar) > 1e-6)], ar[keep&(abs(ar) > 1e-6)]):
            x0, y0 = np.maximum(np.ceil(tr.min(0)), 0).astype(int); x1, y1 = np.minimum(np.floor(tr.max(0)), N-1).astype(int)
            if x1 < x0 or y1 < y0: continue
            xx = np.arange(x0, x1+1)[None]; yy = np.arange(y0, y1+1)[:, None]
            b1 = ((xx-tr[0, 0])*(tr[2, 1]-tr[0, 1])-(tr[2, 0]-tr[0, 0])*(yy-tr[0, 1]))/A
            b2 = ((tr[1, 0]-tr[0, 0])*(yy-tr[0, 1])-(xx-tr[0, 0])*(tr[1, 1]-tr[0, 1]))/A; b0 = 1-b1-b2
            z = 1/(b0*iz[f[0]]+b1*iz[f[1]]+b2*iz[f[2]]+1e-12); s = (slice(y0, y1+1), slice(x0, x1+1))
            m = (b0 >= -1e-6)&(b1 >= -1e-6)&(b2 >= -1e-6)&(z < Z[s])
            if not m.any(): continue
            Z[s][m] = z[m]; I[s][m] = idx+1
            C[s][m] = (b0[..., None]*sh[f[0]]+b1[..., None]*sh[f[1]]+b2[..., None]*sh[f[2]])[m]
    return C, I

# ---------- background plate made from the first frame of this video ----------
def smooth_fit(img, w, deg=3):
    y, x = np.mgrid[:224, :224]/112.-1; A = np.stack([x**i*y**j for i in range(deg+1) for j in range(deg+1-i)], -1); out = np.zeros(img.shape)
    for c in range(3):
        k = w.copy()
        for _ in range(4):
            co = np.linalg.lstsq(A[k], img[k][:, c], rcond=None)[0]; r = img[..., c]-A@co; k = w&(abs(r) < max(4, 2*np.std(r[k])))
        out[..., c] = A@co
    return np.clip(out, 12, 80)

def make_plate(img, robmask, blockmask, vb):
    I = img.astype(float); mx = I.max(2); hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    yy, xx = np.mgrid[:224, :224]; table = yy >= vb
    tape = table&(hsv[..., 1] > 90)&(I[..., 0] > 90)&(I[..., 0] > I[..., 2]+25); tape |= table&(I.min(2) > 105)&(I[..., 0] > I[..., 2]+5)
    tape = cv2.morphologyEx(tape.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)); tape = cv2.dilate(tape, np.ones((3, 3), np.uint8)) > 0
    white = cv2.connectedComponentsWithStats(((I.min(2) > 95)&(yy < vb+25)&~tape).astype(np.uint8))
    R = cv2.dilate(robmask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    for k in range(1, white[0]):
        if ((white[1] == k)&R).any(): R |= cv2.dilate((white[1] == k).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    # table: smooth colour + original detail away from the block, the robot and their mirror images
    B = cv2.dilate(blockmask.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0; ys, xs = np.nonzero(B)
    B[ys.min():min(224, ys.max()+28), xs.min()-2:xs.max()+3] = 1
    cols = np.nonzero(R[int(vb)-12:int(vb)].any(0))[0]; blob = np.zeros_like(B)
    if len(cols): blob[:, max(0, cols.min()-14):cols.max()+20] = 1
    fit = smooth_fit(I, table&~tape&~B&~R&~blob); ex = (B|blob|R).astype(np.float32); a = cv2.GaussianBlur(ex, (0, 0), 4)[..., None]; a = np.where((B|R)[..., None], 1, np.clip(a*1.6, 0, 1))
    T = fit+(I-fit)*(1-a); blue = (hsv[..., 1] > 90)&(I[..., 0] > 80); keep = tape&(blue|~(R|(blob&~blue&(I.min(2) < 105)))); T[keep] = I[keep]
    # curtain: interpolate over the robot, add folds copied from the visible part
    U = I.copy(); hf = I-cv2.GaussianBlur(I, (0, 0), 9)
    for y in range(int(vb)+1):
        m = np.nonzero(R[y])[0]
        if not len(m): continue
        a0, b0 = m.min(), m.max(); rgt = I[y, min(b0+3, 215):min(b0+18, 224)].mean(0)
        lft = I[y, max(0, a0-10):a0-1].mean(0) if a0 > 8 else rgt*np.array([.55, .55, .55])
        for x in range(a0, b0+1):
            s = (x-a0+1)/(b0-a0+2); sx = min(223, 2*b0+6-x); U[y, x] = lft*(1-s)+rgt*s+(hf[y, sx] if not R[y, sx] else 0)
    S = cv2.GaussianBlur(U, (0, 0), 1.5); r2 = cv2.dilate(R.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0; U[r2] = S[r2]
    e = np.clip((yy-vb+1.5)/3, 0, 1)[..., None]
    return np.clip(U*(1-e)+T*e, 0, 255), tape

class Stage:
    """table plane, curtain plane and left wall, textured by looking the point up in the plate"""
    def __init__(s, cam0, plate, zt, vb):
        s.c0, s.plate, s.zt = cam0, plate, zt; s.yb = cam0.ray(112, vb, zt)[1]; s.blur = cv2.GaussianBlur(plate, (0, 0), 6)
    def view(s, cam):
        u, v = np.meshgrid((np.arange(N)+.5)/SS-.5, (np.arange(N)+.5)/SS-.5)
        d = np.stack([(u-cam.cx)/cam.fx, (v-cam.cy)/cam.fy, np.ones_like(u)], -1)@cam.R
        tt = np.where(d[..., 2] < -1e-6, (s.zt-cam.c[2])/np.minimum(d[..., 2], -1e-6), 1e6); tc = np.where(d[..., 1] > 1e-6, (s.yb-cam.c[1])/np.maximum(d[..., 1], 1e-6), 1e6)
        t = np.minimum(np.minimum(tt, tc), 200); X = cam.c+d*t[..., None]; table = tt <= tc
        q = s.c0.view(X); z = np.maximum(q[..., 2], .5); uu = s.c0.cx+s.c0.fx*q[..., 0]/z; vv = s.c0.cy+s.c0.fy*q[..., 1]/z
        o = np.maximum.reduce([-uu, uu-223, -vv, vv-223]); w = np.clip(o/6, 0, 1)[..., None]
        mu, mv = uu.clip(1, 222).astype(np.float32), vv.clip(1, 222).astype(np.float32)
        A = cv2.remap(s.plate.astype(np.float32), mu, mv, cv2.INTER_CUBIC); B = cv2.remap(s.blur.astype(np.float32), mu, mv, cv2.INTER_LINEAR)
        far = np.clip(o/300, 0, .6)[..., None]
        return (A*(1-w)+B*w)*(1-far)+np.array([26, 28, 30])*far, X, table

def block_colours(cam, img, W0):
    """block paint: one colour per face direction, read off the first frame"""
    _, c = photo_cost(cam, img, W0); top = np.clip(c.get('top', np.array([75, 130, 250.])), 0, 255)
    side = [v for k, v in c.items() if k.startswith('s') and v[2] > 150]; side = np.median(side, 0) if side else np.array([40, 60, 250.])
    return top, np.clip(side, 0, 255)

def block_mesh(W, top, side, shade):
    c = W.mean(0); out = []
    for f, base in [([6, 7, 8, 9, 10, 11], 'top'), ([0, 1, 2, 3, 4, 5], 'bot')]+[([k, (k+1) % 6, (k+1) % 6+6, k+6], 's') for k in range(6)]:
        n = W[f].mean(0)-c; n /= np.linalg.norm(n)
        if base != 's': up = n[2]
        k = np.clip(1.0+.10*(n@np.array([-.35, -.9, .1])), .6, 1.06)
        col = side*k*(1-.06*shade)
        if n[2] > .5: col = top*(1-shade)+np.array([12, 24, 132])*shade
        if n[2] < -.5: col = side*.35
        F = [[0, i, i+1] for i in range(1, len(f)-1)]; out.append((W[f], np.array(F), None, tuple(col)))
    return out

def paint(stage, cache, cam, T, hg, bpos, brot, P, cols):
    bg, X, table = cache; zt = P['zt']; W = hexpts(P['af'], P['h'])@brot.T+bpos; rob = robot(T, hg, P)
    rel = bpos-T[:3]; near = abs(rel[0]) < .5 and T[2]+zt-W[:, 2].max() < 1.0; shade = float(np.clip((rel[1]-(-.02))/.1, 0, 1)) if near else 0.
    blk = block_mesh(W, *cols, shade); im = bg.copy()
    # soft shadow of the gripper on the table
    hgt = max(0., T[2]); d2 = ((X[..., 0]-T[0]-.15)/(.55+.25*hgt))**2+((X[..., 1]-T[1]-.30)/(.42+.25*hgt))**2
    im *= np.where(table, 1-(.55/(1+.6*hgt))*np.exp(-d2), 1)[..., None]
    d2 = ((X[..., :2]-bpos[:2])**2).sum(-1)/.06; im *= np.where(table, 1-.35*np.exp(-d2)*np.clip(1-(W[:, 2].min()-zt)*3, 0, 1), 1)[..., None]
    # mirror images in the glossy table
    C, I = raster(rob, cam, mirror=zt); m = ((I > 0)&table).astype(np.float32)[..., None]; low = C*m
    low = cv2.GaussianBlur(low, (0, 0), 7*SS); im += .16*low*table[..., None]
    C, I = raster(blk, cam, mirror=zt); m = ((I > 0)&table).astype(np.float32)[..., None]
    if m.any():
        vv = np.arange(N)[:, None]; y0 = np.nonzero(I.any(1))[0].min(); lift = max(0, W[:, 2].min()-zt)
        fade = np.exp(-(vv-y0)/(17.*SS))[..., None]*.46*np.exp(-lift*2.2); C2 = cv2.GaussianBlur(C*m, (0, 0), (.8+4*lift)*SS); im += C2*fade*table[..., None]
    C, I = raster(rob+blk, cam); im = np.where(I[..., None] > 0, C, im)
    im = cv2.GaussianBlur(im, (0, 0), .55*SS)
    return np.clip(cv2.resize(im, (224, 224), interpolation=cv2.INTER_AREA), 0, 255).astype(np.uint8)

def look_at(eye, at, f):
    w = np.subtract(at, eye); w = w/np.linalg.norm(w); r = np.cross(w, [0, 0, 1]); r /= np.linalg.norm(r); return Cam(f, f, np.stack([r, np.cross(w, r), w]), np.array(eye, float))

def writer(path):
    w = imageio_ffmpeg.write_frames(path, (224, 224), fps=5, codec='libx264', pix_fmt_in='bgr24', macro_block_size=1, output_params=['-crf', '12', '-pix_fmt', 'yuv420p']); w.send(None); return w

def render(OUT, img, mask, s, P, cam, t, only=None):
    vb = 105.; T = s['traj']; W0 = hexpts(P['af'], P['h'])@s['rot'][0].T+s['pos'][0]
    _, I = raster(robot(T[0], s['hg'][0], P), cam); rm = cv2.resize((I > 0).astype(np.uint8), (224, 224), interpolation=cv2.INTER_AREA) > 0
    plate, _ = make_plate(img, rm, mask|(hull_cov(cam, W0) > .3), vb); st = Stage(cam, plate, P['zt'], vb); cols = block_colours(cam, img, W0)
    c = s['pos'][0]; mid = np.array([(c[0]+T[:, 0].mean())/2, (c[1]+T[:, 1].mean())/2, P['zt']+.75])
    nov = look_at(mid+np.array([5.0, -7.5, 3.0]), mid, 350.); out = []
    for name, cm in (('camera', cam), ('novel', nov)):
        w = None if only is not None else writer('%s/%s.mp4' % (OUT, name)); cache = st.view(cm)
        for i in (range(len(T)) if only is None else only):
            f = paint(st, cache, cm, T[i], s['hg'][i], s['pos'][i], s['rot'][i], P, cols)
            if w is None: out.append(f)
            else: w.send(np.ascontiguousarray(f))
        if w: w.close()
    return out, plate
