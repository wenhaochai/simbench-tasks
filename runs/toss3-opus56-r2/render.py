"""Pictures: camera.mp4 (recorded camera) and novel.mp4. The empty scene comes from the first frame with the moving things painted out;
robot, cubes, shadows and reflections are drawn from the simulated poses."""
import numpy as np, cv2, imageio_ffmpeg, os
import sim
from sim import CV, RED, BLACK
EDGE = lambda x: 308-.021*x          # table edge / wall line in the image

def background(img, mask):
    I = img.astype(np.float32); hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV); m = ((hsv[..., 1] > 95) | (img.max(2) < 85)).astype(np.uint8)
    yy, xx = np.mgrid[:sim.H, :sim.W]; tab = yy > EDGE(xx)
    lab, n = cv2.connectedComponents(m)[1], m.copy()*0
    for i in range(1, lab.max()+1):
        k = lab == i
        if k.sum() > 330 and not (yy[k].mean() < 330 and xx[k].mean() > 560): n[k] = 1
    n = cv2.dilate(n, cv2.getStructuringElement(2, (17, 17))); n = cv2.bitwise_or(n, cv2.dilate(((m > 0) & (yy < 300) & (xx < 330)).astype(np.uint8), np.ones((9, 9))))
    n[(xx < 112) & (yy > 338) & (yy < 388)] = 1; r = cv2.dilate(mask.astype(np.uint8), np.ones((17, 17))) > 0; n[r] = 1
    ys, xs = np.where(mask); n[ys.max():ys.max()+45, max(xs.min()-6, 0):xs.max()+8] = np.where((m[ys.max():ys.max()+45, max(xs.min()-6, 0):xs.max()+8] >= 0), 1, 0)
    out = I.copy()
    for reg in (tab, ~tab):
        ok = reg & (n == 0); f = np.median(I[ok], 0).astype(np.float32)
        w = ok.astype(np.float32); res = (I-f)*w[..., None]; add = 0; left = 1.
        for sg in (12, 40, 130):
            g = cv2.GaussianBlur(res, (0, 0), sg); gw = cv2.GaussianBlur(w, (0, 0), sg)[..., None]; q = left*np.clip(gw/.15, 0, 1); add = add+q*g/(gw+1e-4); left = left-q
        fill = f+add; k = reg & (n > 0); out[k] = np.clip(fill[k], 0, np.percentile(I[ok], 97, axis=0))
    cam = sim.real_cam(); T = np.linspace(0, 2*np.pi, 13)
    for x, y in sim.CAL['dots']:                                # dots of the table that were painted out
        p = cam.proj(np.array([x, y, 0])); i, j = int(p[1]), int(p[0])
        if n[i, j]: cv2.polylines(out, [np.round(cam.proj(np.stack([x+.0022*np.cos(T), y+.0022*np.sin(T), 0*T], 1))*16).astype(np.int32)], True, (62, 60, 66), 1, cv2.LINE_AA, 4)
    return out

def shade(F, c, eye):
    n = np.cross(F[1]-F[0], F[2]-F[0]); n = n/(np.linalg.norm(n)+1e-12)
    if n@(eye-F.mean(0)) < 0: n = -n
    return np.clip(c*(.62+.42*max(0, n@sim.LIGHT)+.12*max(0, -n[0])), 0, 255)

BASE = [np.array(f) for f in sim.prism((0, 1), (0, 52), [(-30, -72), (30, -72), (34, 36), (-34, 36)])]
def silhouette(cam, faces, k):
    m = np.zeros((cam.h//k, cam.w//k), np.float32)
    for F in faces:
        Y = cam.cam(F)
        if Y[:, 2].min() > .03: cv2.fillConvexPoly(m, cv2.convexHull(np.round(((cam.f*Y[:, :2]/Y[:, 2:]+cam.c)/k)*16).astype(np.int32)), 1., shift=4)
    return m
def drop(F, z=True):
    G = F-sim.LIGHT*(F[:, 2:]/sim.LIGHT[2])*.6; G = G.copy(); G[:, 2] = 0; return G

def frame(cam1, cam2, bg, tab, names, P, M, base):
    """one instant; cam2 = cam1 supersampled by 2"""
    im = bg.copy(); q = 4; rob = sim.robot_faces(P, M); cubes = [('red', RED, np.array((14, 8, 185.)))]+([('black', BLACK, np.array((20, 20, 20.)))] if 'black' in names else [])
    sh = cv2.GaussianBlur(silhouette(cam1, [np.concatenate([drop(F[0]), drop(F[1])]) for F, c in rob if F[0][:, 2].min() > -.05], q), (0, 0), 4.5)*.20
    refl = np.zeros(sh.shape, np.float32)
    for n, s, c in cubes:
        i = names.index(n); X = CV*s-[0, 0, s/2]; X = X@M[i].T+P[i]; lift = max(0., X[:, 2].min())
        sh = np.maximum(sh, cv2.GaussianBlur(silhouette(cam1, [drop(X)*[1, 1, 0]], q), (0, 0), 1.5+90*lift)*.38)
        if n == 'red': refl = cv2.GaussianBlur(silhouette(cam1, [X*[1, 1, -1]], q), (0, 0), 2.5+30*lift)*max(0, .16-1.5*lift)
    up = lambda a: cv2.resize(a, (cam1.w, cam1.h), interpolation=cv2.INTER_LINEAR)[..., None]*tab[..., None]
    im = im*(1-up(sh)); r = up(refl); im = im*(1-r)+np.array([40, 45, 185.])*r
    big = cv2.resize(im.astype(np.float32), (cam2.w, cam2.h), interpolation=cv2.INTER_LINEAR); zb = np.zeros((cam2.h, cam2.w)); ib = np.zeros((cam2.h, cam2.w), np.uint8)
    parts = [(F, c) for F, c in rob]+[(sim.world(sim.FRED if n == 'red' else sim.FBLACK, P[names.index(n)], M[names.index(n)]), c) for n, s, c in cubes]+([(BASE, np.array(sim.CB, float))] if base else [])
    for F, c in parts:
        ce = np.mean([f.mean(0) for f in F], 0); vis = []
        for f in F:
            N = np.cross(f[1]-f[0], f[2]-f[0]); N = N if N@(f.mean(0)-ce) > 0 else -N
            if N@(cam1.C-f.mean(0)) > 0: vis.append(f)
        sim.draw(cam2, vis, [1]*len(vis), zb, ib, big, [shade(f, c, cam1.C) for f in vis])
    # screws and cable
    p, R_ = P[5], M[5]; S = np.array([(x, y, 22) for x, y in sim.SCREWS])/1000@R_.T+p; Y = cam2.cam(S); u = cam2.proj(S)
    for (x, y), d in zip(u, Y[:, 2]):
        if d > .03 and 0 <= x < cam2.w and 0 <= y < cam2.h and zb[int(y), int(x)] < 1/d*1.03: cv2.circle(big, (int(x), int(y)), max(1, int(cam2.f*.0016/d)), (105, 125, 150), -1, cv2.LINE_AA)
    t = np.linspace(0, len(sim.CABLE)-1, 50); from scipy.interpolate import CubicSpline
    c = CubicSpline(np.arange(len(sim.CABLE)), sim.CABLE)(t); d = np.linspace(-18, -27, 50); C = np.stack([d, c[:, 1], c[:, 0]], 1)/1000@M[3].T+P[3]; Y = cam2.cam(C)
    if Y[:, 2].min() > .05: cv2.polylines(big, [np.round(cam2.proj(C)*8).astype(np.int32)], False, (42, 38, 78), max(1, int(cam2.f*.0019/Y[:, 2].mean())), cv2.LINE_AA, 3)
    return big

def novel_background(bg, cam, rc):
    yy, xx = np.mgrid[:cam.h, :cam.w]; d = cam.rays(np.stack([xx, yy], -1).astype(float)); e = rc.rays(np.array([320., EDGE(320)])); xw = rc.C[0]-rc.C[2]/e[2]*e[0]
    tt = np.where(d[..., 2] < -1e-6, -cam.C[2]/np.minimum(d[..., 2], -1e-6), 1e9); X = cam.C+d*tt[..., None]; tab = (tt < 1e8) & (X[..., 0] < xw) & (X[..., 1] < .55) 
    tw = np.where(d[..., 0] > 1e-6, (xw-cam.C[0])/np.maximum(d[..., 0], 1e-6), 1e9); ty = np.where(d[..., 1] > 1e-6, (1.1-cam.C[1])/np.maximum(d[..., 1], 1e-6), 1e9)
    X = np.where(tab[..., None], X, cam.C+d*np.minimum(np.minimum(tw, ty), 5)[..., None]); Y = rc.cam(X); f = Y[..., 2] > .05; u = rc.f*Y[..., :2]/np.where(f, Y[..., 2], 1)[..., None]+rc.c
    yt = bg[330:470, 200:600].mean((0, 1)); yw = bg[40:280, 200:600].mean((0, 1)); base = np.where(tab[..., None], yt, yw*(.93+.1*np.clip(yy/cam.h, 0, 1))[..., None])
    s = cv2.remap(bg.astype(np.float32), u[..., 0].astype(np.float32), u[..., 1].astype(np.float32), 1, borderMode=cv2.BORDER_REPLICATE)
    good = f & (np.where(tab, u[..., 1] > EDGE(u[..., 0])+6, u[..., 1] < EDGE(u[..., 0])-6)); m = np.minimum(np.minimum(u[..., 0]-4, sim.W-4-u[..., 0]), np.minimum(u[..., 1]-4, sim.H-4-u[..., 1])); a = np.clip(m/110, 0, 1)*good
    a = a*a*(3-2*a); return base*(1-a[..., None])+s*a[..., None], tab.astype(np.float32)

def videos(OUT, img, mask, names, P, M, sub, red, black):
    bg = background(img, mask); rc = sim.real_cam(); nc = sim.look_at(np.array([-.50, -.80, .40]), [-.03, -.27, .06], 600.)
    yy, xx = np.mgrid[:sim.H, :sim.W]; jobs = [('camera', rc, bg, (yy > EDGE(xx)).astype(np.float32), False), ('novel', nc)+novel_background(bg, nc, rc)+(True,)]
    for name, c1, b, tab, base in jobs:
        w = imageio_ffmpeg.write_frames(os.path.join(OUT, name+'.mp4'), (sim.W, sim.H), fps=30, codec='libx264', quality=8, macro_block_size=1, pix_fmt_in='bgr24', output_params=['-threads', '1']); w.send(None)
        c2 = c1.scaled(2); last = None
        for k in range(0, len(P), sub):
            still = np.abs(P[k:k+sub]-P[k]).max() < 2e-4; acc = 0; n = 1 if still else sub
            for j in range(n): acc = acc+cv2.resize(frame(c1, c2, b, tab, names, P[k+j], M[k+j], base), (sim.W, sim.H), interpolation=cv2.INTER_AREA)
            w.send(np.clip(acc/n+.5, 0, 255).astype(np.uint8).tobytes())
        w.close()
