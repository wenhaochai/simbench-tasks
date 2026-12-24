"""camera.mp4 and novel.mp4. Box and door are textured from the first frame only."""
import os
import numpy as np, cv2, imageio_ffmpeg
import scene
from scene import Q
import sim

SS = 2
LIGHT = np.array([.45, -.55, .7]); LIGHT /= np.linalg.norm(LIGHT)

def scaled(cam): return cam[0], cam[1], cam[2]*SS

def on_table(px):
    R, c, f = sim.CAM
    d = np.array([(px[0]-320)/f, (px[1]-240)/f, 1]) @ R
    return c - d*c[2]/d[2]

def room():
    """table top (far edge traced on the camera image) and the wall behind it, as triangles + colours"""
    e = [on_table(p) for p in ((-60, 345), (140, 322), (260, 319), (400, 338), (640, 381), (760, 405))]
    T, col = [], []
    for a, b in zip(e[:-1], e[1:]):
        a0, b0 = np.array([a[0], -.1, -.001]), np.array([b[0], -.1, -.001])
        a1, b1 = a - [0, 0, .001], b - [0, 0, .001]
        T += [[a0, b0, b1], [a0, b1, a1]]; col += [(30, 24, 22)]*2
    y = max(p[1] for p in e) + .12
    def on_wall(u, v):
        R, c, f = sim.CAM
        d = np.array([(u-320)/f, (v-240)/f, 1]) @ R
        return c + d*(y-c[1])/d[1]
    def block(u0, v0, u1, v1, depth, colour):              # things on the wall: shelf, pot, plant
        a, b = on_wall(u0, v1), on_wall(u1, v0)
        p = dict(kind='box', c=np.array([(a[0]+b[0])/2, y-depth/2, (a[2]+b[2])/2]),
                 h=np.array([(b[0]-a[0])/2, depth/2, (b[2]-a[2])/2]))
        for tri in scene.mesh(p):
            n = np.cross(tri[1]-tri[0], tri[2]-tri[0]); n /= np.linalg.norm(n)
            T.append(list(tri)); col.append(tuple(np.array(colour)*(.6 + .5*abs(n @ LIGHT))))
    block(178, 137, 268, 150, .12, (120, 140, 165))
    block(188, 85, 232, 134, .06, (30, 28, 28))
    block(192, 66, 236, 86, .04, (50, 90, 45))
    T += [[(-1.3, y, -.6), (1.3, y, -.6), (1.3, y, 1.1)], [(-1.3, y, -.6), (1.3, y, 1.1), (-1.3, y, 1.1)]]
    col += [(180, 165, 155)]*2
    return np.array(T, float), np.array(col, float)

def layer(parts, fr, cam, first, static, init, texture=True):
    """render the objects and robot; returns colour image and coverage at SS resolution"""
    H, W = 480*SS, 640*SS
    T, ids, pid = sim.assemble(parts, fr)
    idimg, tid, iz = scene.raster(T, ids, cam, (H, W))
    nrm = np.cross(T[:, 1]-T[:, 0], T[:, 2]-T[:, 0]); nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12
    cols = np.array([parts[i]['col'] for i in pid], float)*(.6 + .55*np.abs(nrm @ LIGHT))[:, None]
    hit = tid >= 0
    out = np.zeros((H, W, 3))
    out[hit] = cols[tid[hit]]
    if texture:
        R, c, f = cam
        init_pid, init_iz = init
        for body in ('box', 'door'):
            sel = idimg == sim.BODIES.index(body)
            if not sel.any(): continue
            v, u = np.nonzero(sel)
            z = 1/iz[v, u]
            P = np.stack([(u-W/2)*z/f, (v-H/2)*z/f, z], 1) @ R + c
            (o, Rb), (o0, R0) = fr[body], static[body]
            P0 = (P - o) @ Rb @ R0.T + o0
            R1, c1, f1 = sim.CAM
            q = (P0 - c1) @ R1.T
            a = f1*q[:, 0]/q[:, 2] + 320; b = f1*q[:, 1]/q[:, 2] + 240
            ia = np.clip(np.round(a*SS).astype(int), 0, W-1); ib = np.clip(np.round(b*SS).astype(int), 0, H-1)
            ok = (a >= 0) & (a < 639) & (b >= 0) & (b < 479) & (init_pid[ib, ia] == pid[tid[v, u]])
            ok &= np.abs(init_iz[ib, ia]*q[:, 2] - 1) < .02
            if ok.any():
                x, y = a[ok], b[ok]                                   # bilinear sample of the first frame
                xi, yi = x.astype(int), y.astype(int); fx, fy = (x-xi)[:, None], (y-yi)[:, None]
                out[v[ok], u[ok]] = ((first[yi, xi]*(1-fx) + first[yi, xi+1]*fx)*(1-fy)
                                     + (first[yi+1, xi]*(1-fx) + first[yi+1, xi+1]*fx)*fy)
    return out, hit, iz

def videos(indir, outdir, frames, parts, static):
    first = cv2.imread(os.path.join(indir, 'first.png'))
    cam = scaled(sim.CAM)
    T, ids, pid = sim.assemble(parts, static)
    _, tid, iz = scene.raster(T, ids, cam, (480*SS, 640*SS))
    init = (np.where(tid >= 0, pid[tid], -1), iz)
    # background: the first frame with everything that moves painted out
    hole = cv2.resize((tid >= 0).astype(np.uint8)*255, (640, 480), interpolation=cv2.INTER_NEAREST)
    hole = cv2.dilate(hole, np.ones((11, 11), np.uint8))
    # the parked robot: dark or orange pixels on the right, above the table's far edge
    hsv = cv2.cvtColor(first, cv2.COLOR_BGR2HSV)
    yy, xx = np.mgrid[:480, :640]
    edge = np.interp(xx, [260, 400, 640], [319, 338, 381])
    robot = ((hsv[..., 2] < 75) | ((hsv[..., 0] < 20) & (hsv[..., 1] > 110))) & (xx > 270) & (yy < edge - 2)
    hole |= cv2.dilate(robot.astype(np.uint8)*255, np.ones((9, 9), np.uint8))
    bg = cv2.inpaint(first, hole, 5, cv2.INPAINT_TELEA)
    bg = cv2.resize(bg, (640*SS, 480*SS)).astype(float)
    rT, rc = room()
    novel = scaled(scene.look_at((.42, -.02, .40), (-.02, .46, .11), 620))
    _, rtid, riz = scene.raster(rT, np.arange(len(rT)), novel, (480*SS, 640*SS))
    nbg = np.where(rtid[..., None] >= 0, rc[rtid], np.array([180., 165., 155.]))
    writers = []
    for name in ('camera.mp4', 'novel.mp4'):
        w = imageio_ffmpeg.write_frames(os.path.join(outdir, name), (640, 480), fps=10, quality=7, pix_fmt_in='bgr24', macro_block_size=8)
        w.send(None); writers.append(w)
    for fr in frames:
        for w, view, back in ((writers[0], cam, bg), (writers[1], novel, nbg)):
            col, hit, _ = layer(parts, fr, view, first, static, init)
            img = np.where(hit[..., None], col, back)
            img = cv2.resize(img.astype(np.float32), (640, 480), interpolation=cv2.INTER_AREA)
            w.send(np.ascontiguousarray(np.clip(img, 0, 255).astype(np.uint8)))
    for w in writers: w.close()
