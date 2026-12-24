"""Draws the simulated scene: camera.mp4 (recorded camera) and novel.mp4 (another viewpoint).

Static scene: two planes (table z=0, curtain y=Y_WALL) textured with the given first frame after the robot, the block and their mirror
images have been removed from it.  Moving things: the xArm model of robot.py and the simulated block, z-buffered, with a lamp above the
camera side, soft shadows on the table and the glossy reflections of the block and of the white gripper."""
import os, time, numpy as np, cv2, imageio_ffmpeg
import robot
from camera import RECORDED, Camera
from masks import BLOCK, TOP, LIGHT, shadowed
from physics import H
from raster import rasterize, quat_mat

Y_WALL = 0.089
HIDDEN_TAPE = np.array([(37, 116.5), (42.8, 119.9), (60.2, 111.4), (54.3, 108.9)])      # piece of blue tape behind the gripper at the start
TAPE_COLOR = np.array([196., 142, 34])
# tape and paper lying on the table (outline in the picture, colour); only used where the block covered them in the first frame
FLOOR = [([(179.2, 156.8), (176.4, 156.8), (174.6, 154.8), (170.9, 143.7), (171.7, 142.4), (169.9, 137.2), (139.9, 137.1), (134.4, 138.3), (134.3, 144.9), (136.1, 159.1), (140.8, 161.9), (145.4, 164.4), (178.1, 163.7), (180.3, 158.4)], (249, 190, 45)),
         ([(171.2, 142.5), (145.7, 142.9), (145.8, 150.7), (147.2, 157.2), (150.2, 157.9), (165.2, 157.4), (166.1, 155.7), (174.7, 156.2)], (254, 253, 191)),
         ([(205.2, 192.3), (201.1, 187.9), (196.1, 187.3), (177.9, 196.4), (177.2, 198.6), (180.2, 202.8), (186.8, 204.6), (202.7, 196.8), (205.3, 194.8)], (249, 190, 45)),
         ([(6.3, 184.6), (21.3, 195.4), (31.2, 195.2), (35.3, 192.8), (35.2, 191.4), (28.8, 186.2), (26.2, 185.2), (19.1, 179.7), (15.3, 178.3), (7.3, 182.1)], (249, 190, 45))]
BN = robot.flat(BLOCK); PLATE_B = 262.

def table_hit(cam, ss=1):
    """per pixel: world point on table or curtain, and which of the two"""
    w, h = cam.size; u, v = np.meshgrid((np.arange(w*ss)+.5)/ss-.5, (np.arange(h*ss)+.5)/ss-.5); d = np.stack([(u-cam.c[0])/cam.f[0], (v-cam.c[1])/cam.f[1], np.ones_like(u)], -1) @ cam.R; o = cam.pos
    with np.errstate(divide='ignore', invalid='ignore'):
        a = np.where(d[..., 2] < -1e-6, -o[2]/d[..., 2], np.inf); b = np.where(d[..., 1] > 1e-6, (Y_WALL-o[1])/d[..., 1], np.inf)
    tab = a <= b; s = np.minimum(a, b); s = np.where(np.isfinite(s), s, 50.); return o+d*s[..., None], tab

def shade(n, m, view_r):
    """colour (BGR, 0..255) from normal and material"""
    nl = np.clip(n @ LIGHT, 0, 1); C = np.zeros(n.shape); k = m == robot.WHITE; I = np.clip(.80+.42*nl[k]+.10*n[k][:, 2], 0, 1.02)[:, None]; C[k] = np.clip(np.array([252, 254, 255])*I**np.array([.75, .95, 1.05]), 0, 255)
    k = m == robot.SILVER; g = np.interp(n[k] @ view_r, [-1, -.85, -.5, -.2, .05, .3, .6, .85, 1], [95, 150, 182, 202, 230, 208, 176, 140, 100]); C[k] = np.stack([g*1.02+4, g, g*.985], -1)
    k = m == robot.DARK; C[k] = (np.array([28, 30, 27])+13*nl[k][:, None])
    k = m == robot.PLATE; C[k] = np.where(np.abs(n[k][:, 1:2]) > .7, PLATE_B, 92)*np.ones(3)
    k = m == robot.PIN; C[k] = (120+95*nl[k])[:, None]; k = m == robot.CABLE; C[k] = 24+16*nl[k][:, None]; k = m == robot.SCREW; C[k] = 105.; k = m == robot.SEAM; C[k] = 188.
    return C

def draw(cam, st, pose, give, look, ss):
    """moving things only -> colour, alpha, (all at ss times the resolution)"""
    T, N, m = robot.full(st, give); R = quat_mat(pose[3:7]); Tb = BLOCK @ R.T+pose[:3]; Nb = BN @ R.T
    A, An, Am = np.concatenate([T, Tb]), np.concatenate([N, Nb]), np.r_[m, np.full(len(Tb), robot.BLOCK)]
    lab, zb, idx, bar = rasterize(cam, A, Am, ss, want_bary=True); hit = lab >= 0; k = idx[hit]; b = bar[hit][:, :, None]; n = (An[k]*b).sum(1); n /= np.linalg.norm(n, axis=1, keepdims=True)+1e-9; X = (A[k]*b).sum(1); mm_ = Am[k]
    r = cam.R[0]*[1, 1, 0]; C = shade(n, mm_, r/np.linalg.norm(r)); q = mm_ == robot.BLOCK
    if q.any():
        nb, Xb = n[q], X[q]; tcp = st[:3]*.1; up = nb[:, 2] > .8; sh = shadowed(Xb+nb*1e-4, tcp, robot.rot(st)); y = (Xb[:, 1]-pose[1])
        side = look['side']*(1+.05*nb[:, :1]+.10*np.clip(nb[:, 2:3], -1, 0)); dk = np.interp(y, [-.022, -.006, .004, .012, .022], [215, 165, 132, 100, 58])[:, None]*np.array([.17, .19, 1.])
        lit = look['top']*np.ones((len(nb), 1)); w = np.clip(1-np.interp(y, [-.012, -.004], [0, 1]), 0, 1)[:, None]*sh[:, None]
        top = np.where(sh[:, None], dk, lit); C[q] = np.where(up[:, None], top, side)
    img = np.zeros(lab.shape+(3,)); img[hit] = C; return img, hit.astype(np.float32)

def ground(cam, st, pose, give, tab, X):
    """soft shadow factor and mirror images on the table, at output resolution"""
    T, N, m = robot.full(st, give); Tb = BLOCK @ quat_mat(pose[3:7]).T+pose[:3]; s = cam.size[0]/224.
    def cast(Q): Q = np.maximum(Q, [-9, -9, 0]); P = Q-LIGHT*(Q[..., 2:3]/LIGHT[2]); P[..., 2] = 1e-4; return P
    low = T[:, :, 2].min(1) < st[2]*.1+.06; g = lambda M, q: cv2.GaussianBlur((M >= 0).astype(np.float32), (0, 0), q*s)
    z = max(st[2]*.1-.015, 0); a = g(rasterize(cam, cast(np.concatenate([T[low], Tb])), np.zeros(low.sum()+len(Tb), int))[0], 1.6+45*z); b = g(rasterize(cam, cast(T[~low]), np.zeros((~low).sum(), int))[0], 6.5+12*z)
    dark = np.clip(1-(1-.40*a/(1+4*z))*(1-.70*b), 0, .68)
    f = np.array([1, 1, -1.]); L, _ = rasterize(cam, (T*f), m); white = cv2.GaussianBlur((np.isin(L, (robot.WHITE, robot.SILVER)) & tab).astype(np.float32), (0, 0), sigmaX=6.5*s, sigmaY=10*s)
    near = rasterize(cam, Tb*f, np.zeros(len(Tb), int))[0] >= 0; d0 = max(pose[2]-H/2, 0); base = cam.project(np.array([[pose[0], pose[1], 0.]]))[0]; yy = np.arange(cam.size[1])[:, None]
    fall = np.clip(1.08-(yy-base[1])/((27.+1100*d0)*s), 0, 1)*np.exp(-d0/.05); red = cv2.GaussianBlur((near & tab).astype(np.float32), (0, 0), (1.1+70*d0)*s)*fall
    return dark*tab, white*tab, red*tab

def patch(outline):
    """soft-edged area of an outline given in pixels"""
    a = np.zeros((896, 896), np.float32); cv2.fillPoly(a, [np.round((np.array(outline)+.5)*4*16).astype(np.int32)], 1., cv2.LINE_AA, 4); return cv2.GaussianBlur(cv2.resize(a, (224, 224), interpolation=cv2.INTER_AREA), (0, 0), .5)[..., None]

def clean_plate(first, mask, st, pose, give, cam=RECORDED):
    """first frame without robot, block, shadows and mirror images"""
    X, tab = table_hit(cam); img = first.astype(np.float32); _, a = draw(cam, st, pose, give, dict(side=np.zeros(3), top=np.zeros(3)), 1); dark, white, red = ground(cam, st, pose, give, tab, X)
    rob = cv2.dilate((a > 0).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0; b0 = (mask > 127) | (red > .06)
    rx = cv2.GaussianBlur(img[..., 2]-img[..., :2].max(-1), (0, 0), 1.0); around = cv2.dilate(b0.astype(np.uint8), np.ones((31, 25), np.uint8)) > 0      # everything around the block that is redder than the bare table
    blk = cv2.dilate((b0 | (around & tab & (rx > np.median(rx[tab])+2.5))).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    # gain of the diffuse mirror image of the gripper, from the frame itself
    sat = img.max(-1)-img.min(-1); ok = tab & ~rob & ~blk & (sat < 40) & (np.arange(224)[:, None] > 122); yy, xx = np.mgrid[0:224, 0:224]/224.; B = np.stack([white, np.ones_like(white), xx, yy, xx*yy, xx**2, yy**2], -1)[ok]
    gain = np.clip([np.linalg.lstsq(B, img[..., c][ok], rcond=None)[0][0] for c in range(3)], 10, 120); img = np.clip((img-white[..., None]*gain)/(1-.8*dark[..., None]), 0, 255)
    wall = cv2.dilate((a > 0).astype(np.uint8), np.ones((13, 13), np.uint8)).astype(bool) & ~tab; free = (~wall & ~tab).astype(np.float32); big = lambda q: cv2.GaussianBlur(q, (0, 0), sigmaX=22, sigmaY=5)
    fill = big(img*free[..., None])/(big(free)[..., None]+1e-4); ref = img[:, 90:154]; det = ref-cv2.GaussianBlur(ref, (0, 0), 4); det = np.concatenate([det, det[:, ::-1], det, det[:, ::-1]], 1)[:, :224]   # curtain: low frequencies from around, fine structure from the right
    al = cv2.GaussianBlur(cv2.erode(wall.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(np.float32), (0, 0), 1.5)[..., None]*~tab[..., None]; al = np.maximum(al, rob[..., None] & ~tab[..., None]); img = img*(1-al)+np.clip(fill+.8*det, 0, 255)*al
    # table: tapes stay, everything that carried robot, block, shadow or mirror image gets the smooth colour of the clean table around it
    tape = cv2.dilate(((sat > 60) & (first[..., 0] > 110) & ~blk).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0; robt = rob & tab; tape &= ~robt
    free = (tab & ~tape & ~robt & ~blk & (white < .05) & (dark < .03)).astype(np.float32); big = lambda q: cv2.GaussianBlur(q, (0, 0), sigmaX=26, sigmaY=9); base = np.median(img[free > 0], 0)
    fill = (big(img*free[..., None])+.02*base)/(big(free)[..., None]+.02); w = np.clip(np.maximum.reduce([white/.12, dark/.08, robt*1., blk*1.]), 0, 1); w = np.maximum(cv2.GaussianBlur(w.astype(np.float32), (0, 0), 1.5), robt | blk)*tab*~tape
    img = img*(1-w[..., None])+fill*w[..., None]
    for outline, color in FLOOR: al = patch(outline)*cv2.dilate(blk.astype(np.uint8), np.ones((3, 3), np.uint8))[..., None]; img = img*(1-al)+np.array(color, float)*al
    al = patch(HIDDEN_TAPE)
    near = cv2.dilate((al[..., 0] > .02).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0; img[near] = fill[near]; return img*(1-al)+TAPE_COLOR*al, gain

def frame(cam, plate, tab, X, st, pose, give, look, gain, ss, soft):
    dark, white, red = ground(cam, st, pose, give, tab, X); bg = plate*(1-dark[..., None])+white[..., None]*gain+red[..., None]*look['refl']
    col, al = draw(cam, st, pose, give, look, ss); size = cam.size; al2 = cv2.resize(al, size, interpolation=cv2.INTER_AREA)[..., None]; col = cv2.resize(col, size, interpolation=cv2.INTER_AREA); out = bg*(1-al2)+col
    return np.clip(cv2.GaussianBlur(out, (0, 0), soft), 0, 255).astype(np.uint8)

def write(path, frames, fps=5):
    h, w = frames[0].shape[:2]; f = imageio_ffmpeg.write_frames(path, (w, h), fps=fps, codec='libx264', quality=None, bitrate=None, macro_block_size=1, output_params=['-crf', '12', '-preset', 'medium', '-threads', '1']); f.send(None)
    for a in frames: f.send(np.ascontiguousarray(a[..., ::-1]))
    f.close()

def shoot(n, ss, picture, budget=230.):
    """pictures 0..n-1 with ss-fold supersampling; without it from the moment the video would take longer than its time budget (s)"""
    t0 = time.time(); out = []
    for i in range(n):
        if i > 2 and (time.time()-t0)/i*n > budget: ss = 1
        out.append(picture(i, ss))
    return out

def novel_camera(size=(448, 448)):
    return Camera.look_at((0.90, -0.72, 0.64), (0.385, -0.135, 0.085), 545., size)

def videos(first, mask, t, st, traj, dst):
    X, tab = table_hit(RECORDED); plate, gain = clean_plate(first, mask, st[0], traj[0], traj[0, 7:11])
    m = mask > 127; p0 = RECORDED.project(traj[0, :3]+[0, 0, H/2]); p1 = RECORDED.project(traj[0, :3]-[0, 0, .004]); med = lambda p, r: np.median(first[int(round(p[1]))-r:int(round(p[1]))+r+1, int(round(p[0]))-3:int(round(p[0]))+4].reshape(-1, 3), 0).astype(float)
    top, side = med(p0, 1), med(p1, 3); top = top if top[2] > 150 else np.array([80, 145, 249.]); side = side if side[2] > 150 else np.array([38, 67, 250.])
    look = dict(top=top, side=side, refl=np.array([2., 2., 68.]))
    write(os.path.join(dst, 'camera.mp4'), shoot(len(t), 3, lambda i, ss: frame(RECORDED, plate, tab, X, st[i], traj[i], traj[i, 7:11], look, gain, ss, .55)))
    cam = novel_camera(); X2, tab2 = table_hit(cam); uv = RECORDED.project(X2); front = RECORDED.to_cam(X2)[..., 2] > .05
    inside = np.minimum.reduce([uv[..., 0]-1, 222-uv[..., 0], uv[..., 1]-1, 222-uv[..., 1]]); w = np.clip(inside/26., 0, 1)*front; w = w*w*(3-2*w); w = w[..., None]
    tex = cv2.remap(plate.astype(np.float32), uv[..., 0].astype(np.float32), uv[..., 1].astype(np.float32), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    tb, wl = np.median(plate[150:220].reshape(-1, 3), 0), np.median(plate[20:80].reshape(-1, 3), 0); fold = 1+.10*np.sin(X2[..., 0]*55)+.06*np.sin(X2[..., 0]*131+1)
    plate2 = tex*w+np.where(tab2[..., None], tb, wl*fold[..., None])*(1-w)
    write(os.path.join(dst, 'novel.mp4'), shoot(len(t), 2, lambda i, ss: frame(cam, plate2, tab2, X2, st[i], traj[i], traj[i, 7:11], look, gain*.8, ss, .5)))
