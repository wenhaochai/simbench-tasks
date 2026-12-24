"""camera.mp4 (recorded viewpoint) and novel.mp4 (another viewpoint) of one simulation run."""
import os
import numpy as np, cv2, imageio_ffmpeg
from geo import Cam, place
import physics, render as R

HERE = os.path.dirname(os.path.abspath(__file__))

def writer(path, size):
    w = imageio_ffmpeg.write_frames(path, size, fps=10, codec='libx264', pix_fmt_in='bgr24', macro_block_size=8,
                                    output_params=['-crf', '18', '-preset', 'veryfast', '-threads', '1'])
    w.send(None); return w

def background(first, mask, robot0):
    """the empty scene: assets/plate.png, brought to the lighting of this video's first frame (only pixels
    away from the arm and the block are used to measure it)"""
    plate = cv2.imread(os.path.join(HERE, 'assets', 'plate.png')).astype(np.float32)
    f = first.astype(np.float32)
    moving = cv2.dilate((mask | robot0).astype(np.uint8), np.ones((21, 21), np.uint8)) > 0
    diff = np.abs(cv2.GaussianBlur(f, (0,0), 1) - cv2.GaussianBlur(plate, (0,0), 1)).max(2)
    ratio = (f + 1)/(plate + 1); still = ~moving & (diff < 25)
    gain = np.ones_like(f) * (np.median(ratio[still], 0) if still.sum() > 200 else 1.0)
    yy, xx = np.mgrid[0:240, 0:320]; x, y = xx/160.0 - 1, yy/120.0 - 1
    basis = np.stack([x**0, x, y, x*x, x*y, y*y], -1)
    table = np.zeros((240, 320), bool); table[73:230, 8:314] = True
    use = still & table
    if use.sum() > 4000:                 # smooth (quadratic) lighting change over the table
        A = basis[use]
        for k in range(3):
            v = ratio[..., k][use]; w = np.ones(len(v))
            for _ in range(4):           # down-weight shadows and other changes
                c = np.linalg.lstsq(A*w[:,None], v*w, rcond=None)[0]
                w = 1/(1 + ((v - A@c)/0.02)**2)
            gain[..., k][table] = np.clip(basis[table]@c, 0.8, 1.25)
    return np.clip(plate*gain, 0, 255).astype(np.float32)

def look_at(pos, target, f, size):
    fwd = np.subtract(target, pos); fwd = fwd/np.linalg.norm(fwd)
    right = np.cross(fwd, [0,0,1]); right /= np.linalg.norm(right); down = np.cross(fwd, right)
    Rm = np.stack([right, down, fwd]); W, H = size
    return Cam(np.r_[f, (W-1)/2, (H-1)/2, cv2.Rodrigues(Rm)[0].ravel(), -Rm@pos])

TABLE_X, TABLE_Y = (0.238, 0.845), (-0.66, 0.52)

# how the block's top colour (BGR) changes with its place on the table (lamp glare), fitted on the dev videos:
# rows are the terms 1, x, y, x^2, y^2
BLOCK_LIGHT = np.array([[53.9, 45.4, -36.8], [-150.2, -105.6, 639.5], [-37.9, -27.4, -1.3],
                        [175.9, 136.4, -526.9], [-91.0, 14.1, -11.2]])

def block_light(pose):
    x, y = np.clip(pose[0], 0.43, 0.71), np.clip(pose[1], -0.29, 0.13)
    return np.array([1, x, y, x*x, y*y])@BLOCK_LIGHT

def static_novel(cam, ocam, size, plate, ss=2):
    """everything that does not move, seen from the new viewpoint: (image [ss], inverse depth [ss])"""
    W, H = size[0]*ss, size[1]*ss
    u, v = np.meshgrid((np.arange(W)+0.5)/ss - 0.5, (np.arange(H)+0.5)/ss - 0.5)
    ray = np.stack([(u-cam.cx)/cam.f, (v-cam.cy)/cam.f, np.ones_like(u)], -1) @ cam.R   # z_cam = 1
    C = cam.center
    img = np.full((H, W, 3), (40, 44, 46), np.float32); iz = np.zeros((H, W))
    def plane(axis, value, lo, hi, colour):
        with np.errstate(divide='ignore', invalid='ignore'):
            s = (value - C[axis])/ray[..., axis]
        P = C + s[..., None]*ray
        ok = (s > 0.05) & (P >= np.array(lo)-1e-9).all(-1) & (P <= np.array(hi)+1e-9).all(-1)
        ok &= np.where(ok, 1/np.where(ok, s, 1), 0) > iz
        img[ok] = colour(P[ok]) if callable(colour) else colour
        iz[ok] = 1/s[ok]
    big = 9.0
    plane(2, -0.75, (-0.55,-big,-big), (big, big, big), (62, 66, 70))                    # floor
    wall = lambda P: np.clip(np.array((152,160,160.))*(1 - 0.18*np.clip(P[:,2:3]-0.1, 0, 1)), 0, 255)
    plane(0, -0.32, (-big,-1.3,-0.75), (big, 1.2, 1.1), wall)                             # back wall
    plane(0, -0.318, (-big,-1.3,-0.11), (big, 1.2, -0.03), (52, 56, 56))                  # skirting rail
    for y in (-0.52, 0.34):                                                               # sockets
        plane(0, -0.315, (-big, y, 0.17), (big, y+0.12, 0.25), (80, 92, 96))
        for dy in (0.028, 0.072):
            plane(0, -0.312, (-big, y+dy, 0.19), (big, y+dy+0.02, 0.23), (25, 28, 30))
    plate_f = plate.astype(np.float32)
    mean = plate_f[150:215, 40:120].reshape(-1, 3).mean(0)
    def tabletop(P):
        uv = ocam.proj(P).astype(np.float32)
        col = cv2.remap(plate_f, uv[:,0].reshape(1,-1), uv[:,1].reshape(1,-1), cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_REPLICATE)[0] if len(uv) < 32000 else None
        if col is None:
            col = np.concatenate([cv2.remap(plate_f, c[:,0].reshape(1,-1), c[:,1].reshape(1,-1), cv2.INTER_LINEAR,
                  borderMode=cv2.BORDER_REPLICATE)[0] for c in np.array_split(uv, len(uv)//30000 + 1)])
        seen = (uv[:,0] > 9) & (uv[:,0] < 312) & (uv[:,1] > 74) & (uv[:,1] < 227)
        edge = np.minimum.reduce([uv[:,0]-9, 312-uv[:,0], uv[:,1]-74, 227-uv[:,1]])
        a = (np.clip(edge/6, 0, 1)*seen)[:, None]
        return col*a + mean*(1-a)
    plane(2, 0.0, (TABLE_X[0], TABLE_Y[0], -big), (TABLE_X[1], TABLE_Y[1], big), tabletop)
    for x in TABLE_X:                                                                      # table edges
        plane(0, x, (-big, TABLE_Y[0], -0.035), (big, TABLE_Y[1], 0), (150, 150, 152))
    for y in TABLE_Y:
        plane(1, y, (TABLE_X[0], -big, -0.035), (TABLE_X[1], big, 0), (128, 128, 132))
    m = []
    for x in (TABLE_X[0]+0.04, TABLE_X[1]-0.04):                                           # legs
        for y in (TABLE_Y[0]+0.05, TABLE_Y[1]-0.05):
            m += R.box((x-0.022, y-0.022, -0.75), (x+0.022, y+0.022, -0.035), (38,38,40))
    m.append(R.cylinder((0,0,-0.75), (0,0,0.002), 0.058, (46,46,48), shine=0.15))          # robot pedestal
    m.append(R.cylinder((0,0,-0.005), (0,0,0.022), 0.082, (125,125,126), shine=0.4))
    for y in (-0.93, -0.74, -0.57, 0.62, 0.80):                                            # frame bars
        m.append(R.cylinder((-0.20, y, -0.75), (-0.20, y + 0.07*np.sign(-y), 0.62), 0.017, (20,20,22), n=10))
    col, mz = R.rasterize(m, cam, size[1], size[0], ss, depth=iz)
    drawn = mz > 0
    img[drawn] = col[drawn]; iz = np.where(drawn, mz, iz)
    return img, iz

def render(out, G, P, cam, first, mask, t, tip, poses):
    tips = tip + np.array([P['off_x'], P['off_y']])            # where the simulated stick is
    if P.get('lag'):
        tips = np.stack([np.interp(t + P['lag'], t, tips[:, k]) for k in (0, 1)], 1)
    Q = R.arm_angles(tips)
    # stick end: moved by the calibration offset (away from the camera) and lowered by as much in the image,
    # so that it is drawn where the videos show it
    tip_z, stick_r = max(G['ztip'] + 1.04*P['off_x'], 0.002), P['r_contact']
    outline = physics.t_outline(G['dims']); h = G['h']
    px = first[cv2.erode(mask.astype(np.uint8), np.ones((5,5), np.uint8)) > 0].astype(float)
    px = px[(px[:,2] > 1.4*px[:,1]) & (px[:,2] > 1.4*px[:,0])] if len(px) else px     # red pixels only
    seen = np.median(px, 0) if len(px) > 20 else block_light(poses[0])                # (arm may hide some)
    offset = seen - block_light(poses[0])                                             # this video's exposure
    meshes = [R.robot_meshes(Q[i], tips[i], tip_z, stick_r) for i in range(len(t))]
    _, z0 = R.rasterize(meshes[0], cam, 240, 320, 1)
    bg = background(first, mask, z0 > 0)
    plate = cv2.imread(os.path.join(HERE, 'assets', 'plate.png'))
    size = (640, 480)
    target = np.array([0.46, -0.07, 0.07])
    az, el = np.radians(58), np.radians(34)
    ncam = look_at(target + 1.40*np.array([np.cos(el)*np.cos(az), np.cos(el)*np.sin(az), np.sin(el)]), target, 660, size)
    nimg, niz = static_novel(ncam, cam, size, plate)
    nbg = cv2.resize(nimg, size, interpolation=cv2.INTER_AREA)
    a = writer(os.path.join(out, 'camera.mp4'), (320, 240))
    b = writer(os.path.join(out, 'novel.mp4'), size)
    for i in range(len(t)):
        tm = R.t_mesh(outline, h, poses[i], np.clip(block_light(poses[i]) + offset - 2, 0, 255)/1.026)
        q = place(outline, poses[i])
        prisms = [np.vstack([np.c_[q[list(k)], np.zeros(4)], np.c_[q[list(k)], np.full(4, h)]]) for k in ((0,5,6,7), (1,2,3,4))]
        stick = np.array([[x, y, z] for z in (tip_z, 0.16) for x, y in tips[i] + stick_r*np.array([[1,0],[0,1],[-1,0],[0,-1]])])
        holder = np.array([[x, y, z] for z in (0.16, 0.34) for x, y in tips[i] + 0.047*np.array([[1,0],[0,1],[-1,0],[0,-1]])])
        for view, c, base, depth, w in ((0, cam, bg, None, a), (1, ncam, nbg, niz, b)):
            img = R.shadow(base, c, prisms, 0.13)
            img = R.shadow(img, c, [stick, holder], 0.09)
            H, W = base.shape[:2]
            col, z = R.rasterize(tm + meshes[i], c, H, W, 2, depth=depth)
            img = R.composite(img, col, z > 0)
            w.send(np.ascontiguousarray(np.clip(img + 0.5, 0, 255).astype(np.uint8)))
    a.close(); b.close()
