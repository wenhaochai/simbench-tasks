"""camera.mp4 and novel.mp4: drawn from the simulated states only (and the first frame as the backdrop)."""
import numpy as np, cv2, imageio_ffmpeg
from render import *

SIZE = 2     # output 448x448
SS = 2       # supersampling

def render_static(cam, p):
    T, C = static_mesh(p)
    depth = np.zeros((cam.H, cam.W)); img = np.full((cam.H, cam.W, 3), (40., 48, 56))
    raster(cam, T, depth, img, shade(T, C))
    return img, depth

def clean_plate(p, camp, first, mask, tip0, fing0, size):
    """The first frame without pot and robot; the holes are painted from the modelled scene, colour-matched."""
    cam = Camera.from_params(camp, size)
    base, finger = gripper_meshes(p)
    rob = np.zeros((cam.H, cam.W))
    raster(cam, robot_mesh(p, base, finger, tip0, fing0)[0], rob)
    hole = cv2.resize((mask > 127).astype(np.uint8), (cam.W, cam.H), interpolation=cv2.INTER_NEAREST)
    hole = cv2.dilate(hole, np.ones((4*size+1,)*2, np.uint8))
    hole |= cv2.dilate((rob > 0).astype(np.uint8), np.ones((6*size+1,)*2, np.uint8))
    photo = cv2.resize(first, (cam.W, cam.H), interpolation=cv2.INTER_CUBIC)[:, :, ::-1].astype(float)
    model = render_static(cam, p)[0]
    known = (1-hole).astype(float)
    sig = 7*size
    diff = cv2.GaussianBlur((photo-model)*known[..., None], (0, 0), sig)
    diff /= cv2.GaussianBlur(known, (0, 0), sig)[..., None]+1e-6
    fill = np.clip(model+0.8*diff, 0, 255)
    a = cv2.GaussianBlur(hole.astype(float), (0, 0), 1.0)
    a = np.maximum(a, hole)[..., None]
    return photo*(1-a) + fill*a

def pot_colours(p, first, mask, mesh_):
    """Take the pot's colours from the first frame."""
    rgb = first[:, :, ::-1][mask > 127].astype(float)
    T, C = mesh_
    C = C.copy()
    if len(rgb):
        blue = rgb[rgb[:, 2] >= rgb[:, 0]+8]
        if len(blue) > 30:
            gain = np.clip(np.median(blue, 0)/np.array(BODY), 0.75, 1.25)
            C = C*gain
    return T, C

def frame(cam, p, back, bdepth, pot, base, finger, pose, tip, fing):
    img = back.copy(); depth = bdepth.copy()
    # soft shadow of the pot on the surfaces below it
    ys, xs = np.mgrid[0:cam.H, 0:cam.W]
    z = np.where(depth > 0, 1/np.maximum(depth, 1e-9), 0)
    W = cam.rays(xs+0.5, ys+0.5)*z[..., None] + cam.C
    dist = np.hypot(W[..., 0]-pose[0], W[..., 1]-pose[1])
    under = (depth > 0) & (W[..., 2] < pose[2]+0.03)
    sh = np.clip((p['R']*1.15-dist)/(p['R']*0.5), 0, 1)*under*np.clip(1-(pose[2]-W[..., 2])/2.5, 0, 1)
    img *= (1-0.28*sh)[..., None]
    for T, C in (pot_world(pot, pose), robot_mesh(p, base, finger, tip, fing)):
        raster(cam, T, depth, img, shade(T, C))
    out = cv2.resize(img.astype(np.float32), (cam.W//SS, cam.H//SS), interpolation=cv2.INTER_AREA)
    return np.clip(out, 0, 255).astype(np.uint8)

def write(path, frames):
    h, w = frames[0].shape[:2]
    g = imageio_ffmpeg.write_frames(path, (w, h), fps=5, quality=8, macro_block_size=8,
                                    output_params=['-threads', '1'])
    g.send(None)
    for f in frames:
        g.send(np.ascontiguousarray(f))
    g.close()

def novel_camera(p, scale):
    target = np.array([3.4, 2.0, p['zc']+0.2])
    pos = target + np.array([5.6, -5.6, 5.4])
    fw = target-pos; fw /= np.linalg.norm(fw)
    rt = np.cross(fw, [0, 0, 1]); rt /= np.linalg.norm(rt)
    return Camera(285., np.array([rt, np.cross(fw, rt), fw]), pos, 224, scale)

def make_videos(out, p, camp, first, mask, pose, tip, fing):
    pot = pot_colours(p, first, mask, pot_mesh(p))
    base, finger = gripper_meshes(p)
    k = SIZE*SS
    cam = Camera.from_params(camp, k)
    plate = clean_plate(p, camp, first, mask, tip[0], fing[0], k)
    depth = render_static(cam, p)[1]
    write(f'{out}/camera.mp4', [frame(cam, p, plate, depth, pot, base, finger, pose[i], tip[i], fing[i]) for i in range(len(pose))])
    cam = novel_camera(p, k)
    back, depth = render_static(cam, p)
    write(f'{out}/novel.mp4', [frame(cam, p, back, depth, pot, base, finger, pose[i], tip[i], fing[i]) for i in range(len(pose))])
