"""camera.mp4 (recorded view) and novel.mp4 (side view) of a simulated run."""
import os
import numpy as np, cv2, imageio_ffmpeg
import render
from render import REAL, Camera, W, H
from scene import cable

S = 2  # supersampling

def scaled(c): return Camera(c.R, c.t, c.f*S)

def proj(cam, P):  # pixels of the supersampled canvas
    q = cam.cam(P); return q[:, :2]/np.maximum(q[:, 2:], .05)*cam.f + [W*S/2, H*S/2]

class Big(Camera):
    def proj(self, P): return proj(self, P)

def background(first, mask):
    """The first frame without the cups: they and their shadows are covered with carpet from further left."""
    m = cv2.dilate(mask.astype(np.uint8), np.ones((25, 25), np.uint8))
    patch = first[70:250, 60:310]  # empty carpet in this scene
    patch = np.vstack([patch, patch[::-1]]); patch = np.hstack([patch, patch[:, ::-1]])
    donor = np.tile(patch, (H//patch.shape[0]+1, W//patch.shape[1]+1, 1))[:H, :W]
    gray = cv2.cvtColor(first, cv2.COLOR_BGR2GRAY)
    level = np.median(gray[70:250, 60:310])
    carpet = (m == 0) & (np.abs(gray.astype(float)-level) < 30)
    ok = np.ones((H, W), bool)
    def smooth(img, valid):
        w = valid.astype(np.float32)
        return cv2.GaussianBlur(img.astype(np.float32)*w[..., None], (0, 0), 20)/(cv2.GaussianBlur(w, (0, 0), 20)[..., None]+1e-6)
    fill = np.clip(donor.astype(np.float32)-smooth(donor, ok)+smooth(first, carpet), 0, 255)
    a = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 3)[..., None]
    a = np.maximum(a, (cv2.erode(m, np.ones((7, 7), np.uint8)))[..., None])
    return (first*(1-a)+fill*a).astype(np.uint8)

def table_view(bg, cam, z0):
    """The recorded table texture seen by another camera."""
    src = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
    world = np.array([render.ground(p, z0) for p in src])
    Hm = cv2.getPerspectiveTransform(src, np.float32(cam.proj(world)))
    carpet = np.median(bg[150:280, 60:300].reshape(-1, 3), 0)
    canvas = np.full((H*S, W*S, 3), carpet, np.uint8)
    rng = np.random.default_rng(1)
    canvas = np.clip(canvas.astype(int)+rng.integers(-6, 7, (H*S, W*S, 1)), 0, 255).astype(np.uint8)
    warp = cv2.warpPerspective(bg, Hm, (W*S, H*S))
    a = cv2.warpPerspective(np.full((H, W), 255, np.uint8), Hm, (W*S, H*S))
    a = cv2.GaussianBlur(cv2.erode(a, np.ones((15, 15), np.uint8)), (15, 15), 0)[..., None]/255.
    return (warp*a+canvas*(1-a)).astype(np.uint8)

def shadows(img, cam, P, state):
    sh = np.zeros(img.shape[:2], np.uint8)
    th = np.linspace(0, 2*np.pi, 40)
    for pos, _ in state['cups']:
        height = max(0, pos[2]-P['z0']-P['H']/2)
        ring = np.c_[pos[0]-.008+P['r1']*1.08*np.cos(th), pos[1]+.006+P['r1']*1.08*np.sin(th), np.full(40, P['z0'])]
        render.fill(sh, cam.proj(ring), int(70*np.exp(-height/.08)))
    sh = cv2.GaussianBlur(sh, (0, 0), 7)
    return (img*(1-sh[..., None]/255.)).astype(np.uint8)

def frame(P, cam, base, q, state):
    img = shadows(base, cam, P, state)
    faces = []
    for pos, mat in state['cups']:
        faces += render.cup_faces(P, cam, pos, mat, 229)
    faces += render.parts_faces(cam, render.robot_parts(P, q, state))
    line = cable(q); uv = cam.proj(line); z = cam.cam(line)[:, 2]
    for i in range(len(line)-1):
        d = uv[i+1]-uv[i]; n = np.array([-d[1], d[0]])/(np.linalg.norm(d)+1e-9)*.0028*cam.f/max(z[i], .1)
        faces.append(((z[i]+z[i+1])/2, np.array([uv[i]+n, uv[i+1]+n, uv[i+1]-n, uv[i]-n]), (30, 30, 30)))
    faces.sort(key=lambda f: -f[0])
    for _, u, col in faces:
        render.fill(img, u, col)
    return cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)

def write(P, inp, out, robot, states):
    first = cv2.imread(os.path.join(inp, 'first.png'))
    mask = cv2.imread(os.path.join(inp, 'mask_cups.png'), 0) > 127
    bg = background(first, mask)
    real = Big(REAL.R, REAL.t, REAL.f*S)
    nv = render.look_at((.82, -.55, .42), np.array([.32, .01, .07]), 640*S)
    novel = Big(nv.R, nv.t, nv.f)
    bases = {'camera': (real, cv2.resize(bg, (W*S, H*S), interpolation=cv2.INTER_CUBIC)),
             'novel': (novel, table_view(bg, novel, P['z0']))}
    for name, (cam, base) in bases.items():
        w = imageio_ffmpeg.write_frames(os.path.join(out, name+'.mp4'), (W, H), fps=10, quality=8, macro_block_size=16,
                                        output_params=['-threads', '1'])
        w.send(None)
        for q, s in zip(robot['joints'], states):
            w.send(np.ascontiguousarray(frame(P, cam, base, q, s)[:, :, ::-1]))
        w.close()
