"""Pictures only: draws a finished simulation (qpos per frame). Nothing here feeds back into the physics."""
import numpy as np, cv2, mujoco, imageio_ffmpeg
from scipy.spatial.transform import Rotation as R
from scipy.interpolate import CubicSpline
S = lambda v: ' '.join(f'{x:.6g}' for x in np.ravel(v))

def lathe(name, prof, n=64):
    """surface of revolution as a closed strip mesh (r, z profile)"""
    t = np.arange(n)*2*np.pi/n; V = np.concatenate([np.c_[r*np.cos(t), r*np.sin(t), 0*t+z] for r, z in prof]); F = []
    for k in range(len(prof)-1):
        for i in range(n):
            a, b = k*n+i, k*n+(i+1) % n; F += [[a, b, a+n], [b, b+n, a+n]]
    return f'<mesh name="{name}" vertex="{S(V)}" face="{" ".join(map(str, np.ravel(F)))}" inertia="shell"/>'
def cup_look(P):
    rt, rb, h, rr = P['rt'], P['rb'], P['h'], P['rr']
    return (lathe('look_wall', [(rb, .003), (rt+.0002, h-.001), (rt-.0012, h-.001), (rb-.0014, .003), (rb, .003)]) +
            lathe('look_lid', [(rt-.0014, h-.0045), (.00002, h-.0045), (.00002, h-.0055), (rt-.0014, h-.0055), (rt-.0014, h-.0045)]) +
            lathe('look_lip', [(rt+.0002, h-.0045), (rt+.0002, h), (rt-.0018, h), (rt-.0018, h-.0045), (rt+.0002, h-.0045)]) +
            '<material name="cupw" rgba=".84 .85 .83 1" specular=".05" emission=".12"/><material name="cupl" rgba=".80 .81 .815 1" specular="0" emission=".04"/><material name="cupr" rgba=".93 .93 .90 1" specular=".05" emission=".05"/>' +
            lathe('look_rim', [(rr-.0028, .0004), (rr-.0012, 0), (rr, .0012), (rr, .0028), (rr-.0012, .004), (rr-.0028, .0036), (rr-.0028, .0004)]))
_v = 'contype="0" conaffinity="0" group="4" mass="0"'
CUP_GEOMS = ''.join(f'<geom type="mesh" mesh="look_{n}" material="{m}" {_v}/>' for n, m in (('wall', 'cupw'), ('lid', 'cupl'), ('lip', 'cupr'), ('rim', 'cupr')))
BASE = f'<geom type="box" size=".045 .105 .012" pos="0 0 .012" material="blk2" {_v}/><geom type="cylinder" size=".05 .04" pos="0 0 .05" material="blk" {_v}/>'

def background(img, mask):
    """the first frame with the cups painted over by floor from the left of them"""
    m = cv2.dilate(mask.astype(np.uint8), np.ones((7, 7))); ys, xs = np.nonzero(m)
    x0, x1, y0, y1 = xs.min(), xs.max()+1, ys.min(), ys.max()+1; dx = min(x0, x1-x0+6); dy = min(y0, 16); out = img.copy().astype(np.float32)
    src = img[y0-dy:y1-dy, x0-dx:x1-dx].astype(np.float32); sm = m[y0-dy:y1-dy, x0-dx:x1-dx] > 0
    # smooth brightness of the carpet: only pixels that look like carpet count (no cups, tape or tiles)
    hsv = cv2.cvtColor(cv2.GaussianBlur(img, (0, 0), 2), cv2.COLOR_BGR2HSV).astype(int); med = np.median(hsv[120:300, 20:300].reshape(-1, 3), 0)
    w = ((np.abs(hsv[..., 2]-med[2]) < 28) & (hsv[..., 1] < med[1]+22) & (m == 0)).astype(np.uint8); w = cv2.erode(w, np.ones((5, 5))).astype(np.float32)
    num = sum(cv2.GaussianBlur(img*w[..., None], (0, 0), z)*k for z, k in ((12, 1), (40, .02))); den = sum(cv2.GaussianBlur(w, (0, 0), z)*k for z, k in ((12, 1), (40, .02)))
    low = (num/np.maximum(den, 1e-6)[..., None]).astype(np.float32)[y0:y1, x0:x1]
    tex = src-cv2.GaussianBlur(src, (0, 0), 5); tex[sm] = 0; tex = np.clip(tex, -14, 14)
    a = np.clip(cv2.GaussianBlur((cv2.dilate(m, np.ones((5, 5)))*1.), (0, 0), 2)*1.6, 0, 1)[y0:y1, x0:x1, None]
    keep = (cv2.GaussianBlur(img, (0, 0), 1).max(2) < 85) & (cv2.dilate(mask.astype(np.uint8), np.ones((3, 3))) == 0)     # tape next to a cup stays
    a = a*(1-cv2.GaussianBlur(keep*1., (0, 0), .7))[y0:y1, x0:x1, None]
    out[y0:y1, x0:x1] = a*(low+tex)+(1-a)*out[y0:y1, x0:x1]
    return np.clip(out, 0, 255).astype(np.uint8)

X0, X1, Y0, Y1 = -.4, 1.1, -.75, .75          # floor patch with the picture on it, metres
def floor_texture(sim, bg, n=1500):
    x, y = np.meshgrid(np.linspace(X0, X1, n), np.linspace(Y1, Y0, n)); uv = sim.project(np.c_[x.ravel(), y.ravel(), 0*x.ravel()]).astype(np.float32).reshape(n, n, 2)
    pic = cv2.remap(bg, uv[..., 0], uv[..., 1], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    q = bg[60:290, 15:185]; q = np.vstack([np.hstack([q, q[:, ::-1]]), np.hstack([q[::-1], q[::-1, ::-1]])]).astype(np.float32); q = q-cv2.GaussianBlur(q, (0, 0), 25)
    k = int(np.ceil(n/min(q.shape[:2])))+1; fill = np.tile(q, (k, k, 1))[:n, :n]+np.median(bg[60:290, 15:185].reshape(-1, 3), 0)
    d = np.minimum.reduce([uv[..., 0], uv[..., 1], sim.W-1-uv[..., 0], sim.H-1-uv[..., 1]]); a = np.clip(d/12, 0, 1)[..., None]
    # tiles right of the carpet: continue the picture sideways only
    return np.clip(a*pic+(1-a)*fill, 0, 255).astype(np.uint8)

def cable(scene, d, m):
    def add(pts, r):
        c = CubicSpline(np.linspace(0, 1, len(pts)), pts)(np.linspace(0, 1, 46))
        for a, b in zip(c[:-1], c[1:]):
            if scene.ngeom >= scene.maxgeom: return
            g = scene.geoms[scene.ngeom]; mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.eye(3).ravel(), np.array([.05, .053, .056, 1], np.float32))
            mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, r, a, b); g.segid = scene.ngeom; g.objid = -1; scene.ngeom += 1
    T = lambda b, p: d.body(b).xpos + np.asarray(p) @ d.body(b).xmat.reshape(3, 3).T
    add([T('l6', p) for p in ((-.079, -.078, .040), (-.081, -.115, .036), (-.078, -.165, -.015), (-.055, -.175, -.085))] + [T('l3', (.0, -.13, .10)), T('l3', (.0, -.02, .055))], .0028)
    add([T('l6', p) for p in ((-.012, -.030, -.075), (-.014, -.062, -.088), (-.014, -.084, -.070), (-.014, -.066, -.042), (-.014, -.046, -.036), (-.014, -.032, -.005))], .003)

def writer(path):
    w = imageio_ffmpeg.write_frames(path, (640, 480), fps=10, codec='libx264', pix_fmt_out='yuv420p', macro_block_size=1, output_params=['-crf', '16', '-threads', '1']); w.send(None); return w

def render(sim, first, mask, xys, qpos, OUT):
    bg = background(first, mask); W, H = sim.W, sim.H
    ok, png = cv2.imencode('.png', floor_texture(sim, bg))   # texture axes of a mujoco plane, checked against the marks on the floor
    # 1. the recorded camera: objects and their shadows over the first frame
    m = mujoco.MjModel.from_xml_string(sim.build(xys, pretty=True)); d = mujoco.MjData(m); r = mujoco.Renderer(m, 2*H, 2*W, max_geom=3000)
    o = mujoco.MjvOption(); o.geomgroup[:] = 0; o.geomgroup[[0, 1, 4]] = 1
    e = mujoco.MjvOption(); e.geomgroup[:] = 0; e.geomgroup[0] = 1
    small = lambda x: cv2.resize(x.astype(np.float32), (W, H), interpolation=cv2.INTER_AREA)
    sh = mujoco.Renderer(m, H, W, max_geom=3000); FS = mujoco.mjtRndFlag.mjRND_SHADOW
    def floor_shade(opt):
        sh.update_scene(d, 'cam', opt); sh.scene.flags[FS] = 1; return sh.render().astype(np.float32).mean(2)
    def draw():
        r.update_scene(d, 'cam', o); r.scene.flags[FS] = 0; cable(r.scene, d, m)
        rgb = r.render().astype(np.float32); r.enable_segmentation_rendering(); s = r.render(); r.disable_segmentation_rendering()
        return rgb, (s[..., 0] == m.geom('floor').id) & (s[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM))
    d.qpos[:] = qpos[0]; mujoco.mj_forward(m, d); empty = np.maximum(floor_shade(e), 1)
    vw = writer(f'{OUT}/camera.mp4')
    for q in qpos:
        d.qpos[:] = q; mujoco.mj_kinematics(m, d); mujoco.mj_camlight(m, d); rgb, fl = draw(); shade = floor_shade(o)
        f1 = (small(fl*1.) > .99).astype(np.float32)
        k = cv2.GaussianBlur(np.clip(shade/empty, .4, 1)*f1, (0, 0), 9)/np.maximum(cv2.GaussianBlur(f1, (0, 0), 9), 1e-3); k = 1-.4*(1-np.clip(k, .4, 1))
        a = small(1.-fl)[..., None]; fg = small(np.where(fl[..., None], 0, rgb))      # premultiplied foreground
        im = np.clip(bg[..., ::-1]*k[..., None]*(1-a)+fg, 0, 255); vw.send(np.ascontiguousarray(im.astype(np.uint8)))
    vw.close(); r.close(); sh.close()
    # 2. another viewpoint: the whole scene in 3D, the floor carries the rectified picture
    m = mujoco.MjModel.from_xml_string(sim.build(xys, novel_floor=True, pretty=True), {'floor.png': png.tobytes()}); d = mujoco.MjData(m); r = mujoco.Renderer(m, 2*H, 2*W, max_geom=3000)
    c = mujoco.MjvCamera(); c.type = mujoco.mjtCamera.mjCAMERA_FREE; c.lookat[:] = [.33, .03, .10]; c.distance = .98; c.azimuth = 128; c.elevation = -24
    vw = writer(f'{OUT}/novel.mp4')
    for q in qpos:
        d.qpos[:] = q; mujoco.mj_kinematics(m, d); mujoco.mj_camlight(m, d); r.update_scene(d, c, o); cable(r.scene, d, m)
        vw.send(np.ascontiguousarray(cv2.resize(r.render(), (W, H), interpolation=cv2.INTER_AREA)))
    vw.close(); r.close()
