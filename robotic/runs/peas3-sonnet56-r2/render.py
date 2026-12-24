"""camera.mp4 (recorded view) and novel.mp4 (other viewpoint), drawn from the simulated state."""
import numpy as np, cv2, imageio_ffmpeg
import sim
from scipy.spatial.transform import Rotation as Rot

SS = 2                                    # supersampling
W, H = 640, 480
LIGHT = np.array([-.35, .30, .89]); LIGHT /= np.linalg.norm(LIGHT)
BOX_POLY = [(47, 52), (169, 56), (117, 227), (0, 220), (0, 140)]
TRAY_POLY = [(262, 93), (365, 93), (372, 217), (251, 220)]
# BGR
C_PEA = np.array([88, 165, 228.]); C_SCOOP = np.array([52, 52, 45.]); C_WHITE = np.array([190, 196, 200.]); C_RED = np.array([28, 28, 185.])
C_ARM = np.array([190, 190, 188.]); C_DARK = np.array([30, 30, 30.]); C_CARD = np.array([52, 100, 140.])

class View:
    def __init__(self, Rc, t, f):
        self.R, self.t, self.f = Rc, t, f * SS; self.cx, self.cy = 320 * SS, 240 * SS; self.W, self.H = W * SS, H * SS
        self.pos = -Rc.T @ t
        u, v = np.meshgrid(np.arange(self.W), np.arange(self.H))
        self.rays = np.stack([(u - self.cx) / self.f, (v - self.cy) / self.f, np.ones(u.shape)], -1).astype(np.float32)
    def cam(self, x): return sim.f32(np.asarray(x) @ self.R.T + self.t)

def shade(col, normal):
    return col * (0.42 + 0.62 * abs(float(normal @ LIGHT)))

def mesh_colors(tris, base):
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]); n /= np.linalg.norm(n, axis=1)[:, None] + 1e-12
    return base * (0.42 + 0.62 * np.abs(n @ LIGHT))[:, None]

def cuboid(c, ex, ey, ez):
    c = np.array(c, float); p = [c + sx * np.array(ex) + sy * np.array(ey) + sz * np.array(ez) for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]
    faces = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (1, 5, 7, 3), (0, 2, 6, 4)]
    return np.array([[p[a], p[b], p[c_]] for f in faces for a, b, c_ in [(f[0], f[1], f[2]), (f[0], f[2], f[3])]])

class Scene:
    """z-buffer of triangles and spheres; spheres are shaded per pixel from their centres"""
    def __init__(self, view):
        self.v = view
        self.z = np.full((view.H, view.W), 1e9, np.float32); self.id = np.zeros((view.H, view.W), np.int32)
        self.pal = [np.zeros(3)]; self.sph = []; self.nsph = 0
    def tris(self, tri, cols):
        if not len(tri): return
        ids = np.arange(len(tri), dtype=np.int32) + len(self.pal); self.pal += list(cols)
        t = self.v.cam(tri.reshape(-1, 3))
        sim.lib.triangles(len(tri), t.reshape(-1), ids, self.v.f, self.v.cx, self.v.cy, self.v.W, self.v.H, self.z, self.id)
    def spheres(self, x, r, cols):
        n = len(x); rad = sim.f32(np.broadcast_to(r, n)); c = self.v.cam(x)
        ids = -(np.arange(n, dtype=np.int32) + self.nsph) - 1; self.nsph += n
        self.sph.append((c, rad, np.broadcast_to(cols, (n, 3))))
        sim.lib.spheres(n, c.reshape(-1), rad, ids, self.v.f, self.v.cx, self.v.cy, self.v.W, self.v.H, self.z, self.id)
    def image(self, background):
        img = background.copy(); pos = self.id > 0
        img[pos] = np.clip(np.array(self.pal), 0, 255).astype(np.uint8)[self.id[pos]]
        neg = self.id < 0
        if neg.any():
            c = np.concatenate([s[0] for s in self.sph]); r = np.concatenate([s[1] for s in self.sph]); col = np.concatenate([s[2] for s in self.sph]).astype(np.float32)
            k = -self.id[neg] - 1
            nrm = (self.v.rays[neg] * self.z[neg][:, None] - c[k]) / r[k][:, None]
            lc = (self.v.R @ LIGHT).astype(np.float32)
            lam = np.clip(nrm @ lc, 0, 1)
            img[neg] = np.clip(col[k] * (0.45 + 0.65 * lam)[:, None], 0, 255).astype(np.uint8)
        return img

def robot(scene, q, R, o, grip):
    p = sim.arm_points(q); rad = [.042, .030, .027, .027, .025, .027]
    for i in range(6):
        a, r = sim.capsule(p[i], p[i + 1], rad[i], .004)
        scene.spheres(a, r, C_ARM if i != 5 else C_DARK)
        scene.spheres(p[i + 1][None], rad[i] * 1.12, C_DARK)
    # gripper: body and two fingers around the scoop handle
    h = lambda v: o + R @ np.array(v, float)
    w = .012 + .025 * float(np.clip(grip, 0, 1))
    tris = [cuboid(h([-.07, 0, 0]), R @ [.03, 0, 0], R @ [0, .045, 0], R @ [0, 0, .022])]
    for s in (-1, 1): tris.append(cuboid(h([-.015, s * w, -.008]), R @ [.028, 0, 0], R @ [0, .006, 0], R @ [0, 0, .012]))
    tris.append(cuboid(h([-.02, 0, -.03]), R @ [.012, 0, 0], R @ [0, .01, 0], R @ [0, 0, .024]))   # scoop handle
    tris = np.concatenate(tris); scene.tris(tris, mesh_colors(tris, C_DARK * 1.3))

def scoop(scene, verts, R, o):
    V = o + verts @ R.T
    tri = np.array([V[list(f)] for f in sim.SCOOP_FACES]); scene.tris(tri, mesh_colors(tri, C_SCOOP))
    for a, b in [(0, 3), (3, 2), (2, 1), (1, 0)]:
        p, r = sim.capsule(V[a], V[b], .0016, .002); scene.spheres(p, r, C_SCOOP * 1.7)

def clean_table(first):
    """the first frame with the standing objects painted over by bare wood, used as the ground texture"""
    mask = np.zeros((H, W), np.uint8)
    for poly in ([(0, 45), (170, 45), (195, 130), (160, 270), (0, 265)], [(245, 75), (380, 75), (385, 270), (245, 275)],
                 [(455, 60), (565, 85), (615, 200), (580, 245), (500, 245), (450, 130)]):
        cv2.fillPoly(mask, [np.array(poly)], 1)
    patch = first[285:395, 130:430]
    tile = np.tile(np.concatenate([patch, patch[::-1]]), (3, 3, 1))[:H, :W]
    soft = cv2.GaussianBlur(mask.astype(np.float32), (15, 15), 0)[..., None]
    return (first * (1 - soft) + tile * soft).astype(np.uint8)

def ground(view, tex, z):
    """texture from the recorded camera, seen from `view`, on the plane at height z"""
    d = view.rays.reshape(-1, 3) @ view.R.astype(np.float32)
    s = (z - view.pos[2]) / np.minimum(d[:, 2], -1e-3)
    X = view.pos + d * s[:, None]
    c = X @ sim.RC.T + sim.TC
    u = (sim.CX + sim.F * c[:, 0] / c[:, 2]).reshape(view.H, view.W).astype(np.float32); v = (sim.CY + sim.F * c[:, 1] / c[:, 2]).reshape(view.H, view.W).astype(np.float32)
    img = cv2.remap(tex, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(28, 28, 28))
    img[d[:, 2].reshape(view.H, view.W) > -1e-3] = (40, 36, 34)
    return img

def look_at(pos, target, f):
    fw = np.array(target, float) - pos; fw /= np.linalg.norm(fw); rt = np.cross(fw, [0, 0, 1]); rt /= np.linalg.norm(rt)
    Rc = np.array([rt, np.cross(fw, rt), fw]); return View(Rc, -Rc @ pos, f)

def shadow(img, view, tris, z):
    """soft shadow of the scoop and arm on a horizontal plane"""
    s = (z - tris[..., 2]) / LIGHT[2]
    flat = tris + s[..., None] * LIGHT
    c = view.cam(flat.reshape(-1, 3)).reshape(-1, 3, 3)
    m = np.zeros((view.H, view.W), np.uint8)
    for t in c:
        if (t[:, 2] > .05).all():
            cv2.fillConvexPoly(m, (np.stack([view.cx + view.f * t[:, 0] / t[:, 2], view.cy + view.f * t[:, 1] / t[:, 2]], 1)).astype(np.int32), 255)
    m = cv2.blur(m, (9 * SS, 9 * SS))
    return cv2.multiply(img, cv2.cvtColor(255 - (m * .3).astype(np.uint8), cv2.COLOR_GRAY2BGR), scale=1 / 255)

def writer(path):
    w = imageio_ffmpeg.write_frames(path, (W, H), fps=10, pix_fmt_in='bgr24', quality=7, macro_block_size=1, output_params=['-threads', '1'])
    w.send(None); return w

def render(IN, OUT, rob, states, boxes, Rf, Of):
    first = cv2.imread(f'{IN}/first.png')
    q = rob['joints']; verts = sim.scoop_vertices(); P = sim.P
    rng = np.random.default_rng(3)
    pea_cols = C_PEA * rng.uniform(.8, 1.15, (states.shape[1], 1)) + rng.uniform(-10, 10, (states.shape[1], 3))
    pr = P['r'] * 1.12
    meshes = [sim.container_mesh(b) for b in boxes]
    mesh_col = []
    for (tri, part), base in zip(meshes, (C_WHITE, C_RED)):
        mesh_col.append(mesh_colors(tri, base) * np.where(part == 0, .92, 1.0)[:, None])
    table_z = P['table_z']

    # ---- recorded view: the first frame as backdrop, robot at its start painted out
    cam = View(sim.RC, sim.TC, sim.F)
    sc = Scene(cam); robot(sc, q[0], Rf[0], Of[0], rob['gripper'][0]); scoop(sc, verts, Rf[0], Of[0])
    moving = cv2.resize((sc.id != 0).astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
    backdrop = cv2.inpaint(first, cv2.dilate(moving, np.ones((11, 11), np.uint8)), 5, cv2.INPAINT_TELEA)
    inner = np.zeros((H, W), np.uint8)
    for poly in (BOX_POLY, TRAY_POLY): cv2.fillPoly(inner, [np.array(poly)], 1)
    inner = cv2.resize(inner, (cam.W, cam.H), interpolation=cv2.INTER_NEAREST) > 0
    backdrop = cv2.resize(backdrop, (cam.W, cam.H), interpolation=cv2.INTER_CUBIC)
    empty = Scene(cam)
    for (tri, part), col in zip(meshes, mesh_col): empty.tris(tri[(part != 2)], col[part != 2])
    # inside of the containers: model walls and floor
    base_bg = backdrop.copy()
    hole = inner & (empty.id > 0); base_bg[hole] = empty.image(backdrop)[hole]
    base_bg[inner & (empty.id == 0)] = (120, 130, 140)
    occl_z = np.where(inner, 1e9, np.where(empty.id > 0, empty.z, 1e9)).astype(np.float32)
    # near walls hide the peas behind them
    walls = Scene(cam)
    for (tri, part) in meshes: keep = (part == 1) | (part == 2); walls.tris(tri[keep], np.zeros((int(keep.sum()), 3)))
    occl_z = np.where((walls.id > 0) & ~inner, walls.z, 1e9).astype(np.float32)

    w = writer(f'{OUT}/camera.mp4')
    for k in range(len(rob['t'])):
        s = Scene(cam); s.z[:] = occl_z
        s.spheres(states[k], pr, pea_cols)
        scoop(s, verts, Rf[k], Of[k]); robot(s, q[k], Rf[k], Of[k], rob['gripper'][k])
        V = Of[k] + verts @ Rf[k].T
        bg = shadow(base_bg, cam, np.array([V[list(f)] for f in sim.SCOOP_FACES]), table_z) if V[:, 2].min() > .05 else base_bg
        w.send(np.ascontiguousarray(cv2.resize(s.image(bg), (W, H), interpolation=cv2.INTER_AREA)))
    w.close()

    # ---- novel view: from the side of the tray and much lower, everything in 3D
    nov = look_at(np.array([.76, .56, .37]), [.31, .06, .0], 640.0)
    tex = clean_table(first)
    gnd = ground(nov, tex, table_z)
    static = Scene(nov)
    for (tri, part), col in zip(meshes, mesh_col): static.tris(tri, col)
    # cardboard box, rail at the back, robot base, scale under the tray
    b1 = boxes[1]
    for tri, base in [(cuboid([.33, .39, table_z + .03], [.085, .015, 0], [-.008, .05, 0], [0, 0, .03]), C_CARD),
                      (cuboid([.12, .07, table_z + .012], [.015, 0, 0], [0, .34, 0], [0, 0, .012]), C_ARM * .8),
                      (cuboid([0, 0, (table_z + .03) / 2], [.05, 0, 0], [0, .05, 0], [0, 0, (.03 - table_z) / 2]), C_DARK * 1.5),
                      (cuboid([b1[0], b1[1], (table_z + b1[3]) / 2], [.05, 0, 0], [0, .035, 0], [0, 0, max(b1[3] - table_z, .004) / 2]), C_DARK * 2)]:
        static.tris(tri, mesh_colors(tri, base))
    static_img = static.image(gnd)
    w = writer(f'{OUT}/novel.mp4')
    for k in range(len(rob['t'])):
        s = Scene(nov); s.z[:] = static.z
        s.spheres(states[k], pr, pea_cols)
        scoop(s, verts, Rf[k], Of[k]); robot(s, q[k], Rf[k], Of[k], rob['gripper'][k])
        V = Of[k] + verts @ Rf[k].T
        bg = shadow(static_img, nov, np.array([V[list(f)] for f in sim.SCOOP_FACES]), table_z) if V[:, 2].min() > .05 else static_img
        w.send(np.ascontiguousarray(cv2.resize(s.image(bg), (W, H), interpolation=cv2.INTER_AREA)))
    w.close()
