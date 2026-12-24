"""camera.mp4 (recorded view, over the cleaned first frame) and novel.mp4 (free viewpoint) of one finished run."""
import os, subprocess
import numpy as np, cv2, mujoco, imageio_ffmpeg
from scene import W, H, LINKS, CORNERS, Camera, cube_corners, fill_hull
from shapes import meshes, CABLE, WIRE
import physics

LIGHT = np.array([.45, .12, -.88]); LIGHT = LIGHT / np.linalg.norm(LIGHT)      # direction the light travels
NOVEL = dict(pos=(-.50, -.80, .40), look=(.0, -.24, .03), fov=44.0)
TX, TY = (-.42, .36), (-1.05, .55)                                               # table area, m


class Video:
    def __init__(self, path, w=W, h=H, fps=30):
        cmd = [imageio_ffmpeg.get_ffmpeg_exe(), '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{w}x{h}', '-r', str(fps), '-i', '-', '-threads', '1',
               '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '17', '-pix_fmt', 'yuv420p', '-r', str(fps), path]
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    def add(self, f): self.p.stdin.write(np.ascontiguousarray(f, np.uint8).tobytes())
    def close(self): self.p.stdin.close(); self.p.wait()


# ring marks printed on the table around the start area: image x, y, half width, half height, contrast
MARKS = [(179.5, 365.7, 3.7, 1.2, 46), (152.5, 367.2, 3.8, 1.3, 44), (121.0, 369.2, 3.9, 1.3, 44), (179.5, 374.4, 4.1, 1.3, 54), (146.6, 377.0, 4.2, 1.4, 58),
         (116.8, 378.4, 4.2, 1.4, 58), (173.9, 385.7, 4.5, 1.6, 66), (141.3, 388.4, 4.6, 1.6, 70), (101.8, 390.8, 4.7, 1.6, 70), (170.2, 398.1, 4.9, 1.8, 84),
         (132.0, 400.2, 5.0, 1.9, 80), (92.5, 403.5, 5.1, 1.9, 80), (162.3, 409.5, 5.3, 2.0, 94), (125.5, 410.9, 5.4, 2.1, 91), (87.7, 412.5, 5.5, 2.1, 91)]


def ring(x, y, a, b, up=8):
    """Coverage (0..1) of a small ring mark on the pixel grid."""
    m = np.zeros((14 * up, 24 * up), np.uint8); x0, y0 = int(x) - 11, int(y) - 6; c = (int((x - x0 + .5) * up), int((y - y0 + .5) * up))
    cv2.ellipse(m, c, (int(a * up), int(b * up)), 0, 0, 360, 255, -1); cv2.ellipse(m, c, (int(a * .55 * up), int(b * .45 * up)), 0, 0, 360, 0, -1)
    return (slice(y0, y0 + 14), slice(x0, x0 + 24)), cv2.GaussianBlur(cv2.resize(m, (24, 14), interpolation=cv2.INTER_AREA).astype(np.float32) / 255, (0, 0), .5)


def clean_plate(img, cam, red, black, link_pose):
    """First frame without the robot and the cubes: the gaps are filled from the wall and table around them."""
    m = np.zeros((H, W), np.uint8)
    for p, s in ((red, physics.RED), (black, physics.BLACK)):
        if p is None: continue
        c, si = np.cos(p[2]), np.sin(p[2]); R = np.array([[c, -si, 0], [si, c, 0], [0, 0, 1.]])
        m |= cv2.dilate(fill_hull(cam.project(cube_corners([p[0], p[1], s / 2], R, s))[0]), np.ones((9, 9)))
        refl = cube_corners([p[0], p[1], -s * .7], R, s); m |= fill_hull(cam.project(refl)[0]); sh = cube_corners([p[0], p[1], s / 2], R, s); sh = sh - LIGHT * (sh[:, 2] / LIGHT[2])[:, None]; m |= cv2.dilate(fill_hull(cam.project(sh)[0]), np.ones((5, 5)))
    X = np.arange(W); E = np.interp(X, [0, 100, 320, 500, 639], [322, 312, 303, 297, 293]); wall = np.arange(H)[:, None] < E[None, :]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV); near = np.zeros((H, W), bool); near[:, :260] = True
    paint = near & (((hsv[..., 1] > 95) & (hsv[..., 2] > 25)) | (hsv[..., 2] < 80)); paint = cv2.morphologyEx(paint.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)); paint[322:, 110:] = 0
    n, lab, st, _ = cv2.connectedComponentsWithStats(paint); big = np.isin(lab, [k for k in range(1, n) if st[k, 4] > 120]).astype(np.uint8)
    # cable and other thin parts: whatever differs from the smooth wall next to the arm
    smooth = cv2.GaussianBlur(img[:, 200:330].mean(1, keepdims=True).astype(np.float32), (0, 0), 9); odd = near & wall & (np.abs(img.astype(np.float32) - np.repeat(smooth, W, 1)).max(2) > 26)
    m |= cv2.dilate(big, np.ones((15, 15), np.uint8)) | cv2.dilate(odd.astype(np.uint8), np.ones((7, 7), np.uint8))
    if link_pose is not None: m |= ((shadow_mask(cam, link_pose) > .035) & ~wall & near).astype(np.uint8)
    hidden = []                                            # marks on the table that are covered now: clear them completely, draw them again at the end
    for k in MARKS:
        e = cv2.ellipse(np.zeros((H, W), np.uint8), (round(k[0]), round(k[1])), (round(k[2] + 3), round(k[3] + 3)), 0, 0, 360, 1, -1)
        if (m & e).any(): hidden.append(k); m |= e
    out = img.astype(np.float32).copy()
    # wall and table are smooth: fill each from its own side by normalised blurring at growing scales, then a little noise-free blend
    for side in (wall, ~wall):
        ok = side & (m == 0); acc = np.zeros_like(out); need = side & (m > 0); done = np.zeros((H, W), bool)
        for sg in (4, 9, 20, 45, 100):
            w = cv2.GaussianBlur(ok.astype(np.float32), (0, 0), sg); v = cv2.GaussianBlur(out * ok[..., None], (0, 0), sg); take = need & ~done & (w > .06); acc[take] = v[take] / w[take][:, None]; done |= take
        out[need & done] = acc[need & done]
    sm = cv2.GaussianBlur(out, (0, 0), 2.0); k = cv2.GaussianBlur((m > 0).astype(np.float32), (0, 0), 1.5)[..., None]; out = out * (1 - k) + sm * k
    for x, y, a, b, con in hidden: s, cov = ring(x, y, a, b); out[s] -= con * cov[..., None]
    return out, m


def scene_xml(red, black, table_px, novel):
    vis, assets = {n: '' for n in ['world', 'base', 'red', 'black'] + [l[0] for l in LINKS]}, []
    for k, (link, col, V, F) in enumerate(meshes()):
        v = ' '.join(f'{x:.6f}' for x in V.ravel()); f = ' '.join(map(str, F.ravel())); spec = .12
        assets.append(f'<mesh name="v{k}" vertex="{v}" face="{f}" smoothnormal="false" inertia="shell"/>'); vis[link] += f'<geom type="mesh" mesh="v{k}" rgba="{col[0]} {col[1]} {col[2]} 1" material="plastic"/>'
    for (a, b), (c, d) in zip(CABLE[:-1], CABLE[1:]): vis['wrist'] += f'<geom type="capsule" fromto="-.024 {a/1000} {b/1000} -.024 {c/1000} {d/1000}" size=".0014" rgba="{WIRE[0]} {WIRE[1]} {WIRE[2]} 1"/>'
    assets.append('<material name="plastic" specular=".25" shininess=".3" reflectance="0"/>')
    cam = Camera(); q = _quat(cam.R)
    s = 1.0
    world = f'<camera name="rec" pos="{cam.pos[0]} {cam.pos[1]} {cam.pos[2]}" quat="{q}" resolution="{W} {H}" sensorsize="{W * 1e-5} {H * 1e-5}" focalpixel="{cam.f} {cam.f}" principalpixel="{PSIGN[0] * (cam.cx - (W - 1) / 2)} {PSIGN[1] * (cam.cy - (H - 1) / 2)}"/>'
    p, l = np.array(NOVEL['pos']), np.array(NOVEL['look']); f = (l - p) / np.linalg.norm(l - p); r = np.cross(f, [0, 0, 1]); r /= np.linalg.norm(r); q2 = _quat(np.stack([r, np.cross(f, r), f]))
    world += f'<camera name="novel" pos="{p[0]} {p[1]} {p[2]}" quat="{q2}" fovy="{NOVEL["fov"]}"/>'
    a = -LIGHT * 1.2 + np.array([0, -.3, 0]); shadow = 'true' if novel else 'false'
    world += f'<light directional="true" castshadow="{shadow}" pos="{a[0]} {a[1]} {a[2]}" dir="{LIGHT[0]} {LIGHT[1]} {LIGHT[2]}" diffuse=".42 .42 .42" ambient="0 0 0" specular=".25 .25 .25"/>'
    world += '<light directional="true" castshadow="false" pos="-1 -1 .6" dir=".85 .35 -.35" diffuse=".3 .3 .3" specular="0 0 0"/>'
    if novel:
        cx, cy = np.mean(TX), np.mean(TY); hx, hy = np.ptp(TX) / 2, np.ptp(TY) / 2
        assets.append(f'<texture name="tab" type="2d" builtin="flat" rgb1=".5 .5 .5" width="{table_px[0]}" height="{table_px[1]}"/><material name="tab" texture="tab" texrepeat="1 1" texuniform="false" specular=".1"/>')
        world += f'<geom type="plane" pos="{cx} {cy} .0002" size="{hx} {hy} .01" material="tab"/><geom type="box" pos="{TX[1] + .012} {cy} .9" size=".01 4 1.5" rgba=".60 .63 .66 1"/><geom type="box" pos="{cx - 1.5} 1.9 .9" size="2.5 .01 1.5" rgba=".55 .58 .61 1"/><geom type="box" pos="{cx} {cy} -.03" size="{hx} {hy} .0296" rgba=".42 .38 .33 1"/><geom type="plane" pos="0 0 -.6" size="4 4 .1" rgba=".30 .30 .31 1"/>'
    vis['world'] = world
    extra = f'<visual><global offwidth="{2 * W}" offheight="{2 * H}"/><headlight ambient=".46 .46 .46" diffuse=".16 .16 .16" specular="0 0 0"/><quality shadowsize="4096" offsamples="{4 if novel else 0}"/><map znear=".02" zfar="8" shadowclip="1.1"/></visual><statistic extent="1" center="0 -.3 0"/>'
    return physics.build_xml(red, black, visual=vis, assets=''.join(assets), extra=extra)


PSIGN = (-1, -1)          # MuJoCo measures the principal point the other way round


def _quat(Rcam):
    """MuJoCo camera quaternion (x right, y up, looks along -z) from rows right, down, forward."""
    M = np.stack([Rcam[0], -Rcam[1], -Rcam[2]], 1); from scipy.spatial.transform import Rotation as Rot
    q = Rot.from_matrix(M).as_quat(); return f'{q[3]} {q[0]} {q[1]} {q[2]}'


def table_texture(plate, cam, px=1000):
    """Look straight down on the table, taken from the cleaned first frame; outside the image the mean colour."""
    nx, ny = int(np.ptp(TX) * px), int(np.ptp(TY) * px); x = TX[0] + (np.arange(nx) + .5) / px; y = TY[0] + (np.arange(ny) + .5) / px
    Xg, Yg = np.meshgrid(x, y); uv, z = cam.project(np.stack([Xg, Yg, 0 * Xg], -1)); z = np.where(z > .05, 1, 0); uv = np.where(z[..., None] > 0, uv, -100).astype(np.float32)
    E = np.interp(uv[..., 0], [0, 100, 320, 500, 639], [322, 312, 303, 297, 293])
    ok = (uv[..., 0] > 2) & (uv[..., 0] < W - 3) & (uv[..., 1] > E + 9) & (uv[..., 1] < H - 3); t = cv2.remap(plate.astype(np.float32), uv[..., 0], uv[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    mean = np.median(t[ok], 0); d = np.clip(cv2.distanceTransform(ok.astype(np.uint8), cv2.DIST_L2, 5) / 90, 0, 1); d = (d * d * (3 - 2 * d))[..., None]
    return np.clip(mean + (t - mean) * d, 0, 255)            # fades to the plain table colour at the border of the recorded view


def shadow_mask(cam, bodies, scale=2):
    """Soft shadow of robot and cubes on the table, as the recorded camera sees it (0..1)."""
    h, w = H // scale, W // scale; out = np.zeros((h, w), np.float32); hard = np.zeros((h, w), np.float32)
    for link, _, V, F in MESH:
        if link not in bodies: continue
        X = V @ bodies[link][1].T + bodies[link][0]; lift = X[:, 2].min(); S = X - LIGHT * (X[:, 2] / LIGHT[2])[:, None]
        uv, z = cam.project(S)
        if z.min() < .05: continue
        m = fill_hull(uv / scale, (h, w)).astype(np.float32); out = np.maximum(out, m * np.clip(1.15 - lift / .35, .25, 1))
    for n, s in (('red', physics.RED), ('black', physics.BLACK)):
        if n not in bodies: continue
        X = CORNERS * s @ bodies[n][1].T + bodies[n][0]; S = X - LIGHT * (X[:, 2] / LIGHT[2])[:, None]; uv, z = cam.project(S)
        if z.min() > .05: hard = np.maximum(hard, fill_hull(uv / scale, (h, w)).astype(np.float32) * np.clip(1.2 - X[:, 2].min() / .06, .3, 1))
    a = cv2.GaussianBlur(out, (0, 0), 7 / scale * 1.6) * .30; b = cv2.GaussianBlur(hard, (0, 0), 3 / scale * 1.2) * .33
    return cv2.resize(1 - (1 - a) * (1 - b), (W, H), interpolation=cv2.INTER_LINEAR)


MESH = meshes()
EDGE = None


def painter(cam, bodies, img, light=-LIGHT, up=2, extra=()):
    """Software drawing (used when there is no OpenGL): flat-shaded triangles from far to near. Returns the picture and its coverage."""
    big = cv2.resize(img, None, fx=up, fy=up, interpolation=cv2.INTER_LINEAR).astype(np.uint8); cov = np.zeros(big.shape[:2], np.uint8); todo = []
    solid = [(n, c, V, F) for n, c, V, F in MESH if n in bodies]
    for n, s_, c in (('red', physics.RED, (.52, .008, .006)), ('black', physics.BLACK, (.05, .05, .05))):
        if n in bodies: solid.append((n, c, CORNERS * s_, CUBE_F))
    for n, c, V, F in list(extra) + solid:
        p, R = bodies.get(n, (np.zeros(3), np.eye(3))); X = V @ R.T + p; uv, z = cam.project(X); T = X[F]; N = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]); N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-12
        ok = (((cam.pos - T[:, 0]) * N).sum(1) > 0) & (z[F].min(1) > .02); sh = .62 + .42 * np.clip(N @ light, 0, 1)
        for k in np.flatnonzero(ok): todo.append((z[F[k]].mean(), uv[F[k]], np.array(c)[::-1] * 255 * sh[k]))
    todo.sort(key=lambda a: -a[0])
    for _, q, c in todo:
        q = np.round(((q + .5) * up - .5) * 16).astype(np.int32); cv2.fillConvexPoly(big, q, tuple(map(float, c)), cv2.LINE_8, 4); cv2.fillConvexPoly(cov, q, 255, cv2.LINE_8, 4)
    return cv2.resize(big, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_AREA).astype(np.float32), cv2.resize(cov, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_AREA).astype(np.float32) / 255


class Pinhole:
    """The novel viewpoint for the software drawing."""
    def __init__(self):
        p, l = np.array(NOVEL['pos']), np.array(NOVEL['look']); f = (l - p) / np.linalg.norm(l - p); r = np.cross(f, [0, 0, 1]); r /= np.linalg.norm(r)
        self.R, self.pos, self.f = np.stack([r, np.cross(f, r), f]), p, H / 2 / np.tan(np.radians(NOVEL['fov'] / 2))

    def project(self, X):
        c = (np.asarray(X, float) - self.pos) @ self.R.T; z = c[..., 2]; return np.stack([(W - 1) / 2 + self.f * c[..., 0] / z, (H - 1) / 2 + self.f * c[..., 1] / z], -1), z


CUBE_F = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])


def render_all(img, red, black, run, sub, out_dir, log=print):
    """run: poses at the frame times, sub: poses at several times inside each exposure (for motion blur)."""
    cam = Camera(); names = run['names']; bodies = lambda r, i: {n: (r['pos'][i, k], r['mat'][i, k]) for k, n in enumerate(names)}
    plate, _ = clean_plate(img, cam, red, black, {n: v for n, v in bodies(run, 0).items() if n not in ('red', 'black')}); tex = table_texture(plate, cam); th, tw = tex.shape[:2]
    X = np.arange(W); E = np.interp(X, [0, 100, 320, 500, 639], [322, 312, 303, 297, 293]); on_table = np.clip((np.arange(H)[:, None] - E[None, :]) / 6, 0, 1).astype(np.float32)
    T = len(run['qpos']); S = sub['qpos'].shape[0] // T
    try:
        m1 = mujoco.MjModel.from_xml_string(scene_xml(red, black, (tw, th), False)); d1 = mujoco.MjData(m1); r1 = mujoco.Renderer(m1, 2 * H, 2 * W)
        m2 = mujoco.MjModel.from_xml_string(scene_xml(red, black, (tw, th), True)); a = m2.tex_adr[m2.texture('tab').id]; d2 = mujoco.MjData(m2)
        m2.tex_data[a:a + tw * th * 3] = np.clip(tex * 1.15, 0, 255).astype(np.uint8)[TEXFLIP[0]][:, TEXFLIP[1]][..., ::-1].ravel(); r2 = mujoco.Renderer(m2, H, W); gl = True
    except Exception as e: log('no OpenGL, drawing in software:', repr(e)[:120]); gl = False
    if os.environ.get('SIM_SOFTWARE'): gl = False

    def view(q, k):
        """Colour (black where empty) and coverage of robot and cubes in the recorded view."""
        if not gl: c, a = painter(cam, bodies(sub, k), np.zeros((H, W, 3), np.uint8)); return c, a
        d1.qpos[:] = q; mujoco.mj_kinematics(m1, d1); mujoco.mj_camlight(m1, d1); r1.update_scene(d1, 'rec'); rgb = r1.render()[..., ::-1]; a = (rgb.max(2) > 0).astype(np.float32)
        return cv2.resize(rgb.astype(np.float32), (W, H), interpolation=cv2.INTER_AREA), cv2.resize(a, (W, H), interpolation=cv2.INTER_AREA)
    vid = Video(os.path.join(out_dir, 'camera.mp4')); last = None
    for i in range(T):
        qs = sub['qpos'][i * S:(i + 1) * S]; ks = list(range(i * S, (i + 1) * S))
        if np.abs(qs - qs[0]).max() < 1.5e-3: qs, ks = qs[S // 2:S // 2 + 1], ks[S // 2:S // 2 + 1]
        if last is not None and len(qs) == 1 and np.abs(last[0] - qs[0]).max() < 1e-4: vid.add(last[1]); continue
        acc = np.zeros((H, W, 3), np.float32); mid = None
        sh = shadow_mask(cam, bodies(sub, ks[len(ks) // 2])) * on_table; bg = plate * (1 - sh[..., None])
        for q, k in zip(qs, ks): c, a = view(q, k); acc += bg * (1 - a[..., None]) + c
        f = np.clip(acc / len(qs), 0, 255).astype(np.uint8); vid.add(f); last = (qs[0].copy(), f) if len(qs) == 1 else None
    vid.close(); log('camera.mp4 done', flush=True)
    vid = Video(os.path.join(out_dir, 'novel.mp4')); last = None
    if not gl:
        pc = Pinhole(); gy, gx = np.mgrid[0:H, 0:W].astype(np.float32); d = np.stack([(gx - (W - 1) / 2) / pc.f, (gy - (H - 1) / 2) / pc.f, np.ones_like(gx)], -1) @ pc.R; s0 = np.where(d[..., 2] < -1e-3, -pc.pos[2] / np.minimum(d[..., 2], -1e-3), 0); P = pc.pos + d * s0[..., None]
        on = (s0 > 0) & (P[..., 0] > TX[0]) & (P[..., 0] < TX[1]) & (P[..., 1] > TY[0]) & (P[..., 1] < TY[1]); mx, my = ((P[..., 0] - TX[0]) * tw / np.ptp(TX)).astype(np.float32), ((P[..., 1] - TY[0]) * th / np.ptp(TY)).astype(np.float32)
        base = np.where(on[..., None], cv2.remap(tex.astype(np.float32), mx, my, cv2.INTER_LINEAR), np.array([150., 147, 140])).astype(np.float32)
    for i in range(T):
        q = run['qpos'][i]
        if last is None or np.abs(last[0] - q).max() > 1e-4:
            if gl: d2.qpos[:] = q; mujoco.mj_kinematics(m2, d2); mujoco.mj_camlight(m2, d2); r2.update_scene(d2, 'novel'); f = r2.render()[..., ::-1].copy()
            else: B = bodies(run, i); f = np.clip(painter(pc, B, np.clip(base * (1 - shadow_mask(pc, B)[..., None] * on[..., None]), 0, 255).astype(np.uint8))[0], 0, 255).astype(np.uint8)
            last = (q.copy(), f)
        vid.add(last[1])
    vid.close()


TEXFLIP = (slice(None, None, -1), slice(None))   # texture row 0 is at the +y end of the plane
