"""camera.mp4 (recorded view: cloth from the first frame + rendered robot, racket, ball) and novel.mp4 (3D view)."""
import os, subprocess
import numpy as np, cv2, mujoco, imageio_ffmpeg
from scipy.spatial.transform import Rotation as Ro
import scene as S, physics

# arm kinematics fitted to joints -> wrist pose (position error 1-2 mm): joint axes and link offsets
ARM = {
 'left': ([[0.706,0.708,0.003],[-0.022,-0.058,0.998],[-0.04,-0.07,0.997],[0.685,-0.728,-0.029],[0.721,0.693,0.014],[0.697,-0.717,-0.007]],
          [[0.045,0.105,1.297],[0.08,0.077,0.003],[-0.107,0.254,0.009],[0.104,-0.097,-0.007],[0.099,-0.102,-0.001],[0.084,-0.086,-0.002],[0.088,-0.082,-0.005]]),
 'right': ([[0.702,-0.712,0],[-0.016,-0.042,-0.999],[-0.017,-0.044,-0.999],[0.707,0.707,-0.02],[0.709,-0.705,-0.003],[0.701,0.712,-0.031]],
          [[0.063,-0.103,1.309],[0.085,-0.081,0.002],[-0.104,-0.241,0.011],[0.101,0.102,-0.007],[0.101,0.101,-0.006],[0.084,0.084,0.004],[0.088,0.079,-0.004]])}

def arm_points(side, joints):
    w, t = (np.array(a, float) for a in ARM[side])
    R = Ro.identity(); P = [t[0]]
    for k in range(6):
        P.append(P[-1] + R.apply(t[k + 1]))
        R = R * Ro.from_rotvec(w[k] / np.linalg.norm(w[k]) * joints[k])
    return np.array(P)

# ---------------- the table cloth from the first frame ----------------
X0, X1, Y0, Y1, PX = 0.40, 1.03, -0.20, 0.41, 0.0012      # top-down window (m), size of a texel

def top_grid():
    x = np.arange(X1, X0, -PX); y = np.arange(Y1, Y0, -PX)      # rows: far to near, columns: left to right
    yy, xx = np.meshgrid(y, x)
    return np.stack([xx, yy, np.full_like(xx, S.TABLE_Z)], -1)

def plaid(tex, valid):
    """the cloth is a plaid: colour = f(column) + g(row), fitted on the free texels"""
    f = np.zeros((1, tex.shape[1], 3)); g = np.zeros((tex.shape[0], 1, 3))
    w = valid[..., None].astype(float)
    for _ in range(6):
        g = ((tex - f) * w).sum(1, keepdims=True) / np.maximum(w.sum(1, keepdims=True), 1)
        f = ((tex - g) * w).sum(0, keepdims=True) / np.maximum(w.sum(0, keepdims=True), 1)
    for a, ax in ((g, 0), (f, 1)):      # rows / columns without data repeat the nearest one that has some
        n = valid.sum(1 - ax)
        good = np.nonzero(n > 40)[0]
        if len(good):
            near = good[np.abs(np.arange(len(n))[:, None] - good[None]).argmin(1)]
            a[:] = np.take(a, near, ax)
    return f + g

def background(img, rack, ball, rob):
    """first frame without racket, ball and hands; the top-down texture of the cloth; the toys"""
    G = top_grid()
    uv = S.project(G).astype(np.float32)
    tex = cv2.remap(img, uv[..., 0], uv[..., 1], cv2.INTER_LINEAR).astype(float)
    seen = (uv[..., 0] > 1) & (uv[..., 0] < 638) & (uv[..., 1] > 1) & (uv[..., 1] < 478)
    mov = np.zeros((480, 640), np.uint8)        # things that will move
    c, s = np.cos(rack[2]), np.sin(rack[2])
    Rz = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
    th = np.linspace(0, 2 * np.pi, 90)
    for z in (0.0, 0.022):
        o = np.array([rack[0], rack[1], S.TABLE_Z + z])
        cv2.fillPoly(mov, [S.project(np.c_[0.143 * np.cos(th), 0.143 * np.sin(th), 0 * th] @ Rz + o).astype(np.int32)], 255)
        h = np.array([[0.09, 0.075, 0], [0.2, 0.045, 0], [0.38, 0.045, 0], [0.38, -0.045, 0], [0.2, -0.045, 0], [0.09, -0.075, 0]])
        cv2.fillPoly(mov, [S.project(h @ Rz + o).astype(np.int32)], 255)
    u, v = S.project(ball)
    cv2.circle(mov, (int(u), int(v) + 8), 46, 255, -1)
    for side in ('left', 'right'):              # hands that are already in the picture
        Rh = Ro.from_euler('xyz', rob['hand_rot_' + side][0]); h = rob['hand_' + side][0]
        for a, b, r in S.hand_segments(rob['fingers_' + side][0], side == 'left', physics.DEFAULT) + [(np.array([0, 0, -0.1]), np.array([0, 0, 0.06]), 0.04)]:
            P = h + Rh.apply(np.linspace(a, b, 6))
            z = (P - S.CAM_C) @ S.CAM_R[2]
            for p, zz in zip(S.project(P), z):
                if zz > 0.1 and np.all(np.abs(p) < 2000):
                    cv2.circle(mov, (int(p[0]), int(p[1])), int(S.CAM_F * r / zz) + 10, 255, -1)
    movt = cv2.remap(mov, uv[..., 0], uv[..., 1], cv2.INTER_NEAREST) > 0
    cloth = seen & ~movt & (G[..., 1] < 0.36) & (G[..., 1] > -0.16) & (G[..., 0] < 0.93)
    model = plaid(tex, cloth)
    diff = np.linalg.norm(cv2.GaussianBlur(tex - model, (0, 0), 1.5), axis=2)
    good = cloth & (diff < 30)
    model = plaid(tex, good)
    w = good.astype(float)                     # slowly varying light left over by the plaid
    light = cv2.GaussianBlur((tex - model) * w[..., None], (0, 0), 30) / (cv2.GaussianBlur(w, (0, 0), 30)[..., None] + 1e-3)
    model = np.clip(model + light, 0, 255)
    empty = model.astype(np.uint8)              # clean cloth for the 3D view
    d = S.on_plane(np.stack(np.meshgrid(np.arange(640), np.arange(480)), -1), S.TABLE_Z)
    tx = ((Y1 - d[..., 1]) / PX).astype(np.float32); ty = ((X1 - d[..., 0]) / PX).astype(np.float32)
    inv = cv2.remap(model.astype(np.float32), tx, ty, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    area_ = np.zeros((480, 640), np.uint8)      # where the cloth is in the picture
    cv2.fillPoly(area_, [np.array([[98, 36], [545, 26], [640, 232], [640, 480], [8, 480], [15, 430]])], 1)
    other = cv2.inpaint(img, ((mov > 0) & (area_ == 0)).astype(np.uint8), 5, cv2.INPAINT_TELEA)
    fill = np.where(area_[..., None] > 0, inv, other)
    soft = cv2.GaussianBlur(cv2.dilate(mov, np.ones((5, 5), np.uint8)).astype(float) / 255, (0, 0), 2)[..., None]
    bg = (img * (1 - soft) + fill * soft).astype(np.uint8)
    # toys: what differs from the clean cloth
    odd = (np.linalg.norm(cv2.GaussianBlur(img - inv, (0, 0), 1.5), axis=2) > 55) & (area_ > 0) & (mov == 0)
    tm = cv2.morphologyEx(odd.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    tm = cv2.morphologyEx(tm, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    shapes = []
    for c_ in cv2.findContours(tm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        area = cv2.contourArea(c_)
        if not 250 < area < 6500:
            continue
        one = np.zeros((480, 640), np.uint8); cv2.drawContours(one, [c_], -1, 1, -1)
        col = np.median(img[one > 0], 0)[::-1] / 255
        height = 0.065 if area > 2300 else 0.03
        hull = cv2.approxPolyDP(cv2.convexHull(c_), 2, True)[:, 0]
        if len(hull) >= 3:
            shapes.append((S.on_plane(hull.astype(float), S.TABLE_Z + 0.6 * height), height, col))
    return bg, empty, shapes

# ---------------- the 3D scene ----------------
def build(m, texture, toys, rack):
    """the physics model plus purely visual geometry (no contacts, no joints: qpos is unchanged)"""
    path = os.path.join(texture[0], '_model.xml')
    mujoco.mj_saveLastXML(path, m)
    xml = open(path).read(); os.remove(path)
    import xml.etree.ElementTree as ET
    root = ET.fromstring(xml)
    f = lambda a: ' '.join(f'{float(v):.5g}' for v in np.ravel(a))
    asset = root.find('asset'); world = root.find('worldbody')
    E = lambda p, tag, **kw: ET.SubElement(p, tag, {k.rstrip('_'): str(v) for k, v in kw.items()})
    E(asset, 'texture', name='cloth', type='2d', file='cloth.png')
    E(asset, 'material', name='cloth', texture='cloth', specular='0', shininess='0', emission='0.35')
    z = S.TABLE_Z + 0.0006
    E(asset, 'mesh', name='top', vertex=f([[X1, Y1, z], [X1, Y0, z], [X0, Y0, z], [X0, Y1, z], [X0, Y0, z - 0.01]]),
      texcoord=f([[0, 0], [1, 0], [1, 1], [0, 1], [1, 1]]), face='0 2 1 0 3 2', inertia='shell')
    vis = dict(contype='0', conaffinity='0', mass='0')
    E(world, 'geom', type='mesh', mesh='top', material='cloth', group='2', name='cloth', **vis)
    for i, (P, h, col) in enumerate(toys):
        V = np.vstack([np.c_[P[:, :2], np.full(len(P), S.TABLE_Z)], np.c_[P[:, :2], np.full(len(P), S.TABLE_Z + h)]])
        E(asset, 'mesh', name=f'toy{i}', vertex=f(V))
        E(world, 'geom', type='mesh', mesh=f'toy{i}', name=f'toy{i}', rgba=f(np.r_[col, 1]), group='2', **vis)
    E(world, 'geom', type='box', name='floor', pos='0.4 0 -0.02', size='2 2 0.02', rgba='0.32 0.27 0.24 1', group='2', **vis)
    for sx in (0.34, 0.9):
        for sy in (-0.4, 0.4):
            E(world, 'geom', type='box', name=f'leg{sx}{sy}', pos=f([sx, sy, (S.TABLE_Z - 0.04) / 2]), size=f([0.02, 0.02, (S.TABLE_Z - 0.04) / 2]), rgba='0.25 0.2 0.18 1', group='2', **vis)
    # robot body
    for name, kw in (('torso', dict(type='box', pos='-0.04 0 1.12', size='0.08 0.13 0.2')),
                     ('column', dict(type='box', pos='-0.08 0 0.55', size='0.06 0.08 0.45')),
                     ('base', dict(type='cylinder', pos='-0.08 0 0.08', size='0.24 0.08')),
                     ('neck', dict(type='cylinder', pos='-0.02 0 1.36', size='0.035 0.05')),
                     ('head', dict(type='box', pos='0.0 0 1.45', size='0.05 0.08 0.045'))):
        E(world, 'geom', name=name, rgba='0.8 0.81 0.84 1', group='2', **vis, **kw)
    # arms: capsules on mocap bodies
    for side in 'lr':
        for k in range(7):
            b = E(world, 'body', name=f'arm{side}{k}', mocap='true')
            L, r = arm_len[side][k]
            E(b, 'geom', type='capsule', name=f'arm{side}{k}', size=f([r, max(L / 2, 0.001)]), rgba='0.84 0.85 0.88 1' if k % 2 else '0.3 0.31 0.34 1', group='2', **vis)
    # the net of the racket and the holes of its rim, drawn on the racket
    rb = [b for b in world.iter('body') if b.get('name') == 'racket'][0]
    nz = physics.DEFAULT['net_z']
    for i, o in enumerate(np.arange(-0.105, 0.106, 0.0105)):
        half = np.sqrt(0.113 ** 2 - o * o)
        for j, (p, s) in enumerate((([o, 0, nz], [0.0009, half, 0.0009]), ([0, o, nz], [half, 0.0009, 0.0009]))):
            E(rb, 'geom', type='box', name=f'net{i}_{j}', pos=f(p), size=f(s), rgba='0.93 0.95 0.98 1', group='2', **vis)
    for g in root.iter('geom'):
        if g.get('name') == 'net':
            g.set('rgba', '0.9 0.93 0.97 0.18'); g.attrib.pop('material', None)
    for g in root.iter('geom'):
        if g.get('name') == 'table':
            g.set('rgba', '0.5 0.53 0.58 1')
    for a_ in root.iter('material'):
        if a_.get('name') == 'ball':
            a_.set('emission', '0.05')
    head = root.find('visual').find('headlight')
    head.set('ambient', '0.45 0.43 0.43'); head.set('diffuse', '0.45 0.45 0.45')
    for l in root.iter('light'):
        l.set('castshadow', 'true')
    data = cv2.imencode('.png', texture[1])[1].tobytes()
    return mujoco.MjModel.from_xml_string(ET.tostring(root).decode(), {'cloth.png': data})

arm_len = {}

def look_at(pos, target):
    f = np.asarray(target, float) - pos; f /= np.linalg.norm(f)
    r = np.cross(f, [0, 0, 1]); r /= np.linalg.norm(r)
    return r, np.cross(r, f), f

class GL:
    def __init__(self, m):
        self.r = mujoco.Renderer(m, 480, 640)
        self.opt = mujoco.MjvOption()
        self.opt.geomgroup[:] = 1

    def frame(self, m, d, cam, seg=False):
        pos, right, up, fwd, focal = cam
        self.r.update_scene(d, scene_option=self.opt)
        near = 0.04
        for c in self.r.scene.camera:
            c.pos[:] = pos; c.forward[:] = fwd; c.up[:] = up
            c.frustum_near = near; c.frustum_far = 20
            c.frustum_top = near * 240 / focal; c.frustum_bottom = -near * 240 / focal
            c.frustum_center = 0; c.frustum_width = near * 320 / focal
        rgb = self.r.render().copy()
        ids = None
        if seg:
            self.r.enable_segmentation_rendering()
            s = self.r.render()
            ids = np.where(s[..., 1] == mujoco.mjtObj.mjOBJ_GEOM, s[..., 0], -1)
            self.r.disable_segmentation_rendering()
        return rgb[..., ::-1], ids

class Painter:
    """fallback without OpenGL: every geom as convex faces, painted from far to near"""
    def __init__(self, m):
        self.faces = []
        from scipy.spatial import ConvexHull
        sph = np.array([[np.cos(a) * np.sin(b), np.sin(a) * np.sin(b), np.cos(b)] for a in np.linspace(0, 6.3, 10) for b in np.linspace(0, np.pi, 6)])
        for g in range(m.ngeom):
            t, s = m.geom_type[g], m.geom_size[g]
            if t == mujoco.mjtGeom.mjGEOM_BOX:
                V = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * s
            elif t == mujoco.mjtGeom.mjGEOM_SPHERE:
                V = sph * s[0]
            elif t == mujoco.mjtGeom.mjGEOM_CAPSULE:
                V = np.vstack([sph * s[0] + [0, 0, s[1]], sph * s[0] - [0, 0, s[1]]])
            elif t == mujoco.mjtGeom.mjGEOM_CYLINDER:
                a = np.linspace(0, 6.3, 24)
                V = np.array([[s[0] * np.cos(x), s[0] * np.sin(x), z] for x in a for z in (-s[1], s[1])])
            else:
                k = m.geom_dataid[g]; a, n = m.mesh_vertadr[k], m.mesh_vertnum[k]
                V = m.mesh_vert[a:a + n]
            if mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) in ('cloth', 'net'):
                continue
            mat = m.geom_matid[g]
            col = (m.mat_rgba[mat] if mat >= 0 else m.geom_rgba[g])[:3]
            try:
                H = ConvexHull(V)
            except Exception:
                continue
            self.faces.append((g, V[H.simplices], H.equations[:, :3], col))

    def frame(self, m, d, cam, seg=False):
        pos, right, up, fwd, focal = cam
        R = np.stack([right, -up, fwd])
        polys, depth, cols, gid = [], [], [], []
        for g, T, N, col in self.faces:
            Rg = d.geom_xmat[g].reshape(3, 3)
            W = T @ Rg.T + d.geom_xpos[g]
            n = N @ Rg.T
            keep = ((pos - W[:, 0]) * n).sum(1) > 0
            q = (W[keep] - pos) @ R.T
            ok = (q[..., 2] > 0.06).all(1)
            q = q[ok]
            uv = focal * q[..., :2] / q[..., 2:] + [320, 240]
            polys.extend(np.clip(uv, -2000, 3000).astype(np.int32)); depth.extend(q[..., 2].mean(1))
            shade = 0.45 + 0.55 * np.clip(n[keep][ok] @ np.array([0.1, -0.2, 0.97]), 0, 1)
            cols.extend(np.outer(shade, col[::-1]) * 255); gid.extend([g] * len(q))
        im = np.zeros((480, 640, 3), np.uint8); ids = np.full((480, 640), -1, np.int32)
        for i in np.argsort(depth)[::-1]:
            cv2.fillConvexPoly(im, polys[i], tuple(float(c) for c in cols[i]))
            cv2.fillConvexPoly(ids, polys[i], int(gid[i]))
        return im, ids

class Video:
    def __init__(self, path):
        self.p = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24',
                                   '-s', '640x480', '-r', '10', '-i', '-', '-c:v', 'libx264', '-threads', '1', '-crf', '20',
                                   '-pix_fmt', 'yuv420p', path], stdin=subprocess.PIPE)

    def add(self, im):
        self.p.stdin.write(np.ascontiguousarray(im).tobytes())

    def close(self):
        self.p.stdin.close()
        if self.p.wait():
            raise RuntimeError('ffmpeg failed')

def render(dst, img, mask, rob, m, qpos, masks):
    rack = S.fit_racket(img)
    bg, cloth, toys = background(img, rack, S.fit_ball(mask), rob)
    arms = {s[0]: [arm_points(s, rob['joints_' + s][i]) for i in range(len(qpos))] for s in ('left', 'right')}
    for s, side in (('l', 'left'), ('r', 'right')):
        # the last link ends at the recorded wrist
        for i, P in enumerate(arms[s]):
            back = rob['hand_' + side][i] - 0.09 * Ro.from_euler('xyz', rob['hand_rot_' + side][i]).apply([0, 0, 1])
            arms[s][i] = np.vstack([P, back])
        L = np.linalg.norm(np.diff(arms[s][0], axis=0), axis=1)
        arm_len[s] = [(L[k], (0.05, 0.047, 0.042, 0.038, 0.033, 0.031, 0.03)[k]) for k in range(7)]
    mr = build(m, (dst, cloth), toys, rack)
    d = mujoco.MjData(mr)
    try:
        ren = GL(mr)
    except Exception as e:
        print('OpenGL not available, using the software painter:', e)
        ren = Painter(mr)
    name = lambda g: mujoco.mj_id2name(mr, mujoco.mjtObj.mjOBJ_GEOM, g) or ''
    static = np.array([g for g in range(mr.ngeom) if name(g) in ('table', 'cloth', 'floor', 'net') or name(g).startswith(('toy', 'leg'))])
    cam0 = (S.CAM_C, S.CAM_R[0], -S.CAM_R[1], S.CAM_R[2], S.CAM_F)
    pos = np.array([1.55, -0.72, 1.72])
    r, u, f = look_at(pos, [0.55, 0.05, 1.04])
    cam1 = (pos, r, u, f, 620.)
    va = Video(os.path.join(dst, 'camera.mp4')); vb = Video(os.path.join(dst, 'novel.mp4'))
    mids = {(s, k): mr.body(f'arm{s}{k}').mocapid[0] for s in 'lr' for k in range(7)}
    th = np.linspace(0, 2 * np.pi, 40)
    for i, q in enumerate(qpos):
        d.qpos[:] = q
        for (s, k), j in mids.items():
            a, b = arms[s][i][k], arms[s][i][k + 1]
            z = (b - a) / max(np.linalg.norm(b - a), 1e-9)
            quat = np.array([1 + z[2], -z[1], z[0], 0.]) if z[2] > -0.999999 else np.array([0, 1., 0, 0])
            d.mocap_pos[j] = (a + b) / 2
            d.mocap_quat[j] = quat / np.linalg.norm(quat)
        mujoco.mj_forward(mr, d)
        im, ids = ren.frame(mr, d, cam0, seg=True)
        # soft shadows of racket and ball on the cloth
        sh = np.zeros((480, 640), np.float32)
        Rk = Ro.from_quat(q[[4, 5, 6, 3]])
        ring = q[:3] + Rk.apply(np.c_[0.119 * np.cos(th), 0.119 * np.sin(th), 0 * th])
        ball = q[7:10]
        for P, thick in ((ring, 9), (ball + np.c_[0.026 * np.cos(th), 0.026 * np.sin(th), 0 * th], -1)):
            P = P.copy(); P[:, 2] = S.TABLE_Z
            uv = np.clip(S.project(P), -2000, 3000).astype(np.int32)
            if thick < 0:
                cv2.fillPoly(sh, [uv], 0.35)
            else:
                cv2.polylines(sh, [uv], True, 0.16, thick)
        sh = cv2.GaussianBlur(sh, (0, 0), 9)[..., None]
        out = (bg * (1 - sh)).astype(np.uint8)
        fg = (ids >= 0) & ~np.isin(ids, static)
        out[fg] = im[fg]
        # the see-through net
        nm = np.isin(ids, [g for g in static if name(g) == 'net'])
        out[nm] = (0.82 * out[nm] + 0.18 * np.array([245, 238, 232])).astype(np.uint8)
        lines = out.copy()                  # net strings (too thin for the renderer), behind robot and ball
        for o_ in np.arange(-0.105, 0.106, 0.0105):
            half = np.sqrt(0.113 ** 2 - o_ * o_)
            for a_, b_ in (([o_, -half], [o_, half]), ([-half, o_], [half, o_])):
                P = q[:3] + Rk.apply(np.c_[np.array([a_, b_]), [physics.DEFAULT['net_z']] * 2])
                if np.all((P - S.CAM_C) @ S.CAM_R[2] > 0.08):
                    uv = np.clip(S.project(P) * 4, -8000, 8000).astype(np.int32)
                    cv2.line(lines, tuple(int(v) for v in uv[0]), tuple(int(v) for v in uv[1]), (240, 236, 232), 1, cv2.LINE_AA, 2)
        front = fg & ~np.isin(ids, [g for g in range(mr.ngeom) if name(g).startswith('net')])
        out[~front] = (0.4 * out[~front] + 0.6 * lines[~front]).astype(np.uint8)
        va.add(out)
        vb.add(ren.frame(mr, d, cam1)[0])
    va.close(); vb.close()
