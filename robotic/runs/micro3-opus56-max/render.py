"""Videos of the simulated run.  The bodies are the ones of the physics model at the simulated states; the look of the static
scene comes from the first frame (projected onto the calibrated geometry), everything that the first frame does not show
(oven inside, door edges, hooks, robot) is modelled."""
import os, re
import numpy as np, cv2, mujoco
import imageio_ffmpeg
import model as M, physics, silhouette

W, H = 640, 480
RW, RH = 736, 552                        # rendered with a margin: the lens distortion is applied afterwards
WT, DP = 0.430, 0.290                    # housing width and depth
ZTOPB = 0.0255                           # rise of the housing top towards the back
YWALL = 0.975                            # curtain
ZT = -0.020                              # table below the door bottom
CAV = dict(x0=.030, x1=.302, z0=.033, z1=.200, y1=.270)


def rgb(*c):
    return ' '.join(f'{v/255:.4f}' for v in c) + ' 1'


# ---------------------------------------------------------------- plates
def robot_mask0(mj, q0, pose, grow):
    d = mujoco.MjData(mj)
    d.qpos[:] = q0
    mujoco.mj_kinematics(mj, d)
    S = silhouette.Silhouettes(mj, pose)
    m = np.zeros((H, W), np.uint8)
    for i in S.robot:
        v = S.verts[i] @ d.geom_xmat[i].reshape(3, 3).T + d.geom_xpos[i]
        v = v[(v - M.CAM_POS) @ M.CAM_R[2] > 0.03]
        if len(v) > 2:
            silhouette.fill(m, M.project(v), 1)
    for s in M.SIDES:                                         # connectors and cables, not part of the physics model
        i = mj.body(f'{s}_hand').id
        for p, q, r, _ in PLUGS[s]:
            v = rounded([p, q], r) @ d.xmat[i].reshape(3, 3).T + d.xpos[i]
            if ((v - M.CAM_POS) @ M.CAM_R[2] > .05).all():
                silhouette.fill(m, M.project(v), 1)
    return cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1, 2 * grow + 1)))


def smooth_fill(img, hole, valid, deg=3):
    """fill `hole` with a smooth surface through the valid pixels of the same material, blended at the rim"""
    yy, xx = np.mgrid[0:H, 0:W]
    x, y = xx / W * 2 - 1, yy / H * 2 - 1
    B = np.stack([x ** i * y ** j for i in range(deg + 1) for j in range(deg + 1 - i)], -1)
    k = (valid & ~hole)
    out = img.astype(np.float32).copy()
    ys, xs = np.nonzero(k)
    s = slice(None, None, max(1, len(ys) // 6000))
    c = np.linalg.lstsq(B[ys[s], xs[s]], out[ys[s], xs[s]], rcond=None)[0]
    f = np.clip((B @ c).astype(np.float32), *np.percentile(out[ys[s], xs[s]], (4, 96), axis=0).astype(np.float32))
    # carry the local difference at the rim smoothly into the hole
    w = k.astype(np.float32)
    diff = (out - f) * w[..., None]
    r, ww = np.zeros_like(out), np.zeros((H, W), np.float32)
    for sg in (6, 18, 50):
        a = cv2.GaussianBlur(w, (0, 0), sg)
        b = cv2.GaussianBlur(diff, (0, 0), sg)
        g = np.clip(1 - ww, 0, 1) * np.clip(a * 4, 0, 1)
        r += b / np.maximum(a, 1e-4)[..., None] * g[..., None]
        ww += g
    rng = np.random.default_rng(0)
    grain = cv2.GaussianBlur(rng.normal(0, 1, (H, W)).astype(np.float32), (0, 0), 1.0) * 1.6
    fill = f + r + grain[..., None]
    a = cv2.GaussianBlur(hole.astype(np.float32), (0, 0), 2.0)[..., None]
    a = np.where(hole[..., None], np.maximum(a, .999), a * 0)
    return np.clip(out * (1 - a) + fill * a, 0, 255)


def plates(img, mj, q0, pose):
    """first frame without the robot; and the empty table + curtain"""
    rob = robot_mask0(mj, q0, pose, 13) > 0
    box = np.zeros((H, W), np.uint8)
    silhouette.fill(box, M.project(housing_corners(pose)), 1)
    mw = cv2.dilate(box, np.ones((3, 3), np.uint8)) > 0
    mwg = cv2.dilate(box, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))) > 0
    yy = np.arange(H)[:, None] * np.ones((1, W))
    edge = M.project(np.array([[0.0, YWALL, M.ZB + ZT]]))[0, 1]
    table, wall = yy > edge + 2, yy <= edge + 2
    clean = smooth_fill(img, rob & table & ~mw, table & ~mwg)
    front = (robot_mask0(mj, q0, pose, 4) > 0) & (box > 0)    # a hand in front of the housing: close the hole with its surroundings
    if front.any():
        clean = np.where(front[..., None], cv2.inpaint(clean.astype(np.uint8), front.astype(np.uint8), 5, cv2.INPAINT_TELEA), clean).astype(np.float32)
    mwn = cv2.dilate(box, np.ones((7, 7), np.uint8)) > 0
    bg = smooth_fill(clean, mwn & table, table & ~mwn)
    bg = smooth_fill(bg, mwn & wall, wall & ~mwn, 2)
    halo = cv2.dilate(box, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (71, 71))) > 0
    return clean, bg, smooth_fill(bg, halo & wall, wall & ~halo, 2)       # last: without the bloom of the lamp around the housing


def housing_corners(pose):
    P = [(x, y, z) for x in (0, WT) for y, z in ((0, 0), (0, M.DH), (DP, 0), (DP, M.DH + ZTOPB))]
    return local(pose, np.array(P))


def local(pose, L):
    c, s = np.cos(pose[2]), np.sin(pose[2])
    L = np.asarray(L, float)
    return np.stack([pose[0] + c * L[..., 0] - s * L[..., 1], pose[1] + s * L[..., 0] + c * L[..., 1], M.ZB + L[..., 2]], -1)


# ---------------------------------------------------------------- meshes with projected texture
def quad(name, fn, nu, nv, uvfn, flip=False):
    """fn(a, b) -> 3-D point in the body frame, a, b in 0..1; uvfn(points) -> pixel of the texture (640x480 plate)"""
    a, b = np.meshgrid(np.linspace(0, 1, nu + 1), np.linspace(0, 1, nv + 1))
    p = fn(a.ravel()[:, None], b.ravel()[:, None])
    uv = uvfn(p)
    i = np.arange((nu + 1) * (nv + 1)).reshape(nv + 1, nu + 1)
    f = np.concatenate([np.stack([i[:-1, :-1], i[:-1, 1:], i[1:, 1:]], -1).reshape(-1, 3), np.stack([i[:-1, :-1], i[1:, 1:], i[1:, :-1]], -1).reshape(-1, 3)])
    if flip:
        f = f[:, ::-1]
    t = np.c_[(uv[:, 0] + .5) / W, (uv[:, 1] + .5) / H]
    F = physics.fmt
    return f'<mesh name="{name}" inertia="shell" vertex="{F(p)}" texcoord="{F(t)}" face="{" ".join(map(str, f.ravel()))}"/>'


def bil(p00, p10, p11, p01):
    p00, p10, p11, p01 = (np.asarray(p, float) for p in (p00, p10, p11, p01))
    return lambda a, b: (1 - a) * (1 - b) * p00 + a * (1 - b) * p10 + a * b * p11 + (1 - a) * b * p01


def tex(name, img, assets):
    assets[name + '.png'] = cv2.imencode('.png', np.clip(img, 0, 255).astype(np.uint8))[1].tobytes()
    return f'<texture name="{name}" type="2d" file="{name}.png"/>'


def geom(mesh, mat, extra=''):
    return f'<geom name="v_{mesh}" type="mesh" mesh="{mesh}" material="{mat}" contype="0" conaffinity="0" mass="0" group="2" {extra}/>'


def box(name, lo, hi, mat, extra=''):
    lo, hi = np.minimum(lo, hi), np.maximum(lo, hi)
    return f'<geom name="v_{name}" type="box" pos="{physics.fmt((np.add(lo, hi)) / 2)}" size="{physics.fmt(np.maximum((hi - lo) / 2, 2e-4))}" material="{mat}" contype="0" conaffinity="0" mass="0" group="2" {extra}/>'


# rectified planes: origin, two directions (metres per texture width / height), texture size
TABLE = (np.array([-1.9, -.70, M.ZB + ZT]), np.array([3.8, 0, 0]), np.array([0, YWALL + .70, 0]), (1520, 670))
WALL = (np.array([-1.9, YWALL, M.ZB + ZT]), np.array([3.8, 0, 0]), np.array([0, 0, 1.5]), (1216, 480))


def plane_points(o, u, v, size):
    a, b = np.meshgrid((np.arange(size[0]) + .5) / size[0], (np.arange(size[1]) + .5) / size[1])
    return o + a[..., None] * u + b[..., None] * v


def rectify(img, o, u, v, size, fade=260.):
    """view of a plane from the front; what the first frame does not show is mirrored and fades into the mean colour"""
    P_ = plane_points(o, u, v, size)
    uv = M.project(P_)
    behind = (P_ - M.CAM_POS) @ M.CAM_R[2] < .12
    fold = lambda x, n: np.where(x < 0, -x, np.where(x > n - 1, 2 * (n - 1) - x, x))
    x, y = fold(uv[..., 0], W), fold(uv[..., 1], H)
    im = cv2.remap(img.astype(np.float32), np.clip(x, 0, W - 1).astype(np.float32), np.clip(y, 0, H - 1).astype(np.float32), cv2.INTER_LINEAR)
    out = np.maximum.reduce([-uv[..., 0], uv[..., 0] - W + 1, -uv[..., 1], uv[..., 1] - H + 1, np.zeros(x.shape)])
    out[behind] = 1e4
    a = np.clip(out / fade, 0, 1)[..., None]
    ins = out <= 0
    mean = im[ins].mean(0)
    low = cv2.GaussianBlur(im, (0, 0), 14)                    # mirrored part: keep only the soft folds
    b = np.clip(out / 25., 0, 1)[..., None]
    im = im * (1 - b) + low * b
    return im * (1 - a) + mean * a


def flat(name, plane):
    o, u, v, _ = plane
    p = [o, o + u, o + u + v, o + v]
    F = physics.fmt
    return f'<mesh name="{name}" inertia="shell" vertex="{F(p)}" texcoord="0 0 1 0 1 1 0 1" face="0 1 2 0 2 3"/>'


class Table:
    """colour of the table: first frame x soft shadows of robot and door x light from the open oven"""
    # shadow shift per metre of height and weight of each light: fitted to the brightness changes of the table in the dev videos
    LIGHTS = ((-1.1, 1.1, .085), (-.7, 1.05, .090), (-.7, -.6, .046), (.7, .7, .055), (1.1, .8, .130), (1.1, 1.7, .045), (1.5, 1.9, .045), (1.5, 0, .030), (0, 1.0, .020))
    DARK = 1.0

    def __init__(self, bg, pose):
        self.base = rectify(bg, *TABLE)
        self.pose, self.c0, self.S = pose, None, None
        P_ = plane_points(*TABLE)
        c0 = local(pose, np.array([.19, .0, 0]))
        u = (P_[..., :2] - c0[:2]) @ np.array([np.cos(pose[2]), np.sin(pose[2])])
        v = (P_[..., :2] - c0[:2]) @ np.array([np.sin(pose[2]), -np.cos(pose[2])])
        g = np.exp(-(u / (.13 + .25 * np.clip(v, 0, 1))) ** 2) * np.clip(1.15 - v / .33, 0, 1) * (v > -.06)
        self.glow = cv2.GaussianBlur(g.astype(np.float32), (0, 0), 6)[..., None]
        h = local(pose, np.array([M.HA, M.HB, 0]))            # direction of each table point seen from the hinge: the door blocks the light
        u = (P_[..., :2] - h[:2]) @ np.array([np.cos(pose[2]), np.sin(pose[2])])
        v = (P_[..., :2] - h[:2]) @ np.array([np.sin(pose[2]), -np.cos(pose[2])])
        self.phi = np.degrees(np.arctan2(v, u)).astype(np.float32)[..., None]
        self.tint = np.array([.88, 1.0, 1.24], np.float32)    # blue, green, red: measured in the dev videos
        self.k = 3                                            # shadow grid: one cell = 3 texels

    def cover(self, mj, d):
        if self.S is None:
            self.S = silhouette.Silhouettes(mj, self.pose)
        S, (o, u, v, size) = self.S, TABLE
        n = (size[0] // self.k + 1, size[1] // self.k + 1)
        B = [S.verts[i] @ d.geom_xmat[i].reshape(3, 3).T + d.geom_xpos[i] for i in S.robot]
        B.append(silhouette.local_vertices(mj, S.slab) @ d.geom_xmat[S.slab].reshape(3, 3).T + d.geom_xpos[S.slab])
        C = np.zeros((n[1], n[0]), np.float32)
        sc = np.array([size[0] / u[0], size[1] / v[1]]) / self.k
        for dx, dy, w in self.LIGHTS:
            m = np.zeros((n[1], n[0]), np.uint8)
            for b in B:
                h = np.maximum(b[:, 2:] - o[2], 0)
                silhouette.fill(m, (b[:, :2] + h * [dx, dy] - o[:2]) * sc - .5, 1)
            C += w * m
        return cv2.GaussianBlur(C, (0, 0), 2.6)

    def __call__(self, mj, d, th):
        c = 1 - self.DARK * self.cover(mj, d)
        if self.c0 is None:
            self.c0 = c
        r = np.clip(c / self.c0, .4, 1.12)
        size = TABLE[3]
        r = cv2.resize(r, (r.shape[1] * self.k, r.shape[0] * self.k), interpolation=cv2.INTER_LINEAR)[:size[1], :size[0], None]
        return np.clip(self.base * r * (1 - self.glow * min(max(th / 12, 0), 1) * np.clip((th - self.phi) / 6 + .3, 0, 1) * (1 - self.tint)), 0, 255).astype(np.uint8)


FLAT = dict(dend=(103, 95, 87), lamp=(255, 240, 212), glassd=(58, 63, 60), under=(70, 67, 59), ring=(90, 57, 44), plate=(128, 92, 76), hub=(146, 107, 89), glint=(214, 176, 152),
            frT=(117, 116, 120), frB=(102, 95, 93), frR=(111, 107, 109), frL=(92, 86, 84), bezel=(131, 127, 118))


def cavity_texture(kind, n=128):
    """warm, lamp-lit steel; brighter towards the lamp"""
    y, x = np.mgrid[0:n, 0:n] / (n - 1.0)
    base = dict(floor=(150, 110, 90), back=(120, 86, 72), left=(158, 119, 98), right=(132, 106, 97), roof=(110, 80, 70))[kind]
    if kind == 'floor':
        k = 1.06 - .32 * y + .05 * np.cos(9 * x)
    elif kind == 'back':
        k = 1.10 - .22 * np.abs(x - .45) - .08 * y
    else:
        k = 1.05 - .25 * x
    im = np.array(base, float)[None, None] * k[..., None]
    return im[..., ::-1]


def build(pose, img, mj0, q0):
    assets = {}
    clean, bg, bgn = plates(img, mj0, q0, pose)
    A = ''
    A += tex('clean', clean, assets) + tex('door', clean, assets)
    wx0, wx1, wz0, wz1 = .0575, .2775, .0615, .1735
    win = np.zeros((H * 4, W * 4), np.uint8)                  # window of the closed door in the first frame, rounded corners
    silhouette.fill(win, (M.project(local(pose, rounded([(x, 0, z) for x in (wx0 + .008, wx1 - .008) for z in (wz0 + .008, wz1 - .008)], .008) * [1, 0, 1])) + .5) * 4 - .5, 255)
    win = cv2.GaussianBlur(cv2.resize(win, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255, (0, 0), .8)[..., None]
    zt = M.ZB + ZT
    tab = Table(bg, pose)
    A += tex('table', tab.base, assets) + tex('wall', rectify(bg, *WALL, 620.), assets) + tex('walln', rectify(bgn, *WALL, 620.), assets)
    for k in ('floor', 'back', 'left', 'right', 'roof'):
        A += tex('cav_' + k, cavity_texture(k), assets)
        A += f'<material name="cav_{k}" texture="cav_{k}" emission="0.92" specular="0" shininess="0" rgba="1 1 1 1"/>'
    # projected first frame: shown with its own brightness
    for n_, t_ in (('m_table', 'table'), ('m_wall', 'wall'), ('m_walln', 'walln'), ('m_top', 'clean'), ('m_front', 'clean'), ('m_door', 'door'), ('m_dtop', 'door')):
        A += f'<material name="{n_}" texture="{t_}" emission="1" specular="0" shininess="0"/>'
    for n_, c, e in (('shell', (150, 142, 132), .50), ('edge', (118, 112, 104), .45), ('inner', (146, 144, 137), .42), ('dark', (14, 14, 15), .5)):
        A += f'<material name="{n_}" rgba="{rgb(*c)}" emission="{e}" specular="0.1" shininess="0.2"/>'
    for n_, c in FLAT.items():                                # exact colours: constant textures, not shaded
        A += tex('c_' + n_, np.full((4, 4, 3), c[::-1], np.uint8), assets) + f'<material name="{n_}" texture="c_{n_}" emission="1" specular="0" shininess="0"/>'
    for n_, (r_, g_, b_, e_) in ARM_LOOK.items():
        A += f'<material name="{n_}" rgba="{r_} {g_} {b_} 1" emission="{e_}" specular="{.12 if "neck" in n_ else .45}" shininess=".45"/>'
    A += '<material name="led" rgba="0.25 0.95 0.75 1" emission="1" specular="0" shininess="0"/><material name="screw" rgba="0.42 0.43 0.44 1" specular=".6" shininess=".6"/>'
    # ---- static world: table and curtain
    tm, wm = tab.base[5, 5], rectify(bg, *WALL, 620.)[-5, 5]
    A += tex('c_tm', np.full((4, 4, 3), tm), assets) + tex('c_wm', np.full((4, 4, 3), wm), assets) + '<material name="m_tm" texture="c_tm" emission="1" specular="0"/><material name="m_wm" texture="c_wm" emission="1" specular="0"/>'
    A += f'<texture type="skybox" builtin="flat" width="8" height="8" rgb1="{physics.fmt(wm[::-1] / 255)}" rgb2="{physics.fmt(wm[::-1] / 255)}"/>'
    A += flat('table', TABLE) + flat('wall', WALL) + flat('walln', WALL)
    x0_, x1_ = TABLE[0][0], TABLE[0][0] + TABLE[1][0]
    world = geom('table', 'm_table') + geom('wall', 'm_wall').replace('group="2"', 'group="0"') + geom('walln', 'm_walln').replace('group="2"', 'group="5"') + box('tL', (x0_ - 4, -1.5, zt - .01), (x0_, YWALL, zt), 'm_tm') + box('tR', (x1_, -1.5, zt - .01), (x1_ + 4, YWALL, zt), 'm_tm')
    world += box('wL', (x0_ - 4, YWALL, zt), (x0_, YWALL + .01, zt + 1.5), 'm_wm') + box('wR', (x1_, YWALL, zt), (x1_ + 4, YWALL + .01, zt + 1.5), 'm_wm') + box('tN', (x0_, -1.5, zt - .01), (x1_, TABLE[0][1], zt), 'm_tm')
    # ---- housing (body frame of the microwave)
    L = lambda p: M.project(local(pose, p))
    T, DH, DW = M.DT, M.DH, M.DW
    A += quad('top', bil((0, T, DH), (WT, T, DH), (WT, DP, DH + ZTOPB), (0, DP, DH + ZTOPB)), 30, 24, L)
    A += quad('toplip', bil((DW, 0, DH), (WT, 0, DH), (WT, T, DH), (DW, T, DH)), 8, 4, L)
    A += quad('panel', bil((DW + .0012, 0, 0), (WT, 0, 0), (WT, 0, DH), (DW + .0012, 0, DH)), 12, 24, L)
    V = geom('top', 'm_top') + geom('toplip', 'm_top') + geom('panel', 'm_front')
    V += box('sideF', (WT - .003, .0005, 0), (WT, T, DH - .001), 'shell') + box('back', (0, DP - .003, 0), (WT, DP, DH + ZTOPB - .002), 'shell')
    for n_, x_ in (('sideR', WT - .003), ('sideL', 0)):       # the sides follow the rising top
        side = [(x, y, z) for x in (x_, x_ + .003) for y, z in ((T, 0), (DP, 0), (T, DH - .0006), (DP, DH + ZTOPB - .0006))]
        A += f'<mesh name="{n_}" vertex="{physics.fmt(side)}"/>'
        V += geom(n_, 'shell')
    V += box('bottom', (0, T + .004, -.001), (WT, DP, .002), 'under') + box('gap', (.012, T + .012, ZT + .001), (WT - .012, DP - .01, -.001), 'under')
    V += box('panelL', (DW + .0012, .0008, 0), (DW + .004, T, DH - .001), 'edge')
    C = CAV
    fy = (T, T + .004)
    V += box('frT', (0, fy[0], C['z1']), (DW + .001, fy[1], DH), 'frT') + box('frB', (0, fy[0], 0), (DW + .001, fy[1], C['z0']), 'frB')
    V += box('frL', (0, fy[0], C['z0']), (C['x0'], fy[1], C['z1']), 'frL') + box('frR', (C['x1'], fy[0], C['z0']), (DW + .001, fy[1], C['z1']), 'frR')
    for k, z in enumerate((.161, .085)):
        V += box(f'slot{k}', (.3315, T - .0004, z - .0112), (.3385, T + .001, z + .0112), 'dark')
    F = lambda n_, *q: quad(n_, bil(*q), 4, 4, lambda p: None)
    x0, x1, z0, z1, y0, y1 = C['x0'], C['x1'], C['z0'], C['z1'], T + .004, C['y1']
    uvq = lambda nu, nv: (lambda p: np.stack([a.ravel() for a in np.meshgrid(np.linspace(0, W - 1, nu + 1), np.linspace(H - 1, 0, nv + 1))], 1))
    for n_, q in (('floor', ((x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0))), ('back', ((x0, y1, z0), (x1, y1, z0), (x1, y1, z1), (x0, y1, z1))),
                  ('left', ((x0, y0, z0), (x0, y1, z0), (x0, y1, z1), (x0, y0, z1))), ('right', ((x1, y1, z0), (x1, y0, z0), (x1, y0, z1), (x1, y1, z1))), ('roof', ((x0, y1, z1), (x1, y1, z1), (x1, y0, z1), (x0, y0, z1)))):
        A += quad('cv_' + n_, bil(*q), 4, 4, uvq(4, 4))
        V += geom('cv_' + n_, 'cav_' + n_)
    V += box('lamp', (x1 - .0015, .040, .150), (x1 - .0005, .056, .197), 'lamp')
    c_ = lambda n_, r, h, z, m, extra='': f'<geom name="v_{n_}" type="cylinder" pos=".164 .160 {z}" size="{r} {h}" material="{m}" contype="0" conaffinity="0" mass="0" group="2"/>'
    V += c_('ttring', .0995, .002, z0 + .004, 'ring') + c_('ttglass', .0935, .002, z0 + .0045, 'plate') + c_('tthub', .017, .002, z0 + .005, 'hub') + c_('ttgl', .0035, .002, z0 + .006, 'glint')
    V += box('hinge', (.001, T - .007, DH - .010), (.029, T - .0004, DH - .0012), 'dark')
    # ---- door (body frame of the door joint; closed pose defines the projection)
    a, b = M.HA, M.HB
    D = lambda p: M.project(local(pose, np.asarray(p) + [a, b, 0]))
    r = .008
    o = np.array([a, b, 0])
    A += quad('dface', bil(np.array([r * .5, 0, r * .5]) - o, np.array([DW - .001, 0, r * .5]) - o, np.array([DW - .001, 0, DH - r]) - o, np.array([r * .5, 0, DH - r]) - o), 40, 30, D)
    A += quad('dbevel', bil(np.array([r * .5, 0, DH - r]) - o, np.array([DW - .001, 0, DH - r]) - o, np.array([DW - .001, r, DH]) - o, np.array([r * .5, r, DH]) - o), 40, 3, D)
    A += quad('dtop', bil(np.array([r * .5, r, DH]) - o, np.array([DW - .001, r, DH]) - o, np.array([DW - .001, T, DH]) - o, np.array([r * .5, T, DH]) - o), 40, 3, D)
    V2 = geom('dface', 'm_door') + geom('dbevel', 'm_dtop') + geom('dtop', 'm_dtop')
    V2 += box('dbody', np.array([.0015, .0012, .001]) - o, np.array([DW - .0015, T - .001, DH - r - .0006]) - o, 'edge') + box('dbody2', np.array([.0045, r + .0006, DH - r - .0006]) - o, np.array([DW - .0030, T - .0002, DH - .0003]) - o, 'edge')
    V2 += box('dend', np.array([DW - .0016, .0012, .001]) - o, np.array([DW - .0004, T - .0012, DH - r]) - o, 'dend') + box('dend2', np.array([DW - .0016, r, DH - r]) - o, np.array([DW - .0004, T - .0012, DH - .0012]) - o, 'dend')
    V2 += box('dinner', np.array([.006, T - .001, .006]) - o, np.array([DW - .006, T - .0002, DH - .006]) - o, 'inner')
    V2 += box('dwin', np.array([.050, T - .0002, .045]) - o, np.array([.285, T + .0004, .185]) - o, 'glassd')
    for k, z in enumerate((.156, .080)):
        V2 += box(f'hk{k}', np.array([.3315, T + .005, z - .004]) - o, np.array([.3375, T + .027, z + .004]) - o, 'dark')
        V2 += box(f'hkt{k}', np.array([.3315, T + .020, z - .0105]) - o, np.array([.3375, T + .028, z + .004]) - o, 'dark')
        V2 += box(f'hks{k}', np.array([.3305, T - .001, z - .006]) - o, np.array([.3385, T + .005, z + .006]) - o, 'dend')
    cap = np.array([[x, y, z] for x in (DW - .0016, DW - .0004) for y, z in ((.0010, DH - r - .0004), (r + .0005, DH - r - .0004), (r + .0005, DH - .0010))]) - o
    A += f'<mesh name="dcap" vertex="{physics.fmt(cap)}"/>'
    V2 += geom('dcap', 'dend')
    # ---- light on the robot and on the modelled parts: ceiling lamps; the soft shadows on the table are computed in Table
    lights = ''
    for dx, dy, k in ((.15, -.35, .40), (-.45, .25, .22), (.55, .35, .22)):
        lights += f'<light type="directional" castshadow="false" pos="0 0 1.5" dir="{dx} {dy} -1" diffuse="{k} {k} {k}" ambient="0 0 0" specular="{k} {k} {k}"/>'
    for n_, v_, _ in hand_meshes():
        A += f'<mesh name="h_{n_}" vertex="{physics.fmt(v_)}"/>'
    for f_, sg in (('a', 1), ('b', -1)):
        A += f'<mesh name="h_tip{f_}" vertex="{physics.fmt(tip_mesh(sg))}"/>'
    fore = mj0.geom('left_fore').size
    A += f'<mesh name="fore" vertex="{physics.fmt(lathe(fore[0], fore[1], .020, .014))}"/>'
    # cameras
    up = -M.CAM_R[1]
    x = M.CAM_R[0]
    cams = f'<camera name="rec" pos="{physics.fmt(M.CAM_POS)}" xyaxes="{physics.fmt(np.r_[x, up])}" resolution="{RW} {RH}" focalpixel="{M.CAM["f"]:.4f} {M.CAM["f"]:.4f}" principalpixel="{PX[0]:.4f} {PX[1]:.4f}" sensorsize="0.00736 0.00552"/>'
    cams += novel_camera(pose)
    off = f'''<visual><global offwidth="{RW}" offheight="{RH}"/><quality offsamples="4"/><map znear="0.02" zfar="12"/>
<headlight ambient="0.16 0.16 0.16" diffuse="0.10 0.10 0.10" specular="0 0 0"/></visual>'''
    xml = physics.build_xml(pose, visual=V, assets=A, extra_world=world + lights + cams, offscreen=off)
    # visual parts of the door go into the door body; the robot gets its small details
    for a_, b_ in LOOK:
        assert a_ in xml
        xml = xml.replace(a_, b_, 1)
    xml = xml.replace('<geom name="door_slab"', V2 + '<geom name="door_slab"', 1)
    for s_ in M.SIDES:
        g = re.search(f'<geom name="{s_}_fore" type="cylinder".*?(pos=".*?" quat=".*?")', xml)
        xml = xml[:g.start()] + f'<geom name="{s_}_xfore" type="mesh" mesh="fore" {g.group(1)} material="brown" contype="0" conaffinity="0" mass="0" group="2"/>' + xml[g.start():]
        xml = xml.replace(f'<body name="{s_}_fa"', details(s_) + f'<body name="{s_}_fa"', 1)
        for f_ in 'ab':                                       # finger tips: after the joint of the tip body
            i = xml.index('/>', xml.index(f'<joint name="{s_}_t{f_}"')) + 2
            xml = xml[:i] + f'<geom name="{s_}_xtip{f_}" type="mesh" mesh="h_tip{f_}" material="black" contype="0" conaffinity="0" mass="0" group="2"/>' + xml[i:]
    return xml, assets, tab, (clean.astype(np.float32), win)


PX = (-(M.CAM['cx'] - (W - 1) / 2.0), -(M.CAM['cy'] - (H - 1) / 2.0))


LOOK = (('name="silver" rgba=".62 .64 .67 1" specular=".6" shininess=".6"', 'name="silver" rgba=".40 .435 .455 1" specular=".55" shininess=".40" emission=".10"'),
        ('name="silver2" rgba=".80 .80 .80 1" specular=".6" shininess=".6"', 'name="silver2" rgba=".47 .475 .47 1" specular=".35" shininess=".5" emission=".15"'),
        ('name="grey" rgba=".60 .60 .61 1" specular=".3" shininess=".4"', 'name="grey" rgba=".385 .395 .39 1" specular=".30" shininess=".4" emission=".22"'),
        ('name="brown" rgba=".16 .065 .045 1" specular=".5" shininess=".7"', 'name="brown" rgba=".135 .062 .042 1" specular=".45" shininess=".6" emission=".12"'),
        ('name="gold" rgba=".62 .47 .24 1" specular=".5" shininess=".6"', 'name="gold" rgba=".47 .385 .25 1" specular=".5" shininess=".5"'),
        ('name="black" rgba=".05 .05 .055 1"', 'name="black" rgba=".052 .066 .062 1"'))
ARM_LOOK = dict(grey_left=(.60, .655, .655, .22), grey_right=(.575, .55, .535, .22), foot_left=(.72, .80, .83, .15), foot_right=(.575, .565, .575, .15),
                wrist_left=(.325, .355, .37, .10), wrist_right=(.46, .50, .53, .10), cap_left=(.44, .37, .255, 0), cap_right=(.385, .285, .16, 0),
                neck_left=(.055, .027, .016, .1), neck_right=(.055, .026, .013, .1), motor_left=(.175, .082, .052, .2), motor_right=(.19, .10, .07, .25))
REDRAWN = ('fore', 'a_pad', 'a_padlow', 'b_pad', 'b_padlow', 'plug', 'sleeve', 'palm0', 'palm1', 'palm2', 'bar', 'cambox', 'foot', 'collar')      # simple shapes of the physics model with a nicer drawn version

_ball = np.array([[np.cos(a) * np.cos(b), np.sin(a) * np.cos(b), np.sin(b)] for b in np.radians((-90, -60, -30, 0, 30, 60, 90)) for a in np.arange(12) * np.pi / 6])


def rounded(corners, r):
    """convex body with rounded edges: hull of balls at the (inset) corners"""
    return (np.asarray(corners, float)[:, None] + r * _ball[None]).reshape(-1, 3)


def rbox(h, r):
    return rounded([(x, y, z) for x in (-h[0] + r, h[0] - r) for y in (-h[1] + r, h[1] - r) for z in (-h[2] + r, h[2] - r)], r)


def lathe(r, h, b0, b1, n=48):
    """cylinder (radius r, half length h) with rounded rims of radius b0 at the lower and b1 at the upper end"""
    t, q = np.arange(n) * 2 * np.pi / n, np.radians(np.arange(0, 91, 15))
    pr = [(r - b + b * np.cos(a), sg * (h - b + b * np.sin(a))) for b, sg in ((b0, -1), (b1, 1)) for a in q]
    return np.vstack([np.c_[c * np.cos(t), c * np.sin(t), np.full(n, z)] for c, z in pr])


def hand_meshes():
    """drawn shape of the gripper body and of the wrist camera, hand frame"""
    B = M.rotx(np.radians(24.5))
    bar = np.array([.003, .086, -.020])
    out = [('sleeve', rbox((.0198, .0150, .034), .007) + [.0005, -.0135, .030], 'black')]
    pr = ((.0185, .046), (.0385, .0665), (.0395, .0755), (.032, .0855), (.018, .0930), (.006, .0950))
    out.append(('palm', rounded([(sg * x, y, z) for sg in (-1, 1) for x, z in pr for y in (-.0190, -.0020)], .0018), 'black'))
    out.append(('bar', (rbox((.0155, .0265, .007), .002) + [0, -.0165, 0]) @ B.T + bar, 'grey'))
    out.append(('strip', (rbox((.0058, .017, .0050), .0025) + [0, .026, -.0025]) @ B.T + bar, 'grey'))
    out.append(('ears', (rounded([(-.0165, .005, -.004), (.0165, .005, -.004), (-.0165, .005, .003), (.0165, .005, .003)], .0032)) @ B.T + bar, 'grey'))
    out.append(('box', rbox((.021, .0205, .0125), .0055) @ M.rotx(np.radians(18)).T + [.001, .108, .000], 'grey'))
    out.append(('foot', rbox((.013, .017, .009), .0018) @ B.T + [.002, .036, -.052], 'silver2'))
    t = np.arange(24) * np.pi / 12
    out.append(('collar', np.vstack([np.c_[r * np.cos(t), r * np.sin(t) - .010, np.full(24, z)] for r, z in ((.0325, -.076), (.0325, -.086), (.027, -.095))]), 'brown'))
    return out


# connectors and cables on the wrist: end points in the hand frame, radius, material
PLUGS = dict(left=[((-.030, -.016, -.054), (-.043, -.020, -.055), .0045, 'silver'), ((-.041, -.019, -.053), (-.041, -.019, -.042), .0026, 'silver'), ((-.041, -.019, -.042), (-.041, -.019, -.024), .0031, 'black'),
                   ((-.041, -.019, -.024), (-.040, -.017, -.013), .0016, 'black'), ((-.040, -.017, -.013), (-.031, -.008, -.003), .0016, 'black'), ((.022, -.003, .015), (.043, -.0045, .0145), .0036, 'silver')],
             right=[((.022, -.002, .0045), (.050, -.001, .0150), .0036, 'silver'), ((.047, -.004, .0165), (.049, .004, .0175), .0036, 'silver'), ((.043, -.004, .0105), (.036, -.006, -.002), .0016, 'black'),
                    ((.036, -.006, -.002), (.029, -.007, -.013), .0016, 'black'), ((.027, -.010, -.063), (.034, -.012, -.064), .0045, 'silver')])


def tip_mesh(sg):
    """drawn finger tip (frame of the tip body)"""
    return rounded([(-sg * .0060 + x, y, z) for z, hx, y0, y1 in ((.002, .0042, -.0150, -.0050), (.0125, .0046, -.0158, -.0042), (.0285, .0020, -.0125, -.0065)) for x in (-hx, hx) for y in (y0, y1)], .0010)


def details(s):
    d = ''
    def dot(n, p, ax, r, h, m):
        R = M.align_z(ax)
        return f'<geom name="{s}_x{n}" type="cylinder" pos="{physics.fmt(p)}" quat="{physics.fmt(M.quat(R))}" size="{r} {h}" material="{m}" contype="0" conaffinity="0" mass="0" group="2"/>'
    for n, _, m in hand_meshes():
        m = dict(grey='grey_' + s, silver2='foot_' + s).get(m, m)
        d += f'<geom name="{s}_m{n}" type="mesh" mesh="h_{n}" material="{m}" contype="0" conaffinity="0" mass="0" group="2"/>'
    k = 0
    for x in (-.039, -.030, .030, .039):
        d += dot(f'b{k}', (x, .0002, .0765), (0, 1, 0), .0021, .0008, 'screw'); k += 1
    for x, y, z in ((.0035, .121, -.0125), (.0035, .102, -.0205), (-.0135, .0925, -.0225), (.0195, .0925, -.0225), (.0110, .047, -.0565), (-.0070, .047, -.0565)):
        d += dot(f'b{k}', (x, y, z), (0, .415, -.91), .0021, .0012, 'dark'); k += 1
    led, nrm = ((-.0340, -.0145, -.0397), (-.98, -.20, 0)) if s == 'left' else ((.0288, -.0120, -.0446), (.99, -.12, 0))
    d += dot('led', led, nrm, .0052, .0010, 'led') + dot('led2', led, nrm, .0034, .0012, 'silver')
    for n, (p, q, r, m) in enumerate(PLUGS[s]):
        e = M.cyl('p', p, q, r, m, False, 'capsule')
        d += f'<geom name="{s}_xp{n}" type="capsule" pos="{physics.fmt(e["pos"])}" quat="{physics.fmt(M.quat(e["R"]))}" size="{physics.fmt(e["size"])}" material="{m}" contype="0" conaffinity="0" mass="0" group="2"/>'
    d += dot('ringg', (-.003, -.008, -.012), (0, 0, 1), .0323, .0004, 'screw')
    return d


def novel_camera(pose):
    """a clearly different viewpoint: from the right of the robot, lower and turned by about 60 degrees"""
    c = np.array([.78, .22, .14])
    tgt = np.array([0, .64, -.27])
    f = (tgt - c) / np.linalg.norm(tgt - c)
    x = np.cross(f, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    up = np.cross(x, f)
    return f'<camera name="novel" pos="{physics.fmt(c)}" xyaxes="{physics.fmt(np.r_[x, up])}" fovy="52"/>'


# ---------------------------------------------------------------- rendering
class Lens:
    """pinhole rendering (RW x RH) -> recorded camera: radial distortion"""
    def __init__(self):
        gx, gy = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
        a0, b0 = (gx - M.CAM['cx']) / M.CAM['f'], (gy - M.CAM['cy']) / M.CAM['f']
        a, b = a0.copy(), b0.copy()
        for _ in range(12):
            d = 1 + M.CAM['k'] * (a * a + b * b)
            a, b = a0 / d, b0 / d
        self.mx = (a * M.CAM['f'] + M.CAM['cx'] + (RW - W) / 2).astype(np.float32)
        self.my = (b * M.CAM['f'] + M.CAM['cy'] + (RH - H) / 2).astype(np.float32)

    def __call__(self, im):
        return cv2.remap(im, self.mx, self.my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def writer(path):
    w = imageio_ffmpeg.write_frames(path, (W, H), fps=10, codec='libx264', pix_fmt_in='rgb24', pix_fmt_out='yuv420p', quality=None,
                                    output_params=['-crf', '18', '-preset', 'veryfast', '-threads', '1'], macro_block_size=1)
    w.send(None)
    return w


class Scene:
    def __init__(self, src, pose, Q):
        img = cv2.imread(os.path.join(src, 'first.png'))
        mj0 = mujoco.MjModel.from_xml_string(physics.build_xml(pose))
        xml, assets, self.table, self.face = build(pose, img, mj0, Q[0])
        self.seen = None
        self.mj = mujoco.MjModel.from_xml_string(xml, assets)
        assert self.mj.nq == Q.shape[1]
        self.d = mujoco.MjData(self.mj)
        self.R = mujoco.Renderer(self.mj, RH, RW)
        self.opt = mujoco.MjvOption()
        self.opt.geomgroup[:] = 0
        self.opt.geomgroup[1] = self.opt.geomgroup[2] = 1
        self.jd, self.jb = self.mj.joint('door').qposadr[0], self.mj.joint('button').qposadr[0]
        self.lens = Lens()
        for i in range(self.mj.ngeom):
            n = self.mj.geom(i).name
            if n.split('_', 1)[-1] in REDRAWN and n.startswith(M.SIDES):
                self.mj.geom_matid[i] = self.mj.material('hidden').id
            elif n.startswith(M.SIDES) and n.count('_') == 1 and f'{n.split("_")[1]}_{n.split("_")[0]}' in ARM_LOOK:
                self.mj.geom_matid[i] = self.mj.material(f'{n.split("_")[1]}_{n.split("_")[0]}').id
        self.pose_at(Q[0])

    def pose_at(self, q):
        """state of one video frame: bodies, table shadows, tint of the door"""
        mj, d = self.mj, self.d
        d.qpos[:] = q
        mujoco.mj_forward(mj, d)
        th = np.degrees(q[self.jd])
        lamp = q[self.jb] > LAMP_TRAVEL or th > 1.2            # the oven lamp is on while the button is in or the door is not latched
        self.upload('table', self.table(mj, d, float(th)))
        if self.seen is None or abs(th - self.seen[0]) > .3 or lamp != self.seen[1]:
            self.seen, (face, win) = (th, lamp), self.face
            tint, add = [np.interp(th, DOOR_DEG, c) for c in DOOR_TINT], [lamp * np.interp(th, DOOR_DEG, c) for c in DOOR_WINDOW]
            im = face * np.array(tint[::-1], np.float32)
            self.upload('door', np.clip(im * (1 - win) + (face + np.array(add[::-1], np.float32)) * win, 0, 255).astype(np.uint8))

    def upload(self, name, bgr):
        i = self.mj.texture(name).id
        a = self.mj.tex_adr[i]
        self.mj.tex_data[a:a + bgr.size] = bgr[..., ::-1].ravel()
        self.R._gl_context.make_current()
        mujoco.mjr_uploadTexture(self.mj, self.R._mjr_context, i)

    def shot(self, cam):
        self.opt.geomgroup[0], self.opt.geomgroup[5] = cam == 'rec', cam == 'novel'
        self.mj.vis.headlight.diffuse[:] = NOVEL_FILL if cam == 'novel' else .10     # the near arm would be black in the second view
        self.R.update_scene(self.d, camera=cam, scene_option=self.opt)
        return self.R.render()


# look of the door against its opening angle, measured in the dev videos: colour of the frame relative to the closed door,
# and light added in the window (oven lamp, later the reflection of the table)
DOOR_DEG = (0, 3, 16, 40, 60)
DOOR_TINT = ((1, 1, .93, .935, .96), (1, 1, .95, .995, 1.045), (1, 1, .955, 1.02, 1.10))
DOOR_WINDOW = ((25, 26, 33, 40, 50), (8, 8, 20, 38, 52), (5, 5, 16, 35, 50))
LAMP_TRAVEL = .0040
NOVEL_FILL = .32


def run(src, dst, pose, Q):
    S = Scene(src, pose, Q)
    rng = np.random.default_rng(1)
    a, b = writer(os.path.join(dst, 'camera.mp4')), writer(os.path.join(dst, 'novel.mp4'))
    y0, x0 = (RH - H) // 2, (RW - W) // 2
    for k, q in enumerate(Q):
        S.pose_at(q)
        im = S.lens(S.shot('rec'))
        grain = rng.normal(0, 1.2, im.shape[:2])[..., None]
        a.send(np.clip(im + grain, 0, 255).astype(np.uint8).tobytes())
        b.send(np.ascontiguousarray(S.shot('novel')[y0:y0 + H, x0:x0 + W]).tobytes())
    a.close()
    b.close()
