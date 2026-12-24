"""camera.mp4 (recorded viewpoint) and novel.mp4 (new viewpoint) from the simulated body poses.
Everything that moves is rendered from the simulation; the still background of the camera view is the given first frame
with the mug and the robot removed. MuJoCo's renderer is used; if no GL is available a small software renderer takes over."""
import os, time, numpy as np, cv2, imageio_ffmpeg
from scene import CAM, quat, pose_rot
from fit import RC, TC, project, on_plane
import masks as mk

W, H = 640, 360
WOOD = (.90, .76, .52); MUG = (.67, .87, .42)
TABLE = np.array([[-1.36, -.622], [.50, -.622], [.50, .44], [-1.36, .44]])      # table top; the foam mat covers x < -.115, y < .315


# ---------------------------------------------------------------- parts
def dome(r, z0, z1, n=32):
    """blue end cap: closed, rounded at z0 (z0 < z1)"""
    h = z1-z0; return mk.revolve([(0, z0), (r*.45, z0+.03*h), (r*.72, z0+.14*h), (r*.90, z0+.38*h), (r*.985, z0+.70*h), (r, z1)], n)


def tube(pts, r, n=8):
    out = []
    for a, b in zip(pts[:-1], pts[1:]):
        a, b = np.array(a, float), np.array(b, float); d = b-a; L = np.linalg.norm(d); d /= L; u = np.cross(d, [0, 1, 0.1]); u /= np.linalg.norm(u); R = np.stack([u, np.cross(d, u), d], 1); out.append(mk.outward(mk.cylinder(r, 0, L, n, 1.)@R.T+a))
    return out


def moving_parts(p):
    """[(body, triangles, rgb, specular)]"""
    G, B, S, D, K = (.66, .65, .62), (.66, .82, .88), (.80, .81, .81), (.35, .345, .31), mk.BLACK; pal = {mk.GREY: G, mk.BLUE: B, mk.STEEL: S, mk.DARK: D, mk.WHITE: (.97, .96, .93), mk.ORANGE: (1., .53, .17), mk.GREEN: (.38, .66, .50)}
    out = [(n, T, pal.get(c, c), .25) for n, T, c in mk.robot_parts(p) if not n.startswith('arm')]; out += details(p)
    ax = lambda T: T[..., [2, 1, 0]]*np.array([1, 1, -1.]); cy = lambda r, a, b: mk.cylinder(r, a, b, 36, .05)
    A = [('arm0', cy(.0595, .02, .15), G), ('arm0', cy(.075, 0, .02), S)]
    A += [('arm0y', cy(.0585, -.052, .066), G), ('arm0y', dome(.058, -.078, -.052), B)]
    A += [('arm1', cy(.0585, .067, .19), G), ('arm1', dome(.058, -.218, -.19)*np.array([1, -1, -1.]), B), ('arm1', ax(cy(.0535, 0, .425))*np.array([-1, 1, 1.])*np.array([1, 1, 1.])+np.array([0, 0, .136]), G)]
    A += [('arm1', cy(.0555, .078, .185)+np.array([-.425, 0, 0]), G), ('arm1', (dome(.055, -.210, -.185)*np.array([1, -1, -1.]))+np.array([-.425, 0, 0]), B)]
    A += [('arm2', cy(.0545, -.045, .077), G), ('arm2', dome(.054, -.068, -.045), B), ('arm2', ax(cy(.0400, 0, .392))*np.array([-1, 1, 1.])+np.array([0, 0, .0165]), G)]
    A += [('arm3', cy(.0385, -.018, .070), G), ('arm3', dome(.0395, -.055, -.018), B)]
    A += [('arm4', cy(.0385, -.018, .060), G), ('arm4', dome(.0395, -.055, -.018), B)]
    A += [('arm5', cy(.0385, -.015, .0283), G), ('arm5', dome(.0397, -.054, -.015), B), ('arm5', cy(.0402, -.0165, -.0140), (.85, .90, .92))]
    out += [(n, T, c, .35 if c is not S else .6) for n, T, c in A]
    for y in (-.012, .010):
        out += [('flange', T, (.24, .23, .23), .2) for T in tube([(.086, y, .014), (.083, y, -.03), (.072, y*.6, -.10), (.062, y*.4, -.18), (.066, 0, -.26), (.085, 0, -.34)], .0024)]
    b, h = mk.mug_mesh(p, 56); out.append(('mug', b, MUG, .3)); out.append(('mug', strap(p), tuple(min(1, 1.06*v) for v in MUG), .3)); return out


def strap(p):
    """handle as one mitred ribbon plus the crossbar"""
    hp = mk.handle_path(p); out = []; hth = p['hth']; xo = hp[1][0][0]; zt = hp[0][0][1]
    P = [(hp[0][0], hp[0][2]), ((xo-.004, zt), hp[0][2]), ((xo-.001, zt-.001), hp[0][2]), ((xo, zt-.004), hp[0][2]), (hp[1][1], hp[1][3])]+[(q, w) for _, q, _, w in hp[3:]]
    C = np.array([a for a, _ in P], float); w = np.array([b for _, b in P]); d = np.gradient(C, axis=0); d /= np.linalg.norm(d, axis=1)[:, None]; n = np.c_[-d[:, 1], d[:, 0]]*hth/2
    f = lambda i: [[C[i, 0]+n[i, 0], -w[i]/2, C[i, 1]+n[i, 1]], [C[i, 0]+n[i, 0], w[i]/2, C[i, 1]+n[i, 1]], [C[i, 0]-n[i, 0], w[i]/2, C[i, 1]-n[i, 1]], [C[i, 0]-n[i, 0], -w[i]/2, C[i, 1]-n[i, 1]]]
    for i in range(len(C)-1):
        a, b = np.array(f(i)), np.array(f(i+1)); out.append(mk.outward(np.concatenate([mk.grid_quad(a[k], a[(k+1) % 4], b[(k+1) % 4], b[k], 1, 1) for k in range(4)])))
    s, q = np.array(hp[2][0]), np.array(hp[2][1]); w2 = hp[2][2]/2; out.append(mk.outward(mk.box((s[0], -w2, s[1]-hth/2), (q[0], w2, s[1]+hth/2), .05))); return np.concatenate(out)


def details(p):
    """small visible features: ribs of the soft fingers, screws, holes of the gripper body"""
    out = []; z1, z2, z3 = p['zf'][1:]; w = p['fw']+.0009; mir = lambda T: (T*np.array([-1, 1, 1.]))[:, ::-1]; th = lambda z: np.interp(z, [.100, .152, .190, .222, .230], [.0415, .036, .0235, .0085, .005])
    for z in np.arange(.120, .213, .0072):
        b = th(z+.004)-.0045; nm, off, zo = ('', 0, 0) if z < z1 else (('1', -.004, z1) if z < z2 else ('2', -.004, z2)); q = [(.0035+off, z-zo), (b+off, z+.006-zo), (b+off, z+.0088-zo), (.0035+off, z+.0026-zo)]
        if b > .006:
            for y in (-w, w-.0004):
                T = mk.extrude_y(q, y, y+.0004, .05)
                for k, f in (('A', lambda a: a), ('B', mir)):
                    out.append((f'finger{k}' if nm == '' else f'ph{k}{nm}', f(T), (.80, .27, .06), .05))
    disc = lambda x, z, r, y: mk.cylinder(r, 0, .0006, 12, 1.)[..., [0, 2, 1]][:, ::-1]+np.array([x, y, z])
    for x, z in ((.0067, .1145), (.0375, .1145), (.0355, .1500)):
        for y in (-.0151, .0145):
            for k, f in (('A', lambda a: a), ('B', mir)):
                out.append((f'finger{k}', f(disc(x, z, .0017, y)), (.25, .24, .23), .1))
    for x in np.arange(-.0565, .0235, .0196):
        out.append(('flange', disc(x, .064, .0016, -.0256), (.9, .9, .88), .1))
    out.append(('flange', disc(.003, .045, .0027, -.0256), (1, 1, 1), .1)); return out


def tree_parts(p):
    ha, hb, tb, ox, oy, pa, pb, rb = p['tree']; c = []; rc = .008
    for sx, sy, a0 in ((1, 1, 0), (-1, 1, 90), (-1, -1, 180), (1, -1, 270)):
        c += [[sx*(ha-rc)+rc*np.cos(t), sy*(hb-rc)+rc*np.sin(t)] for t in np.radians(a0+np.linspace(0, 90, 6))]
    pl = mk.extrude_y(np.array(c)[:, [0, 1]], 0, tb, .03)[..., [0, 2, 1]][:, ::-1]                    # polygon in x-y, extruded along z
    out = [pl, mk.box((ox-pa, oy-pb, tb), (ox+pa, oy+pb, .415), .05)]
    for h, az, el, L in p['branches']+[(p['branches'][3][0]-.005, 0., .41, .105)]:
        d = np.array([np.cos(az)*np.cos(el), np.sin(az)*np.cos(el), np.sin(el)]); u = np.cross(d, [0, 0, 1]); u /= np.linalg.norm(u); R = np.stack([u, np.cross(d, u), d], 1); out.append(mk.cylinder(rb, 0, L, 20, .05)@R.T+np.array([ox, oy, h]))
    return out


# ---------------------------------------------------------------- background of the camera view and texture of the table
def clone_patch(im, m, bad):
    """fill region m of the image from the best matching shifted patch (Poisson blending); bad = pixels that must not be copied"""
    y, x = np.nonzero(m); ring = cv2.dilate(m, np.ones((9, 9)))-m; ry, rx = np.nonzero(ring); f = cv2.GaussianBlur(im, (0, 0), 1.).astype(np.float32); best = None
    for dy in range(-100, 101, 10):
        for dx in range(-130, 131, 10):
            if abs(dx)+abs(dy) < 40:
                continue
            Y, X = y+dy, x+dx; RY, RX = ry+dy, rx+dx
            if min(Y.min(), RY.min()) < 0 or max(Y.max(), RY.max()) >= H or min(X.min(), RX.min()) < 0 or max(X.max(), RX.max()) >= W or bad[Y, X].any() or bad[RY, RX].any():
                continue
            c = np.abs(f[ry, rx]-f[RY, RX]).mean()+.01*np.hypot(dx, dy)
            if best is None or c < best[0]:
                best = (c, dx, dy)
    if best is None:
        return cv2.inpaint(im, m, 5, cv2.INPAINT_TELEA)
    _, dx, dy = best; src = im.copy(); src[y, x] = im[y+dy, x+dx]; sm = cv2.dilate(m, np.ones((3, 3)))
    ok = ((bad == 0) & (sm == 0)).astype(np.float32); g = lambda a_, sg: cv2.GaussianBlur(a_.astype(np.float32), (0, 0), sg)
    lo = smooth_fill(im, ok, 9); det = src.astype(np.float32)-g(src, 6); w = cv2.GaussianBlur(sm.astype(np.float32), (0, 0), 1.5)[..., None]
    return np.clip(im*(1-w)+(lo+det)*w, 0, 255).astype(np.uint8)


def smooth_fill(im, ok, sg):
    """normalised blur: smooth continuation of the pixels marked ok"""
    out = None
    for s_ in (sg*16, sg*8, sg*4, sg*2, sg):
        w = cv2.GaussianBlur(ok.astype(np.float32), (0, 0), s_)[..., None]; v = cv2.GaussianBlur(im.astype(np.float32)*ok[..., None].astype(np.float32), (0, 0), s_)/np.maximum(w, 1e-6); c = np.clip(w*6-.3, 0, 1)
        out = v if out is None else out*(1-c)+v*c
    return out


def clean_background(first, mask0, robot0):
    """first frame without the mug (and its soft shadow) and without the robot"""
    m = (mask0 > 127).astype(np.uint8); m = cv2.dilate(m, np.ones((15, 15))); m[8:] |= m[:-8]; m[8:] |= m[:-8]; m[:, 5:] |= m[:, :-5]
    r = cv2.dilate(robot0.astype(np.uint8), np.ones((9, 9))); y, x = np.mgrid[:H, :W]; r[(y > 45)] = 0
    hsv = cv2.cvtColor(first, cv2.COLOR_BGR2HSV).astype(int); mat = (hsv[..., 1] < 60) & (hsv[..., 2] > 60) & (hsv[..., 2] < 150); bad = cv2.dilate(((~mat) | (m > 0)).astype(np.uint8), np.ones((3, 3)))
    im = clone_patch(first, m, bad)
    # the mug also tints the mat around it: give a wider surrounding the colour (not the brightness) of the plain mat further away
    wide = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (61, 61))); lab = cv2.cvtColor(im, cv2.COLOR_BGR2LAB).astype(np.float32); hs = cv2.cvtColor(im, cv2.COLOR_BGR2HSV); mt = ((hs[..., 1] < 75) & (hs[..., 2] > 40) & (hs[..., 2] < 170)).astype(np.uint8)
    far = (wide == 0) & (cv2.erode(mt, np.ones((5, 5), np.uint8)) > 0)
    if far.sum() > 500:
        ref = smooth_fill(lab, far, 9); w = cv2.GaussianBlur(cv2.erode(wide, np.ones((9, 9), np.uint8)).astype(np.float32), (0, 0), 4.)*cv2.GaussianBlur(mt.astype(np.float32), (0, 0), 1.); lab[..., 1:] += w[..., None]*(ref[..., 1:]-cv2.GaussianBlur(lab[..., 1:], (0, 0), 1.)); im = cv2.cvtColor(np.clip(lab+.5, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)
    if r.any():
        bad2 = cv2.dilate((~((hsv[..., 0] > 95) & (hsv[..., 0] < 125) & (hsv[..., 1] > 80))).astype(np.uint8), np.ones((3, 3))); bad2 = cv2.morphologyEx(bad2, cv2.MORPH_OPEN, np.ones((7, 7))); im = clone_patch(im, r, bad2 | r)
    return im


def table_texture(bg, tree_mask, n=1600):
    """top view of the table from the cleaned first frame; what the camera did not see is continued with plain mat / perforated plate"""
    lo, hi = TABLE.min(0), TABLE.max(0); gx, gy = np.meshgrid(np.linspace(lo[0], hi[0], n), np.linspace(lo[1], hi[1], n)); P = np.stack([gx, gy, np.full_like(gx, .002)], -1); uv = project(P).astype(np.float32); front = (P@RC.T+TC)[..., 2] > .1
    seen = (uv[..., 0] > 2) & (uv[..., 0] < W-3) & (uv[..., 1] > 2) & (uv[..., 1] < H-3) & front; hide = cv2.remap(cv2.dilate(tree_mask.astype(np.uint8), np.ones((11, 11)))*255, uv[..., 0], uv[..., 1], cv2.INTER_LINEAR) > 20
    t = cv2.remap(bg, uv[..., 0], uv[..., 1], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT); ismat = (gx < -.115) & (gy < .315); rng = np.random.default_rng(0)
    noise = cv2.GaussianBlur(rng.standard_normal((n, n)).astype(np.float32), (0, 0), 2.); noise = (noise/noise.std()*3.)[..., None]; dots = (np.mod(gx, .025)-.0125)**2+(np.mod(gy, .025)-.0125)**2 < .0034**2
    syn = np.zeros((n, n, 3), np.float32); hsv = cv2.cvtColor(t, cv2.COLOR_BGR2HSV); base = {}
    for reg, dflt in ((ismat, (104, 110, 112)), ((~ismat) & (gx >= -.115), (150, 100, 50)), ((~ismat) & (gx < -.115), (95, 80, 62))):
        ok = seen & ~hide & reg & (t.max(2) < 215); q = cv2.resize(t, (n//8, n//8), interpolation=cv2.INTER_AREA); k = cv2.resize(ok.astype(np.float32), (n//8, n//8), interpolation=cv2.INTER_AREA) > .99
        if k.sum() > 50:
            f = cv2.resize(smooth_fill(q, k.astype(np.float32), 3), (n, n), interpolation=cv2.INTER_LINEAR); md = np.median(t[ok], 0); f = .5*f+.5*md
        else:
            f = np.full((n, n, 3), dflt, np.float32)
        syn[reg] = f[reg]
    syn = np.where((dots & ~ismat)[..., None], syn*.4, syn)+np.where(ismat[..., None], noise, noise*.5); edge = ((np.abs(gx+.74) < .0012) | (np.abs(gy-.01) < .0012) | (np.abs(gx+1.35) < .0012)) & ismat; syn = np.where(edge[..., None], syn*.6, syn)
    w = cv2.erode((seen & ~hide).astype(np.uint8), np.ones((7, 7))).astype(np.float32); w = cv2.GaussianBlur(w, (0, 0), 3)[..., None]*(seen & ~hide)[..., None]; return np.clip(t*w+syn*(1-w), 0, 255).astype(np.uint8), lo, hi


# ---------------------------------------------------------------- MuJoCo scene for drawing
def fmt(a):
    return ' '.join('%.5g' % v for v in np.ravel(a))


def mesh_xml(name, T):
    v, inv = np.unique(np.round(T.reshape(-1, 3), 6), axis=0, return_inverse=True); f = inv.reshape(-1, 3); f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]
    return f'<mesh name="{name}" inertia="shell" vertex="{fmt(v)}" face="{" ".join(map(str, f.ravel()))}"/>'


def fix(T):
    """outward orientation when the part is convex, unchanged otherwise"""
    o = mk.outward(T); return o


def body_poses(sim, k):
    """world pose of every drawn body in frame k"""
    n = sim['names']; o = {a: (sim['X'][k][i], sim['R'][k][i]) for i, a in enumerate(n)}
    x, R = o['arm0']; Rx = np.array([[1, 0, 0], [0, 0, -1.], [0, 1, 0]])                               # joint 2 housing turns with joint 1 only
    o['arm0y'] = (o['arm1'][0], R@Rx); return o


NOVEL = dict(eye=(-1.36, -.10, .40), at=(-.50, -.27, .13), fovy=42.)


def look(eye, at):
    eye, at = np.array(eye, float), np.array(at, float); z = eye-at; z /= np.linalg.norm(z); x = np.cross([0, 0, 1.], z); x /= np.linalg.norm(x); return eye, np.stack([x, np.cross(z, x), z], 1)


class GLScene:
    def __init__(s, p, sim, tree_pose, tex, size=(1280, 720)):
        import mujoco; s.mj = mujoco; parts = moving_parts(p); s.names = sorted({n for n, *_ in parts}); A = []; B = []; mats = {}; png = lambda a: cv2.imencode('.png', a)[1].tobytes(); im, lo, hi = tex
        for i, (n, T, c, sp) in enumerate(parts):
            A.append(mesh_xml(f'm{i}', T if n == 'mug' else fix(T))); mats.setdefault((tuple(c), sp), f'mat{len(mats)}')
        for (c, sp), nm in mats.items():
            A.append(f'<material name="{nm}" rgba="{fmt(c)} 1" specular="{sp}" shininess=".5" reflectance="0" emission="{.12 if c[2] < .6*max(c) and max(c) > .7 else (.10 if min(c) > .9 else 0)}"/>')
        for n in s.names:
            B.append(f'<body name="{n}" mocap="true">'+''.join(f'<geom type="mesh" mesh="m{i}" material="{mats[(tuple(c), sp)]}"/>' for i, (nn, T, c, sp) in enumerate(parts) if nn == n)+'</body>')
        for i, T in enumerate(tree_parts(p)):
            A.append(mesh_xml(f't{i}', mk.outward(T)))
        A.append('<texture name="wood" type="cube" file="wood.png"/><material name="wood" texture="wood" texuniform="true" texrepeat="1 1" specular=".15" shininess=".3"/><texture name="mat" type="2d" file="mat.png"/><material name="table" texture="mat" texrepeat="1 1" specular=".05" shininess=".1"/>')
        rng = np.random.default_rng(1); g = np.linspace(0, 1, 256)[None, :]*30; w = np.sin(g+1.2*cv2.GaussianBlur(rng.standard_normal((256, 256)).astype(np.float32), (0, 0), sigmaX=6, sigmaY=40)*18); wood = np.clip(np.array(WOOD)[::-1]*255*(1+.045*w[..., None]), 0, 255).astype(np.uint8)
        tx, ty = tree_pose[:2]; zt = p['zt']; c = (lo+hi)/2; h = (hi-lo)/2; pol = TABLE-c
        A.append(f'<mesh name="top" inertia="shell" vertex="{fmt(np.r_[np.c_[pol, np.zeros(len(pol))], np.c_[pol, np.full(len(pol), -.03)]])}" texcoord="{fmt(np.r_[(TABLE-lo)/(hi-lo), (TABLE-lo)/(hi-lo)])}" face="{" ".join(str(v) for v in self_faces(len(pol)))}"/>')
        eye, R = look(NOVEL['eye'], NOVEL['at']); Rc = RC.T@np.diag([1, -1, -1.]); Cc = -RC.T@TC; s.cam = {}
        xml = (f'<mujoco><compiler angle="radian"/><option gravity="0 0 0"/><size memory="32M"/><visual><global offwidth="{size[0]}" offheight="{size[1]}"/><quality shadowsize="2048" offsamples="4"/><headlight ambient=".50 .50 .50" diffuse=".24 .24 .24" specular=".05 .05 .05"/><map znear=".02" zfar="30"/></visual>'
               f'<asset><texture name="sky" type="skybox" builtin="gradient" rgb1=".78 .80 .82" rgb2=".62 .64 .66" width="64" height="64"/>'+''.join(A)+'</asset><worldbody>'
               ''+''.join(f'<light pos="{-.55-1.6*a} {-.2-1.6*b} 1.6" dir="{a} {b} -1" directional="true" castshadow="true" diffuse=".068 .068 .066" specular=".07 .07 .07"/>' for a, b in ((.28, -.22), (.52, -.14), (.04, -.30), (.20, .02), (.36, -.46)))+'<light pos=".3 -1.6 2.6" dir="-.35 .6 -1" directional="true" castshadow="false" diffuse=".12 .12 .12" specular=".05 .05 .05"/>'
               f'<camera name="rec" pos="{fmt(Cc)}" quat="{fmt(quat(Rc))}" resolution="{W} {H}" sensorsize=".064 .036" focalpixel="{CAM["f"]} {CAM["f"]}" principalpixel="{W/2-CAM["cx"]-.5} {CAM["cy"]+.5-H/2}"/><camera name="nov" pos="{fmt(eye)}" quat="{fmt(quat(R))}" fovy="{NOVEL["fovy"]}"/>'
               f'<geom name="top" type="mesh" mesh="top" material="table" pos="{c[0]} {c[1]} {zt}"/><geom name="floor" type="plane" size="6 6 .1" pos="0 0 -.85" rgba=".63 .64 .65 1"/>'
               f'<body name="tree" pos="{tx} {ty} {zt}" quat="{fmt(quat(pose_rot(tree_pose)))}">'+''.join(f'<geom type="mesh" mesh="t{i}" material="wood"/>' for i in range(len(tree_parts(p))))+'</body>'+''.join(B)+'</worldbody></mujoco>')
        s.m = mujoco.MjModel.from_xml_string(xml, {'wood.png': png(np.tile(wood, (1, 1, 1))), 'mat.png': png(im)}); s.d = mujoco.MjData(s.m); s.r = mujoco.Renderer(s.m, size[1], size[0]); s.size = size
        s.mid = {n: s.m.body(n).mocapid[0] for n in s.names}; mv = [s.m.body(n).id for n in s.names]; s.moving = np.isin(s.m.geom_bodyid, mv); s.opt = mujoco.MjvOption(); s.m.geom_group[s.moving] = 1

    def quality(s, q):
        """0: 1280x720 with 5 shadow lights, 1: 640x360, 2: 640x360 with one light"""
        if q >= 1 and s.size != (W, H):
            s.r.close(); s.size = (W, H); s.r = s.mj.Renderer(s.m, H, W)
        if q >= 2 and s.m.light_active[1]:
            s.m.light_active[1:5] = 0; s.m.light_diffuse[0] *= 5; s.m.light_specular[0] *= 5

    def pose(s, sim, k):
        o = body_poses(sim, k)
        for n in s.names:
            s.d.mocap_pos[s.mid[n]] = o[n][0]; s.d.mocap_quat[s.mid[n]] = quat(o[n][1])
        s.mj.mj_forward(s.m, s.d)

    def draw(s, cam, seg=False, moving=True):
        s.opt.geomgroup[1] = 1 if moving else 0
        if seg:
            s.r.enable_segmentation_rendering()
        s.r.update_scene(s.d, cam, s.opt); a = s.r.render().copy()
        if seg:
            s.r.disable_segmentation_rendering(); g = a[..., 0]; return (g >= 0) & s.moving[np.clip(g, 0, None)] & (a[..., 1] == int(s.mj.mjtObj.mjOBJ_GEOM))
        return a


def self_faces(n):
    f = []
    for i in range(1, n-1):
        f += [0, i, i+1, n, n+i+1, n+i]
    for i in range(n):
        j = (i+1) % n; f += [i, n+i, n+j, i, n+j, j]
    return f


# ---------------------------------------------------------------- software fallback
def soft_frame(parts, sim, k, cam, bg, ss=2):
    """painter's algorithm with flat shading; cam = (R world->cv, t, f, cx, cy)"""
    Rw, t, f, cx, cy = cam; o = body_poses(sim, k) if sim is not None else {}; T3 = []; C = []; L = np.array([-.35, .15, .92]); L /= np.linalg.norm(L)
    for n, T, c, _ in parts:
        X, R = o[n] if n in o else (np.zeros(3), np.eye(3)); P = T@R.T+X; N = np.cross(P[:, 1]-P[:, 0], P[:, 2]-P[:, 0]); l = np.linalg.norm(N, axis=1); g = l > 1e-12; P, N = P[g], N[g]/l[g, None]; q = P@Rw.T+t; s = np.sign(np.einsum('ij,ij->i', N, (-Rw.T@t)-P[:, 0])); N = N*s[:, None]
        T3.append(q); C.append(np.clip(np.array(c)[::-1]*255*(.55+.5*np.clip(N@L, 0, 1))[:, None], 0, 255))
    q = np.concatenate(T3); C = np.concatenate(C); g = q[..., 2].min(1) > .05; q, C = q[g], C[g]; uv = np.stack([f*q[..., 0]/q[..., 2]+cx, f*q[..., 1]/q[..., 2]+cy], -1); im = cv2.resize(bg, None, fx=ss, fy=ss, interpolation=cv2.INTER_LINEAR)
    P = np.round(((uv+.5)*ss-.5)*16).astype(np.int64); g = (np.abs(P) < 2**20).all((1, 2)); P = P[g].astype(np.int32); C = C[g]
    for i in np.argsort(-q[g][..., 2].mean(1)):
        cv2.fillConvexPoly(im, P[i], C[i].tolist(), cv2.LINE_AA, 4)
    return cv2.resize(im, (bg.shape[1], bg.shape[0]), interpolation=cv2.INTER_AREA)


def writer(path):
    w = imageio_ffmpeg.write_frames(path, (W, H), fps=10, codec='libx264', quality=None, macro_block_size=1, output_params=['-crf', '16', '-preset', 'medium', '-threads', '1'], pix_fmt_in='bgr24', pix_fmt_out='yuv420p'); w.send(None); return w


def robot_mask0(p, sim):
    parts = [(n, mk.subdivide(T, .05), c, s) for n, T, c, s in moving_parts(p) if n != 'mug']; a = soft_frame([(n, T, (1, 1, 1), 0) for n, T, *_ in parts], sim, 0, (RC, TC, CAM['f'], CAM['cx'], CAM['cy']), np.zeros((H, W, 3), np.uint8)); return a.max(2) > 40


def render(p, sim, first, mask0, tree_pose, OUT, frames=None, t0=None, budget=420.):
    """budget: seconds after t0 by which the videos should be ready; the drawing quality is lowered if the machine is too slow for it"""
    t0 = time.time() if t0 is None else t0
    bg = clean_background(first, mask0, robot_mask0(p, sim)); n = len(sim['X']); ks = range(n) if frames is None else frames; from fit import wood_mask; tex = table_texture(bg, wood_mask(first))
    wc, wn = writer(os.path.join(OUT, 'camera.mp4')), writer(os.path.join(OUT, 'novel.mp4'))
    try:
        S = GLScene(p, sim, tree_pose, tex); gl = True
    except Exception as e:
        print('no GL renderer (%s), using the software one' % str(e)[:200], flush=True); gl = False
    if gl:
        small = lambda a: cv2.resize(a, (W, H), interpolation=cv2.INTER_AREA)

        def still():
            """the scene without the moving bodies: reference for their shadows"""
            S.pose(sim, 0); return S.draw('rec', moving=False).astype(np.float32).mean(2)

        def frame(k):
            S.pose(sim, k); c = S.draw('rec').astype(np.float32); fg = S.draw('rec', seg=True); a = fg.astype(np.float32); ratio = np.where(fg, 1., np.clip((c.mean(2)+4)/(st+4), .3, 1.05)).astype(np.float32); w0 = small(1-a); ra = small(ratio*(1-a))/np.maximum(w0, 1e-3); ra = np.where(w0 < 1e-3, 1, ra); ra = 1-.8*(1-cv2.GaussianBlur(ra.astype(np.float32), (0, 0), 4.))
            al = small(a)[..., None]; col = small(c[..., ::-1]*a[..., None]); out = bg.astype(np.float32)*ra[..., None]*(1-al)+col; nv = small(S.draw('nov').astype(np.float32))[..., ::-1]
            return [np.ascontiguousarray(np.clip(v+.5, 0, 255).astype(np.uint8)) for v in (out, nv)]
        st = still(); q = 0; frame(ks[0]); i = 0; ks = list(ks); took = []
        while i < len(ks):
            if len(took) > 1:                                                                         # on a slow machine draw more simply
                per = float(np.mean(took[-12:]))
                if time.time()-t0+per*(len(ks)-i) > budget*(1+.05*q) and q < 2:
                    q += 1; S.quality(q); st = still(); took = []; print('slow machine: %.1f s per frame, drawing quality %d' % (per, q), flush=True)
            t1 = time.time(); a, b = frame(ks[i]); wc.send(a); wn.send(b); i += 1; took.append(time.time()-t1)
    else:
        parts = [(n_, mk.subdivide(T, .03), c, s) for n_, T, c, s in moving_parts(p)]; Rt = pose_rot(tree_pose); tr = [('_t', mk.subdivide(T, .03)@Rt.T+np.array([tree_pose[0], tree_pose[1], p['zt']]), WOOD, 0) for T in tree_parts(p)]
        eye, R = look(NOVEL['eye'], NOVEL['at']); Rn = (R@np.diag([1, -1, -1.])).T; tn = -Rn@eye; fn = H/2/np.tan(np.radians(NOVEL['fovy'])/2); im, lo, hi = tex; m = im.shape[0]
        ph = np.array([[lo[0], lo[1]], [hi[0], lo[1]], [hi[0], hi[1]], [lo[0], hi[1]]]); q = np.c_[ph, np.full(4, p['zt'])]@Rn.T+tn; u, v = np.meshgrid(np.arange(W), np.arange(H)); d = np.stack([(u-W/2)/fn, (v-H/2)/fn, np.ones_like(u, float)], -1)@Rn; s_ = (p['zt']-eye[2])/np.where(np.abs(d[..., 2]) < 1e-6, -1e-6, d[..., 2]); X = eye+d*s_[..., None]
        mu, mv = (X[..., 0]-lo[0])/(hi[0]-lo[0])*(m-1), (X[..., 1]-lo[1])/(hi[1]-lo[1])*(m-1); nb = cv2.remap(im, mu.astype(np.float32), mv.astype(np.float32), cv2.INTER_LINEAR, borderValue=(165, 163, 160)); ins = cv2.pointPolygonTest; nb[(s_ < 0)] = (190, 188, 185)
        for k in ks:
            wc.send(np.ascontiguousarray(soft_frame(parts, sim, k, (RC, TC, CAM['f'], CAM['cx'], CAM['cy']), bg))); wn.send(np.ascontiguousarray(soft_frame(parts+tr, sim, k, (Rn, tn, fn, W/2, H/2), nb)))
    wc.close(); wn.close()
