"""camera.mp4 (the recorded camera) and novel.mp4 (another viewpoint) from one finished simulation run."""
import os
os.environ.setdefault('MUJOCO_GL', 'egl')
import numpy as np, cv2, mujoco, imageio_ffmpeg
import model as M, plate as PL, look as LK
from model import P, CAM_R, CAM_T, CAM_F, project, pixel_rays

W, H = 640, 480
LIGHT = np.array([.90, .06, 2.3])


def elbow(side, J):
    """wrist centre and elbow of the arm (axes of joints 3 and 4), only drawn"""
    x = np.array(M.CAL['fk'][side]); from scipy.spatial.transform import Rotation as R
    Rm = R.from_rotvec(x[3:6]).as_matrix(); p = x[:3].copy(); A = []
    for k in range(6):
        w = x[6 + 6 * k:9 + 6 * k]; w = w / np.linalg.norm(w); A.append((p.copy(), Rm @ w)); Rm = Rm @ R.from_rotvec(w * J[k]).as_matrix(); p = p + Rm @ x[9 + 6 * k:12 + 6 * k]
    def near(a, b):      # point of line a closest to line b
        (p, u), (q, v) = a, b; n = p - q; B = u @ v; t = (B * (v @ n) - u @ n) / max(1 - B * B, 1e-6); return p + t * u
    return near(A[3], A[4]), near(A[3], A[2]), near(A[1], A[0])


class View:
    """one camera: pose (R columns = right, down, forward), focal length"""
    def __init__(s, name, R, t, f): s.name, s.R, s.t, s.f = name, R, t, f

    def xml(s):
        a = np.r_[s.R[:, 0], -s.R[:, 1]]
        return f'<camera name="{s.name}" pos="{s.t[0]} {s.t[1]} {s.t[2]}" xyaxes="{" ".join("%.6f" % c for c in a)}" fovy="{np.degrees(2 * np.arctan(H / 2 / s.f)):.5f}"/>'

    def rays(s, w, h, k):
        v, u = np.mgrid[:h, :w]; d = np.stack([((u + .5) / k - .5 - 320) / s.f, ((v + .5) / k - .5 - 240) / s.f, np.ones((h, w))], -1); return d @ s.R.T


def look_at(eye, target):
    z = np.array(target, float) - eye; z /= np.linalg.norm(z); x = np.cross(z, [0, 0, 1.]); x /= np.linalg.norm(x); return np.stack([x, np.cross(z, x), z], 1)


def net_layer(o_pos, o_mat, view, depth, k, p):
    """white hexagonal net of the racket: coverage and shade per pixel (analytic plane, depth-tested)"""
    h, w = depth.shape; d = view.rays(w, h, k); n = o_mat[:, 2]; c = o_pos + n * p['net_z'] + n * .003
    t = ((c - view.t) @ n) / np.where(np.abs(d @ n) < 1e-6, 1e-6, d @ n); X = (view.t + d * t[..., None] - o_pos) @ o_mat; r = np.hypot(X[..., 0], X[..., 1])
    ok = (t > 0) & (r < p['rim_R'] - .004) & (t < depth + .001); a = np.zeros((h, w), np.float32); pitch = .0047
    x, y = X[ok][:, 1] / pitch, X[ok][:, 0] / pitch * 2 / np.sqrt(3); row = np.round(y); xr = x - .5 * (row % 2)     # hexagonal lattice of round holes
    best = np.full(len(x), 9.)
    for dy in (-1, 0, 1):
        rr = row + dy; ofs = .5 * (rr % 2); cx = np.round(x - ofs) + ofs; best = np.minimum(best, np.hypot(x - cx, (y - rr) * np.sqrt(3) / 2))
    px = t[ok] / (view.f * k) / pitch; ang = np.abs(d[ok] @ n) / np.linalg.norm(d[ok], axis=1); e = np.clip((best - .325) / (px * 1.0 / np.maximum(ang, .35)) + .5, 0, 1); far = np.clip((px - .22) / .3, 0, 1)
    a[ok] = e * (1 - far) + .61 * far
    return a


class RayRenderer:
    """stand-in for mujoco.Renderer where no OpenGL is available: ray casting, simple shading"""
    def __init__(s, m, h, w): s.m, s.h, s.w, s.mode = m, h, w, 'rgb'

    def update_scene(s, d, cam, opt):
        i = s.m.camera(cam).id; f = s.h / 2 / np.tan(np.radians(s.m.cam_fovy[i]) / 2); A = d.cam_xmat[i].reshape(3, 3); q = 2; v, u = np.mgrid[:s.h:q, :s.w:q] + (q - 1) / 2
        r = (np.stack([(u + .5 - s.w / 2) / f, -(v + .5 - s.h / 2) / f, -np.ones_like(u)], -1) @ A.T).reshape(-1, 3); L = np.linalg.norm(r, axis=1); r = r / L[:, None]; n = len(r); g = np.zeros(n, np.int32); t = np.zeros(n)
        mujoco.mj_multiRay(s.m, d, d.cam_xpos[i], r.ravel(), opt.geomgroup, 1, -1, g, t, None, n, 20.); t = np.where(g < 0, 1e3, t)
        D = (t / L).reshape(u.shape); X = (d.cam_xpos[i] + r * t[:, None]).reshape(*u.shape, 3); N = np.cross(np.gradient(X, axis=1), np.gradient(X, axis=0)); N /= np.linalg.norm(N, axis=-1, keepdims=True) + 1e-12
        l = LIGHT - X; l /= np.linalg.norm(l, axis=-1, keepdims=True); sh = .42 + .62 * np.abs((N * l).sum(-1)); G = g.reshape(u.shape); c = s.m.geom_rgba[np.maximum(G, 0), :3] * sh[..., None] * 255 * (G >= 0)[..., None]
        up = lambda a: np.repeat(np.repeat(a, q, 0), q, 1); s.o = dict(rgb=up(np.clip(c, 0, 255).astype(np.uint8)), seg=np.stack([up(G)] * 2, -1), dep=up(D))

    def render(s): return s.o[s.mode]
    def enable_segmentation_rendering(s): s.mode = 'seg'
    def enable_depth_rendering(s): s.mode = 'dep'
    def disable_segmentation_rendering(s): s.mode = 'rgb'
    disable_depth_rendering = disable_segmentation_rendering


class Renderer:
    def __init__(s, o, img, ball, rack, xy, hands_uv):
        p = o['p']; s.p, s.o = p, o; L = LK.Look(); r = L; V = {k: LK.hand_looks(L, k) for k in ('left', 'right')}
        s.plate, tex, s.full, s.on = PL.make(img, ball, rack, hands_uv); s.gain = .5 + .5 * 0
        eye = np.array([1.02, -.62, 1.42]); s.cam = View('cam', CAM_R, CAM_T, CAM_F); s.nov = View('nov', look_at(eye, [.665, .035, 1.0]), eye, 560.)
        rk = LK.racket_looks(L, p); red = red_toy(img); world = s.cam.xml() + s.nov.xml() + '<light name="key" pos="%g %g %g" dir="%g %g %g" directional="false" castshadow="true" diffuse=".62 .61 .60" specular=".22 .22 .22" cutoff="70" exponent="1" attenuation="1 0 0"/>' % (*LIGHT, *(np.array([.66, .0, .95]) - LIGHT)) \
            + '<light name="fill" pos=".2 -.3 2" dir=".35 .25 -1" directional="true" castshadow="false" diffuse=".16 .16 .17" specular="0 0 0"/>'
        pr = LK.props(L, red); z = p['table_z']; world += '<body name="props">' + ''.join(pr).replace('group="2"', '').replace('class="vis"', 'class="prop"') + '</body>'
        world += f'<geom name="wtable" type="box" pos="{(PL.X0 + 1.0) / 2 + .0} 0 {z - .02}" size=".9 1.2 .02" class="tab" rgba=".62 .62 .62 1" material="matte"/>'
        look = dict(racket=''.join(rk), left=V['left'], right=V['right'], world=world, asset='<material name="matte" specular="0" shininess="0" reflectance="0"/>' + ''.join(L.assets),
                    visual='<quality shadowsize="4096" offsamples="4"/><headlight ambient=".40 .40 .41" diffuse=".12 .12 .12" specular="0 0 0"/><map znear=".05" zfar="8" shadowclip=".55"/>')
        x = M.scene_xml(p, xy, rack, look).replace('<default class="fin">', '<default class="prop"><geom contype="0" conaffinity="0" group="4" mass="0"/></default><default class="tab"><geom contype="0" conaffinity="0" group="1" mass="0"/></default><default class="fin">')
        s.m = mujoco.MjModel.from_xml_string(x); s.d = mujoco.MjData(s.m); s.k = 2; s.gl = os.environ.get('MUJOCO_GL') != 'disable'
        s.r = mujoco.Renderer(s.m, H * s.k, W * s.k) if s.gl else RayRenderer(s.m, H * s.k, W * s.k)
        if s.gl: s.r.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 1
        s.base = {}; s.bg = {}
        for v in (s.cam, s.nov): s.base[v.name] = s.table_only(v)
        s.gt = s.m.geom('wtable').id; s.bg['nov'] = s.novel_bg(s.nov)

    def opt(s, groups):
        q = mujoco.MjvOption(); q.geomgroup[:] = 0
        for g in groups: q.geomgroup[g] = 1
        return q

    def table_only(s, v):
        s.d.qpos[:] = s.o['qpos'][0]; mujoco.mj_kinematics(s.m, s.d); mujoco.mj_camlight(s.m, s.d); s.r.update_scene(s.d, v.name, s.opt([1])); return cv2.GaussianBlur(s.r.render().astype(np.float32).mean(-1), (0, 0), 3)

    def arm(s, k):
        """fore- and upper arms as plain capsules of the scene"""
        for side in ('left', 'right'):
            w, e, sh = elbow(side, s.o['J'][side][k]); b = s.o['xpos'][k, s.o['model'].body(side[0] + '_base').id]
            for a, c, r, col in ((b, w, .030, (.1, .1, .11, 1)), (w, w + (e - w) * .22, .036, (.12, .12, .13, 1)), (w + (e - w) * .2, e, .037, (.86, .86, .87, 1)), (e, sh, .043, (.86, .86, .87, 1))):
                if np.linalg.norm(c - a) < 1e-3: continue
                S = s.r.scene; g = S.geoms[S.ngeom]; mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.eye(3).ravel(), np.array(col, np.float32)); mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, r, a, c); g.segid = S.ngeom; g.objid = 100000; g.objtype = 0; g.category = int(mujoco.mjtCatBit.mjCAT_DECOR); S.ngeom += 1

    def novel_bg(s, v):
        """table texture seen from the new camera; around it a dark room, a pale wall behind"""
        d = v.rays(W * s.k, H * s.k, s.k); z = s.p['table_z']; t = (z - v.t[2]) / np.minimum(d[..., 2], -1e-4); X = v.t + d * t[..., None]
        mx = ((X[..., 0] - PL.X0) * PL.RES - .5).astype(np.float32); my = ((X[..., 1] - PL.Y0) * PL.RES - .5).astype(np.float32); c = cv2.remap(s.full, my, mx, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT).astype(np.float32)
        on = (X[..., 0] > .47) & (X[..., 0] < .985) & (d[..., 2] < 0); yl, yr = .315, -.300; on &= (X[..., 1] < yl) & (X[..., 1] > yr); a = cv2.GaussianBlur(on.astype(np.float32), (0, 0), 1.)[..., None]
        up = np.clip((d[..., 2:3] / np.linalg.norm(d, axis=-1, keepdims=True) + .62) / .62, 0, 1); fl = np.array([52., 50, 56]) * (1 - up) + np.array([118., 114, 122]) * up
        # cloth hanging over the near edges: the border colours of the cloth, darker
        for ax, edge, lo, hi in ((0, .985, yr, yl), (1, yr, .47, .985)):
            t2 = (edge - v.t[ax]) / np.where(np.abs(d[..., ax]) < 1e-6, 1e-6, d[..., ax]); Y = v.t + d * t2[..., None]; o = Y[..., 1 - ax]; hit = (t2 > 0) & (Y[..., 2] < z) & (Y[..., 2] > z - .11) & (o > lo) & (o < hi)
            q = np.stack([np.full_like(o, edge - .012 if ax == 0 else edge + .012), o] if ax == 0 else [o, np.full_like(o, edge + .012)], -1)
            e = cv2.remap(s.full, ((q[..., 1] - PL.Y0) * PL.RES - .5).astype(np.float32), ((q[..., 0] - PL.X0) * PL.RES - .5).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT).astype(np.float32)
            fl = np.where(hit[..., None], e * (.62 - 2.2 * (z - Y[..., 2:3])), fl)
        return c * a + fl * (1 - a), a

    def frame(s, k, view):
        s.d.qpos[:] = s.o['qpos'][k]; mujoco.mj_kinematics(s.m, s.d); mujoco.mj_camlight(s.m, s.d); nov = view.name == 'nov'; op = s.opt([1, 2, 4] if nov else [1, 2])
        s.r.update_scene(s.d, view.name, op); _ = s.arm(k) if s.gl else 0; rgb = s.r.render()[..., ::-1].astype(np.float32)
        soft = rgb
        if s.gl:      # objects: the shadows thrown on them are blurred, as under the wide real lamp
            s.r.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0; soft = s.r.render()[..., ::-1].astype(np.float32); s.r.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 1
        s.r.enable_segmentation_rendering(); seg = s.r.render()[..., 0].copy(); s.r.disable_segmentation_rendering()
        s.r.enable_depth_rendering(); dep = s.r.render().copy(); s.r.disable_depth_rendering()
        fg = (seg != s.gt) & (dep < 6); fgf = fg.astype(np.float32)
        q = np.clip(rgb.mean(-1) / np.maximum(soft.mean(-1), 1), 0, 1); q = cv2.GaussianBlur(q * fgf, (0, 0), 16) / np.maximum(cv2.GaussianBlur(fgf, (0, 0), 16), 1e-3); obj = soft * (.35 + .65 * q[..., None]) * (np.array([.80, .83, .86]) if not nov else .92)
        sh = np.where(fg, np.nan, rgb.mean(-1) / np.maximum(s.base[view.name], 1)); w = (~fg).astype(np.float32); v0 = np.nan_to_num(sh, nan=0.)
        sh = np.clip(cv2.GaussianBlur(v0 * w, (0, 0), 20) / np.maximum(cv2.GaussianBlur(w, (0, 0), 20), 1e-3), .30, 1.0) ** .65
        if nov: bg, on = s.bg['nov']; bg = bg * (1 - on * (1 - sh[..., None]))
        else:
            if 'cam' not in s.bg: s.bg['cam'] = (cv2.resize(s.plate, (W * s.k, H * s.k), interpolation=cv2.INTER_CUBIC).astype(np.float32), cv2.resize(cv2.GaussianBlur(s.on.astype(np.float32), (0, 0), 2), (W * s.k, H * s.k))[..., None])
            bg, on = s.bg['cam']; bg = bg * (1 - on * (1 - sh[..., None]))
        im = np.where(fg[..., None], obj, bg); j = s.o['racket']
        a = net_layer(s.o['xpos'][k, j], s.o['xmat'][k, j], view, dep, s.k, s.p)[..., None] * .94; white = np.array([236., 232, 230]); im = im * (1 - a) + white * a
        im = cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA)
        if not nov: im = s.distort(im)
        return np.clip(im, 0, 255).astype(np.uint8)

    def distort(s, im):
        if not hasattr(s, 'mp'):
            v, u = np.mgrid[:H, :W]; d = pixel_rays(np.stack([u, v], -1)) @ CAM_R; q = d[..., :2] / d[..., 2:] * CAM_F + np.array([320., 240.]); s.mp = q.astype(np.float32)
        return cv2.remap(im.astype(np.float32), s.mp[..., 0], s.mp[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def red_toy(img):
    """the loose red cylinder moves a little between the videos: find it in the first frame"""
    h = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(int); m = (((h[..., 0] < 8) | (h[..., 0] > 170)) & (h[..., 1] > 150) & (h[..., 2] > 60)).astype(np.uint8); m[:300] = 0; m[:, :470] = 0
    n, _, st, c = cv2.connectedComponentsWithStats(m)
    if n < 2: return 537., 418.
    k = 1 + np.argmax(st[1:, 4]); return float(st[k, 0] + st[k, 2] / 2), float(st[k, 1] + st[k, 3] - st[k, 2] * .42)


def write(path, frames, fps=10):
    w = imageio_ffmpeg.write_frames(path, (W, H), fps=fps, codec='libx264', pix_fmt_in='bgr24', pix_fmt_out='yuv420p', macro_block_size=8, output_params=['-crf', '17', '-threads', '1', '-preset', 'medium']); w.send(None)
    for f in frames: w.send(np.ascontiguousarray(f))
    w.close()


def hands_first(o):
    """outlines of the hands in the first frame"""
    m = o['model']; a = np.linspace(0, 2 * np.pi, 12, endpoint=False); S = np.array([[np.cos(u) * np.cos(v), np.sin(u) * np.cos(v), np.sin(v)] for u in a for v in (-1.2, -.5, .5, 1.2)]); out = []
    for g in range(m.ngeom):
        n = m.geom(g).name; h = m.geom_size[g]
        if n[:2] not in ('l_', 'r_'): continue
        X = np.vstack([S * h[0] + [0, 0, h[1]], S * h[0] - [0, 0, h[1]]]) if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CAPSULE else np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * h
        uv, z = project(X @ o['gmat'][0, g].T + o['gpos'][0, g])
        if z.min() > .05: out.append(uv)
    return out


def render(o, img, ball, rack, xy, out):
    R = Renderer(o, img, ball, rack, xy, hands_first(o)); n = len(o['xpos'])
    write(os.path.join(out, 'camera.mp4'), (R.frame(k, R.cam) for k in range(n)))
    write(os.path.join(out, 'novel.mp4'), (R.frame(k, R.nov) for k in range(n)))
