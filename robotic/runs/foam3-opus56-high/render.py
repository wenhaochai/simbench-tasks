"""Pictures of the simulated scene: camera view and a second viewpoint. Own ray caster, two lamps with shadow maps.
The still background is the first frame of the case itself, with the moving things painted out."""
import numpy as np, cv2
from scipy.spatial.transform import Rotation as Rot
from scene import Camera, Solid, box, foam_parts, foam_world, robot_parts, link_frames, cast, real_camera, W_IMG, H_IMG

LIGHTS = [(np.array([.89, .09, 1.01]), 1.0), (np.array([-.02, .55, 1.15]), .55)]
RAILS = [box(-.045, -.02, -.36, .37, -.025, 0), box(.018, .043, -.36, .37, -.025, 0),
         box(.84, .865, -.36, .37, -.025, 0), box(.905, .93, -.36, .38, -.025, 0),
         box(-.045, .93, .352, .377, -.025, 0), box(-.1, 1., -.385, -.36, -.025, 0)]
COL = dict(finger=(26, 26, 22), cam1=(30, 30, 26), cam2=(30, 30, 26), body=(36, 36, 31), neck=(18, 18, 16), wrist6=(28, 28, 24), wrist5=(50, 49, 43), wrist4=(25, 25, 22),
           motor4=(36, 36, 32), motor3=(40, 40, 36), motor2=(30, 30, 27), fore=(28, 28, 25), fore2=(26, 26, 23), upper=(22, 25, 26), base1=(24, 24, 22), base0=(20, 20, 18))
TX, TY = (-.16, 1.08), (-.36, .42); RES = .002       # table patch covered by the wood map


def look_at(pos, target, f, scale):
    pos, target = np.array(pos, float), np.array(target, float); z = target - pos; z /= np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1.]); x /= np.linalg.norm(x); y = np.cross(z, x)
    return Camera(np.stack([x, y, z]), pos, f, W_IMG / 2, H_IMG / 2, scale=scale)


class Shadow:
    """depth map seen from a lamp"""
    def __init__(s, pos):
        s.cam = look_at(pos, [.45, -.02, 0.], 560, .9); s.pos = pos
    def update(s, solids):
        s.z = np.full((s.cam.h, s.cam.w), 1e9, np.float32); ib = np.zeros(s.z.shape, np.int8); cast(s.cam, solids, s.z, ib)
    def lit(s, X, bias=.006):
        uv, z = s.cam.project(X)
        u = np.rint(uv).astype(int); ok = (u[..., 0] >= 0) & (u[..., 1] >= 0) & (u[..., 0] < s.cam.w) & (u[..., 1] < s.cam.h) & (z > .05)
        d = np.where(ok, s.z[np.clip(u[..., 1], 0, s.cam.h - 1), np.clip(u[..., 0], 0, s.cam.w - 1)], 1e9)
        return (z < d + bias).astype(np.float32)


class Renderer:
    def __init__(s, P, first, foam0, q0, ss=2):
        s.P, s.ss = P, ss; s.tz = P['table_z']
        s.foam = [Solid(V) for V in foam_parts(P)]
        s.rob = [(side, l, Solid(V), n) for side in ('left', 'right') for l, V, n in robot_parts(P, side)]
        s.rails = [Solid(V).world(np.eye(3), np.zeros(3)) for V in RAILS]
        s.shadow = [Shadow(p) for p, _ in LIGHTS]
        s.cam1 = real_camera(P); s.cam = real_camera(P, ss)
        s.nov = look_at([.02, -.98, .62], [.46, -.0, .06], 520, ss)
        s.make_plate(first, foam0, q0)

    def solids(s, foam, q, i):
        F = {side: link_frames(s.P, side, q[side][i:i + 1]) for side in ('left', 'right')}
        so = [S.world(F[side][l][0][0], F[side][l][1][0]) for side, l, S, n in s.rob]
        col = [tuple(np.array(COL.get(n, (40, 40, 38))) * (.66, .6, .4)) for _, _, _, n in s.rob]; moving = [l >= 2 for _, l, _, _ in s.rob]
        fo = foam_world(s.P, s.foam, *foam, q['flap'][i] if 'flap' in q else 0.)
        return so, col, moving, fo

    def table_hit(s, cam):
        D = cam.rays; t = (s.tz - cam.c[2]) / np.minimum(D[..., 2], -1e-4); return cam.c + D * t[..., None], t

    def make_plate(s, img, foam0, q0):
        so, col, mov, fo = s.solids(foam0, q0, 0); c = s.cam1
        zb = np.full((c.h, c.w), 1e9, np.float32); ib = np.zeros((c.h, c.w), np.int8)
        cast(c, [w for w, m in zip(so, mov) if m] + fo, zb, ib, ids=[1] * (sum(mov) + len(fo)))
        hid = cv2.dilate((ib == 1).astype(np.uint8), np.ones((9, 9), np.uint8))
        X, t = s.table_hit(c); on = (X[..., 0] > TX[0] + .02) & (X[..., 0] < TX[1] - .04) & (X[..., 1] > -.35) & (X[..., 1] < .37)
        zr = np.full((c.h, c.w), 1e9, np.float32); ir = np.zeros((c.h, c.w), np.int8); cast(c, s.rails, zr, ir, ids=[1] * len(s.rails)); rail = ir == 1
        # cables: thin dark things over the wood close to the arms
        dark = (img.max(2) < 75) & on & ~cv2.dilate(rail.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool) & (cv2.dilate(hid, np.ones((61, 61), np.uint8)) > 0)
        hid = (hid | cv2.dilate(dark.astype(np.uint8), np.ones((5, 5), np.uint8))).astype(bool)
        # wood map
        gx = np.arange(TX[0], TX[1], RES); gy = np.arange(TY[1], TY[0], -RES); G = np.stack([*np.meshgrid(gx, gy), np.full((len(gy), len(gx)), s.tz)], -1)
        uv, _ = c.project(G); uv = uv.astype(np.float32); s.gx, s.gy = gx, gy
        tex = cv2.remap(img, uv[..., 0], uv[..., 1], cv2.INTER_LINEAR).astype(np.float32)
        bad = cv2.remap((hid | cv2.dilate(rail.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool) | ~on).astype(np.float32), uv[..., 0], uv[..., 1], cv2.INTER_LINEAR, borderValue=1) > .01
        for sh in s.shadow: sh.update([w for w, m in zip(so, mov) if m] + fo)
        sh0 = np.zeros(bad.shape, bool)
        for sh, r in zip(s.shadow[:1], (27,)): sh0 |= cv2.dilate((sh.lit(G) < .5).astype(np.uint8), np.ones((r, r), np.uint8)) > 0
        inner = (G[..., 0] > .055) & (G[..., 0] < .83) & (G[..., 1] > -.345) & (G[..., 1] < .345)
        # wood = smooth lamp light (bright pixels count more: they are not in a shadow) x plank detail
        gray = tex.max(2) / 255
        def smooth(m, ks):
            out = 0; a = 1
            for k in ks:
                w = cv2.GaussianBlur(m, (0, 0), k)[..., None]; v = cv2.GaussianBlur(tex * m[..., None], (0, 0), k) / (w + 1e-6)
                c = np.clip(w / (m.max() * .15), 0, 1) if k != ks[-1] else 1; out = out + a * c * v; a = a * (1 - c)
            return out
        ok = ~bad & inner
        L = smooth((ok & ~sh0) * gray ** 3, (25, 50, 110, 300)); L = cv2.GaussianBlur(L, (0, 0), 10)
        loc = smooth(ok.astype(np.float32), (12, 40, 300)); src = ok & ~sh0
        det = np.clip(tex / np.maximum(loc, 8), .8, 1.22); hole = ~src; H, wd = tex.shape[:2]
        rng = np.random.default_rng(5); proc = np.ones_like(tex)      # hidden wood: butcher-block staves along x with fine grain
        warm = np.array([1.35, 1.0, .75])                              # darker staves are redder
        for r in range(0, H, 21):
            c = -int(rng.integers(0, 200))
            while c < wd:
                ln = int(rng.integers(110, 300)); g = rng.normal(0, .055)
                proc[r:r + 21, max(c, 0):max(c + ln, 0)] = 1 + g * warm if g < 0 else 1 + .6 * g
                proc[r:r + 21, max(c, 0):max(c + 1, 0)] *= .95; c += ln
            proc[r:r + 1] *= .96
        gr = cv2.GaussianBlur(rng.normal(0, 1, (H, wd)).astype(np.float32), (0, 0), sigmaX=28, sigmaY=.9); proc *= (1 + .022 * gr / gr.std())[..., None]
        det[hole] = cv2.GaussianBlur(proc.astype(np.float32), (0, 0), .7)[hole]
        wood = np.clip(L * det, 0, 255); keep = cv2.GaussianBlur(cv2.erode((~bad & ~sh0).astype(np.float32), np.ones((9, 9), np.uint8)), (0, 0), 3)[..., None]
        s.wood = tex * keep + wood * (1 - keep)
        # camera plate: the real picture, repaired only where the robot, the box or their shadows were
        mx = ((X[..., 0] - gx[0]) / RES).astype(np.float32); my = ((gy[0] - X[..., 1]) / RES).astype(np.float32)
        W = cv2.remap(s.wood, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        dirty = (hid | (cv2.remap(sh0.astype(np.float32), mx, my, cv2.INTER_LINEAR) > .3)) & on
        s.on = on & ~rail
        off = hid & ~on
        plate = cv2.inpaint(img, (off | cv2.dilate(off.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)).astype(np.uint8), 7, cv2.INPAINT_TELEA).astype(np.float32)
        dirty = cv2.dilate(dirty.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0; near = cv2.dilate(rail.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        a = cv2.GaussianBlur((dirty & on & (~near | hid)).astype(np.float32), (0, 0), 1.2)[..., None]
        plate = plate * (1 - a) + W * a
        rc = np.full(plate.shape, 34., np.float32) * (1 - .25 * ((X[..., :1] * 700).astype(int) % 9 == 0)); m = rail & hid & on; plate[m] = rc[m]
        s.plate = plate; s.railmask = rail
        s.wire = [('left', [(-.12, .02, .05), (-.16, .03, .10), (-.13, -.03, .11), (-.09, -.08, .07), (-.06, -.10, .02)]),
                  ('right', [(-.10, -.03, .045), (-.07, -.08, .07), (-.10, -.13, .08), (-.16, -.09, .09), (-.20, -.02, .07)])]

    def shade(s, X, N, base, spec, lit, eye, amb=None):
        out = base * (amb if amb is not None else .42)
        for (p, w), v in zip(LIGHTS, lit):
            l = p - X; l /= np.linalg.norm(l, axis=-1, keepdims=True); nl = np.maximum((l * N).sum(-1), 0)
            h = l + eye; h /= np.linalg.norm(h, axis=-1, keepdims=True); sp = np.maximum((h * N).sum(-1), 0) ** 24
            out = out + (base * (.75 * w * nl * v)[:, None]) + spec * (sp * v * w)[:, None]
        return out

    def objects(s, cam, frame, so, col, fo, extra=()):
        """draw all solids over `frame` (float image at cam resolution)"""
        al = so + fo + list(extra); zb = np.full((cam.h, cam.w), 1e9, np.float32); ib = np.full((cam.h, cam.w), -1, np.int16); nb = np.zeros((cam.h, cam.w, 3), np.float32)
        cast(cam, al, zb, ib, nb)
        m = ib >= 0; k = ib[m]; X = cam.c + cam.rays[m] * zb[m][:, None]; N = nb[m]
        base = np.array([c for c in col] + [(236, 230, 214)] * len(fo) + [(34, 34, 34)] * len(extra), np.float32)[k]
        isf = (k >= len(so)) & (k < len(so) + len(fo)); spec = np.where(isf[:, None], 0, 34.).astype(np.float32)
        eye = -cam.rays[m]; eye = eye / np.linalg.norm(eye, axis=1, keepdims=True)
        lit = [sh.lit(X + N * .004) for sh in s.shadow]
        c = s.shade(X, N, base, spec, lit, eye, np.where(isf[:, None], np.array([.72, .64, .49], np.float32), .42))

        frame[m] = c
        return ib, zb

    def wires(s, cam, img, zb, q, i, scale):
        for side, pts in s.wire:
            R, p = link_frames(s.P, side, q[side][i:i + 1])[6]; from scipy.interpolate import CubicSpline
            A = np.array(pts) + np.array([.1475, 0, 0]); u = np.linspace(0, 1, len(A)); C = CubicSpline(u, A)(np.linspace(0, 1, 40)) @ R[0].T + p[0]
            uv, z = cam.project(C)
            for a, b, zz in zip(uv[:-1], uv[1:], z):
                x, y = int(a[0]), int(a[1])
                if 0 <= x < cam.w and 0 <= y < cam.h and zb[y, x] > zz - .01:
                    cv2.line(img, (int(a[0] * 16), int(a[1] * 16)), (int(b[0] * 16), int(b[1] * 16)), (40, 38, 36), max(1, int(round(scale * 1.6 * .8 / zz))), cv2.LINE_AA, 4)

    def table_light(s, X, blur):
        l = [cv2.GaussianBlur(sh.lit(X), (0, 0), blur) for sh in s.shadow]
        return 1 - .40 * (1 - l[0]) - .16 * (1 - l[1])

    def frame(s, foam, q, i, views=('camera', 'novel')):
        so, col, mov, fo = s.solids(foam, q, i); out = {}
        mv = [w for w, m in zip(so, mov) if m] + fo
        for sh in s.shadow: sh.update(mv)
        if 'camera' in views:
            X, _ = s.table_hit(s.cam1); k = np.where(s.on, s.table_light(X, 2.2), 1)[..., None]
            im = cv2.resize(np.clip(s.plate * k, 0, 255), (s.cam.w, s.cam.h), interpolation=cv2.INTER_LINEAR)
            keep = im[int(.955 * s.cam.h):].copy()    # the frame bar in front of the lens side
            ib, zb = s.objects(s.cam, im, [w for w, l in zip(so, s.rob) if l[1] >= 1], [c for c, l in zip(col, s.rob) if l[1] >= 1], fo)
            im = np.ascontiguousarray(np.clip(im, 0, 255).astype(np.uint8)); s.wires(s.cam, im, zb, q, i, s.ss); im[int(.955 * s.cam.h):] = keep
            out['camera'] = cv2.GaussianBlur(cv2.resize(im, (W_IMG, H_IMG), interpolation=cv2.INTER_AREA), (0, 0), .55)
        if 'novel' in views:
            c = s.nov; X, t = s.table_hit(c)
            if not hasattr(s, 'nplate'):
                y, x = np.mgrid[0:c.h, 0:c.w].astype(np.float32); y /= c.h; x /= c.w
                bgc = np.stack([46 + 14 * np.sin(x * 60) * (1 - y), 42 + 12 * np.sin(x * 60) * (1 - y), 14 + 5 * np.sin(x * 60) * (1 - y)], -1)
                Xf = c.c + c.rays * ((-.75 - c.c[2]) / np.minimum(c.rays[..., 2], -1e-4))[..., None]
                fl = (c.rays[..., 2] < -.02) & (Xf[..., 1] < 1.3); bgc[fl] = (150, 140, 70)
                s.ton = (c.rays[..., 2] < -1e-3) & (X[..., 0] > -.14) & (X[..., 0] < 1.05) & (X[..., 1] > -.355) & (X[..., 1] < .39)
                W = cv2.remap(s.wood, ((X[..., 0] - s.gx[0]) / RES).astype(np.float32), ((s.gy[0] - X[..., 1]) / RES).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                bgc[s.ton] = W[s.ton]; s.nplate = bgc.astype(np.float32)
                s.slab = Solid(box(-.14, 1.05, -.355, .39, s.tz - .035, s.tz - .001)).world(np.eye(3), np.zeros(3))
            zb = np.full((c.h, c.w), 1e9, np.float32); ib = np.zeros((c.h, c.w), np.int8); im = s.nplate.copy(); cast(c, [s.slab], zb, ib, ids=[1]); im[(ib == 1) & ~s.ton] = (110, 140, 165)
            k = np.where(s.ton, s.table_light(X, 2.2 * s.ss), 1)[..., None]; im = (im * k).astype(np.float32)
            ib, zb = s.objects(c, im, so, col, fo, s.rails)
            im = np.ascontiguousarray(np.clip(im, 0, 255).astype(np.uint8)); s.wires(c, im, zb, q, i, s.ss)
            out['novel'] = cv2.resize(im, (W_IMG, H_IMG), interpolation=cv2.INTER_AREA)
        return out
