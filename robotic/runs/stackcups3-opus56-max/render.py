"""Pictures of the simulated scene: camera.mp4 (recorded camera) and novel.mp4 (free viewpoint). Only draws the simulated state.
Table and floor: the first frame, cups removed, laid on the table plane. Robot and cups: 3-D models drawn by MuJoCo."""
import os, subprocess
import numpy as np, cv2, mujoco, imageio_ffmpeg
from scipy.spatial.transform import Rotation as R
import scene as sc, robot_model as rm, view

W, H = 640, 480
# black tape frame on the table, in pixels of the fixed camera (outer and inner corners)
TAPE_O = np.array([[200, 301], [452, 305], [460, 477], [180, 477]], np.float32); TAPE_I = np.array([[216, 318], [437, 321], [439, 458], [202, 457]], np.float32)

# ---------- table picture ----------
def clean_plate(img, mask):
    """first frame without the cups: smooth shading is interpolated, the cloth pattern is copied from free cloth on the left"""
    m = cv2.dilate(mask.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))) > 0
    f = img.astype(np.float32); tape = np.zeros((H, W), np.uint8)
    cv2.fillPoly(tape, [np.round(TAPE_O).astype(int)], 1); cv2.fillPoly(tape, [np.round(TAPE_I).astype(int)], 0); tape = tape > 0
    hole = m & ~tape; ok = (~m & ~cv2.dilate(tape.astype(np.uint8), np.ones((9, 9))).astype(bool)).astype(np.float32)
    low = f.copy(); w = ok
    num, den = np.zeros_like(f), np.zeros((H, W), np.float32)
    for s in (8, 16, 32, 64):                                      # multi-scale normalised blur = smooth filling
        b = cv2.GaussianBlur(f*w[..., None], (0, 0), s); d = cv2.GaussianBlur(w, (0, 0), s); a = d*(8/s)**2+1e-9; num += b/np.maximum(d, 1e-6)[..., None]*a[..., None]; den += a
    low = num/den[..., None]
    base = cv2.GaussianBlur(f, (0, 0), 8); hi = f-base; out = f.copy()
    hs = np.roll(np.roll(hi, 330, 1), 25, 0); out[hole] = (low+hs)[hole]
    t = m & tape
    if t.any(): ref = np.roll(f, 130, 1); out[t] = ref[t]
    return np.clip(np.where(m[..., None], out, f), 0, 255)

MX, MY, MS = (-2.9, 1.3), (-1.7, 2.1), 400.                       # table map: x, y range in m, pixels per m
def map_xy(p): return np.c_[(p[:, 1]-MY[0])*MS, (p[:, 0]-MX[0])*MS]    # map column = y, row = x
MWH = (int((MY[1]-MY[0])*MS), int((MX[1]-MX[0])*MS))
def table_h(project):
    """homography map pixel -> image pixel for the table plane"""
    g = np.array([[x, y, sc.TABLE] for x in (.05, .35, .65) for y in (-.25, .0, .25)]); u, _ = project(g)
    return cv2.findHomography(map_xy(g).astype(np.float64), u, 0)[0]

def world_map(plate):
    """the table picture seen from above, continued with cloth and floor tiles outside of the photograph"""
    Hc = table_h(sc.project); inv = np.linalg.inv(Hc); m = cv2.warpPerspective(plate.astype(np.float32), inv, MWH, flags=cv2.INTER_LINEAR)
    val = cv2.warpPerspective(np.ones((H, W), np.float32), inv, MWH); val = cv2.erode(val, np.ones((5, 5)))
    # cloth: mirrored copies of a free patch
    r0, r1 = int((.14-MX[0])*MS), int((.34-MX[0])*MS); c0, c1 = int((-.24-MY[0])*MS), int((-.02-MY[0])*MS); p = m[r0:r1, c0:c1]
    p = p-cv2.GaussianBlur(p, (0, 0), 12)+p.mean((0, 1)); q = np.concatenate([p, p[::-1]], 0); q = np.concatenate([q, q[:, ::-1]], 1)
    big = np.tile(q, (MWH[1]//q.shape[0]+1, MWH[0]//q.shape[1]+1, 1))[:MWH[1], :MWH[0]].copy()
    # floor tiles right of the cloth (edge measured in the picture)
    e = np.array([[547, 0], [622, 470]], np.float32).reshape(-1, 1, 2); e = cv2.perspectiveTransform(e, inv)[:, 0]; rows = np.arange(MWH[1]); edge = e[0, 0]+(rows-e[0, 1])*(e[1, 0]-e[0, 0])/(e[1, 1]-e[0, 1])
    cc = np.arange(MWH[0])[None]; floor = cc > edge[:, None]; t = np.full_like(big, 0); t[:] = (134, 146, 156)
    n = cv2.resize(np.random.default_rng(1).normal(0, 3, (MWH[1]//6, MWH[0]//6)).astype(np.float32), MWH); t += n[..., None]
    d = (cc-edge[:, None]); g = (np.abs((d+4) % 115) < 1.6) | (np.abs((rows[:, None]-e[0, 1]+30) % 102) < 1.6); t[g] = (70, 72, 82); big[floor] = t[floor]
    a = cv2.GaussianBlur(val, (0, 0), 6)[..., None]*(val > 0)[..., None]; return big*(1-a)+m*a

# ---------- soft shadows on the table ----------
SS, SX0, SY0 = 250., -.5, -.75; SWH = (int(1.55*SS), int(1.6*SS))        # shadow map: only the space the robot can reach; pixels per m, corner, size
S2M = np.array([[MS/SS, 0, (SY0-MY[0])*MS], [0, MS/SS, (SX0-MX[0])*MS], [0, 0, 1.]])   # shadow map pixel -> table map pixel
def shadow_map(parts, cups):
    """light comes from above from many lamps: every body darkens the table below it, the more the lower it is"""
    dens = np.zeros((SWH[1], SWH[0]), np.float32); lay = {}
    def add(V, k):
        z = max(V[:, 2].min()-sc.TABLE, 0); zc = V[:, 2].mean()-sc.TABLE
        if z > .45: return
        b = 0 if z < .012 else 1 if z < .05 else 2 if z < .11 else 3 if z < .2 else 4
        L = lay.setdefault(b, np.zeros_like(dens)); P = np.c_[(V[:, 1]+.03*zc-SY0)*SS, (V[:, 0]-.10*zc-SX0)*SS]
        cv2.fillConvexPoly(L, cv2.convexHull(np.round(P*8).astype(np.int32)), 1., lineType=cv2.LINE_AA, shift=3)
    for V in parts: add(V, 1)
    for V in cups: add(V, 1)
    for b, L in lay.items():
        s, a = ((2.2, .34), (5, .24), (9, .20), (15, .17), (24, .12))[b]; dens = 1-(1-dens)*(1-a*cv2.GaussianBlur(L, (0, 0), s))
    return 1-dens

# ---------- 3-D models ----------
def v(a): return ' '.join('%.5g' % x for x in np.ravel(a))
def lathe(prof, n=56):
    a = np.linspace(0, 2*np.pi, n, endpoint=False); V = np.array([[r*np.cos(t), r*np.sin(t), z] for r, z in prof for t in a]); F = []
    for i in range(len(prof)-1):
        for j in range(n):
            k = (j+1) % n; p, q = i*n, (i+1)*n; F += [[p+j, p+k, q+k], [p+j, q+k, q+j]]
    return V, np.array(F)
def mesh(name, V, F=None): return f'<mesh name="{name}" vertex="{v(V)}"' + (f' face="{" ".join(map(str, np.ravel(F)))}"' if F is not None else '') + ' inertia="shell"/>'
def prism(poly, x0, x1):
    """convex polygon in the y-z plane, extruded along x"""
    p = np.asarray(poly, float); return np.r_[np.c_[np.full(len(p), x0), p], np.c_[np.full(len(p), x1), p]]
def arc(c, r, a0, a1, n=8): a = np.radians(np.linspace(a0, a1, n)); return np.c_[c[0]+r*np.cos(a), c[1]+r*np.sin(a)]

def visual_xml():
    y = rm.Y0; M, B = [], {k: [] for k in ('l0', 'l1', 'l2', 'l3', 'l4', 'l5', 'l6', 'fp', 'fn')}
    def hullgeom(b, V, mat): n = f'm{len(M)}'; M.append(mesh(n, V)); B[b].append(f'<geom type="mesh" mesh="{n}" material="{mat}"/>')
    def bx(b, x0, x1, y0, y1, z0, z1, mat): B[b].append(f'<geom type="box" size="{v([(x1-x0)/2, (y1-y0)/2, (z1-z0)/2])}" pos="{v([(x0+x1)/2, (y0+y1)/2, (z0+z1)/2])}" material="{mat}"/>')
    def cy(b, p, q, r, mat, t='cylinder'): B[b].append(f'<geom type="{t}" fromto="{v([p, q])}" size="{r:.5g}" material="{mat}"/>')
    # --- hand (link 6): the same shapes as the contact/silhouette model, plus details
    for n, P, m in rm.hand_parts():
        if n in ('wrist', 'label', 'bracket', 'realsense', 'rslip'): continue
        hullgeom('l6', P, 'black')
    hp = {n: P for n, P, _ in rm.hand_parts()}; body = hp['body']; bx0, bz0, bz1 = body[:, 0].min(), body[:, 2].min(), body[:, 2].max()
    for s in (-1, 1):
        bx('l6', bx0-.003, bx0+.002, y+s*.0235-.0014, y+s*.0235+.0014, bz0, bz1, 'edge')
        r = hp['rail']; e = np.abs(r[:, 1]-y).max(); bx('l6', r[:, 0].min()-.0012, r[:, 0].min()+.001, *(sorted((y+s*.036, y+s*(e-.012)))), r[:, 2].mean()-.0015, r[:, 2].mean()+.0015, 'edge')
        bx('l6', r[:, 0].min()-.002, r[:, 0].max()+.002, *(sorted((y+s*(e-.008), y+s*(e+.0005)))), r[:, 2].min()-.002, r[:, 2].max()+.006, 'black')
    w = hp['wrist']; rw = np.ptp(w[:, 1])/2; cy('l6', [0, y, w[:, 2].min()], [0, y, w[:, 2].max()], rw, 'black'); cy('l6', [0, y, -.009], [0, y, -.001], rw+.0012, 'gloss')
    l = hp['label']; cy('l6', [0, y, l[:, 2].min()], [0, y, l[:, 2].max()], np.ptp(l[:, 1])/2, 'label'); rl = np.ptp(l[:, 1])/2; g = np.random.default_rng(3)
    for _ in range(26):
        a = np.pi+g.uniform(-1.2, 1.2); z = g.uniform(l[:, 2].min()+.003, l[:, 2].max()-.003); c = np.array([rl*np.cos(a), y+rl*np.sin(a), z]); d = np.array([-np.sin(a), np.cos(a), g.uniform(-.8, .8)])*g.uniform(.0004, .0013); cy('l6', c-d, c+d, .00035, 'ink', 'capsule')
    b = hp['bracket']; x0, x1 = b[:, 0].min(), b[:, 0].max(); y0, y1, z0, z1 = b[:, 1].min(), b[:, 1].max(), b[:, 2].min(), b[:, 2].max(); rr = (z1-z0)*.48
    hullgeom('l6', prism(np.r_[arc((y0+rr, z0+rr), rr, 180, 270), arc((y1-.004, z0+.004), .004, 270, 360, 4), [[y1, z1-.010], [y1-.011, z1]], arc((y0+rr, z1-rr), rr, 90, 180)], x0, x1), 'plate')
    for k in (0, 3):
        s = SCREWS[k:k+3]; cy('l6', [x0-.0022, s[1], s[2]], [x0+.001, s[1], s[2]], .0061, 'steel'); cy('l6', [x0-.0026, s[1], s[2]], [x0, s[1], s[2]], .0032, 'steel2')
        bx('l6', x0-.0029, x0, s[1]-.0019, s[1]+.0019, s[2]-.0004, s[2]+.0004, 'ink'); bx('l6', x0-.0029, x0, s[1]-.0004, s[1]+.0004, s[2]-.0019, s[2]+.0019, 'ink')
    q = hp['realsense']; X0, X1, Y_0, Y_1, Z0, Z1 = q[:, 0].min(), q[:, 0].max(), q[:, 1].min(), q[:, 1].max(), q[:, 2].min(), q[:, 2].max(); r = min(X1-X0, Z1-Z0)*.42
    def rounded(q):
        X0, X1, Y_0, Y_1, Z0, Z1 = q[:, 0].min(), q[:, 0].max(), q[:, 1].min()-.0045, q[:, 1].max(), q[:, 2].min(), q[:, 2].max(); t = np.linspace(0, 2*np.pi, 28, endpoint=False); V = []     # rounded ends: a bit longer than the box used for the masks
        for yy, f in ((Y_0, .80), (Y_0+.002, .92), (Y_0+.006, 1), (Y_1-.012, 1), (Y_1-.004, .90), (Y_1, .70)):
            V.append(np.c_[(X0+X1)/2+f*(X1-X0)/2*np.sign(np.cos(t))*np.abs(np.cos(t))**.45, np.full(28, yy), (Z0+Z1)/2+f*(Z1-Z0)/2*np.sign(np.sin(t))*np.abs(np.sin(t))**.45])
        return np.concatenate(V)
    hullgeom('l6', rounded(q), 'silver'); q = hp['rslip']; hullgeom('l6', rounded(q), 'silver'); X0, Y_0, Y_1, Z0, Z1 = q[:, 0].min(), q[:, 1].min(), q[:, 1].max(), q[:, 2].min(), q[:, 2].max()
    for k in range(22): c = Y_0+.008+(Y_1-Y_0-.016)*k/21; bx('l6', X0-.0004, X0+.001, c-.0007, c+.0007, Z1-.0052, Z1-.0040, 'ink')
    bx('l6', X0+.004, X1-.004, Y_0+.006, Y_1-.006, Z1-.001, Z1+.0006, 'glass')
    g_ = hp['plug']; c_ = g_.mean(0); cy('l6', [c_[0], g_[:, 1].max(), c_[2]], [c_[0], g_[:, 1].min()-.006, c_[2]], .0050, 'rubber', 'capsule')
    # --- fingers
    for s, nme in ((1, 'fp'), (-1, 'fn')):
        for P in rm.finger_parts(s): hullgeom(nme, P, 'black')
    # --- arm
    j = rm.arm_parts()[5][0][1]; rj = np.ptp(j[:, 0])/2; h0, h1 = j[:, 2].min(), j[:, 2].max()
    cy('l5', [0, 0, h0+.004], [0, 0, h1-.004], rj, 'gloss')
    for a, bb in ((h0-.004, h0+.004), (h1-.004, h1+.004)): cy('l5', [0, 0, a], [0, 0, bb], rj*1.16, 'black')
    f = rm.arm_parts()[4][0][1]; rf = np.ptp(f[:, 0])/2; cy('l4', [0, 0, f[:, 2].min()], [0, 0, f[:, 2].max()], rf, 'black')
    for s in (-1, 1): cy('l4', [-rf*.92, s*.012, -.040], [-rf*1.015, s*.012, -.040], .0024, 'screw')
    cy('l3', [-.022, -.0, -.041], [-.022, .0, .041], .041, 'gloss'); cy('l3', [0, 0, -.046], [0, 0, .046], .038, 'black'); cy('l2', [.0, 0, 0], [.285, 0, 0], .036, 'black', 'capsule'); cy('l2', [0, 0, -.05], [0, 0, .05], .043, 'gloss')
    cy('l1', [0, 0, -.095], [0, 0, .02], .046, 'black'); B['l0'].append(f'<geom type="box" group="4" size=".08 {(BASE_Y[1]-BASE_Y[0])/2} .006" pos="{BASE_X-.08} {(BASE_Y[0]+BASE_Y[1])/2} {sc.TABLE+.006}" material="base"/><geom type="cylinder" group="4" fromto="-.01 0 0 -.01 0 .05" size=".052" material="black"/>')
    # --- cup
    Hc, rt, rb, rr, hr = sc.CUP_H, sc.R_TOP, sc.R_BOT, sc.R_RIM, sc.H_RIM
    M.append(mesh('cwall', *lathe([(rb, hr*.6), (rb+(rt-rb)*.33, hr+(Hc-hr)*.33), (rb+(rt-rb)*.66, hr+(Hc-hr)*.66), (rt, Hc-.0004), (rt-.0006, Hc), (rt-.0013, Hc-.0004), (rt-.0016, Hc-.0065)])))
    M.append(mesh('cdisc', *lathe([(rt-.0014, Hc-.0060), (rt-.004, Hc-.0066), (.00002, Hc-.0066)]))); M.append(mesh('cin', *lathe([(rt-.0022, Hc-.008), (rb-.0008, hr*.4), (rb-.0002, .0002)][::1])))
    t = np.linspace(-.55*np.pi, 1.2*np.pi, 12); M.append(mesh('crim', *lathe([(rr-hr/2+hr/2*np.cos(x), hr/2+hr/2*np.sin(x)) for x in t])))
    cups = ''.join(f'<body name="cup{k}" mocap="true"><geom type="mesh" mesh="cwall" material="paper{k}"/><geom type="mesh" mesh="cdisc" material="disc{k}"/><geom type="mesh" mesh="cin" material="inner"/><geom type="mesh" mesh="crim" material="rim{k}"/></body>' for k in range(3))
    mats = dict(black=((.055, .074, .076), .5, .45), gloss=((.055, .076, .080), .8, .6), plate=((.115, .150, .165), .2, .3), edge=((.15, .18, .18), .4, .4), base=((.12, .135, .14), .2, .2), silver=((.70, .75, .79), .5, .5), glass=((.02, .02, .025), .9, .9),
                steel=((.76, .76, .74), .9, .6), steel2=((.90, .90, .88), .9, .6), ink=((.05, .05, .05), 0, 0), label=((.72, .78, .79), .1, .1), rubber=((.055, .060, .062), .25, .3), inner=((.62, .61, .58), 0, 0), led=((.1, .9, .3), 0, 0), screw=((.42, .42, .40), .6, .5))
    ms = ''.join(f'<material name="{n}" rgba="{v(c)} 1" specular="{s}" shininess="{h}" reflectance="0"/>' for n, (c, s, h) in mats.items())
    ms += ''.join(f'<material name="{n}{k}" rgba="{v(c)} 1" specular=".05" shininess=".1"/>' for k in range(3) for n, c in (('paper', PAPER[k]), ('disc', DISC[k]), ('rim', RIM[k])))
    bodies = ''.join(f'<body name="{k}" mocap="true">{"".join(g)}</body>' for k, g in B.items())
    return f'''<mujoco><visual><global offwidth="{SX*W}" offheight="{SX*H}"/><quality offsamples="0" shadowsize="1024"/><headlight ambient=".58 .58 .58" diffuse=".07 .07 .07" specular=".12 .12 .12"/><map znear=".01" zfar="20"/></visual>
<statistic extent="1" center=".3 0 0"/><asset>{ms}{"".join(M)}</asset><worldbody><light directional="true" dir=".12 .05 -1" diffuse=".27 .27 .275" specular=".25 .25 .25" castshadow="false"/><light directional="true" dir="-.55 .35 -.6" diffuse=".05 .05 .05" specular=".2 .2 .2" castshadow="false"/>
<light directional="true" dir=".5 -.5 -.45" diffuse=".04 .04 .04" specular=".15 .15 .15" castshadow="false"/>{bodies}{cups}</worldbody></mujoco>'''
SX = 2
SCREWS = np.array([-0.0869, -0.0571, 0.0135, -0.0871, -0.0129, 0.0141]); BASE_X, BASE_Y = .041, (-.126, .131)
PAPER = [(.945, .95, .935), (.925, .95, .93), (.94, .955, .935)]; DISC = [(.87, .885, .91), (.86, .89, .895), (.87, .885, .91)]; RIM = [(.98, .98, .96)]*3

def bezier(P, n):
    t = np.linspace(0, 1, n)[:, None]; return (1-t)**3*P[0]+3*(1-t)**2*t*P[1]+3*(1-t)*t*t*P[2]+t**3*P[3]
def cable(p0, d0, p1, d1, L, n=26):
    """cable of constant length between two clamps with given directions (drawn only)"""
    lo, hi = .02, 1.2
    for _ in range(22):
        s = (lo+hi)/2; C = bezier(np.array([p0, p0+s*d0, p1+s*d1, p1]), n); l = np.linalg.norm(np.diff(C, axis=0), axis=1).sum()
        if l > L: hi = s
        else: lo = s
    C[:, 2] = np.maximum(C[:, 2], sc.TABLE+.004); return C

class Drawer:
    def __init__(self):
        self.m = mujoco.MjModel.from_xml_string(visual_xml()); self.d = mujoco.MjData(self.m); self.gl = mujoco.GLContext(SX*W, SX*H); self.gl.make_current()
        self.sc = mujoco.MjvScene(self.m, maxgeom=1500); self.con = mujoco.MjrContext(self.m, mujoco.mjtFontScale.mjFONTSCALE_100); mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN, self.con)
        self.opt = mujoco.MjvOption(); self.pert = mujoco.MjvPerturb(); self.cam = mujoco.MjvCamera(); self.rect = mujoco.MjrRect(0, 0, SX*W, SX*H); self.id = {self.m.body(i).name: self.m.body(i).mocapid[0] for i in range(1, self.m.nbody)}
        self.rgb = np.zeros((SX*H, SX*W, 3), np.uint8); self.z = np.zeros((SX*H, SX*W), np.float32); self.mat0 = self.m.mat_rgba.copy()
    def pose(self, name, p, M):
        i = self.id[name]; q = R.from_matrix(M).as_quat(); self.d.mocap_pos[i] = p; self.d.mocap_quat[i] = [q[3], q[0], q[1], q[2]]
    def state(self, Ts, fing, cups, shade):
        for k in range(7): self.pose(f'l{k}', Ts[k][:3, 3], Ts[k][:3, :3])
        for n, s, f in (('fp', 1, fing[0]), ('fn', -1, fing[1])): self.pose(n, Ts[6][:3, :3] @ [0, rm.Y0+s*f, 0]+Ts[6][:3, 3], Ts[6][:3, :3])
        for k, p in enumerate(cups): self.pose(f'cup{k}', p[:3], R.from_quat([p[4], p[5], p[6], p[3]]).as_matrix())
        for k in range(3):
            for n in ('paper', 'disc', 'rim'): i = self.m.mat(f'{n}{k}').id; self.m.mat_rgba[i, :3] = self.mat0[i, :3]*shade[k][n == 'disc']
        mujoco.mj_kinematics(self.m, self.d); mujoco.mj_camlight(self.m, self.d)
    def draw(self, eye, Rc, f, cx, cy, lines, base=False):
        self.opt.geomgroup[4] = int(base)
        mujoco.mjv_updateScene(self.m, self.d, self.opt, self.pert, self.cam, mujoco.mjtCatBit.mjCAT_ALL, self.sc)
        for C, r, col in lines:
            for a, b in zip(C[:-1], C[1:]):
                g = self.sc.geoms[self.sc.ngeom]; mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.eye(3).ravel(), np.array([*col, 1], np.float32)); mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, r, a, b); g.specular = .3; g.shininess = .3; self.sc.ngeom += 1
        n = .02
        for c in self.sc.camera:
            c.pos[:] = eye; c.forward[:] = Rc[2]; c.up[:] = -Rc[1]; c.frustum_near = n; c.frustum_far = 12.; l, r, t, b = -cx/f*n, (W-cx)/f*n, cy/f*n, -(H-cy)/f*n
            c.frustum_center = (l+r)/2; c.frustum_width = (r-l)/2; c.frustum_top = t; c.frustum_bottom = b
        mujoco.mjr_render(self.rect, self.sc, self.con); mujoco.mjr_readPixels(self.rgb, self.z, self.rect, self.con)
        a = cv2.compare(self.z, 1., cv2.CMP_LT); rgb = cv2.bitwise_and(self.rgb, self.rgb, mask=a)     # empty background = black, alpha 0
        rgb, a = (cv2.resize(q, (W, H), interpolation=cv2.INTER_AREA)[::-1].astype(np.float32) for q in (rgb, a)); return np.ascontiguousarray(rgb[..., ::-1]), np.ascontiguousarray(a)/255

class FlatDrawer:
    """used only if there is no OpenGL: the same bodies as shaded convex polyhedra, drawn from far to near"""
    LIGHT = np.array([-.15, .1, .98])
    def __init__(self):
        from scipy.spatial import ConvexHull
        def faces(P):
            h = ConvexHull(P); return P, [(P[f], n[:3]) for f, n in zip(h.simplices, h.equations)]
        col = dict(black=(20, 19, 14), dark=(42, 38, 29), silver=(200, 190, 178), white=(200, 198, 184)); self.parts = [(6, 0, col[m], faces(P)) for _, P, m in rm.hand_parts()]
        self.parts += [(6, s, col['black'], faces(P+[0, rm.Y0, 0])) for s in (1, -1) for P in rm.finger_parts(s)]+[(l, 0, col[m], faces(P)) for l, q in rm.arm_parts().items() for _, P, m in q]
        self.parts += [(l, 0, col['black'], faces(P)) for l, P in ((2, rm.cyl('x', (0, 0, 0), .036, 0, .285)), (1, rm.cyl('z', (0, 0, 0), .046, -.095, .02)), (3, rm.cyl('y', (0, 0, 0), .04, -.046, .046)))]; self.cup = [(faces(view.RIM), (236, 240, 240)), (faces(view.CONE), None)]
    def state(self, Ts, fing, cups, shade):
        self.todo = []
        for l, s, c, (P, F) in self.parts:
            M, t = Ts[l][:3, :3], Ts[l][:3, 3]+Ts[l][:3, :3] @ [0, s*fing[0 if s > 0 else 1], 0]; self.todo.append((P.mean(0) @ M.T+t, [(V @ M.T+t, M @ n, c) for V, n in F]))
        for p, sh in zip(cups, shade):
            M = R.from_quat([p[4], p[5], p[6], p[3]]).as_matrix()
            for (P, F), c in self.cup: self.todo.append((P.mean(0) @ M.T+p[:3], [(V @ M.T+p[:3], M @ n, c or ((228, 226, 222) if n[2] > .9 else tuple(sh[0]*x for x in (188, 193, 190)))) for V, n in F]))
    def draw(self, eye, Rc, f, cx, cy, lines, base=False):
        S = SX; rgb, a = np.zeros((S*H, S*W, 3), np.uint8), np.zeros((S*H, S*W), np.uint8)
        def pix(V): q = (V-eye) @ Rc.T; return np.c_[f*q[:, 0]/q[:, 2]+cx, f*q[:, 1]/q[:, 2]+cy]*S, q[:, 2].min()
        for _, F in sorted(self.todo, key=lambda q: -np.linalg.norm(q[0]-eye)):
            for V, n, c in F:
                if n @ (V[0]-eye) >= 0: continue
                u, z = pix(V)
                if z < .03: continue
                u = np.round(np.clip(u, -4000, 4000)*16).astype(np.int32); k = .8+.2*max(0, n @ self.LIGHT); cv2.fillConvexPoly(rgb, u, tuple(k*x for x in c), shift=4); cv2.fillConvexPoly(a, u, 255, shift=4)
        for C, r, c in lines:
            u, z = pix(C)
            if z > .03: q = [np.round(np.clip(u, -4000, 4000)).astype(np.int32)]; w = max(1, int(2*r*f*S/np.linalg.norm(C.mean(0)-eye))); cv2.polylines(rgb, q, False, tuple(255*x for x in c[::-1]), w); cv2.polylines(a, q, False, 255, w)
        return cv2.resize(rgb, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32), cv2.resize(a, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32)/255

class Video:
    def __init__(self, path):
        self.p = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{W}x{H}', '-r', '10', '-i', '-', '-an', '-c:v', 'libx264', '-threads', '1', '-preset', 'fast', '-crf', '16', '-pix_fmt', 'yuv420p', path], stdin=subprocess.PIPE)
    def add(self, f): self.p.stdin.write(np.clip(f, 0, 255).astype(np.uint8).tobytes())
    def close(self): self.p.stdin.close(); self.p.wait()

def look(eye, at):
    f = np.asarray(at, float)-eye; f /= np.linalg.norm(f); r = np.cross(f, [0, 0, 1.]); r /= np.linalg.norm(r); return np.array([r, np.cross(f, r), f])
NOVEL_EYE, NOVEL_AT, NOVEL_F = np.array([.86, -.62, .47]), np.array([.36, .035, .055]), 640.

CABLE_L = .310
def frame_lines(Ts):
    """USB cable of the wrist camera (clamped at the plug and beside the elbow) and the two short leads at the wrist; drawn only"""
    T6, T4 = Ts[6], Ts[4]; g = {n: P for n, P, _ in rm.hand_parts()}['plug']; P = lambda T, p: T[:3, :3] @ np.asarray(p, float)+T[:3, 3]; D = lambda T, p: T[:3, :3] @ np.asarray(p, float); y = rm.Y0
    d0, d1 = np.array([.184, -1, -.938])/1.383, np.array([1.301, -.320, 1])/1.672       # leaves the plug / the forearm in these directions (fitted to the pictures)
    C = cable(P(T6, [g[:, 0].mean(), g[:, 1].min()-.008, g[:, 2].mean()]), D(T6, d0), P(T4, [-.0009, -.0296, -.0913]), D(T4, d1), CABLE_L, 34); col = (.115, .120, .125)
    L = bezier(np.array([P(T6, [-.012, y-.028, -.056]), P(T6, [-.030, y-.085, -.066]), P(T6, [-.040, y-.075, -.022]), P(T6, [-.030, y-.046, -.026])]), 14); L2 = bezier(np.array([L[-1], L[-1]*2-L[-2]+(L[-1]-L[-2])*1.5, P(T6, [-.028, y-.034, -.018]), P(T6, [-.022, y-.030, .004])]), 10)
    L = np.r_[L, L2[1:]]; o = D(T6, [0, 0, .0034]); return [(C, .0027, col), (L, .0020, col), (L+o, .0020, col)]

def render(inp, out, rob, run, frames=None, still=None):
    img = cv2.imread(os.path.join(inp, 'first.png')); mask = cv2.imread(os.path.join(inp, 'mask_cups.png'), 0) > 0; plate = clean_plate(img, mask); wm = world_map(plate)
    try: dr = Drawer()
    except Exception as e: print('no OpenGL (%s), simple drawing instead' % e, flush=True); dr = FlatDrawer()
    Hc = table_h(sc.project); Rn = look(NOVEL_EYE, NOVEL_AT); tn = -Rn @ NOVEL_EYE
    def pn(X): c = X @ Rn.T+tn; return np.c_[NOVEL_F*c[:, 0]/c[:, 2]+W/2, NOVEL_F*c[:, 1]/c[:, 2]+H/2], c[:, 2]
    Hn = table_h(pn); novel_bg = cv2.warpPerspective(wm, Hn, (W, H), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)
    # lens distortion of the recorded camera
    f, cx, cy, k1 = sc.CAM[6], sc.CAM[7]+.5, sc.CAM[8]+.5, sc.CAM[9]; uu, vv = np.meshgrid((np.arange(W)+.5-cx)/f, (np.arange(H)+.5-cy)/f); s = 1/(1+k1*(uu*uu+vv*vv)); s = 1/(1+k1*s*s*(uu*uu+vv*vv)); mx, my = (uu*s*f+cx-.5).astype(np.float32), (vv*s*f+cy-.5).astype(np.float32)
    n = len(rob['t']); idx = range(n) if frames is None else frames; vids = None if still else [Video(os.path.join(out, x)) for x in ('camera.mp4', 'novel.mp4')]; res = []; g = np.random.default_rng(0)
    noise = [g.normal(0, 1.1, (H, W, 1)).astype(np.float32) for _ in range(4)]
    # shadow of the cups which is already in the photograph is gone with the cups: draw all shadows new
    for i in idx:
        Ts = rm.fk_all(rob['joints'][i]); fing = run['fingers'][i]; parts = view.robot_parts(rob, i, fing); cups = run['poses'][i]; CV = [view.CONE @ R.from_quat([p[4], p[5], p[6], p[3]]).as_matrix().T+p[:3] for p in cups]
        sh = shadow_map([P for P, _, _ in parts], CV); shade = []
        for p, V in zip(cups, CV):                                  # light on a cup: less if the robot is above it
            c = V.mean(0); a = 0.
            for P, _, _ in parts:
                q = P.mean(0)
                if q[2] > c[2]+.02: a += .11*np.exp(-np.sum((q[:2]-c[:2])**2)/(2*.05**2))
            h = np.clip((p[2]-sc.TABLE)/.11, 0, 1); shade.append((1-.12*min(1., a)+.04*h, 1-.16*min(1., a)-.09*h))        # wall, bottom disc: a lifted wall gets light from all sides, a lifted disc less from the lamps
        dr.state(Ts, fing, cups, shade); lines = frame_lines(Ts)
        fgc, ac = dr.draw(sc.EYE, sc.RC, f, cx, cy, lines); fgc, ac = cv2.remap(fgc, mx, my, cv2.INTER_LINEAR), cv2.remap(ac, mx, my, cv2.INTER_LINEAR)
        s1 = cv2.warpPerspective(sh, Hc @ S2M, (W, H), borderValue=1.)[..., None]; A = plate*s1*(1-ac[..., None])+fgc; A = cv2.GaussianBlur(A, (0, 0), .55)+noise[i % 4]
        fgn, an = dr.draw(NOVEL_EYE, Rn, NOVEL_F, W/2, H/2, lines, True); s2 = cv2.warpPerspective(sh, Hn @ S2M, (W, H), borderValue=1.)[..., None]; Bm = novel_bg*s2*(1-an[..., None])+fgn+noise[(i+1) % 4]
        if still: res.append((np.clip(A, 0, 255).astype(np.uint8), np.clip(Bm, 0, 255).astype(np.uint8)))
        else: vids[0].add(A); vids[1].add(Bm)
    if still: return res
    for x in vids: x.close()
