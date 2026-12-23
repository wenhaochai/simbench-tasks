#!/usr/bin/env python
"""Cup stacking simulator.  python sim.py IN OUT [--render]
MuJoCo rigid-body simulation: the arm + fingers follow robot.npz, the cups are free bodies that move only through
contact, friction and gravity.  See NOTES.md."""
import os, sys
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MUJOCO_GL', 'egl')
import numpy as np, cv2, mujoco
from scipy.optimize import least_squares
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation as R
cv2.setNumThreads(1)
HERE = os.path.dirname(os.path.abspath(__file__))
W, H = 640, 480

# ------------------------------------------------------------------ fitted constants
P = dict(
    f=619.89, cx=318.28, cy=234.11, rv=[1.979, 2.005, -.4352], tv=[.01, -.2991, .7773],
    dq=[.0011, -.015, .0087, 0, .0013, 0],          # joint zero offsets, rad
    rt=.02978, rb=.04139, rr=.0434, h=.10495,       # cup: top / bottom / rim radius, height
    e=.0015, tipz=.1426, tipx=0.0,                  # inner face of a finger is at y = +-(opening/2+e); finger length
    lag=0.0,                                        # s, delay of the motion against the frames
    kp=1500., fmax=15., mu_f=1.2, mu_g=.5, mu_c=.35, tors=.01, mass=.010, pad_tc=.01, dt=.001,
    padw=.009, taper=0.0)
P.update(e=-0.0002, tipz=0.14012, tipx=-0.00279, lag=-0.01041, dq=[-0.00139, -0.01513, -0.00162, 0.0, -0.00861, 0.0], taper=-0.07762, tors=0.00507, mu_f=0.76699, pad_tc=0.003, mu_g=0.30913)   # contact and offset values fitted on the three dev videos

# ------------------------------------------------------------------ camera
def cam():
    return np.array(P['rv'], float), np.array(P['tv'], float)
def project(X):
    rv, tv = cam(); Y = X @ R.from_rotvec(rv).as_matrix().T + tv
    return Y[:, :2] / Y[:, 2:] * P['f'] + [P['cx'], P['cy']]

# ------------------------------------------------------------------ start state: three upright cups fitted to the first mask
_th = np.linspace(0, 2*np.pi, 72, endpoint=False); _c = np.c_[np.cos(_th), np.sin(_th), 0*_th]
def outlines(xy):
    circ = lambda z, r: project(_c*r + [xy[0], xy[1], z]).astype(np.float32)
    return [cv2.convexHull(np.r_[circ(P['h'], P['rt']), circ(.004, P['rb'])])[:, 0],
            cv2.convexHull(np.r_[circ(0, P['rr']), circ(.004, P['rr'])])[:, 0]]
def resample(p, n=90):
    q = np.r_[p, p[:1]]; l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    t = np.linspace(0, l[-1], n, endpoint=False)
    return np.c_[np.interp(t, l, q[:, 0]), np.interp(t, l, q[:, 1])]
def depth_in(q, s):
    """signed depth of the points s inside the convex polygon q"""
    e = np.roll(q, -1, 0)-q; l = np.linalg.norm(e, axis=1); k = l > 1e-6; e = e[k]/l[k, None]; a = q[k]
    c = (s[:, None, 0]-a[None, :, 0])*e[None, :, 1] - (s[:, None, 1]-a[None, :, 1])*e[None, :, 0]
    sg = np.sign(((q.mean(0)-a)[:, 0]*e[:, 1]-(q.mean(0)-a)[:, 1]*e[:, 0]).sum())
    return (c*sg).min(1)
def silhouette(xys):
    m = np.zeros((H, W), np.uint8)
    for xy in xys:
        for p in outlines(xy): cv2.fillConvexPoly(m, np.round(p).astype(int), 1)
    return m > 0
def fit_start(mask):
    m = mask.astype(np.uint8)
    S = cv2.distanceTransform(1-m, cv2.DIST_L2, 5) - cv2.distanceTransform(m, cv2.DIST_L2, 5)
    def res(x):
        fl = [p for xy in x.reshape(3, 2) for p in outlines(xy)]; out = []
        for a, p in enumerate(fl):
            s = resample(p); w = np.ones(len(s))
            for b, q in enumerate(fl):
                if a != b: w *= np.clip(1-depth_in(q, s), 0, 1)
            out.append(w*cv2.remap(S, s[:, 0].astype(np.float32), s[:, 1].astype(np.float32), 1, borderMode=cv2.BORDER_REPLICATE).ravel())
        return np.concatenate(out)
    base = np.array([[.358, .087], [.363, .176], [.283, .134]])
    # shift the usual layout so that the bounding boxes agree, then try a few layouts
    best = None; rng = np.random.default_rng(0)
    ys, xs = np.nonzero(mask); tgt = np.array([xs.mean(), ys.mean()])
    for k in range(14):
        x = base.copy()
        if k: 
            a = rng.uniform(-np.pi, np.pi)*min(1, k/7.); c = x.mean(0); x = (x-c) @ np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])*rng.uniform(1, 1.3) + c
        for _ in range(6):
            sm = silhouette(x); 
            if not sm.any(): break
            yy, xx = np.nonzero(sm); d = tgt-[xx.mean(), yy.mean()]; x += np.array([d[1], d[0]])/930.
        s = least_squares(res, x.ravel(), diff_step=1e-4, x_scale=.01, loss='soft_l1', max_nfev=25)
        m2 = silhouette(s.x.reshape(3, 2)); iou = (m2 & mask).sum()/(m2 | mask).sum()
        if best is None or iou > best[0]: best = (iou, s.x.reshape(3, 2))
        if iou > .965: break
    return best[1], best[0]

# ------------------------------------------------------------------ model
def frustum(n, r0, z0, r1, z1):
    t = np.linspace(0, 2*np.pi, n, endpoint=False)
    return np.r_[np.c_[r0*np.cos(t), r0*np.sin(t), 0*t+z0], np.c_[r1*np.cos(t), r1*np.sin(t), 0*t+z1]]
def S(v): return ' '.join(f'{x:.6g}' for x in np.ravel(v))
def finger(s):
    """convex pieces of a finger, inner face at y=0 and body to the side s"""
    z1 = P['tipz']; w = P['padw']; tp = P['taper']
    yin = lambda z: tp*(z1-z)
    lower = [(x, s*y, z) for z, wx, y0, y1 in ((z1, w*.75, 0, .005), (z1-.004, w, 0, .0075), (.098, w*1.25, 0, .017), (.082, w*1.35, .000, .0255)) for x in (-wx, wx) for y in (yin(z)+y0, yin(z)+y1)]
    upper = [(x, s*y, z) for z, wx, y0, y1 in ((.082, .0125, .000, .0255), (.066, .0125, .004, .029)) for x in (-wx, wx) for y in (y0, y1)]
    return lower, upper
ALPHA = np.radians([0, -90, 0, 90, -90, 90]); A = [0, 0, .28503, -.02198, 0, 0]; D = [.123, 0, 0, .25075, 0, .091]
TH0 = np.radians([0, -172.22, -102.78, 0, 0, 0])
def build(xys, novel_floor=False, pretty=False):
    rv, tv = cam(); Rc = R.from_rotvec(rv).as_matrix(); C = -Rc.T @ tv
    q = R.from_matrix(Rc.T @ np.diag([1, -1, -1])).as_quat()[[3, 0, 1, 2]]
    vis = 'contype="0" conaffinity="0" group="1"'
    meshes = [('cupwall', frustum(48, P['rb'], .003, P['rt'], P['h']))]
    for s, n in ((-1, 'L'), (1, 'R')):
        lo, up = finger(s); meshes += [('fl'+n, lo), ('fu'+n, up)]
        meshes.append(('jaw'+n, [(x, s*y, z) for x in (-.016, .013) for y, z0, z1 in ((-.030, .040, .064), (.012, .040, .064), (.040, .050, .066)) for z in (z0, z1)]))
        meshes.append(('jawe'+n, [(x, s*y, z) for x in (-.017, .014) for y in (.036, .042) for z in (.050, .069)]))
    meshes.append(('plate', [(x, y, z) for (x, z) in ((-.090, .002), (-.086, .002), (-.090, .030), (-.084, .031)) for y in (-.066, .010)] + [(-.087, -.071, .018), (-.087, .018, .012)]))
    meshes.append(('arm', [(x, y, z) for (x, z) in ((-.088, .006), (-.088, .018), (-.028, .0), (-.028, .030)) for y in (-.030, .018)]))
    if pretty:   # looks only: recessed lid, wall and rolled rim, drawn instead of the collision hull
        import render; meshes_look = render.cup_look(P)
    else: meshes_look = ''
    asset = ''.join(f'<mesh name="{n}" vertex="{S(v)}"/>' for n, v in meshes)
    asset += meshes_look
    asset += '<texture type="skybox" builtin="gradient" rgb1=".62 .63 .64" rgb2=".42 .43 .44" width="64" height="384"/><texture name="floor" type="2d" file="floor.png"/><material name="floor" texture="floor" texuniform="false" specular="0" shininess="0" reflectance="0"/>' if novel_floor else ''
    asset += '''<material name="blk" rgba=".06 .064 .068 1" specular=".25" shininess=".3"/><material name="blk2" rgba=".07 .073 .078 1" specular=".35" shininess=".4"/>
      <material name="silver" rgba=".66 .67 .70 1" specular=".5" shininess=".5"/><material name="white" rgba=".80 .81 .83 1" specular=".1"/>
      <material name="bolt" rgba=".62 .62 .60 1" specular=".8" shininess=".8"/><material name="green" rgba=".1 .8 .3 1" emission=".8"/>'''
    # visuals of each arm link, in its own frame
    V = {1: f'<geom type="cylinder" size=".045 .05" pos="0 0 -.05" material="blk" {vis}/>',
         2: f'<geom type="cylinder" size=".045 .045" material="blk" {vis}/><geom type="box" size=".15 .032 .038" pos=".14 0 0" material="blk" {vis}/><geom type="cylinder" size=".042 .045" pos=".28503 0 0" material="blk" {vis}/>',
         3: f'<geom type="box" size=".03 .05 .036" pos="-.012 -.04 0" material="blk" {vis}/><geom type="capsule" fromto="-.02 -.08 0 -.02 -.21 0" size=".032" material="blk" {vis}/>',
         4: f'<geom type="cylinder" fromto="0 0 -.036 0 0 .033" size=".036" material="blk" {vis}/><geom type="cylinder" fromto="0 0 -.037 0 0 .034" size=".026" material="blk2" {vis}/>',
         5: f'<geom type="box" size=".026 .042 .026" pos="0 -.022 0" material="blk" {vis}/>',
         6: f'''<geom type="cylinder" fromto="0 0 -.066 0 0 .006" size=".0315" material="blk" {vis}/><geom type="cylinder" fromto="0 0 -.026 0 0 -.0075" size=".0322" material="white" {vis}/>
               <geom type="box" size=".022 .0310 .024" pos="0 0 .026" material="blk" {vis}/><geom type="box" size=".014 .045 .010" pos="0 0 .052" material="blk2" {vis}/>
               <geom type="mesh" mesh="plate" material="blk2" {vis}/><geom type="mesh" mesh="arm" material="blk" {vis}/>
               <geom type="capsule" fromto="-.079 -.069 .041 -.079 -.001 .041" size=".0110" material="silver" {vis}/>
               <geom type="cylinder" fromto="-.093 -.0555 .017 -.086 -.0555 .017" size=".0075" material="bolt" {vis}/><geom type="cylinder" fromto="-.093 -.0094 .017 -.086 -.0094 .017" size=".0075" material="bolt" {vis}/>'''}
    body = ''; end = ''
    for i in range(6):
        qi = R.from_euler('x', ALPHA[i]).as_quat()[[3, 0, 1, 2]]
        pos = np.array([A[i], 0, 0]) + R.from_euler('x', ALPHA[i]).apply([0, 0, D[i]])
        body += f'<body name="l{i+1}" pos="{S(pos)}" quat="{S(qi)}" gravcomp="1"><inertial pos="0 0 0" mass="1" diaginertia=".01 .01 .01"/><joint name="j{i+1}" type="hinge" axis="0 0 1" armature="1000"/>' + V[i+1]
        end += '</body>'
    for s, n in ((-1, 'L'), (1, 'R')):
        g = f'contype="4" conaffinity="8" friction="{P["mu_f"]} {P["tors"]} .0005" solref="{P["pad_tc"]} 1" condim="6" priority="2" group="1" material="blk"'
        body += f'''<body name="f{n}" pos="{P['tipx']} {s*P['e']} 0" gravcomp="1"><inertial pos="0 0 .1" mass=".15" diaginertia="1e-4 1e-4 1e-4"/><joint name="s{n}" type="slide" axis="0 {s} 0" damping="0"/>
          <geom name="fl{n}" type="mesh" mesh="fl{n}" {g}/><geom name="fu{n}" type="mesh" mesh="fu{n}" {g}/>
          <geom type="mesh" mesh="jaw{n}" material="blk" {vis}/><geom type="mesh" mesh="jawe{n}" material="blk" {vis}/>
          <geom type="cylinder" fromto="-.0145 {s*.020} .076 .0145 {s*.020} .076" size=".0035" material="bolt" {vis}/></body>'''
    cups = ''
    if novel_floor or pretty: import render
    for k, (x, y) in enumerate(xys):
        n = 32; tt = np.arange(n)*2*np.pi/n; rs = .0012
        feet = ''.join(f'<geom type="sphere" size="{rs}" pos="{(P["rr"]-rs)*np.cos(a):.6f} {(P["rr"]-rs)*np.sin(a):.6f} {rs}" contype="2" conaffinity="1" friction="{P["mu_g"]} .001 .0001" solref=".006 1" group="3" mass="0"/>' for a in tt)
        m = P['mass']; I = m*(.036**2/2+P['h']**2/12); Iz = m*.036**2
        cups += f'''<body name="cup{k}" pos="{x} {y} 0"><freejoint name="c{k}"/><inertial pos="0 0 {P['h']*.5}" mass="{m}" diaginertia="{I} {I} {Iz}"/>
          <geom name="wall{k}" type="mesh" mesh="cupwall" contype="9" conaffinity="12" friction="{P['mu_c']} .001 .0001" solref=".006 1" rgba=".7 .71 .7 1" group="2" mass="0"/>
          <geom name="rim{k}" type="cylinder" size="{P['rr']} .0018" pos="0 0 .0024" contype="8" conaffinity="12" friction="{P['mu_c']} .001 .0001" solref=".006 1" rgba=".8 .81 .8 1" group="2" mass="0"/>
          {feet}{render.CUP_GEOMS if pretty else ''}</body>'''
    floor = '<geom name="floor" type="plane" size="%s .1" pos="%s" contype="1" conaffinity="2" friction="%g .001 .0001" solref=".006 1" %s/>' % (
        ('.75 .75', '.35 0 0', P['mu_g'], 'material="floor"') if novel_floor else ('3 3', '0 0 0', P['mu_g'], 'rgba=".6 .6 .6 1"'))
    act = ''.join(f'<general name="a{n}" joint="s{n}" gainprm="{P["kp"]}" biastype="affine" biasprm="0 {-P["kp"]} {-2*np.sqrt(P["kp"]*.15)}" forcerange="{-P["fmax"]} {P["fmax"]}"/>' for n in 'LR')
    fy = 2*np.degrees(np.arctan(H/2/P['f']))
    return f'''<mujoco><compiler angle="radian" autolimits="true"/><option timestep="{P['dt']}" cone="elliptic" impratio="10" integrator="implicitfast" iterations="60"><flag multiccd="enable"/></option>
      <visual><global offwidth="1280" offheight="960"/><quality shadowsize="4096" offsamples="0"/><map znear=".05" shadowscale=".9"/><headlight ambient=".45 .45 .45" diffuse=".25 .25 .25" specular=".1 .1 .1"/></visual>
      <asset>{asset}</asset><worldbody>
      <light name="sun" pos=".2 -.3 1.9" dir=".1 .15 -1" directional="false" cutoff="70" diffuse=".42 .42 .42" specular=".15 .15 .15" castshadow="true"/>
      {floor}
      <camera name="cam" pos="{S(C)}" quat="{S(q)}" resolution="{W} {H}" focalpixel="{P['f']} {P['f']}" principalpixel="{W/2-P['cx']-.5} {H/2-P['cy']-.5}" sensorsize="{W/1000} {H/1000}"/>
      {body}{end}{cups}{render.BASE if novel_floor else ''}</worldbody><actuator>{act}</actuator></mujoco>'''

# ------------------------------------------------------------------ physics
def simulate(rb, xys):
    """one run from the first frame to the last; returns the model and qpos per frame"""
    m = mujoco.MjModel.from_xml_string(build(xys)); d = mujoco.MjData(m)
    t = np.asarray(rb['t'], float); t = t-t[0]
    if len(t) < 2: t = np.r_[t, t[-1]+.1]
    Q = np.asarray(rb['joints'], float) + P['dq'] + TH0; g = np.asarray(rb['gripper'], float)
    if len(Q) < len(t): Q = np.r_[Q, Q]; g = np.r_[g, g]
    fq = PchipInterpolator(t, Q); fv = fq.derivative(); fg = PchipInterpolator(t, g)
    T = np.arange(int(round(t[-1]/P['dt']))+2)*P['dt']; tt = np.clip(T-P['lag'], 0, t[-1])
    qs, vs, gs = fq(tt), fv(tt), fg(tt)
    ja = np.array([m.joint(f'j{i+1}').qposadr[0] for i in range(6)]); va = np.array([m.joint(f'j{i+1}').dofadr[0] for i in range(6)])
    fa = [m.joint('sL').qposadr[0], m.joint('sR').qposadr[0]]
    d.qpos[ja] = qs[0]; d.qpos[fa] = gs[0]/2
    out = []; nxt = 0
    for k in range(len(T)):
        d.qpos[ja] = qs[k]; d.qvel[va] = vs[k]              # the recorded motion drives the arm ...
        d.ctrl[:] = gs[k]/2                                 # ... and is the position target of the force-limited fingers
        while nxt < len(t) and T[k] >= t[nxt]-1e-9: out.append(d.qpos.copy()); nxt += 1
        if nxt >= len(rb['t']): break
        mujoco.mj_step(m, d)
    while len(out) < len(rb['t']): out.append(d.qpos.copy())
    return m, np.array(out[:len(rb['t'])])

# ------------------------------------------------------------------ images
def opts(cups=True):
    o = mujoco.MjvOption(); o.geomgroup[:] = 0; o.geomgroup[0] = o.geomgroup[1] = 1; o.geomgroup[2] = 1; return o
def render_masks(m, qpos):
    d = mujoco.MjData(m); r = mujoco.Renderer(m, H, W); r.enable_segmentation_rendering(); o = opts()
    iscup = np.array([m.body(m.geom_bodyid[g]).name.startswith('cup') for g in range(m.ngeom)] + [False])
    M = np.zeros((len(qpos), H, W), bool); seg = np.zeros((len(qpos), H, W), np.int16)
    for i, q in enumerate(qpos):
        d.qpos[:] = q; mujoco.mj_kinematics(m, d); mujoco.mj_camlight(m, d)
        r.update_scene(d, 'cam', o); r.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0; s = r.render(); g = np.where(s[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM), s[..., 0], -1)
        M[i] = iscup[g]; seg[i] = g
    r.close(); return M, seg

def render_masks_cpu(m, qpos):
    """fallback without OpenGL: every (convex) part is filled from far to near"""
    d = mujoco.MjData(m); parts = []; T = mujoco.mjtGeom
    for g in range(m.ngeom):
        if m.geom_group[g] not in (1, 2): continue
        s = m.geom_size[g]; t = m.geom_type[g]
        if t == T.mjGEOM_MESH: a = m.mesh_vertadr[m.geom_dataid[g]]; v = m.mesh_vert[a:a+m.mesh_vertnum[m.geom_dataid[g]]]
        elif t == T.mjGEOM_BOX: v = np.array([(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])*s
        elif t == T.mjGEOM_CYLINDER: v = np.r_[_c*s[0]+[0, 0, s[1]], _c*s[0]-[0, 0, s[1]]]
        else: v = np.concatenate([_c*s[0]*np.cos(u)+[0, 0, np.sign(u)*s[1]+s[0]*np.sin(u)] for u in (-1.2, -.8, -.4, -.01, .01, .4, .8, 1.2)])
        parts.append((g, np.array(v), m.body(m.geom_bodyid[g]).name.startswith('cup')))
    rv, tv = cam(); Rc = R.from_rotvec(rv).as_matrix(); C = -Rc.T @ tv; M = np.zeros((len(qpos), H, W), bool)
    for i, q in enumerate(qpos):
        d.qpos[:] = q; mujoco.mj_kinematics(m, d); im = np.zeros((H, W), np.uint8); L = []
        for g, v, c in parts:
            X = v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]; Z = (X @ Rc.T + tv)[:, 2]
            if Z.min() > .03: L.append((-np.linalg.norm(X.mean(0)-C), g, project(X), c))
        for _, _, uv, c in sorted(L, key=lambda a: a[:2]): cv2.fillConvexPoly(im, cv2.convexHull(np.clip(np.round(uv), -4000, 4000).astype(np.int32)), 1 if c else 2)
        M[i] = im == 1
    return M

def main():
    IN, OUT = [a for a in sys.argv[1:] if not a.startswith('--')][:2]; os.makedirs(OUT, exist_ok=True)
    rb = dict(np.load(f'{IN}/robot.npz')); mask = cv2.imread(f'{IN}/mask_cups.png', 0) > 127
    xys, iou = fit_start(mask); print('start', np.round(xys, 4).tolist(), 'IoU', round(float(iou), 3))
    m, qpos = simulate(rb, xys)
    try: M, _ = render_masks(m, qpos)
    except Exception as ex: print('no OpenGL, software masks:', ex); M = render_masks_cpu(m, qpos)
    np.savez_compressed(f'{OUT}/masks.npz', cups=M)
    if '--render' in sys.argv:
        import render; render.render(sys.modules[__name__], cv2.imread(f'{IN}/first.png'), mask, xys, qpos, OUT)
if __name__ == '__main__': main()
