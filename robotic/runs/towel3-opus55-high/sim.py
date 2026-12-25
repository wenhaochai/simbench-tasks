"""Towel-folding scene simulator (MuJoCo flex cloth + kinematically driven YAM arms).
usage: python sim.py IN OUT [--render]"""
import sys, os, json, time
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import numpy as np
import cv2
cv2.setNumThreads(1)
import mujoco
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation as Rot

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import yam
import raster

H_IMG, W_IMG = 480, 640
ARMS = ('left', 'right')


def load_params():
    with open(os.path.join(HERE, 'params.json')) as f:
        P = json.load(f)
    if os.environ.get('SIM_PARAMS'):
        P.update(json.loads(os.environ['SIM_PARAMS']))
    yam.apply_params(P)
    return P


# ----------------------------------------------------------------------------- camera
class Camera:
    def __init__(self, rotvec, center, f, cx=320.0, cy=240.0):
        self.R = Rot.from_rotvec(rotvec).as_matrix()
        self.C = np.asarray(center, float)
        self.t = -self.R @ self.C
        self.K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]])

    def project(self, P):
        return raster.project(self.K, self.R, self.t, P)

    def backproject_plane(self, uv, z=0.0):
        uv = np.atleast_2d(uv).astype(float)
        d = np.c_[(uv[:, 0] - self.K[0, 2]) / self.K[0, 0], (uv[:, 1] - self.K[1, 2]) / self.K[1, 1], np.ones(len(uv))]
        d = d @ self.R  # camera->world direction (R^T d)
        s = (z - self.C[2]) / d[:, 2]
        return self.C + s[:, None] * d


def look_at_camera(eye, target, f, up=(0, 0, 1)):
    eye = np.asarray(eye, float); target = np.asarray(target, float)
    z = target - eye; z /= np.linalg.norm(z)
    x = np.cross(z, up); x /= np.linalg.norm(x)
    y = np.cross(z, x)
    cam = Camera([0, 0, 0], eye, f)
    cam.R = np.stack([x, y, z]); cam.t = -cam.R @ eye
    return cam


def base_poses(P):
    out = {}
    for a, key, default in (('left', 'left_base', [0.0, 0.0, 0.0]), ('right', 'right_base', None)):
        bx, by, yaw = P.get(key, default)
        out[a] = (Rot.from_euler('z', yaw).as_matrix(), np.array([bx, by, P.get('base_z', 0.0) + P.get(key + '_z', 0.0)]))
    return out


# ----------------------------------------------------------------------------- towel initial state
def _resample(pts, n):
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.r_[0, np.cumsum(seg)]
    if s[-1] <= 0:
        return np.repeat(pts[:1], n, 0)
    q = np.linspace(0, s[-1], n)
    return np.stack([np.interp(q, s, pts[:, k]) for k in range(pts.shape[1])], 1)


def towel_init(mask, cam, P):
    """Fit the towel's start state to the first-frame mask: a flat sheet on the table whose border is
    the mask contour back-projected onto the table plane (Coons patch between the four corners)."""
    m = (mask > 127).astype(np.uint8)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cn = max(cnts, key=cv2.contourArea).reshape(-1, 2).astype(float)
    Wc = cam.backproject_plane(cn + 0.5, P['radius'])[:, :2]
    rect = cv2.minAreaRect(Wc.astype(np.float32))
    box = cv2.boxPoints(rect).astype(float)
    cen = box.mean(0)
    ang = np.arctan2(box[:, 1] - cen[1], box[:, 0] - cen[0])
    box = box[np.argsort(ang)]                       # counter-clockwise (x fwd, y left)
    k = np.argmin(box[:, 0] + box[:, 1]); box = np.roll(box, -k, 0)   # start near-right
    idx = []
    for b in box:  # contour point closest to each rectangle corner
        d = ((Wc - b) ** 2).sum(1)
        idx.append(int(np.argmin(d)))
    n = len(Wc)
    fwd = lambda i, j: (j - i) % n
    if fwd(idx[0], idx[1]) > fwd(idx[0], idx[3]):     # make contour order follow c00->c10->c11->c01
        Wc = Wc[::-1].copy(); idx = [n - 1 - i for i in idx]

    def seg(i, j):
        L = fwd(i, j)
        return Wc[(i + np.arange(L + 1)) % n]
    c00, c10, c11, c01 = (Wc[i] for i in idx)
    Lu = 0.5 * (np.linalg.norm(c10 - c00) + np.linalg.norm(c11 - c01))
    Lv = 0.5 * (np.linalg.norm(c01 - c00) + np.linalg.norm(c11 - c10))
    sp = P['grid_spacing']
    nu = max(3, int(round(Lu / sp)) + 1); nv = max(3, int(round(Lv / sp)) + 1)
    Bot = _resample(seg(idx[0], idx[1]), nu)          # b=0, a: 0->1
    Rgt = _resample(seg(idx[1], idx[2]), nv)          # a=1, b: 0->1
    Top = _resample(seg(idx[2], idx[3]), nu)[::-1]    # b=1, a: 0->1
    Lft = _resample(seg(idx[3], idx[0]), nv)[::-1]    # a=0, b: 0->1
    a = np.linspace(0, 1, nu)[:, None, None]; b = np.linspace(0, 1, nv)[None, :, None]
    G = ((1 - b) * Bot[:, None] + b * Top[:, None] + (1 - a) * Lft[None] + a * Rgt[None]
         - ((1 - a) * (1 - b) * c00 + a * (1 - b) * c10 + (1 - a) * b * c01 + a * b * c11))
    verts = np.concatenate([G.reshape(-1, 2), np.full((nu * nv, 1), P['radius'])], 1)
    tris = []
    for i in range(nu - 1):
        for j in range(nv - 1):
            p00 = i * nv + j; p10 = (i + 1) * nv + j; p01 = i * nv + j + 1; p11 = (i + 1) * nv + j + 1
            if (i + j) % 2 == 0:
                tris += [[p00, p10, p11], [p00, p11, p01]]
            else:
                tris += [[p00, p10, p01], [p10, p11, p01]]
    return verts, np.array(tris), (nu, nv)


# ----------------------------------------------------------------------------- MuJoCo model
def _fmt(a):
    return ' '.join(f'{v:.6g}' for v in np.ravel(a))


def _quat(R):
    q = Rot.from_matrix(R).as_quat()  # x y z w
    return np.r_[q[3], q[:3]]


def arm_xml(prefix, bR, bt, P):
    prims = yam.primitives()
    out = [f'<body name="{prefix}base" pos="{_fmt(bt)}" quat="{_fmt(_quat(bR))}">']

    def geoms(link):
        s = []
        for k, (l, kind, prm, col) in enumerate(prims):
            if l != link:
                continue
            rgba = _fmt(np.r_[np.array(col) / 255.0, 1])
            if kind == 'box':
                c, h, R = prm
                s.append(f'<geom class="robot" type="box" pos="{_fmt(c)}" quat="{_fmt(_quat(R))}" size="{_fmt(h)}" rgba="{rgba}"/>')
            else:
                p0, p1, r = prm
                s.append(f'<geom class="robot" type="capsule" fromto="{_fmt(p0)} {_fmt(p1)}" size="{r:.4g}" rgba="{rgba}"/>')
        return s

    out += geoms(0)
    for i in range(6):
        out.append(f'<body name="{prefix}l{i+1}">')
        out.append(f'<joint name="{prefix}j{i+1}" class="arm" pos="{_fmt(yam.Rp[i])}" axis="{_fmt(yam.W[i])}"/>')
        gg = geoms(i + 1)
        out += gg if gg else [f'<inertial pos="{_fmt(yam.Rp[i])}" mass="0.1" diaginertia="1e-4 1e-4 1e-4"/>']
    # compliant hand (gripper body + fingers) on a preloaded spring slide along the tool axis
    out.append(f'<body name="{prefix}hand">')
    out.append(f'<joint name="{prefix}wrist" class="wrist" pos="0.2 0 0.164" axis="1 0 0"/>')
    out += [g.replace('class="robot"', 'class="handgeom"') for g in geoms(7)]
    # fingers: slide along +-y of the gripper
    for name, sgn in (('a', 1), ('b', -1)):
        out.append(f'<body name="{prefix}f{name}">')
        out.append(f'<joint name="{prefix}x{name}" class="fingerax" pos="{yam.FINGER_TIP:.4g} 0 {yam.P0[2]:.4g}" axis="1 0 0"/>')
        out.append(f'<joint name="{prefix}f{name}" class="finger" pos="{yam.FINGER_TIP:.4g} 0 {yam.P0[2]:.4g}" axis="0 {sgn} 0"/>')
        if P.get('pad_friction', 0) > 0:
            out.append(f'<geom name="{prefix}g{name}" class="finger" type="mesh" mesh="finger_{name}" friction="{P["finger_friction"]} 0.01 0.001"/>')
            out.append(f'<geom name="{prefix}p{name}" class="finger" type="mesh" mesh="pad_{name}" friction="{P["pad_friction"]} 0.01 0.001" mass="0.005"/>')
        else:
            out.append(f'<geom name="{prefix}g{name}" class="finger" type="mesh" mesh="finger_{name}"/>')
        out.append('</body>')
    out.append('</body>')
    out += ['</body>'] * 6
    out.append('</body>')
    return '\n'.join(out)


def contact_xml(P):
    """optional explicit finger-table contacts with a margin (finger tips stop above the plane, so the cloth
    under a pressing finger is not squeezed out sideways)."""
    mg = P.get('finger_table_margin', 0.0)
    if mg <= 0:
        return ''
    s = ['  <contact>']
    for pre in 'LR':
        for f in 'ab':
            s.append(f'    <exclude body1="world" body2="{pre}f{f}"/>')
            s.append(f'    <pair geom1="table" geom2="{pre}g{f}" margin="{mg}" condim="3" friction="{P["table_friction"]} {P["table_friction"]} 0.01 0.001 0.001"/>')
    s.append('  </contact>')
    return '\n'.join(s)


def build_model(P, verts, tris):
    B = base_poses(P)
    sr = _fmt(P['contact_solref']); si = _fmt(P['contact_solimp'])
    fsr = _fmt(P.get('finger_solref', P['contact_solref'])); fsi = _fmt(P.get('finger_solimp', P['contact_solimp']))
    fmin = P.get('finger_min', -0.005)
    xml = f"""
<mujoco model="towel_fold">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="{P['timestep']}" integrator="discrete" solver="CG" cone="elliptic" impratio="{P.get('impratio', 10)}"
          iterations="{P.get('iterations', 60)}" tolerance="1e-7" gravity="0 0 -9.81">
    <flag refsafe="{P.get('refsafe', 'enable')}"/>
  </option>
  <size memory="200M"/>
  <default>
    <default class="robot">
      <geom contype="2" conaffinity="0" friction="{P['finger_friction']} 0.01 0.001" solref="{sr}" solimp="{si}" density="300"/>
    </default>
    <default class="arm"><joint type="hinge" armature="{P.get('arm_armature', 50.0)}" damping="0"/></default>
    <default class="wrist">
      <joint type="slide" range="-0.04 0" stiffness="{P.get('wrist_k', 800.0)}" springref="{P.get('wrist_preload', 0.012)}" damping="{P.get('wrist_damping', 30.0)}" armature="0.05"/>
    </default>
    <default class="handgeom">
      <geom contype="2" conaffinity="1" friction="{P['finger_friction']} 0.01 0.001" solref="{fsr}" solimp="{fsi}" priority="1" mass="0.25"/>
    </default>
    <default class="fingerax">
      <joint type="slide" range="-0.03 0" stiffness="{P.get('finger_ax_k', 500.0)}" springref="{P.get('finger_ax_preload', 0.01)}" damping="{P.get('finger_ax_damping', 10.0)}" armature="0.01"/>
    </default>
    <default class="finger">
      <joint type="slide" range="{fmin} 0.06" armature="0.01" damping="{P.get('finger_damping', 20.0)}"/>
      <geom contype="2" conaffinity="1" friction="{P['finger_friction']} 0.01 0.001" solref="{fsr}" solimp="{fsi}" priority="1" mass="0.05" rgba="0.1 0.1 0.1 1"/>
    </default>
  </default>
  <asset>
    <mesh name="finger_a" vertex="{_fmt(yam.finger_vertices(1))}"/>
    <mesh name="finger_b" vertex="{_fmt(yam.finger_vertices(-1))}"/>
    <mesh name="pad_a" vertex="{_fmt(yam.pad_vertices(1))}"/>
    <mesh name="pad_b" vertex="{_fmt(yam.pad_vertices(-1))}"/>
  </asset>
  <worldbody>
    <geom name="table" type="plane" size="3 3 0.1" contype="1" conaffinity="1" friction="{P['table_friction']} 0.005 0.0001" solref="{_fmt(P.get('table_solref', P['contact_solref']))}" solimp="{si}" solmix="{P.get('table_solmix', 1.0)}"/>
    {arm_xml('L', *B['left'], P)}
    {arm_xml('R', *B['right'], P)}
    <flexcomp name="towel" type="direct" dim="2" radius="{P['radius']}" mass="{P['towel_mass']}"
              point="{_fmt(verts)}" element="{_fmt(tris)}" rgba="1 0.55 0.2 1">
      <contact contype="1" conaffinity="3" condim="3" friction="{P['towel_friction']} 0.005 0.0001" solref="{sr}" solimp="{si}" selfcollide="{P['selfcollide']}"/>
      <elasticity young="{P['young']}" poisson="{P['poisson']}" thickness="{P['thickness']}" damping="{P['damping']}" elastic2d="both"/>
    </flexcomp>
  </worldbody>
{contact_xml(P)}
  <actuator>
    <position name="Lfa" joint="Lfa" kp="{P.get('finger_kp', 3000.0)}" forcerange="-{P['grip_force']} {P['grip_force']}"/>
    <position name="Lfb" joint="Lfb" kp="{P.get('finger_kp', 3000.0)}" forcerange="-{P['grip_force']} {P['grip_force']}"/>
    <position name="Rfa" joint="Rfa" kp="{P.get('finger_kp', 3000.0)}" forcerange="-{P['grip_force']} {P['grip_force']}"/>
    <position name="Rfb" joint="Rfb" kp="{P.get('finger_kp', 3000.0)}" forcerange="-{P['grip_force']} {P['grip_force']}"/>
  </actuator>
</mujoco>"""
    return mujoco.MjModel.from_xml_string(xml), xml


# ----------------------------------------------------------------------------- simulation
def simulate(P, robot, verts, tris, log=print, hook=None):
    m, _ = build_model(P, verts, tris)
    d = mujoco.MjData(m)
    t = robot['t']; n = len(t)
    jadr = {}; dadr = {}
    for a, pre in zip(ARMS, 'LR'):
        jadr[a] = [m.jnt_qposadr[m.joint(f'{pre}j{i+1}').id] for i in range(6)]
        dadr[a] = [m.jnt_dofadr[m.joint(f'{pre}j{i+1}').id] for i in range(6)]
    fadr = {a: [m.jnt_qposadr[m.joint(f'{pre}{k}').id] for k in ('fa', 'fb', 'wrist', 'xa', 'xb')] for a, pre in zip(ARMS, 'LR')}
    act = {a: [m.actuator(f'{pre}f{k}').id for k in 'ab'] for a, pre in zip(ARMS, 'LR')}
    tt = t - t[0]
    spl = {a: CubicSpline(tt, robot['joints_' + a], axis=0) if n > 1 else None for a in ARMS}
    dspl = {a: spl[a].derivative() if n > 1 else None for a in ARMS}
    grip = {a: np.asarray(robot['gripper_' + a], float) for a in ARMS}

    def set_robot(time_s, first=False):
        for a in ARMS:
            if n > 1:
                q = spl[a](time_s); qd = dspl[a](time_s)
            else:
                q = robot['joints_' + a][0]; qd = np.zeros(6)
            d.qpos[jadr[a]] = q; d.qvel[dadr[a]] = qd
            g = np.interp(time_s, tt, grip[a])
            h = yam.half_open(g)
            for k in range(2):
                d.ctrl[act[a][k]] = h - (P.get('squeeze', 0.004) if g > 0.5 else 0.0)
                if first:
                    d.qpos[fadr[a][k]] = h
    set_robot(0.0, first=True)
    mujoco.mj_forward(m, d)
    dt = m.opt.timestep
    vadr = m.flex_vertadr[0]; nvt = m.flex_vertnum[0]
    V = np.zeros((n, nvt, 3)); F = np.zeros((n, 2, 5))
    t0 = time.time()
    for k in range(n):
        V[k] = d.flexvert_xpos[vadr:vadr + nvt]
        for ai, a in enumerate(ARMS):
            F[k, ai] = d.qpos[fadr[a]]
        if hook is not None:
            hook(k, m, d)
        if k == n - 1:
            break
        nsub = max(1, int(round((tt[k + 1] - tt[k]) / dt)))
        h = (tt[k + 1] - tt[k]) / nsub
        for s in range(nsub):
            set_robot(tt[k] + s * h)
            mujoco.mj_step(m, d)
        if not np.isfinite(d.qpos).all():
            log('simulation diverged at frame', k)
            V[k + 1:] = V[k]; F[k + 1:] = F[k]
            break
    log(f'simulated {n} frames in {time.time()-t0:.1f}s')
    return V, F


# ----------------------------------------------------------------------------- rendering
def robot_tris_frame(robot, k, F, B):
    T = []; C = []
    for ai, a in enumerate(ARMS):
        tr, col = yam.arm_tris(robot['joints_' + a][k], None, *B[a], finger_q=F[k, ai, :2], wrist=F[k, ai, 2], finger_ax=F[k, ai, 3:5], arm=a[0].upper())
        T.append(tr); C.append(col)
    return np.concatenate(T), np.concatenate(C)


def towel_masks(cam, robot, V, F, tris, B):
    n = len(V); out = np.zeros((n, H_IMG, W_IMG), bool)
    Nt = len(tris)
    for k in range(n):
        tw = V[k][tris]
        rt, _ = robot_tris_frame(robot, k, F, B)
        allt = np.concatenate([tw, rt])
        ids = np.arange(len(allt))
        dep, idm = raster.zbuffer(cam.project(allt), ids, H_IMG, W_IMG)
        out[k] = (idm >= 0) & (idm < Nt)
    return out


def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    render = '--render' in sys.argv
    IN, OUT = args[0], args[1]
    os.makedirs(OUT, exist_ok=True)
    P = load_params()
    cam = Camera(P['cam_rotvec'], P['cam_center'], P['cam_f'])
    B = base_poses(P)
    R = np.load(os.path.join(IN, 'robot.npz'))
    robot = {k: R[k] for k in R.files}
    mask = cv2.imread(os.path.join(IN, 'mask_towel.png'), cv2.IMREAD_GRAYSCALE)
    verts, tris, shape = towel_init(mask, cam, P)
    print('towel grid', shape, 'verts', len(verts))
    V, F = simulate(P, robot, verts, tris)
    t0 = time.time()
    masks = towel_masks(cam, robot, V, F, tris, B)
    print(f'masks in {time.time()-t0:.1f}s')
    np.savez_compressed(os.path.join(OUT, 'masks.npz'), towel=masks)
    np.savez_compressed(os.path.join(OUT, 'state.npz'), V=V.astype(np.float32), F=F, tris=tris, shape=np.array(shape))
    if render:
        import render as rnd
        first = cv2.imread(os.path.join(IN, 'first.png'))
        rnd.render_videos(OUT, first, mask, cam, robot, V, F, tris, B, P)


if __name__ == '__main__':
    main()
