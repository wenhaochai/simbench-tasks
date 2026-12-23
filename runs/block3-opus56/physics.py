"""Scene parameters, start-pose fit from the first frame, and the rigid-body simulation (MuJoCo).
Lengths in robot units (0.1 m) outside of MuJoCo, in metres inside."""
import numpy as np, cv2, mujoco
from scipy.optimize import least_squares
from scipy.interpolate import PchipInterpolator

PAR = dict(
    # camera (fitted on the screw dots of the gripper housing)
    f=444.2, rvec=(2.037, 0.032, -0.023), tvec=(-4.212, 0.343, 12.363),
    # block: regular hexagonal prism, and the table height
    flat=0.362, height=0.437, table=0.2992, mass=0.045,
    # gripper: inner half gap = ga + gb*opening; pads span y in [yf, yf+yd], bottom at tip + arc*(opening-3.4)
    yaw=-0.07, x0=0.0031, ga=-0.0004, gb=0.0492, yf=-0.2974, yd=0.3674, tip=0.2098, arc=0.026, padh=0.75, padt=0.0764,
    # contact
    mu_f=1.0677, mu_t=0.3618, squeeze=0.0207, kp=5000., fmax=25.,
    # recorded state -> pose in the image: weights of samples i+1, i, i-1
    kern=(0.146, 0.558, 0.296), dt=0.001)

# ---------------------------------------------------------------- camera
def camera(par=PAR):
    return dict(f=par['f'], R=cv2.Rodrigues(np.array(par['rvec'], float))[0], T=np.array(par['tvec'], float), c=112., size=224)

def project(cam, X):
    Y = X @ cam['R'].T + cam['T']
    return cam['c'] + cam['f'] * Y[:, :2] / Y[:, 2:]

def hexagon(par):
    r = par['flat'] / np.sqrt(3); a = np.arange(6) * np.pi / 3 + np.pi / 6
    return np.array([[r*np.cos(t), r*np.sin(t), z] for z in (-par['height']/2, par['height']/2) for t in a])

# ---------------------------------------------------------------- start pose from the first frame
def red_mask(img, near):
    im = img.astype(int)
    m = (im[..., 2] > 145) & (im[..., 2]-im[..., 0] > 60) & (im[..., 2]-im[..., 1] > 50) & (cv2.dilate(near.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
    n, l, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8))
    if n > 1:
        m = l == 1 + st[1:, 4].argmax()
        if m.sum() > .5 * near.sum(): return m
    return near > 0

def start_pose(img, near, par=PAR):
    """x, y, yaw of the upright block on the table whose outline fits the first frame."""
    cam = camera(par); V = hexagon(par); m = red_mask(img, near)
    A = np.linspace(0, 2*np.pi, 24, endpoint=False); U = np.c_[np.cos(A), np.sin(A)]
    ys, xs = np.nonzero(m); S = (np.c_[xs, ys] @ U.T).max(0) + .4*np.abs(U).max(1)
    # centre of the outline -> ray -> block mid height
    zc = par['table'] + par['height']/2
    d = cam['R'].T @ np.array([(xs.min()+xs.max())/2 - cam['c'], (ys.min()+ys.max())/2 - cam['c'], cam['f']]); C = -cam['R'].T @ cam['T']
    p0 = C + d * (zc - C[2]) / d[2]
    def res(q):
        c, s = np.cos(q[2]), np.sin(q[2]); X = V @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]]) + [q[0], q[1], zc]
        return (project(cam, X) @ U.T).max(0) - S
    fits = [least_squares(res, [p0[0], p0[1], y], loss='soft_l1', x_scale=[.1, .1, .3]) for y in np.deg2rad([-25, -15, -5, 5, 15, 25])]
    return min(fits, key=lambda s: s.cost).x

# ---------------------------------------------------------------- robot motion
def robot_motion(t, state, par=PAR):
    """Smooth gripper position and opening over time (the recorded samples are late by a fraction of a frame)."""
    s = state[:, [0, 1, 2, 6]].astype(float); n = len(s); i = np.arange(n)
    q = sum(w * s[np.clip(i-j, 0, n-1)] for j, w in zip((-1, 0, 1), par['kern']))
    return PchipInterpolator(t, q) if n > 1 else (lambda x: np.repeat(q, len(x), 0))

# ---------------------------------------------------------------- simulation
def model(par):
    L = .1; V = hexagon(par) * L; hp = par['padh']/2*L; ht = par['padt']/2*L; hy = par['yd']/2*L; yc = (par['yf']+par['yd']/2)*L
    col = 'contype="2" conaffinity="1"'
    fing = ''.join(f'''<body name="f{n}"><joint name="f{n}" type="slide" axis="{s} 0 0" damping="30" armature="0.2"/>
      <geom name="f{n}" type="box" size="{ht} {hy} {hp}" pos="{s*ht} {yc} {hp}" mass="0.05" friction="{par['mu_f']} 0.005 0.0001" {col} solref="0.004 1"/></body>''' for n, s in (('l', -1), ('r', 1)))
    return mujoco.MjModel.from_xml_string(f'''<mujoco><option timestep="{par['dt']}" cone="elliptic" impratio="20" integrator="implicitfast" noslip_iterations="4"/>
    <asset><mesh name="hex" vertex="{' '.join('%.6f' % v for v in V.ravel())}"/></asset>
    <worldbody>
     <geom name="table" type="plane" size="3 3 .1" pos="0 0 {par['table']*L}" friction="{par['mu_t']} 0.002 0.0001" contype="1" conaffinity="1" solref="0.004 1"/>
     <body name="grip" euler="0 0 {np.rad2deg(par['yaw'])}">
      <joint name="gx" type="slide" axis="{np.cos(par['yaw'])} {-np.sin(par['yaw'])} 0" armature="1000"/><joint name="gy" type="slide" axis="{np.sin(par['yaw'])} {np.cos(par['yaw'])} 0" armature="1000"/><joint name="gz" type="slide" axis="0 0 1" armature="1000"/>
      <geom name="palm" type="box" size=".04 .035 .03" pos="0 0 .135" mass="1" {col}/>
      <body name="lift"><joint name="arc" type="slide" axis="0 0 1" armature="1000"/><geom type="sphere" size=".001" pos="0 0 .12" mass=".1" contype="0" conaffinity="0"/>{fing}</body>
     </body>
     <body name="block"><freejoint/><geom name="block" type="mesh" mesh="hex" mass="{par['mass']}" friction="0.001 0.002 0.0001" contype="1" conaffinity="3" solref="0.004 1"/></body>
    </worldbody>
    <equality><joint joint1="fl" joint2="fr" polycoef="0 1 0 0 0" solref="0.002 1"/></equality>
    <actuator><general joint="fl" biastype="affine" gainprm="{par['kp']}" biasprm="0 {-par['kp']} -60" forcerange="{-par['fmax']} {par['fmax']}"/>
     <general joint="fr" biastype="affine" gainprm="{par['kp']}" biasprm="0 {-par['kp']} -60" forcerange="{-par['fmax']} {par['fmax']}"/></actuator></mujoco>''')

def simulate(t, state, pose, par=PAR):
    """One run. The recorded motion drives the gripper body and the finger motors; the block is a free
    body moved by gravity and by contact with table and fingers only. Returns poses at the frame times."""
    L = .1; m = model(par); d = mujoco.MjData(m); mot = robot_motion(t, state, par); dt = par['dt']
    def drive(x):
        q = np.array(mot(np.clip(x, t[0], t[-1])))
        return np.c_[(q[:, 0]+par['x0'])*L, q[:, 1]*L, q[:, 2]*L, (par['tip']+par['arc']*(q[:, 3]-3.4))*L], (par['ga']+par['gb']*q[:, 3])*L
    q, h = drive(t[:1]); d.qpos[:4] = q[0]; d.qpos[4:6] = h[0]
    b = 6; d.qpos[b:b+3] = np.r_[pose[0]*L, pose[1]*L, (par['table']+par['height']/2)*L]; d.qpos[b+3:b+7] = [np.cos(pose[2]/2), 0, 0, np.sin(pose[2]/2)]
    bid = m.body('block').id; out = []
    def rec():
        mujoco.mj_kinematics(m, d)
        out.append(dict(block=(d.xpos[bid]/L, d.xmat[bid].reshape(3, 3).copy()), grip=d.qpos[:3]/L, arc=d.qpos[3]/L, gap=(d.qpos[4]/L, d.qpos[5]/L)))
    rec()
    for t0, t1 in zip(t[:-1], t[1:]):
        n = max(1, int(round((t1-t0)/dt))); q, h = drive(np.linspace(t0, t1, n+1)); v = np.diff(q, axis=0)/((t1-t0)/n)
        for k in range(n):
            d.qpos[:4] = q[k]; d.qvel[:4] = v[k]              # robot bodies follow the recording
            d.ctrl[:] = h[k] - par['squeeze']*L               # finger motors: always the same rule
            mujoco.mj_step(m, d)
        d.qpos[:4] = q[-1]; rec()
    return out
