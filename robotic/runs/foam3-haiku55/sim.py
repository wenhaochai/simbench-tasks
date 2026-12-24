"""Foam-box simulator: a rigid box on a table (MuJoCo, gravity + contact + friction).
The two grippers are kinematic boxes that follow the recorded hand points and hand
orientations; they act on the box only by contact. The box start pose is fitted to the
first-frame mask. Nothing else moves the box.
Usage: python sim.py IN OUT [--render]
"""
import os, sys, numpy as np, cv2, mujoco
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scipy.optimize import minimize

# ---- calibration (fitted on /task/dev, see NOTES.md) ----
TABLE_IMG = np.array([[132.5,187.5],[515,182.5],[585,445],[82,450]], np.float32)   # table corners in image px
TABLE_WORLD = np.array([[0,0.6],[0.8,0.6],[0.8,0],[0,0]], np.float32)               # metres, x right, y away from camera, z up
FOCAL, CX, CY = 0.0, 320.0, 240.0   # FOCAL is set by camera() (scan of 350..875 px)
PAR = dict(bL=(0.0,0.35,0.0), bR=(0.90,0.30,0.0), yawR=np.pi, rg=0.015,
           mu_foam=0.6, mu_grip=0.8, density=40.0, dt=0.002, solref=0.02, gl=0.04, gw=0.015, gt=0.012)
# fitted on the three dev videos (random search + Powell on the mean silhouette error, see NOTES.md)
PAR_FIT = dict(bL=(-0.02866, 0.25882, -0.06421),   # left arm base in table frame (m)
               bR=(0.70918, -0.03649, -0.09706),   # right arm base in table frame (m)
               yawR=3.00389,                       # right arm base yaw (rad); left arm yaw 0
               mu_foam=0.59163, mu_grip=0.3115, density=float(np.exp(3.8318)),
               gl=0.02204, axis=0)                 # gripper box half-length, approach axis index
H, W = 480, 640

def camera(focal=None):
    """pinhole camera fitted so that the table rectangle (z=0) projects onto the table corners in the image"""
    from scipy.optimize import least_squares
    P = np.c_[TABLE_WORLD, np.zeros(4)]
    def fit_f(f):
        K = np.array([[f,0,CX],[0,f,CY],[0,0,1.]])
        Hm = cv2.getPerspectiveTransform(TABLE_WORLD, TABLE_IMG).astype(float)
        M = np.linalg.inv(K) @ Hm
        M = M / np.linalg.norm(M[:,0])
        if M[2,2] < 0: M = -M
        r1, r2, t0 = M[:,0], M[:,1], M[:,2]
        R0 = np.stack([r1, r2, np.cross(r1, r2)], 1)
        U, _, Vt = np.linalg.svd(R0); R0 = U @ Vt
        rv0 = cv2.Rodrigues(R0)[0].ravel()
        def res(x):
            R = cv2.Rodrigues(x[:3])[0]
            Xc = (R @ P.T).T + x[3:6]
            uv = (K @ Xc.T).T
            return (uv[:,:2]/uv[:,2:3] - TABLE_IMG).ravel()
        best = None; rng = np.random.default_rng(0)
        for trial in range(30):
            x0 = np.r_[rv0 + (rng.normal(0, 0.6, 3) if trial else 0), t0 + (rng.normal(0, 0.3, 3) if trial else 0)]
            r = least_squares(res, x0)
            R = cv2.Rodrigues(r.x[:3])[0]; t = r.x[3:6]
            Zc = (R @ P.T).T[:,2] + t[2]
            if np.all(Zc > 0) and (best is None or r.cost < best[0].cost): best = (r, R, t)
        return best, K
    if focal is None:
        cands = [(fit_f(f), f) for f in np.arange(350, 900, 25.0)]
        cands = [c for c in cands if c[0][0] is not None]
        (best, K), f = min(cands, key=lambda c: c[0][0][0].cost)
    else:
        (best, K), f = fit_f(focal), focal
    r, R, t = best
    global FOCAL
    FOCAL = f
    return K, R, t
K_CAM, R_CAM, T_CAM = camera()

def project(P, K=K_CAM, R=R_CAM, t=T_CAM):
    P = np.atleast_2d(P).astype(float)
    Xc = (R @ P.T).T + t
    uv = (K @ Xc.T).T
    return uv[:, :2] / uv[:, 2:3]

def rotz(t):
    c, s = np.cos(t), np.sin(t); return np.array([[c,-s,0],[s,c,0],[0,0,1.]])

def box_pts(st, a, b, h):
    R = np.zeros(9); mujoco.mju_quat2Mat(R, st[3:7]); R = R.reshape(3,3)
    pts = [R @ np.array([sx*a, sy*b, sz*h/2]) + st[:3] for sx in (-1,1) for sy in (-1,1) for sz in (-1,1)]
    return np.array(pts)

def hull_mask(uv, shape=(H,W)):
    hull = cv2.convexHull(uv.astype(np.float32).reshape(-1,1,2))
    m = np.zeros(shape, np.uint8); cv2.fillConvexPoly(m, np.round(hull).astype(np.int32), 1)
    return m.astype(bool)

# ---- 1. foam start pose from the first frame ----
def fit_foam(img_mask):
    ys, xs = np.nonzero(img_mask)
    Hinv = cv2.getPerspectiveTransform(TABLE_IMG, TABLE_WORLD)
    w = cv2.perspectiveTransform(np.array([[[xs.mean(), ys.mean()]]], np.float32), Hinv)[0,0]
    def corners(p):
        cx, cy, th, a, b, h = p
        c, s = np.cos(th), np.sin(th); out = []
        for sx in (-1,1):
            for sy in (-1,1):
                for z in (0,h):
                    x, y = sx*a, sy*b
                    out.append([cx+c*x-s*y, cy+s*x+c*y, z])
        return np.array(out)
    def loss(p):
        if min(p[3], p[4], p[5]) < 0.02: return 1e3
        s = hull_mask(project(corners(p)))
        return 1 - (s & img_mask).sum() / max(1, (s | img_mask).sum())
    best = None
    for th0 in np.linspace(0, np.pi, 6, endpoint=False):
        for a0, b0, h0 in [(0.2,0.12,0.1),(0.12,0.2,0.15)]:
            r = minimize(loss, [w[0], w[1], th0, a0, b0, h0], method='Nelder-Mead',
                         options={'maxfev': 700, 'xatol': 1e-4, 'fatol': 1e-5})
            if best is None or r.fun < best.fun: best = r
    return best.x   # cx, cy, th, a, b, h

# ---- 2. physics ----
def build_xml(a, b, h, p):
    vol = (2*a)*(2*b)*h
    return f"""
<mujoco>
 <option timestep="{p['dt']}" gravity="0 0 -9.81" integrator="Euler" cone="elliptic"/>
 <default><geom condim="3" solref="{p['solref']} 1"/></default>
 <worldbody>
  <geom name="floor" type="plane" size="3 3 0.1" pos="0 0 0" friction="{p['mu_foam']} 0.02 0.001"/>
  <body name="foam" pos="0 0 {h/2}">
    <freejoint name="foamj"/>
    <geom name="foamg" type="box" size="{a} {b} {h/2}" mass="{p['density']*vol}" friction="{p['mu_foam']} 0.02 0.001"/>
  </body>
  <body name="gL" mocap="true" pos="0 0 1"><geom type="box" size="{p['gl']} {p['gw']} {p['gt']}" pos="{-p['gl']} 0 0" friction="{p['mu_grip']} 0.02 0.001"/></body>
  <body name="gR" mocap="true" pos="0 0 1"><geom type="box" size="{p['gl']} {p['gw']} {p['gt']}" pos="{-p['gl']} 0 0" friction="{p['mu_grip']} 0.02 0.001"/></body>
 </worldbody>
</mujoco>"""

def hand_world(robot, p):
    """world positions of the two hand points (T,2,3)"""
    bL = np.array(p['bL'], float); bR = np.array(p['bR'], float)
    wL = bL + robot['hand_left'];                        # left arm: base yaw 0
    wR = bR + (rotz(p['yawR']) @ robot['hand_right'].T).T  # right arm: base yaw yawR
    return np.stack([wL, wR], 1)

def hand_quats(robot, p):
    """world orientation of the gripper frame per frame, as unit quaternions (T,2,4); x = approach axis"""
    RL = robot['hand_rot_left']; RR = np.einsum('ij,tjk->tik', rotz(p['yawR']), robot['hand_rot_right'])
    out = np.zeros((len(RL), 2, 4))
    for k in range(len(RL)):
        for j, Rm in enumerate([RL[k], RR[k]]):
            perm = {0: [0,1,2], 1: [1,2,0], 2: [2,0,1]}[int(p.get('axis', 0))]
            Rm = Rm[:, perm]
            q = np.zeros(4); mujoco.mju_mat2Quat(q, np.ascontiguousarray(Rm, dtype=float).reshape(-1)); out[k, j] = q
    return out

def simulate(foam, robot, p):
    cx, cy, th, a, b, h = foam
    m = mujoco.MjModel.from_xml_string(build_xml(a, b, h, p)); d = mujoco.MjData(m)
    j = m.joint('foamj').qposadr[0]
    d.qpos[j:j+3] = [cx, cy, h/2]
    d.qpos[j+3:j+7] = [np.cos(th/2), 0, 0, np.sin(th/2)]
    iL = m.body('gL').mocapid[0]; iR = m.body('gR').mocapid[0]
    t = np.asarray(robot['t'], float); hw = hand_world(robot, p); hq = hand_quats(robot, p); T = len(t)
    nsub = max(1, int(round((t[1]-t[0]) / p['dt']))) if T > 1 else 1
    d.mocap_quat[iL] = hq[0,0]; d.mocap_quat[iR] = hq[0,1]
    mujoco.mj_forward(m, d)
    states = []
    for k in range(T):
        states.append(d.qpos[j:j+7].copy())
        if k == T-1: break
        for s in range(nsub):
            u = s / nsub
            d.mocap_pos[iL] = (1-u)*hw[k,0] + u*hw[k+1,0]
            d.mocap_pos[iR] = (1-u)*hw[k,1] + u*hw[k+1,1]
            for g, idx in ((0, iL), (1, iR)):
                q = (1-u)*hq[k,g] + u*hq[k+1,g]; d.mocap_quat[idx] = q/np.linalg.norm(q)
            mujoco.mj_step(m, d)
            if not np.all(np.isfinite(d.qpos)):
                break
        if not np.all(np.isfinite(d.qpos)):
            states += [states[-1]] * (T-k-1); break
    return np.array(states), hw

def run(first_mask, robot, p):
    foam = fit_foam(first_mask)
    st, hw = simulate(foam, robot, p)
    a, b, h = foam[3:6]
    masks = np.stack([hull_mask(project(box_pts(s, a, b, h))) for s in st])
    return masks, st, foam, hw

def main():
    args = [x for x in sys.argv[1:] if not x.startswith('--')]
    render = '--render' in sys.argv
    IN, OUT = args[0], args[1]
    os.makedirs(OUT, exist_ok=True)
    img = cv2.imread(os.path.join(IN, 'first.png'))
    fm = cv2.imread(os.path.join(IN, 'mask_foam.png'), 0) > 127
    robot = dict(np.load(os.path.join(IN, 'robot.npz')))
    p = dict(PAR); 
    p.update(PAR_FIT)
    masks, st, foam, hw = run(fm, robot, p)
    np.savez_compressed(os.path.join(OUT, 'masks.npz'), foam=masks.astype(bool))
    if render:
        from render import render_videos
        render_videos(sys.modules[__name__], img, fm, st, foam, hw, p, OUT)

if __name__ == '__main__':
    main()
