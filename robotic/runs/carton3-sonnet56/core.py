"""Physics (MuJoCo) and mask projection. The robot is prescribed; the box is free and moves only by contact, friction and gravity."""
import json, os
import numpy as np, cv2, mujoco
from scipy.spatial.transform import Rotation as Rot, Slerp
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
CAL = json.load(open(os.path.join(HERE, 'calib.json')))
h = np.pi/2

# ---------------- camera ----------------
CAM = np.array(CAL['cam']); RC = Rot.from_rotvec(CAM[:3]).as_matrix(); TC = CAM[3:6]; F = CAM[6]
CPOS = -RC.T @ TC
def project(P, R=RC, t=TC, f=F, c=(320, 240)):
    X = P @ R.T + t
    return f*X[:, :2]/np.maximum(X[:, 2:], 1e-3) + c, X[:, 2]

# ---------------- kinematics ----------------
def T(xyz, rpy=(0, 0, 0)):
    M = np.eye(4); M[:3, :3] = Rot.from_euler('xyz', rpy).as_matrix(); M[:3, 3] = xyz; return M
FINGER_Y = [(0.023, -0.007), (-0.0224, -0.0071), (-0.0678, -0.00709)]
def chain(f):
    if f < 3:
        y, x = FINGER_Y[f]
        return [T((x, y, -0.0187), (h, h, 0)), T((-0.0122, 0.0381, 0.0145), (-h, 0, h)), T((0.015, 0.0143, -0.013), (h, -h, 0)), T((0, -0.0361, 0.0002))]
    return [T((-0.0693, -0.0012, -0.0216), (0, h, 0)), T((0, 0.0143, -0.013), (h, -h, 0)), T((0, 0.0145, -0.017), (-h, 0, 0)), T((0, 0.0466, 0.0002), (0, 0, np.pi))]
ARM = [((0, 0, .267), (0, 0, 0)), ((0, 0, 0), (-h, 0, 0)), ((0, -.293, 0), (h, 0, 0)), ((.0525, 0, 0), (h, 0, 0)), ((.0775, -.3425, 0), (h, 0, 0)), ((0, 0, 0), (h, 0, 0)), ((.076, .097, 0), (-h, 0, 0))]
ARMT = [T(x, r) for x, r in ARM]
PEDESTAL = 0.12
def arm_fk(q):
    M = T((0, 0, PEDESTAL)); out = [M]
    for C, a in zip(ARMT, q):
        M = M @ C
        c, s = np.cos(a), np.sin(a); Z = np.eye(4); Z[:2, :2] = [[c, -s], [s, c]]
        M = M @ Z; out.append(M)
    return out
LIM_F = [(-0.31, 2.23), (-1.05, 1.05), (-0.5, 1.89), (-0.37, 2.04)]
LIM_T = [(-0.35, 2.09), (-0.47, 2.44), (-1.2, 1.9), (-1.34, 1.88)]

def finger_targets(raw, p):
    """raw (n,16) recorded values -> joint targets (n,16) in chain order."""
    sg = np.array(CAL['sg']); out = np.zeros_like(raw)
    offF = np.array(CAL['offF']) + [p['off_flex'], 0, p['off_pip'], p['off_dip']]
    offT = np.array(CAL['offT']) + [p['off_t0'], p['off_t1'], p['off_t2'], p['off_t3']]
    for f in range(3):
        q = raw[:, 4*f:4*f+4][:, CAL['perm']]*sg[:4] + offF
        out[:, 4*f:4*f+4] = np.clip(q, [l[0] for l in LIM_F], [l[1] for l in LIM_F])
    q = raw[:, 12:16]*sg[4:] + offT
    out[:, 12:16] = np.clip(q, [l[0] for l in LIM_T], [l[1] for l in LIM_T])
    return out

# ---------------- hand geometry (palm frame) ----------------
def hand_geoms(p):
    """list of bodies: (name, parent, frame, joint_index or None, [geoms]). geom = ('cap', a, b, r) or ('box', center, half)."""
    tF, tT = CAL['tipF'], CAL['tipT']; r = p['rad']; rt = p['rtip']
    bodies = []
    for f in range(4):
        C = chain(f); parent = 'palm'
        for j in range(4):
            if j < 3:
                end = C[j+1][:3, 3]; g = [('cap', (0, 0, 0), tuple(end), r)]
            else:
                c = tF if f < 3 else tT
                y1 = c[1] - p['tipext']
                g = [('cap', (c[0], -0.008, c[2]), (c[0], y1, c[2]), rt), ('cap', (0, 0, 0), (c[0], -0.008, c[2]), r)]
            name = f'f{f}j{j}'
            bodies.append((name, parent, C[j], 4*f+j, g)); parent = name
    return bodies

def mount_matrix(p):
    M = np.array(CAL['mount'])
    D = np.eye(4); D[:3, :3] = Rot.from_rotvec([p['rx'], p['ry'], p['rz']]).as_matrix()
    M = M @ D; M[:3, 3] += [p['dx'], p['dy'], p['dz']]
    return M

PALM_BOX = ((-0.05, -0.022, -0.022), (0.043, 0.056, 0.015))
def wrist_caps(M):
    """flange adapter and last wrist link, given in the palm frame. M = flange->palm"""
    Mi = np.linalg.inv(M)
    f = lambda v: tuple(Mi[:3, :3] @ v + Mi[:3, 3])
    return [('cap', f(np.array([0, 0, -0.085])), f(np.array([0, 0, -0.03])), 0.043)]

# ---------------- model ----------------
def quat(R):
    q = Rot.from_matrix(R).as_quat(); return q[[3, 0, 1, 2]]

def build_xml(p, dims):
    v = lambda a: ' '.join(f'{x:.6g}' for x in a)
    def geom(g, extra):
        if g[0] == 'cap':
            return f'<geom type="capsule" fromto="{v(g[1])} {v(g[2])}" size="{g[3]:.5g}" {extra}/>'
        return f'<geom type="box" pos="{v(g[1])}" size="{v(g[2])}" {extra}/>'
    hand = f'contype="1" conaffinity="2" friction="{p["mu_hand"]:.4g} {p["tor"]:.4g} {p["roll"]:.4g}" priority="1" condim="{int(p["condim"])}" solref="{p["tc"]:.4g} 1" solimp="0.9 0.97 {p["width"]:.4g}"'
    bodies = hand_geoms(p)
    def sub(parent):
        s = ''
        for name, par, M, jid, gs in bodies:
            if par != parent: continue
            s += f'<body name="{name}" pos="{v(M[:3,3])}" quat="{v(quat(M[:3,:3]))}" gravcomp="1">'
            s += f'<joint name="{name}" type="hinge" axis="0 0 -1" armature="0.002" damping="{p["kd"]:.4g}"/>'
            s += ''.join(geom(g, hand + ' mass="0.02"') for g in gs) + sub(name) + '</body>'
        return s
    M = mount_matrix(p)
    palm = geom(('box',) + PALM_BOX, hand + ' mass="50"') + ''.join(geom(g, hand + ' mass="20"') for g in wrist_caps(M))
    act = ''.join(f'<position joint="{b[0]}" kp="{p["kp"]*(p["kpt"] if b[3]>=12 else 1):.4g}" forcerange="{-p["tau"]*(p["kpt"] if b[3]>=12 else 1):.4g} {p["tau"]*(p["kpt"] if b[3]>=12 else 1):.4g}"/>' for b in bodies)
    a, b, c = np.array(dims)/2
    m = p['mass']
    return f'''<mujoco>
<compiler angle="radian"/>
<option timestep="{p['dt']}" integrator="implicitfast" cone="elliptic" impratio="{p['impratio']:.4g}" iterations="30" noslip_iterations="{int(p["noslip"])}" />
<worldbody>
 <geom name="table" type="plane" size="3 3 0.1" contype="2" conaffinity="1" friction="{p['mu_table']:.4g} 0.005 0.0001" solref="0.006 1"/>
 <body name="box" pos="0.5 0 {c}"><freejoint name="box"/>
  <inertial pos="{p['com_x']:.4g} 0 {p['com_z']:.4g}" mass="{m:.4g}" diaginertia="{m/3*(b*b+c*c)*p['inert']:.5g} {m/3*(a*a+c*c)*p['inert']:.5g} {m/3*(a*a+b*b)*p['inert']:.5g}"/>
  <geom type="box" size="{a:.5g} {b:.5g} {c:.5g}" contype="2" conaffinity="3" friction="{p['mu_table']:.4g} 0.005 0.0001" condim="4" solref="{p['tc']:.4g} 1"/>
 </body>
 <body name="palm"><freejoint name="palm"/>{palm}{sub('palm')}</body>
</worldbody>
<actuator>{act}</actuator>
</mujoco>'''

def robot_tracks(rob, p, times):
    """palm pose and finger targets at arbitrary times (s)."""
    t = rob['t']; n = len(t)
    M = mount_matrix(p)
    H = np.tile(np.eye(4), (n, 1, 1)); H[:, :3, :3] = rob['hand_rot']; H[:, :3, 3] = rob['hand']
    P = H @ M
    q = finger_targets(rob['fingers'], p)
    tt = np.clip(times, t[0], t[-1])
    pos = np.stack([np.interp(tt, t, P[:, i, 3]) for i in range(3)], 1)
    rot = Slerp(t, Rot.from_matrix(P[:, :3, :3]))(tt)
    fq = np.stack([np.interp(tt, t, q[:, i]) for i in range(16)], 1)
    return pos, rot, fq

def simulate(rob, pose0, p, dims=None):
    """pose0 = (x, y, yaw) of the box on the table. Returns per video frame: box (pos, mat), finger angles, palm pose."""
    dims = np.array(CAL['dims'] if dims is None else dims)*[p['sx'], p['sy'], p['sz']]
    m = mujoco.MjModel.from_xml_string(build_xml(p, dims)); d = mujoco.MjData(m)
    t = rob['t']; dt = p['dt']; ns = int(round((t[-1]-t[0])/dt)) + 1
    times = t[0] + np.arange(ns+1)*dt
    pos, rot, fq = robot_tracks(rob, p, times - p['delay'])
    lv = np.diff(pos, axis=0)/dt
    av = (rot[:-1].inv()*rot[1:]).as_rotvec()/dt          # local frame
    qu = rot.as_quat()[:, [3, 0, 1, 2]]
    jb = m.joint('box'); jp = m.joint('palm')
    ab, vb = jb.qposadr[0], jb.dofadr[0]; ap, vp = jp.qposadr[0], jp.dofadr[0]
    fa = np.array([m.joint(f'f{f}j{j}').qposadr[0] for f in range(4) for j in range(4)])
    d.qpos[ab:ab+7] = [pose0[0], pose0[1], dims[2]/2, np.cos(pose0[2]/2), 0, 0, np.sin(pose0[2]/2)]
    d.qpos[ap:ap+3] = pos[0]; d.qpos[ap+3:ap+7] = qu[0]; d.qpos[fa] = fq[0]
    frame_step = np.round((t - t[0])/dt).astype(int)
    out = []; k = 0
    qpos, qvel, ctrl = d.qpos, d.qvel, d.ctrl
    for s in range(ns):
        while k < len(t) and frame_step[k] <= s:
            out.append((qpos[ab:ab+3].copy(), qpos[ab+3:ab+7].copy(), qpos[fa].copy(), pos[s].copy(), rot[s].as_matrix()))
            k += 1
        if k >= len(t): break
        qpos[ap:ap+3] = pos[s]; qpos[ap+3:ap+7] = qu[s]; qvel[vp:vp+3] = lv[s]; qvel[vp+3:vp+6] = av[s]
        ctrl[:] = fq[s]
        mujoco.mj_step(m, d)
        if not np.isfinite(qpos[ab]) or abs(qpos[ab]) > 10:
            break
    while len(out) < len(t):
        out.append(out[-1])
    return out, dims

# ---------------- geometry for rendering / occlusion ----------------
def box_corners(pos, q, dims):
    R = Rot.from_quat(np.r_[q[1:], q[0]]).as_matrix()
    S = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
    return (S*dims/2) @ R.T + pos, R

# arm capsules: (frame index from arm_fk, a, b, radius) approximating the white links
ARM_CAPS = [(0, (0, 0, -.12), (0, 0, .0), .045), (0, (0, 0, .0), (0, 0, .2), .058), (1, (0, 0, -.06), (0, 0, .03), .056), (2, (0, 0, -.06), (0, 0, .06), .056),
            (2, (0, 0, .0), (0, -.17, 0), .047), (3, (0, 0, -.11), (0, 0, .04), .051), (4, (0, 0, -.05), (0, 0, .05), .05), (4, (0, 0, 0), (.075, -.14, 0), .044),
            (5, (0, 0, -.12), (0, 0, .03), .046), (6, (0, 0, -.045), (0, 0, .045), .047), (6, (.02, 0, 0), (.076, .06, 0), .041), (7, (0, 0, -.06), (0, 0, -.02), .044)]

def robot_shapes(joints, state, p):
    """capsules [(a,b,r,kind)] and palm box vertices, world frame, for one frame."""
    _, _, fq, ppos, pR = state
    P = np.eye(4); P[:3, :3] = pR; P[:3, 3] = ppos
    caps = []
    w = lambda M, a: M[:3, :3] @ np.array(a) + M[:3, 3]
    Ms = {'palm': P}
    for name, par, C, jid, gs in hand_geoms(p):
        c, s = np.cos(fq[jid]), np.sin(fq[jid]); Z = np.eye(4); Z[:2, :2] = [[c, s], [-s, c]]
        M = Ms[par] @ C @ Z; Ms[name] = M
        for gi, g in enumerate(gs):
            caps.append((w(M, g[1]), w(M, g[2]), g[3], 'tip' if (jid % 4 == 3 and gi == 0) else 'hand'))
    Mm = mount_matrix(p)
    for g in wrist_caps(Mm):
        caps.append((w(P, g[1]), w(P, g[2]), g[3], 'wrist'))
    A = arm_fk(joints)
    for i, a, b, r in ARM_CAPS:
        caps.append((w(A[i], a), w(A[i], b), r, 'arm'))
    c, hs = np.array(PALM_BOX[0]), np.array(PALM_BOX[1])
    pv = np.array([c + hs*[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) @ pR.T + ppos
    return caps, pv

# ---------------- masks ----------------
def ray_box(o, D, center, R, half):
    lo = (o - center) @ R; ld = D @ R
    ld = np.where(np.abs(ld) < 1e-9, 1e-9, ld)
    t1 = (-half - lo)/ld; t2 = (half - lo)/ld
    tn = np.minimum(t1, t2).max(1); tf = np.maximum(t1, t2).min(1)
    return np.where((tn <= tf) & (tf > 0), tn, np.inf)

def ray_capsule(o, D, a, b, r):
    ba = b - a; oa = o - a; baba = ba @ ba; bard = D @ ba; baoa = ba @ oa; rdoa = D @ oa; oaoa = oa @ oa
    dd = np.einsum('ij,ij->i', D, D)
    A = baba*dd - bard*bard; B = baba*rdoa - baoa*bard; C = baba*oaoa - baoa*baoa - r*r*baba
    disc = B*B - A*C
    t = np.full(len(D), np.inf)
    ok = disc >= 0
    tc = (-B - np.sqrt(np.maximum(disc, 0)))/np.where(A < 1e-12, 1e-12, A)
    y = baoa + tc*bard
    body = ok & (y > 0) & (y < baba)
    t[body] = tc[body]
    for c in (a, b):
        oc = o - c; B2 = D @ oc; C2 = oc @ oc - r*r; d2 = B2*B2 - dd*C2
        ts = (-B2 - np.sqrt(np.maximum(d2, 0)))/dd
        sel = (d2 >= 0) & ~body
        t[sel] = np.minimum(t[sel], ts[sel])
    return t

def box_mask(state, dims, joints, p):
    pos, q = state[0], state[1]
    V, R = box_corners(pos, q, dims)
    m = np.zeros((480, 640), np.uint8)
    uv, z = project(V)
    if (z < 0.05).any():
        return m.astype(bool)
    hull = cv2.convexHull(np.round(uv*16).astype(np.int32))
    cv2.fillConvexPoly(m, hull, 1, 8, 4)
    # exact pixel-centre silhouette and occlusion by ray casting
    x, y, w, hh = cv2.boundingRect((uv).astype(np.float32))
    x0, y0, x1, y1 = max(x-1, 0), max(y-1, 0), min(x+w+1, 640), min(y+hh+1, 480)
    m[:] = 0
    if x1 <= x0 or y1 <= y0:
        return m.astype(bool)
    U, Vv = np.meshgrid(np.arange(x0, x1), np.arange(y0, y1))
    D = np.stack([(U.ravel()-320)/F, (Vv.ravel()-240)/F, np.ones(U.size)], 1) @ RC
    tb = ray_box(CPOS, D, pos, R, np.array(dims)/2)
    idx = np.flatnonzero(np.isfinite(tb))
    if len(idx):
        caps, pv = robot_shapes(joints, state, p)
        U1, V1 = U.ravel()[idx], Vv.ravel()[idx]; Di = D[idx]; ti = tb[idx]; vis = np.ones(len(idx), bool)
        for a, b, r, kind in caps:
            e, ze = project(np.array([a, b])); rp = F*r/max(ze.min()-r, 0.1)
            near = (U1 >= e[:, 0].min()-rp) & (U1 <= e[:, 0].max()+rp) & (V1 >= e[:, 1].min()-rp) & (V1 <= e[:, 1].max()+rp) & vis
            if near.any():
                j = np.flatnonzero(near)
                vis[j] = ray_capsule(CPOS, Di[j], a, b, r) > ti[j]
        c = pv.mean(0); PR = state[4]
        j = np.flatnonzero(vis)
        if len(j):
            vis[j] = ray_box(CPOS, Di[j], c, PR, np.array(PALM_BOX[1])) > ti[j]
        m[V1[vis], U1[vis]] = 1
    return m.astype(bool)

# ---------------- start state from the first frame ----------------
def fit_box_pose(mask, dims):
    mask = mask > 127 if mask.dtype == np.uint8 else mask.astype(bool)
    dims = np.array(dims)
    def sil(x):
        q = [np.cos(x[2]/2), 0, 0, np.sin(x[2]/2)]
        V, _ = box_corners(np.array([x[0], x[1], dims[2]/2]), q, dims)
        uv, _ = project(V)
        m = np.zeros((480*2, 640*2), np.uint8)
        cv2.fillConvexPoly(m, cv2.convexHull(np.round((uv*2+0.5)*16).astype(np.int32)), 1, 8, 4)
        return cv2.resize(m.astype(np.float32), (640, 480), interpolation=cv2.INTER_AREA)
    mf = mask.astype(np.float32)
    loss = lambda x: np.abs(sil(x)-mf).sum()
    vu = np.argwhere(mask).mean(0)
    d = np.array([(vu[1]-320)/F, (vu[0]-240)/F, 1]) @ RC
    c = CPOS + d*(dims[2]/2 - CPOS[2])/d[2]
    cands = [np.array([c[0], c[1], a]) for a in np.linspace(0, np.pi, 12, endpoint=False)]
    cands.sort(key=loss)
    best = None
    for x0 in cands[:3]:
        r = minimize(loss, x0, method='Nelder-Mead', options={'initial_simplex': [x0, x0+[.02, 0, 0], x0+[0, .02, 0], x0+[0, 0, .2]], 'maxiter': 300, 'xatol': 1e-4, 'fatol': 0.5})
        if best is None or r.fun < best.fun:
            best = r
    x = best.x.copy(); x[2] = (x[2] + np.pi/2) % np.pi - np.pi/2   # the long axis points towards +x (camera)
    return x

DEFAULT = dict(dt=0.004, noslip=0, condim=4, roll=0.0005, delay=0.1, mu_hand=1.0, mu_table=0.5, tor=0.02, tc=0.012, width=0.002, mass=0.25, kp=3.0, kd=0.05, tau=0.6, kpt=1.0,
               impratio=5.0, rad=0.015, rtip=0.0125, tipext=0.008, dx=0, dy=0, dz=0, rx=0, ry=0, rz=0, off_flex=0, off_pip=0, off_dip=0,
               off_t0=0, off_t1=0, off_t2=0, off_t3=0, sx=1, sy=1, sz=1, inert=1.0, com_x=0.0, com_z=0.0)
def load_params():
    p = dict(DEFAULT)
    f = os.path.join(HERE, 'params.json')
    if os.path.exists(f):
        p.update(json.load(open(f)))
    return p
