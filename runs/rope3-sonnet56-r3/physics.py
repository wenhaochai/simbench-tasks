"""MuJoCo simulation: rope = chain of capsules on ball joints (+ knots and the bead); the two jaws are
kinematic bodies that follow the recorded robot motion. The rope is moved only by contact, friction,
gravity and its joint springs."""
import numpy as np, mujoco
from calib import *
from kin import frames

P0 = dict(
    ext=0.004,      # tip extension along the tool axis (m)
    hx=0.0, hy=0.0,   # horizontal correction of the hand position (m), within the arm model's 1 cm
    off_d=0.0, off_w=0.0,   # finger offsets (m): across the jaws, sideways
    kj=KJ, g0=2.5,  # jaw angle = kj*(gripper-g0)
    mu_f=1.2, mu_t=0.6, mu_spin=0.002,
    stiff=4e-4, damp=3e-4, mass=0.007, mbead=0.004, rin=0.0047, mu_b=0.3,
    r=0.0036, rknot=0.0072, rbead=0.0105,
    length=0.225, tc=0.004, noslip=2, dt=0.001, fw=0.010, ft=0.006, lag=LAG, dx=0.0, dy=0.0, dz=0.0,
)
NSEG = 25
DT = 0.001
BEAD_S = 0.055
KNOTS = (0.007, 0.037, 0.170, 0.215)     # arc length from the bead end, for length 0.225
BACK_PIVOT, SIDE_PIVOT = 0.078, 0.012

def jaw_motion(joints, gripper, p, nstep, tgrid):
    """poses of the two jaws (2,nstep): position of the jaw frame and rotation matrix (columns a, d, w)"""
    idx = np.clip(tgrid + p['lag'], 0, len(joints) - 1)
    k = np.arange(len(joints))
    J = np.stack([np.interp(idx, k, joints[:, i]) for i in range(5)], 1)
    G = np.interp(idx, k, gripper)
    H, a, n, s, d = frames(J, DJ, ROLL0)
    w = np.cross(a, d)
    T = H + (DA + p['ext']) * a + DN * n + DS * s + (C + p['off_d']) * d + p['off_w'] * w
    T = T + [p['hx'], p['hy'], p['dz']]
    R0 = np.stack([a, d, w], 2)
    th = np.clip(p['kj'] * (G - p['g0']), -0.02, 1.7)
    c, sn = np.cos(th)[:, None], np.sin(th)[:, None]
    piv = T - BACK_PIVOT * a + SIDE_PIVOT * d
    a2, d2 = a * c + d * sn, -a * sn + d * c
    T2 = piv + BACK_PIVOT * a2 - SIDE_PIVOT * d2
    R1 = np.stack([a2, d2, w], 2)
    return (T, R0), (T2, R1)

def mat2quat(R):
    q = np.empty((len(R), 4))
    for i in range(len(R)):
        mujoco.mju_mat2Quat(q[i], R[i].ravel())
    return q

def build(p):
    l = p['length'] / NSEG
    mseg = p['mass'] / NSEG
    sc = p['length'] / 0.225
    fw, ft = p['fw'] / 2, p['ft'] / 2
    def finger(name, sign):
        return f'''<body name="{name}" gravcomp="1"><freejoint/>
      <inertial pos="0 0 0" mass="1" diaginertia="1e-2 1e-2 1e-2"/>
      <geom class="jaw" type="box" pos="-0.018 {sign*ft} 0" size="0.018 {ft} {fw}"/>
      <geom class="jaw" type="box" pos="-0.053 {sign*ft*1.8} 0" size="0.017 {ft*1.8} {fw*1.5}"/>
    </body>'''
    chain = ''
    for i in range(NSEG):
        pos = '0 0 0' if i == 0 else f'{l} 0 0'
        joint = '<freejoint/>' if i == 0 else f'<joint type="ball" stiffness="{p["stiff"]}" damping="{p["damp"]}" armature="2e-7"/>'
        chain += f'<body name="s{i}" pos="{pos}">{joint}<geom class="rope" type="capsule" fromto="0 0 0 {l} 0 0" size="{p["r"]}" mass="{mseg}"/>'
        for k in KNOTS:
            k *= sc
            if i * l <= k < (i + 1) * l or (i == NSEG - 1 and k >= NSEG * l):
                chain += f'<geom class="rope" type="sphere" pos="{k-i*l} 0 0" size="{p["rknot"]}" mass="0.0004"/>'
    chain += '</body>' * NSEG
    rc = 0.0030
    rm = p['rin'] + rc
    ring = ''
    for k in range(6):
        t0, t1 = k * np.pi / 3, (k + 1) * np.pi / 3
        ring += (f'<geom class="bead" type="capsule" size="{rc}" mass="{p["mbead"]/6}" '
                 f'fromto="0 {rm*np.cos(t0)} {rm*np.sin(t0)} 0 {rm*np.cos(t1)} {rm*np.sin(t1)}"/>')
    return f'''<mujoco>
  <option timestep="{p['dt']}" integrator="implicitfast" cone="elliptic" impratio="5" noslip_iterations="{p['noslip']}"/>
  <default>
    <default class="rope"><geom contype="1" conaffinity="2" condim="4" friction="0.05 {p['mu_spin']} 0.0001" solref="0.004 1"/></default>
    <default class="bead"><geom contype="3" conaffinity="3" condim="3" priority="1" friction="{p['mu_b']} 0.002 0.0001" solref="0.004 1"/></default>
    <default class="jaw"><geom contype="2" conaffinity="1" condim="4" priority="2" friction="{p['mu_f']} {p['mu_spin']} 0.0001" solref="{p['tc']} 1" solimp="0.92 0.98 0.001"/></default>
  </default>
  <worldbody>
    <geom name="table" type="plane" size="2 2 0.1" contype="2" conaffinity="1" condim="4" priority="1" friction="{p['mu_t']} {p['mu_spin']} 0.0001" solref="0.004 1"/>
    {finger("jaw0", -1)}{finger("jaw1", 1)}
    {chain}
    <body name="bead"><freejoint/>{ring}</body>
  </worldbody>
</mujoco>'''

def set_rope(m, d, X, p, bead_s):
    l = p['length'] / NSEG
    sc = p['length'] / 0.225
    z = np.full(NSEG + 1, p['r'] + 0.0005)
    sn = np.linspace(0, p['length'], NSEG + 1)
    for k in KNOTS:
        z = np.maximum(z, p['rknot'] - np.abs(sn - k * sc) * 0.25)
    zr = p['rin'] + 0.0030
    z = np.maximum(z, zr - p['rin'] + p['r'] + 0.0002 - np.abs(sn - bead_s) * 0.25)
    X = X.copy(); X[:, 2] = z
    prev = None
    node = X[0].copy()
    qadr = m.joint(int(m.body('s0').jntadr[0])).qposadr[0]
    for i in range(NSEG):
        t = X[i + 1] - node; t /= np.linalg.norm(t)
        y = np.cross([0, 0, 1], t); y /= np.linalg.norm(y) + 1e-12
        R = np.stack([t, y, np.cross(t, y)], 1)
        if i == 0:
            d.qpos[qadr:qadr + 3] = node
            mujoco.mju_mat2Quat(d.qpos[qadr + 3:qadr + 7], R.ravel())
        else:
            q = np.empty(4); mujoco.mju_mat2Quat(q, (prev.T @ R).ravel())
            adr = m.jnt_qposadr[m.body(f's{i}').jntadr[0]]
            d.qpos[adr:adr + 4] = q
        prev = R
        if i * l <= bead_s < (i + 1) * l:
            a = m.jnt_qposadr[m.body('bead').jntadr[0]]
            d.qpos[a:a + 3] = node + (bead_s - i * l) * t
            d.qpos[a + 2] = zr + 0.0001
            mujoco.mju_mat2Quat(d.qpos[a + 3:a + 7], R.ravel())
        node = node + l * t

def simulate(p, start, joints, gripper):
    start, bead_xy = start
    """start = output of rope_start. Returns rope nodes (frames,NSEG+1,3), rope segment rotations,
    jaw poses per frame."""
    nf = len(joints)
    dt = p['dt']
    sub = int(round(0.1 / dt))
    nstep = (nf - 1) * sub + 1
    tgrid = np.arange(nstep) / sub
    jaws = jaw_motion(joints, gripper, p, nstep, tgrid)
    m = mujoco.MjModel.from_xml_string(build(p))
    d = mujoco.MjData(m)
    X = start + [p['dx'], p['dy'], 0]
    sn = np.linspace(0, 1, len(X))
    bead_s = BEAD_S * p['length'] / 0.225
    if bead_xy is not None:
        fine = np.linspace(0, 1, 500)
        F = np.stack([np.interp(fine, sn, X[:, i]) for i in range(2)], 1)
        bead_s = fine[np.argmin(((F - bead_xy)**2).sum(1))] * p['length']
        bead_s = float(np.clip(bead_s, KNOTS[1] * p['length'] / 0.225 + 0.010, KNOTS[2] * p['length'] / 0.225 - 0.010))
    set_rope(m, d, X, p, bead_s)
    bid = m.body('bead').id
    bead = np.zeros((nf, 3)); beadR = np.zeros((nf, 3, 3))
    adr = []
    qp = np.zeros((2, nstep, 7)); qv = np.zeros((2, nstep, 6))
    for j, name in enumerate(('jaw0', 'jaw1')):
        jid = m.body(name).jntadr[0]
        adr.append((m.jnt_qposadr[jid], m.jnt_dofadr[jid]))
        T, R = jaws[j]
        qp[j, :, :3] = T; qp[j, :, 3:] = mat2quat(R)
        qv[j, :-1, :3] = np.diff(T, axis=0) / dt
        # angular velocity in the body frame
        dR = np.einsum('nji,njk->nik', R[:-1], R[1:])
        qv[j, :-1, 3:] = np.stack([dR[:, 2, 1] - dR[:, 1, 2], dR[:, 0, 2] - dR[:, 2, 0], dR[:, 1, 0] - dR[:, 0, 1]], 1) / (2 * dt)
    ids = [m.body(f's{i}').id for i in range(NSEG)]
    l = p['length'] / NSEG
    nodes = np.zeros((nf, NSEG + 1, 3)); rots = np.zeros((nf, NSEG, 3, 3))
    qadr = [a for a, _ in adr]; vadr = [b for _, b in adr]
    qpos, qvel = d.qpos, d.qvel
    for n in range(nstep):
        for j in (0, 1):
            qpos[qadr[j]:qadr[j] + 7] = qp[j, n]
            qvel[vadr[j]:vadr[j] + 6] = qv[j, n]
        if n % sub == 0:
            f = n // sub
            mujoco.mj_kinematics(m, d)
            R = d.xmat[ids].reshape(-1, 3, 3)
            nodes[f, :-1] = d.xpos[ids]
            nodes[f, -1] = d.xpos[ids[-1]] + R[-1][:, 0] * l
            rots[f] = R
            bead[f] = d.xpos[bid]; beadR[f] = d.xmat[bid].reshape(3, 3)
        if n < nstep - 1:
            mujoco.mj_step(m, d)
    frames_idx = np.arange(nf) * sub
    return nodes, (rots, bead, beadR), [(T[frames_idx], R[frames_idx]) for T, R in jaws]
