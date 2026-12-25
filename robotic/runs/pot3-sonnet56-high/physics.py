"""MuJoCo model of the kitchen, the pot and the gripper, and one run of the recording.

The pot is a free body. It moves only by gravity and by MuJoCo contact and friction with the
kitchen and the gripper. The recording is used for one thing: it is the command of the arm and
finger servos. Both servos have a force limit, so the arm yields when something cannot move
out of its way. Nothing here reads the pot's state to decide anything.

Model units are metres (one unit of the robot frame = 0.1 m)."""
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation
import params as P

S = 0.1                      # robot unit -> metre
ARM_JOINTS = ('hx', 'hy', 'hz', 'az', 'ay', 'ax')

DEFAULT = dict(
    dt=0.001,
    n_seg=28,                # flat pieces in the pot wall
    n_foot=10,               # contact points under the pot
    mass=0.129, com_h=0.27,   # pot mass (kg), height of its centre of mass (fraction)
    mu_pot_counter=0.743, mu_pot_finger=0.554, mu_torsion=0.0014,
    contact_t=0.00906,         # contact time constant, pot against kitchen (s)
    finger_t=0.00522,          # ... pot against finger (stiffer, so the wall is not pierced)
    housing_t=0.02411,          # ... pot against the gripper housing
    kp=3000.0, fmax=12.0,    # finger servos: stiffness (N/m), force limit (N)
    arm_kp=2e4, arm_fmax=48.5, arm_mass=2.0,       # arm servo: same, per axis
)


def v(a):
    return ' '.join(f'{x:.6f}' for x in np.ravel(a))


def box(name, lo, hi, extra=''):
    lo, hi = np.array(lo, float) * S, np.array(hi, float) * S
    return f'<geom name="{name}" type="box" pos="{v((lo+hi)/2)}" size="{v((hi-lo)/2)}" {extra}/>'


def scene_xml(cfg):
    zc, zs = P.Z_COUNTER, P.Z_SINK
    x0, y0, x1, y1 = P.COUNTER
    sx0, sy0, sx1, sy1, sr = P.SINK
    kit = 'class="kitchen"'
    low = zs - 0.25
    g = [box('cl', (x0, y0, low), (sx0, y1, zc), kit),
         box('cr', (sx1, y0, low), (x1, y1, zc), kit),
         box('cf', (sx0, y0, low), (sx1, sy0, zc), kit),
         box('cb', (sx0, sy1, low), (sx1, y1, zc), kit),
         box('sink', (sx0, sy0, low), (sx1, sy1, zs), kit)]
    # rounded corners of the bowl: a 45 degree block in each corner
    for i, (cx, cy, ang) in enumerate(((sx0, sy0, 45), (sx1, sy0, 135), (sx1, sy1, 225), (sx0, sy1, 315))):
        d = sr * (np.sqrt(2) - 1)           # distance from the corner to the arc
        half = d * S / np.sqrt(2)
        c = np.array([cx, cy, 0]) * S
        g.append(f'<geom name="corner{i}" type="box" pos="{v([c[0], c[1], (zs+zc)/2*S])}" '
                 f'euler="0 0 {ang}" size="{half:.5f} {2*d*S:.5f} {(zc-zs)/2*S:.5f}" {kit}/>')
    g.append(box('panel', (-0.35, 3.37, zc), (-0.08, 5.45, 5.0), kit))
    g.append(box('backwall', (-0.5, 5.35, zs), (7.5, 5.6, 5.0), kit))
    fx, fy = P.FAUCET
    g.append(f'<geom name="faucet" type="capsule" fromto="{fx*S} {fy*S} {zc*S} {fx*S} {fy*S} {(zc+1.6)*S}" size="0.022" {kit}/>')
    return '\n'.join(g)


def pot_xml(cfg):
    """Ring of wall pieces with a rounded lip, raised band, two handle tabs, bottom, feet."""
    R, H, w = P.POT_R, P.POT_H, P.POT_WALL
    n = cfg['n_seg']
    out = []
    zb0, zb1 = P.BAND_Z[0] * H, P.BAND_Z[1] * H
    top = H - w / 2
    for i in range(n):
        a = 2 * np.pi * i / n
        deg = np.degrees(a)
        c, s = np.cos(a), np.sin(a)
        half = R * np.tan(np.pi / n)
        r = R - w / 2
        out.append(f'<geom class="pot" name="w{i}" type="box" pos="{v([r*c*S, r*s*S, (top+0.03)/2*S])}" '
                   f'size="{v([w/2*S, half*S, (top-0.03)/2*S])}" euler="0 0 {deg:.3f}"/>')
        a0 = np.array([r*c + half*s, r*s - half*c, top]) * S
        a1 = np.array([r*c - half*s, r*s + half*c, top]) * S
        out.append(f'<geom class="pot" name="r{i}" type="capsule" fromto="{v(a0)} {v(a1)}" size="{w/2*S:.5f}"/>')
        rb = R + P.POT_BAND / 2
        out.append(f'<geom class="pot" name="b{i}" type="box" pos="{v([rb*c*S, rb*s*S, (zb0+zb1)/2*S])}" '
                   f'size="{v([P.POT_BAND/2*S, half*S, (zb1-zb0)/2*S])}" euler="0 0 {deg:.3f}"/>')
    out.append(f'<geom class="pot" name="bottom" type="cylinder" pos="0 0 {0.08*S}" size="{(R-w/2)*S:.5f} {0.05*S:.5f}"/>')
    # the pot stands on a ring of small feet: few, well spread contact points
    for i in range(cfg['n_foot']):
        a = 2 * np.pi * (i + 0.5) / cfg['n_foot']
        r = R - 0.07
        out.append(f'<geom class="pot" name="f{i}" type="sphere" pos="{v([r*np.cos(a)*S, r*np.sin(a)*S, 0.05*S])}" size="{0.05*S:.5f}"/>')
    zt0, zt1 = P.TAB_Z[0] * H, P.TAB_Z[1] * H
    for i, deg in enumerate((0, 180)):
        a = np.radians(deg)
        r = R + P.TAB_LEN / 2
        out.append(f'<geom class="pot" name="t{i}" type="box" pos="{v([r*np.cos(a)*S, r*np.sin(a)*S, (zt0+zt1)/2*S])}" '
                   f'size="{v([P.TAB_LEN/2*S, P.TAB_W*S, (zt1-zt0)/2*S])}" euler="0 0 {deg}"/>')
    return '\n'.join(out)


def tool_rotation():
    """Gripper axes (x closing, z up the tool) in the frame of the recorded position."""
    return Rotation.from_euler('xz', [np.radians(P.TILT), P.FINGER_YAW])


def finger_geoms(name):
    """Pad, narrower tip, and the knuckle that joins the pad to the housing."""
    T, W, L = P.FINGER_T, P.FINGER_W, P.FINGER_LEN
    z0, tip = -P.TIP, 0.07
    pad = (f'<geom class="finger" name="{name}a" type="box" pos="0 0 {(z0+tip+(L-tip)/2)*S:.5f}" '
           f'size="{v([T/2*S, W/2*S, (L-tip)/2*S])}"/>')
    end = (f'<geom class="finger" name="{name}b" type="box" pos="0 0 {(z0+tip/2)*S:.5f}" '
           f'size="{v([T/2*S*0.8, W/2*S*0.6, tip/2*S])}"/>')
    side = -1 if name == 'l' else 1
    xa, xb = sorted((-side * 0.02, side * 0.11))
    za, zb = z0 + L - 0.06, 0.66
    knuckle = (f'<geom class="finger" name="{name}k" type="box" '
               f'pos="{v([(xa+xb)/2*S, 0, (za+zb)/2*S])}" size="{v([(xb-xa)/2*S, 0.13*S, (zb-za)/2*S])}"/>')
    return pad + end + knuckle


def half_gap(opening):
    """Distance of each finger's centre from the gripper axis for a recorded opening."""
    return P.FINGER_T / 2 + 0.05 * np.clip(opening, 0.0, 4.2)


def tcp():
    """Point between the finger tips, relative to the recorded position (rotation centre)."""
    return P.GRIP + tool_rotation().apply([0, 0, 0.1 - P.TIP])


def hand_pose(pos, rv):
    """Gripper transform for a recorded pose: rotation about the tool centre point."""
    R = Rotation.from_rotvec(rv)
    c = tcp()
    return pos + c - R.apply(c), R


def arm_xml(cfg):
    """Position servos for the six arm joints, critically damped and force limited."""
    kp, f, m = cfg['arm_kp'], cfg['arm_fmax'], cfg['arm_mass']
    out = []
    for j in ARM_JOINTS[:3]:
        out.append(f'<position name="s{j}" joint="{j}" kp="{kp}" kv="{2*np.sqrt(kp*m)}" forcerange="{-f} {f}"/>')
    kr, tm = kp / 50, f * 0.15
    kv = 2 * np.sqrt(kr * 0.025)
    for j in ARM_JOINTS[3:]:
        out.append(f'<position name="s{j}" joint="{j}" kp="{kr}" kv="{kv}" forcerange="{-tm} {tm}"/>')
    return ''.join(out)


def model_xml(cfg):
    R, H = P.POT_R, P.POT_H
    m = cfg['mass']
    # thin walled cylinder, heavier bottom
    r, h = R * S, H * S
    ixx = m * (r * r / 2 + h * h / 12) * 0.9
    izz = m * r * r * 0.85
    tr = tool_rotation()
    q = tr.as_quat()
    tq = v([q[3], q[0], q[1], q[2]])
    c0 = tcp()                  # the hand body sits at the tool centre point
    C = c0 * S
    G = (P.GRIP - c0) * S
    body_c = (P.GRIP + tr.apply([0, 0, 1.09]) - c0) * S
    base_c = (P.GRIP + tr.apply([0, 0, 0.57]) - c0) * S
    stroke = (f'limited="true" range="{half_gap(0)*S-0.0005:.5f} {half_gap(4.2)*S+0.001:.5f}" '
              f'solreflimit="0.004 1"')
    mt = cfg['mu_torsion']
    ft, ht = cfg['finger_t'], cfg['housing_t']
    return f'''
<mujoco>
  <compiler angle="degree"/>
  <option timestep="{cfg['dt']}" gravity="0 0 -9.81" integrator="implicitfast" cone="elliptic" impratio="8" iterations="60" noslip_iterations="4"/>
  <default>
    <geom solref="{cfg['contact_t']} 1" solimp="0.95 0.99 0.0005" margin="0"/>
    <default class="kitchen"><geom friction="{cfg['mu_pot_counter']} 0.003 0.0001" condim="4" contype="2" conaffinity="1"/></default>
    <default class="pot"><geom friction="{cfg['mu_pot_counter']} 0.003 0.0001" condim="4" contype="1" conaffinity="6" mass="0"/></default>
    <default class="finger"><geom friction="{cfg['mu_pot_finger']} {mt} 0.0001" condim="4" contype="4" conaffinity="1" priority="1" mass="0" solref="{ft} 1"/></default>
  </default>
  <worldbody>
    {scene_xml(cfg)}
    <body name="pot" pos="0 0 0">
      <freejoint name="potj"/>
      <inertial pos="0 0 {cfg['com_h']*h:.5f}" mass="{m}" diaginertia="{ixx:.3e} {ixx:.3e} {izz:.3e}"/>
      {pot_xml(cfg)}
    </body>
    <body name="hand" pos="{v(C)}" gravcomp="1">
      <joint name="hx" type="slide" axis="1 0 0"/>
      <joint name="hy" type="slide" axis="0 1 0"/>
      <joint name="hz" type="slide" axis="0 0 1"/>
      <joint name="az" type="hinge" axis="0 0 1" armature="0.005"/>
      <joint name="ay" type="hinge" axis="0 1 0" armature="0.005"/>
      <joint name="ax" type="hinge" axis="1 0 0" armature="0.005"/>
      <inertial pos="0 0 0" mass="{cfg['arm_mass']}" diaginertia="0.02 0.02 0.02"/>
      <geom class="finger" name="housing" solref="{ht} 1" type="box" pos="{v(body_c)}" quat="{tq}" size="{v([0.48*S, 0.31*S, 0.46*S])}"/>
      <geom class="finger" name="hbase" solref="{ht} 1" type="box" pos="{v(base_c)}" quat="{tq}" size="{v([0.36*S, 0.22*S, 0.09*S])}"/>
      <body name="fl" pos="{v(G)}" quat="{tq}" gravcomp="1">
        <joint name="jl" type="slide" axis="-1 0 0" {stroke} damping="8" armature="0.02"/>
        <inertial pos="0 0 0" mass="0.05" diaginertia="2e-5 2e-5 1e-5"/>
        {finger_geoms('l')}
      </body>
      <body name="fr" pos="{v(G)}" quat="{tq}" gravcomp="1">
        <joint name="jr" type="slide" axis="1 0 0" {stroke} damping="8" armature="0.02"/>
        <inertial pos="0 0 0" mass="0.05" diaginertia="2e-5 2e-5 1e-5"/>
        {finger_geoms('r')}
      </body>
    </body>
  </worldbody>
  <equality><joint joint1="jl" joint2="jr" solref="0.004 1"/></equality>
  <actuator>
    {arm_xml(cfg)}
    <position name="al" joint="jl" kp="{cfg['kp']}" forcerange="{-cfg['fmax']} {cfg['fmax']}"/>
    <position name="ar" joint="jr" kp="{cfg['kp']}" forcerange="{-cfg['fmax']} {cfg['fmax']}"/>
  </actuator>
</mujoco>'''


class Motion:
    """Recorded robot motion, linear between frames. Index is in frames."""

    def __init__(self, state):
        st = np.asarray(state, float)
        st = np.nan_to_num(st)
        self.pos = st[:, :3].copy()
        self.open = st[:, 6].copy()
        rpy = st[:, 3:6] - P.NOMINAL_RPY
        rpy = (rpy + 1.8) % 3.6 - 1.8          # angles wrap at +-180 deg = +-1.8
        self.dR = Rotation.from_euler('xyz', rpy * 100.0, degrees=True)
        self.rotvec = self.dR.as_rotvec()
        for i in range(1, len(self.rotvec)):   # keep the vector continuous
            a = self.rotvec[i]
            n = np.linalg.norm(a)
            if n > 1e-9:
                alt = a * (1 - 2 * np.pi / n)
                if np.linalg.norm(alt - self.rotvec[i-1]) < np.linalg.norm(a - self.rotvec[i-1]):
                    self.rotvec[i] = alt
        self.n = len(st)

    def __call__(self, tau):
        tau = float(np.clip(tau, 0, self.n - 1))
        i = min(int(tau), max(self.n - 2, 0))
        j = min(i + 1, self.n - 1)
        a = tau - i
        pos = self.pos[i] * (1 - a) + self.pos[j] * a
        vel = self.pos[j] - self.pos[i]                     # units per frame
        op = self.open[i] * (1 - a) + self.open[j] * a
        rv = self.rotvec[i] * (1 - a) + self.rotvec[j] * a
        return pos, vel, op, rv, self.rotvec[j] - self.rotvec[i]


def simulate(state, t, pot_xy, pot_yaw, pot_z=None, cfg=None):
    """Run the whole recording once. Returns a dict with, per frame, the pose of the pot and
    of the simulated gripper (positions in robot units, rotation matrices) and the finger gaps.
    """
    cfg = dict(DEFAULT, **(cfg or {}))
    model = mujoco.MjModel.from_xml_string(model_xml(cfg))
    data = mujoco.MjData(model)
    mot = Motion(state)
    n = mot.n
    t = np.asarray(t, float)
    frame_dt = float(np.median(np.diff(t))) if len(t) > 1 else 0.2
    if not np.isfinite(frame_dt) or frame_dt <= 0:
        frame_dt = 0.2
    pj = model.joint('potj').qposadr[0]
    hq = [model.joint(j).qposadr[0] for j in ARM_JOINTS]
    jl = model.joint('jl').qposadr[0]
    jr = model.joint('jr').qposadr[0]
    # A position servo with damping lags a moving target by kv/kp; command that far ahead.
    lead = -model.actuator_biasprm[:6, 2] / model.actuator_gainprm[:6, 0]
    c0 = tcp()

    def setpoint(tau, moving):
        """Arm joint positions and velocities that reproduce the recording at tau."""
        pos, vel, op, rv, drv = mot(tau)
        ang = Rotation.from_rotvec(rv).as_euler('xyz')
        q = np.r_[pos * S, ang[::-1]]                      # hx hy hz az ay ax
        qd = np.zeros(6)
        if moving and 0 <= tau < n - 1:
            qd[:3] = vel * S / frame_dt
            if np.abs(drv).max() > 0:
                a1 = Rotation.from_rotvec(rv + 0.05 * drv).as_euler('xyz')
                d = (a1 - ang + np.pi) % (2 * np.pi) - np.pi
                qd[3:] = d[::-1] / (0.05 * frame_dt)
        return q, qd, op

    def drive(tau, moving=True):
        """Command the arm and finger servos from the recording."""
        q, qd, op = setpoint(tau, moving)
        # angles: go to the nearest equivalent of the target, never the long way round
        q[3:] -= 2 * np.pi * np.round((q[3:] - data.qpos[hq[3:]]) / (2 * np.pi))
        data.ctrl[:6] = q + qd * lead
        data.ctrl[6:] = half_gap(op) * S

    z0 = P.Z_COUNTER if pot_z is None else pot_z
    data.qpos[pj:pj+3] = np.array([pot_xy[0], pot_xy[1], z0 + 0.003]) * S
    data.qpos[pj+3:pj+7] = [np.cos(pot_yaw/2), 0, 0, np.sin(pot_yaw/2)]
    data.qpos[jl] = data.qpos[jr] = half_gap(mot.open[0]) * S
    data.qpos[hq] = setpoint(0, False)[0]
    # let the pot settle on its support before the recording starts
    for _ in range(int(round(0.3 / cfg['dt']))):
        drive(0, moving=False)
        mujoco.mj_step(model, data)

    res = dict(pot_pos=[], pot_mat=[], hand_pos=[], hand_mat=[], gap=[])
    sim_t = 0.0                                 # seconds since state index 0
    for k in range(n):
        target = max(k - P.FRAME_LAG, 0.0) * frame_dt
        while sim_t < target - 1e-9:
            drive(sim_t / frame_dt)
            mujoco.mj_step(model, data)
            sim_t += cfg['dt']
        q = data.qpos[pj+3:pj+7]
        mat = Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()
        pos = data.qpos[pj:pj+3] / S
        if not np.all(np.isfinite(pos)):
            pos = res['pot_pos'][-1] if res['pot_pos'] else np.array([pot_xy[0], pot_xy[1], z0])
            mat = res['pot_mat'][-1] if res['pot_mat'] else np.eye(3)
        res['pot_pos'].append(np.array(pos))
        res['pot_mat'].append(mat)
        # where the gripper actually is (it may have yielded), as a transform that takes a
        # point given relative to the recorded position to the world
        arm = data.qpos[hq]
        Rh = Rotation.from_euler('xyz', arm[3:][::-1]).as_matrix()
        res['hand_pos'].append(arm[:3] / S + c0 - Rh @ c0)
        res['hand_mat'].append(Rh)
        res['gap'].append((data.qpos[jl] / S, data.qpos[jr] / S))
    return {k: np.array(x) for k, x in res.items()}
