"""MuJoCo simulation. Only the hand and the finger actuators are driven by the recording; the mug is free."""
import numpy as np, mujoco
from scipy.spatial.transform import Rotation as Rot
import scene as S

P = dict(mass=.09, mu=1.0, mu_tor=.01, force=25., dt=.001, pad_w=.022, pad_t=.012, tree_mu=.6,
         table_mu=.8, solref=.004, wall=.003)

def quat(R):
    q = Rot.from_matrix(R).as_quat()
    return np.r_[q[3], q[:3]]

def f(v):
    return ' '.join(f'{x:.6g}' for x in np.ravel(v))

def build(tree_pose, mug_pose, width0, p):
    mesh, mg = [], []
    parts = S.mug_parts(wall=p['wall'], n=36)
    vol = np.ones(len(parts))
    for i, v in enumerate(parts):
        mesh.append(f'<mesh name="m{i}" vertex="{f(v)}"/>')
        mg.append(f'<geom type="mesh" mesh="m{i}" class="mug"/>')
    tparts, branches = S.tree_parts(*tree_pose)
    tg = []
    for i in (0, 1):
        mesh.append(f'<mesh name="t{i}" vertex="{f(tparts[i])}"/>')
        tg.append(f'<geom type="mesh" mesh="t{i}" class="tree"/>')
    for J, E in branches:
        tg.append(f'<geom type="capsule" fromto="{f(J)} {f(E)}" size="{S.TREE["branch_r"]}" class="tree"/>')
    # inertia of a thin walled cup
    m, r, H = p['mass'], .041, S.MUG['H']
    I = [m * (r * r / 2 + H * H / 12) * 1.0] * 2 + [m * r * r * .9]
    x, y, yaw = mug_pose
    w, t, L = p['pad_w'] / 2, p['pad_t'], S.FINGER_L
    fingers = ''
    for name, s in (('fa', 1), ('fb', -1)):
        fingers += f'''<body name="{name}" gravcomp="1">
          <joint name="{name}" type="slide" axis="{s} 0 0" damping="8" armature=".05"/>
          <inertial pos="0 0 .19" mass=".05" diaginertia="1e-4 1e-4 1e-4"/>
          <geom type="box" pos="{s*t/2} {S.FINGER_OFF} {L-.032}" size="{t/2} {w} .032" class="pad"/>
          <geom type="box" pos="{s*(t/2+.008)} {S.FINGER_OFF} {L-.084}" size=".013 .016 .02" class="hand"/>
        </body>'''
    xml = f'''<mujoco>
  <option timestep="{p['dt']}" integrator="implicitfast" cone="elliptic" impratio="10" noslip_iterations="3"/>
  <default>
    <geom solref="{p['solref']} 1" solimp=".95 .99 .001"/>
    <default class="mug"><geom contype="1" conaffinity="2" condim="4" friction="{p['table_mu']} .005 .0001" mass="0"/></default>
    <default class="tree"><geom contype="2" conaffinity="1" condim="4" friction="{p['tree_mu']} .003 .0001"/></default>
    <default class="pad"><geom contype="2" conaffinity="1" condim="4" priority="1" friction="{p['mu']} {p['mu_tor']} .0001"/></default>
    <default class="hand"><geom contype="2" conaffinity="1" friction=".4 .005 .0001"/></default>
  </default>
  <asset>{''.join(mesh)}</asset>
  <worldbody>
    <geom type="plane" pos="0 0 {S.ZT}" size="3 3 .1" class="tree" friction="{p['table_mu']} .005 .0001"/>
    {''.join(tg)}
    <body name="mug" pos="{x} {y} {S.ZT+.0003}" quat="{f(quat(Rot.from_euler('z', yaw).as_matrix()))}">
      <freejoint name="mug"/>
      <inertial pos="0.003 0 {H*.42}" mass="{m}" diaginertia="{f(I)}"/>
      {''.join(mg)}
    </body>
    <body name="hand" gravcomp="1">
      <freejoint name="hand"/>
      <inertial pos="0 0 .08" mass="50" diaginertia="5 5 5"/>
      <geom type="box" pos="0 0 .075" size=".085 .03 .055" class="hand"/>
      <geom type="cylinder" pos="0 0 .01" size=".045 .02" class="hand"/>
      {fingers}
    </body>
  </worldbody>
  <actuator>
    <position joint="fa" kp="3000" forcerange="-{p['force']} {p['force']}" ctrlrange="0 .06"/>
    <position joint="fb" kp="3000" forcerange="-{p['force']} {p['force']}" ctrlrange="0 .06"/>
  </actuator>
</mujoco>'''
    return mujoco.MjModel.from_xml_string(xml)

class Robot:
    """The recording, sampled at video time (in frames)."""
    def __init__(s, rec):
        s.n = len(rec['t']); s.t = np.asarray(rec['t'], float)
        s.joints = np.asarray(rec['joints'], float); s.grip = np.asarray(rec['gripper'], float)
        s.pos = np.asarray(rec['hand'], float)
        s.quat = Rot.from_matrix(rec['hand_rot']).as_quat()
        for i in range(1, s.n):
            if s.quat[i] @ s.quat[i - 1] < 0:
                s.quat[i] *= -1
    def __call__(s, k):
        k = min(max(k + S.LAG, 0), s.n - 1); a = int(k); b = min(a + 1, s.n - 1); w = k - a
        lerp = lambda x: (1 - w) * x[a] + w * x[b]
        q = lerp(s.quat); q = q / np.linalg.norm(q)
        return lerp(s.pos), q, float(lerp(s.grip)), lerp(s.joints)

def simulate(rec, tree_pose, mug_pose, params=None, stop=None):
    """Returns (frames,7) mug poses [xyz, wxyz] and (frames,) finger positions, one continuous run."""
    p = dict(P, **(params or {}))
    rob = Robot(rec)
    model = build(tree_pose, mug_pose, rob.grip[0], p)
    data = mujoco.MjData(model)
    jh = model.joint('hand'); hq, hv = jh.qposadr[0], jh.dofadr[0]
    mq = model.joint('mug').qposadr[0]
    fq = [model.joint(n).qposadr[0] for n in ('fa', 'fb')]
    def pose(k):
        pos, q, g, _ = rob(k)
        return pos, q, g
    pos, q, g = pose(0)
    data.qpos[hq:hq + 7] = np.r_[pos, q[3], q[:3]]
    for a in fq:
        data.qpos[a] = g / 2
    data.ctrl[:] = g / 2
    dt = model.opt.timestep
    out, fing = [], []
    for k in range(rob.n):
        if k:
            t0, t1 = rob.t[k - 1], rob.t[k]
            n = max(1, int(round((t1 - t0) / dt)))
            h = (t1 - t0) / n
            model.opt.timestep = h
            for i in range(n):
                a = k - 1 + i / n
                pos, q, g = pose(a); pos2, q2, _ = pose(a + 1 / n)
                R1 = Rot.from_quat(q)
                data.qpos[hq:hq + 7] = np.r_[pos, q[3], q[:3]]
                data.qvel[hv:hv + 3] = (pos2 - pos) / h
                data.qvel[hv + 3:hv + 6] = (R1.inv() * Rot.from_quat(q2)).as_rotvec() / h
                data.ctrl[:] = min(max(g / 2, 0), .056)
                mujoco.mj_step(model, data)
        out.append(data.qpos[mq:mq + 7].copy())
        fing.append([data.qpos[a] for a in fq])
        if stop is not None and k >= stop:
            break
    return np.array(out), np.array(fing)
