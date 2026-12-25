"""Contact physics of the scene (MuJoCo).  The robot log drives the flange and
the two finger carriages; the mug is a free rigid body that is moved only by
contact, friction and gravity."""
import numpy as np, mujoco
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation as Ro

# ---- geometry (metres), fitted on the three example videos -------------------
MUG = dict(Rb=.0389, Rt=.0403, H=.0875, t=.0026, hz=.0824, ho=.0313, w=.015, hl=.0024, ho2=.0297, zs=.046)
TREE = dict(a=.0776, tb=.015, p=.0115, yawoff=-.056, r=.0047,
            # dowels: root height, elevation (rad), length from post face, face normal
            dowels=[(.306, .358, .089, (1, 0)), (.144, .399, .092, (1, 0)),
                    (.223, .280, .092, (0, 1)), (.154, .304, .084, (-1, 0))],
            sink=.0026)  # height of the branches in contact, below the height seen in the image (fitted)
PHYS = dict(mass=.095, comx=0.0057102, comz=0.038979, mu_pad=0.57373, mu_wood=0.11545, mu_table=0.56551, kx=3578.5, dx=8., kr=5.7561, dr=.02, zpiv=.19, pad_tc=.006, wood_tc=.004,
            z0=.100, ztip=.245, padw=0.0158, face=-5.6544e-05, cx=0.0025232, cy=0.0034891, psi=0.03791, shear=1.407, dt=.001, tors=0.0075862, impratio=5.)

def handle_path(m=MUG):
    """centre line of the handle strap in the (r, z) plane, top bar first"""
    Rt, Rb, h = m['Rt'], m['Rb'], .0016
    z = m['hz'] - h
    return np.array([[Rt - .002, z], [Rt + m['ho'] - .008, z], [Rt + m['ho'] - .0035, z - .0015], [Rt + m['ho'] - h, z - .006],
                     [Rt + m['ho'] - h, .062], [Rt + m['ho2'] - h, .046], [Rt + .022, .030], [Rt + .012, .016], [Rb + .005, .007]])

def quat(R): 
    q = Ro.from_matrix(R).as_quat(); return np.array([q[3], q[0], q[1], q[2]])
def fmt(v): return ' '.join('%.6g' % x for x in np.ravel(v))

def seg_box(a, b, hw, ht, extra, ov=.0):
    """box along the segment a-b of the r-z plane (handle), half width hw in y"""
    a, b = np.array([a[0], 0, a[1]]), np.array([b[0], 0, b[1]]); d = b - a; L = np.linalg.norm(d); x = d / L
    y = np.array([0, 1., 0]); R = np.stack([x, y, np.cross(x, y)], 1)
    return f'<geom type="box" pos="{fmt((a+b)/2)}" quat="{fmt(quat(R))}" size="{fmt([L/2+ov, hw, ht])}" {extra}/>'

def mug_xml(P, nf=48):
    m = MUG; g = []
    ex = 'class="mug"'
    tilt = np.arctan2(m['Rt'] - m['Rb'], m['H'])
    for i in range(nf):
        a = 2 * np.pi * (i + .5) / nf; rm = (m['Rb'] + m['Rt']) / 2 - m['t'] / 2
        R = Ro.from_euler('z', a).as_matrix() @ Ro.from_euler('y', tilt).as_matrix()
        g.append(f'<geom name="w{i}" type="box" pos="{fmt([rm*np.cos(a), rm*np.sin(a), m["H"]/2])}" quat="{fmt(quat(R))}" '
                 f'size="{fmt([m["t"]/2, rm*np.tan(np.pi/nf)*1.02, m["H"]/2])}" {ex}/>')
    g.append(f'<geom name="mbot" type="cylinder" pos="0 0 .003" size="{m["Rb"]-.0015} .003" {ex}/>')
    p = handle_path()
    for i in range(len(p) - 1): g.append(seg_box(p[i], p[i+1], m['w']/2, .0016, ex, .0008))
    g.append(seg_box([m['Rb'], m['zs']], [m['Rt'] + m['ho2'] - .002, m['zs']], m['w']/2, .0014, ex))
    return '\n'.join(g)

def tree_xml(pose, P):
    T = TREE; x, y, yaw = pose
    g = [f'<body name="tree" pos="{x:.6g} {y:.6g} 0" euler="0 0 {yaw:.6g}">',
         f'<geom name="base" class="wood" type="box" pos="0 0 {T["tb"]/2}" size="{T["a"]} {T["a"]} {T["tb"]/2}"/>',
         f'<body name="post" euler="0 0 {T["yawoff"]}"><geom name="post" class="wood" type="box" pos="0 0 .21" size="{T["p"]} {T["p"]} .197"/>']
    for i, (h, e, L, d) in enumerate(T['dowels']):
        d = np.array([d[0], d[1], 0.]); h = h - T['sink']; r = d * (T['p'] - .004) + [0, 0, h]; v = d * np.cos(e) + [0, 0, np.sin(e)]
        g.append(f'<geom name="dowel{i}" class="wood" type="cylinder" fromto="{fmt(np.r_[r, d*T["p"]+[0,0,h]+v*L])}" size="{T["r"]}"/>')
    return '\n'.join(g) + '</body></body>'

def finger_xml(s, P):
    """s=+1/-1: finger on the +x/-x side of the flange frame.  The carriage follows
    the log; the soft fin-ray finger is a pad on a sprung slide and a sprung hinge."""
    n = 'p' if s > 0 else 'n'; ht = .004; L = (P['ztip'] - P['z0']) / 2; zc = P['zpiv']
    return f'''<body name="car_{n}" gravcomp="1"><joint name="sl_{n}" type="slide" axis="{s} 0 0"/><inertial pos="0 0 .1" mass="200" diaginertia="1 1 1"/>
<body name="pad_{n}" gravcomp="1" pos="{s*P['face']} 0 {zc}"><joint name="px_{n}" type="slide" axis="{s} 0 {-P['shear']}" stiffness="{P['kx']}" damping="{P['dx']}"/>
<joint name="pr_{n}" type="hinge" axis="0 1 0" stiffness="{P['kr']}" damping="{P['dr']}"/>
<inertial pos="0 0 0" mass=".04" diaginertia="8e-5 8e-5 2e-5"/>
<geom name="pad_{n}" class="pad" type="box" pos="{s*ht} 0 {P['z0']+L-zc}" size="{ht} {P['padw']} {L}"/>
<geom name="back_{n}" class="pad" type="mesh" mesh="back_{n}" mass="0"/></body>
<geom name="hold_{n}" class="pad" type="box" pos="{s*.022} 0 .118" size=".020 .0145 .034"/></body>'''

def back_mesh(s, P):
    """the tapering back of the finger, a few millimetres slimmer than it looks"""
    v = [(s * x, y, z - P['zpiv']) for x, z in ((.002, .150), (.036, .150), (.036, .158), (.004, P['ztip'] - .001), (.002, P['ztip'] - .001)) for y in (-.0110, .0110)]
    return f'<mesh name="back_{"p" if s > 0 else "n"}" vertex="{fmt(v)}"/>'

def build(mug_pose, tree_pose, P=PHYS):
    x, y, yaw = mug_pose
    xml = f'''<mujoco><compiler angle="radian"/>
<option timestep="{P['dt']}" integrator="implicitfast" cone="elliptic" impratio="{P['impratio']}" iterations="40" noslip_iterations="4"/>
<default>
 <default class="mug"><geom contype="1" conaffinity="6" condim="4" density="0" friction="{P['mu_wood']} {P['tors']} .0001" solref="{P['wood_tc']} 1" priority="0" margin="0"/></default>
 <default class="wood"><geom contype="2" conaffinity="1" condim="4" friction="{P['mu_wood']} {P['tors']} .0001" solref="{P['wood_tc']} 1" priority="1"/></default>
 <default class="pad"><geom contype="4" conaffinity="1" condim="4" friction="{P['mu_pad']} {P['tors']} .0001" solref="{P['pad_tc']} 1" solimp=".7 .97 .002" priority="2"/></default>
</default>
<asset>{back_mesh(1, P)}{back_mesh(-1, P)}</asset>
<worldbody>
<geom name="table" type="plane" size="3 3 .1" contype="2" conaffinity="1" condim="4" friction="{P['mu_table']} {P['tors']} .0001" solref=".005 1" priority="1"/>
{tree_xml(tree_pose, P)}
<body name="mug" pos="{x:.6g} {y:.6g} 0.0002" euler="0 0 {yaw:.6g}"><freejoint name="mug"/>
<inertial pos="{P['comx']} 0 {P['comz']}" mass="{P['mass']}" diaginertia="{P['mass']*.00150:.6g} {P['mass']*.00170:.6g} {P['mass']*.00150:.6g}"/>
{mug_xml(P)}</body>
<body name="flange" gravcomp="1"><freejoint name="flange"/><inertial pos="0 0 0" mass="2000" diaginertia="50 50 50"/>
<body name="hand" pos="{P['cx']} {P['cy']} 0" euler="0 0 {P['psi']}" gravcomp="1">
<geom name="palm" class="pad" type="box" pos=".004 0 .047" size=".073 .026 .037"/>
{finger_xml(1, P)}
{finger_xml(-1, P)}
</body></body></worldbody></mujoco>'''
    return mujoco.MjModel.from_xml_string(xml)

class Robot:
    """recorded motion as a smooth function of the row index"""
    def __init__(s, rob):
        n = len(rob['t']); i = np.arange(n); s.n = n
        s.p = PchipInterpolator(i, rob['hand']); s.g = PchipInterpolator(i, np.clip(rob['gripper'], 0, None))
        q = Ro.from_matrix(rob['hand_rot']).as_quat()
        for a in range(1, n):
            if q[a] @ q[a-1] < 0: q[a] = -q[a]
        s.q = PchipInterpolator(i, q)
    def at(s, x):
        x = np.clip(x, 0, s.n - 1); q = s.q(x); return s.p(x), q / np.linalg.norm(q, axis=-1, keepdims=True), s.g(x)

def simulate(rob, mug_pose, tree_pose, frame_x, P=PHYS, rate=10., log=None, x0=0.):
    """run once from the first to the last frame.  frame_x: row index of the robot
    log seen in each video frame.  Returns qpos at each frame and the model."""
    m = build(mug_pose, tree_pose, P); d = mujoco.MjData(m)
    jf = m.joint('flange'); fq, fv = jf.qposadr[0], jf.dofadr[0]; sq = [m.joint(j).qposadr[0] for j in ('sl_p', 'sl_n')]; sv = [m.joint(j).dofadr[0] for j in ('sl_p', 'sl_n')]
    R = Robot(rob); dt = m.opt.timestep; X = np.maximum.accumulate(np.clip(frame_x, 0, R.n - 1)); N = int(np.ceil((X[-1] - x0) / rate / dt)) + 2
    xs = x0 + np.arange(N + 1) * dt * rate; p, q, g = R.at(xs)
    vel = np.diff(p, axis=0) / dt; w = (Ro.from_quat(q[:-1]).inv() * Ro.from_quat(q[1:])).as_rotvec() / dt  # body frame
    gv = np.diff(g) / dt / 2; out = np.zeros((len(X), m.nq)); k = 0
    # masks of the kinematic robot bodies for gravity: they are overwritten each step
    for i in range(N):
        d.qpos[fq:fq+3] = p[i]; d.qpos[fq+3:fq+7] = q[i, [3, 0, 1, 2]]; d.qvel[fv:fv+3] = vel[i]; d.qvel[fv+3:fv+6] = w[i]
        for a in (0, 1): d.qpos[sq[a]] = g[i] / 2; d.qvel[sv[a]] = gv[i]
        while k < len(X) and X[k] <= xs[i] + 1e-9: out[k] = d.qpos; k += 1
        if k >= len(X): break
        mujoco.mj_step(m, d)
        if log is not None: log(i, m, d)
    return out, m
