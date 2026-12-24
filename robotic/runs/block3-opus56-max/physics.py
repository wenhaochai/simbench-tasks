"""Rigid-body simulation of the scene in MuJoCo.

robot.npz drives the robot bodies (gripper base, finger carriages) and nothing else.  The block is a free body: the only
things that act on it are gravity and the contact / friction forces that MuJoCo computes against table, pads and gripper.
"""
import numpy as np, mujoco
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation, Slerp

# ---- block (fitted to the first frames) ------------------------------------------------------------------------------
W, H = 0.0378, 0.0401            # hexagonal prism: width across flats, height (m)
# ---- parameters of the physics ---------------------------------------------------------------------------------------
PAR = dict(
    mass=0.045,                        # block (kg); assumed
    mu_table=0.1274,                   # friction block - table; fitted to the push in video 1
    mu_pad=1.1, mu_shell=0.943,        # friction of the edges of the finger plate and of the shell behind it; same push
    mu_grip=0.22,                      # friction of the flat gripping face; the block turns flat between the plates, so it is below 0.3
    k_pad=6000., f_max=40.,            # grip: spring (N/m) with force limit (N); assumed
    k_rise=20000., f_rise=30.,         # the same for a finger that presses down on something; assumed
    squeeze=0.0010, y_front=-0.0140, y_back=0.0113, thick=0.0100, tip=0.0580,     # finger geometry (m); from the pictures and the push
    r_base=0.0125,                     # ring that stands for the pressure under the base (m); fitted, resistance of the block to turning
    dt=0.001)

def q_of(g):                     # recorded opening -> angle of the gripper's drive joint (xArm gripper: 0 open .. 0.85 closed)
    return 0.85 - np.asarray(g)/10.
def half_gap(q):                 # linkage: half distance between the two pads
    return 0.035 + 0.035465*np.cos(q) - 0.042039*np.sin(q) - 0.02682
def finger_z(q):                 # linkage: distance of the finger joint below the gripper flange (the fingers extend as they close)
    return 0.059098 + 0.035465*np.sin(q) + 0.042039*np.cos(q)

def tool_rotation(o):            # recorded roll, pitch, yaw (1 unit = 100 degrees) -> rotation of the gripper away from straight down (1.8, 0, 0.9)
    return Rotation.from_euler('xyz', np.asarray(o, float)*100, degrees=True)*Rotation.from_euler('xyz', [180, 0, 90], degrees=True).inv()

def hex_vertices(w=W, h=H):
    a = np.arange(6)*np.pi/3; r = w/np.sqrt(3)
    return np.array([[r*np.cos(t), r*np.sin(t), z] for z in (-h/2, h/2) for t in a])

def build(p):
    v = ' '.join('%.7f' % c for c in hex_vertices().ravel())
    yc, yh = (p['y_front']+p['y_back'])/2, (p['y_back']-p['y_front'])/2
    inertia = '%.9f %.9f %.9f' % ((p['mass']*(3*(W/1.9)**2+H**2)/12,)*2 + (p['mass']*(W/1.9)**2/2,))
    # the flat base presses evenly on the table: a ring of small feet with the friction moment of that pressure (MuJoCo alone would
    # stand the prism on 4 of its 6 corners); the feet stick out 0.05 mm, so the corners still carry the block when it tips
    feet = ''.join('<geom name="foot%d" type="sphere" size="0.0015" pos="%.6f %.6f %.6f" friction="0.3 0.002 0.0001" condim="3"/>' % (i, p['r_base']*np.cos(a), p['r_base']*np.sin(a), -H/2-0.00005+0.0015) for i, a in enumerate(np.arange(8)*np.pi/4+0.2))
    fingers = ''
    for n, s in (('L', -1), ('R', 1)):
        # carriage: kinematic (x opening, z extension); finger: on stiff, force-limited springs along x (grip) and z (arm), so that a
        # finger that comes down on the block rests on it instead of crushing it
        fingers += f'''
        <body name="car{n}" pos="0 0 0"><inertial pos="0 0 0" mass="0.1" diaginertia="1e-4 1e-4 1e-4"/>
          <joint name="open{n}" type="slide" axis="1 0 0" armature="1e4"/><joint name="ext{n}" type="slide" axis="0 0 1" armature="1e4"/>
          <body name="fin{n}" pos="0 0 0" gravcomp="1"><inertial pos="0 0 0.03" mass="0.05" diaginertia="2e-5 2e-5 2e-5"/>
            <joint name="give{n}" type="slide" axis="1 0 0" armature="0.05"/><joint name="rise{n}" type="slide" axis="0 0 1" armature="0.05"/>
            <geom name="pad{n}" type="box" pos="{s*0.002} {yc} 0.0225" size="0.002 {yh} 0.0225" friction="{p['mu_pad']} 0.002 0.0001" priority="2"/>
            <geom name="face{n}" type="box" pos="{s*0.0005} {yc} 0.0225" size="0.0006 {yh-0.0002} 0.0224" friction="{p['mu_grip']} 0.002 0.0001" priority="3"/>
            <geom name="shell{n}" type="box" pos="{s*(0.0041+(p['thick']-0.0041)/2)} {yc} 0.0325" size="{(p['thick']-0.0041)/2} {yh-0.0001} 0.0320" friction="{p['mu_shell']} 0.002 0.0001" priority="2"/>
          </body></body>'''
    return mujoco.MjModel.from_xml_string(f'''
<mujoco><compiler angle="radian"/>
 <option timestep="{p['dt']}" gravity="0 0 -9.81" integrator="implicitfast" cone="elliptic" impratio="20" iterations="60" noslip_iterations="6"><flag multiccd="enable"/></option>
 <default><geom condim="4" solref="0.006 1" solimp="0.95 0.99 0.0005"/></default>
 <asset><mesh name="hex" vertex="{v}"/></asset>
 <worldbody>
  <geom name="table" type="plane" size="2 2 .1" friction="{p['mu_table']} 0.002 0.0001" priority="1"/>
  <body name="block" pos="0 0 {H/2}"><freejoint name="block"/>
    <inertial pos="0 0 0" mass="{p['mass']}" diaginertia="{inertia}"/><geom name="block" type="mesh" mesh="hex" friction="0.3 0.002 0.0001"/>{feet}</body>
  <body name="base"><inertial pos="0 0 0.1" mass="1" diaginertia="1e-2 1e-2 1e-2"/>
    <joint name="x" type="slide" axis="1 0 0" armature="1e4"/><joint name="y" type="slide" axis="0 1 0" armature="1e4"/><joint name="z" type="slide" axis="0 0 1" armature="1e4"/>
    <joint name="rot" type="ball" armature="1e4"/>
    <geom name="palm" type="box" pos="0 {yc} 0.115" size="0.052 0.030 0.050" friction="{p['mu_shell']} 0.002 0.0001"/>{fingers}
  </body>
 </worldbody>
 <contact><exclude body1="finL" body2="finR"/><exclude body1="base" body2="finL"/><exclude body1="base" body2="finR"/></contact>
</mujoco>''')

def simulate(t, state, pose0, t_out, par=None, record=None):
    """t, state: time (s) and recorded rows of the robot; pose0: x, y, yaw of the block on the table; returns the block poses
    (x, y, z, quaternion) and the spring travel of the fingers (x left, x right, z left, z right) at the times t_out."""
    if len(t) == 1: t, state = np.r_[t, t+1.], np.repeat(state, 2, 0)      # a single row: the robot stands still
    p = dict(PAR, **(par or {})); m = build(p); d = mujoco.MjData(m); dt = p['dt']
    jq = {m.joint(i).name: (m.jnt_qposadr[i], m.jnt_dofadr[i]) for i in range(m.njnt)}
    q = q_of(state[:, 6]); xyz = state[:, :3]*0.1
    # joint targets of the robot, straight from the recording; `squeeze` is a constant offset between recorded opening and pad face
    hg = half_gap(q) - p['squeeze']; tip_z = 0.172 - (finger_z(q) + p['tip'])
    n = int(round(t_out[-1]/dt))+1; s = np.arange(n+2)*dt; sc = np.clip(s, t[0], t[-1])
    tgt = PchipInterpolator(t, np.c_[xyz, hg, tip_z], axis=0); pos = tgt(sc); vel = tgt.derivative()(sc)*((s > t[0]) & (s < t[-1]))[:, None]
    rot = Slerp(t, tool_rotation(state[:, 3:6]))(sc); quat = rot.as_quat()[:, [3, 0, 1, 2]]; omega = (rot[:-1].inv()*rot[1:]).as_rotvec()/dt
    b0 = jq['block'][0]; d.qpos[b0:b0+7] = [pose0[0], pose0[1], H/2, np.cos(pose0[2]/2), 0, 0, np.sin(pose0[2]/2)]
    gl, gr, zl, zr = (jq[k] for k in ('giveL', 'giveR', 'riseL', 'riseR')); springs = [(j, k, f, 2*np.sqrt(k*0.1)*0.7) for j, k, f in ((gl, p['k_pad'], p['f_max']), (gr, p['k_pad'], p['f_max']), (zl, p['k_rise'], p['f_rise']), (zr, p['k_rise'], p['f_rise']))]
    joints = [(jq[k], c, sg) for k, c, sg in (('x', 0, 1), ('y', 1, 1), ('z', 2, 1), ('openL', 3, -1), ('openR', 3, 1), ('extL', 4, 1), ('extR', 4, 1))]; ball = jq['rot']
    out = []; k = 0
    for i in range(n+1):
        for j, c, sg in joints: d.qpos[j[0]] = sg*pos[i, c]; d.qvel[j[1]] = sg*vel[i, c]          # the robot follows the recording
        d.qpos[ball[0]:ball[0]+4] = quat[i]; d.qvel[ball[1]:ball[1]+3] = omega[i]
        while k < len(t_out) and s[i] >= t_out[k]-1e-9:
            mujoco.mj_kinematics(m, d); out.append(np.r_[d.qpos[b0:b0+7], [d.qpos[j[0]] for j in (gl, gr, zl, zr)]]); k += 1
            if record is not None: record(m, d, s[i])
        if k >= len(t_out): break
        for j, ks, fs, ds in springs:       # springs of the fingers, with force limit
            d.qfrc_applied[j[1]] = np.clip(-ks*d.qpos[j[0]], -fs, fs) - ds*d.qvel[j[1]]
        mujoco.mj_step(m, d)
    return np.array(out)
