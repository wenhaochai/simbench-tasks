"""MuJoCo model of the scene and the forward simulation.
The arm joints follow robot.npz. The rope (chain of capsules) and the nut are free bodies moved by contact, friction, gravity and bending stiffness only."""
import json, os
import numpy as np, mujoco
from scipy.interpolate import PchipInterpolator
from scipy.spatial import ConvexHull
from scene import *

VIEW = np.array([RC[0, 2], RC[1, 2]])/np.hypot(RC[0, 2], RC[1, 2])      # horizontal viewing direction: the least certain direction of the calibration
PAR = json.load(open(os.path.join(HERE, 'physics.json')))
G_FIN = [(-.1025, .0092), (-.080, .0110), (-.055, .0120), (-.035, .0125)]      # fixed finger: (y, x inner)
G_FOUT = [(-.1025, .0145), (-.080, .0275), (-.055, .0340), (-.035, .0360)]
G_MIN = [(-.0805, -.0215), (-.055, -.0170), (-.0300, -.0145), (-.012, -.0135)]  # moving finger, its own frame
G_MOUT = [(-.0805, -.0170), (-.055, -.0035), (-.0300, .0030), (-.012, .0080)]

def prism(a, b, i, z0, z1, flip=False, blunt=.0015):
    """convex slab between stations i and i+1 of a finger outline"""
    v = []
    for j in (i, i + 1):
        s = blunt if j == 0 else 0
        for (y, x) in (a[j], b[j]):
            for z in (z0 + s, z1 - 1.8*s): v.append([x, y, z])
    if i == 0:   # rounded tip
        xm = (a[0][1] + b[0][1])/2; v += [[xm, a[0][0] - .0015, z0 + .003], [xm, a[0][0] - .0015, z1 - .004]]
    v = np.array(v)
    if flip: v[:, 2] *= -1
    return v

def jaw_turn():
    """the outline was measured with another zero of the jaw angle"""
    w = np.radians(-5.6434) - C['jaw'][1]; return np.array([[np.cos(w), -np.sin(w), 0], [np.sin(w), np.cos(w), 0], [0, 0, 1]])

def finger_parts(par):
    z0 = -.006 + par['fz']; z1 = z0 + par['fw']
    ext = lambda S, e: [(S[0][0] - e, S[0][1])] + S[1:]; te, tm = par['te'], par['te'] + par['tem']; F_IN, F_OUT, M_IN, M_OUT = ext(G_FIN, te), ext(G_FOUT, te), ext(G_MIN, tm), ext(G_MOUT, tm)
    F = [prism(F_IN, F_OUT, i, z0, z1) for i in range(3)]
    M = [prism(M_IN, M_OUT, i, z0 - .0, z0 + par['fwm'], flip=True) for i in range(3)]
    return F, [v @ jaw_turn().T for v in M]

def xml(par, ropeinit, r=R):
    xy, sn = ropeinit; ks, L = layout(r); N = 32; h = L/N; s = np.linspace(0, L, len(xy)); z = ZT + r['knot']
    at = lambda q: np.array([np.interp(q, s, xy[:, 0]), np.interp(q, s, xy[:, 1])])
    J = np.array([at(i*h) for i in range(N + 1)]); hd = np.unwrap(np.arctan2(*np.diff(J, axis=0).T[::-1]))
    F, M = finger_parts(par); st = lambda v: ' '.join(f'{x:.6g}' for x in np.ravel(v)); mesh = ''; gf = gm = ''
    fr = f"friction=\"{par['mu_jaw']} .003 .0002\" solref=\"{par['tc_jaw']} 1\" solimp=\".9 .97 .002\""
    for nm, P in (('f', F), ('m', M)):
        for i, v in enumerate(P):
            mesh += f'<mesh name="{nm}{i}" vertex="{st(v)}"/>'
            g = f'<geom class="jaw" type="mesh" mesh="{nm}{i}" {fr}/>'
            if nm == 'f': gf += g
            else: gm += g
    rho = par['m_rope']/L; body = ''; end = ''
    for i in range(N):
        a, b = i*h, (i + 1)*h; mid = (a + b)/2; rad = r['tailr']*.85 if (mid < ks[0] or mid > ks[3]) else r['rad']
        g = f'<geom class="rope" type="capsule" fromto="0 0 0 {h} 0 0" size="{rad}" mass="{rho*h}"/>'
        for q, k in enumerate(ks):
            if a <= k < b: g += f'<geom class="rope" name="knot{q}" type="sphere" pos="{k-a} 0 0" size="{r["knot"]}" mass="{par["m_knot"]}"/>'
        if i == 0: body += f'<body name="r0" pos="{J[0][0]} {J[0][1]} {z}" ><freejoint name="rope"/>{g}'
        else: body += f'<body name="r{i}" pos="{h} 0 0"><joint class="bend" name="b{i}"/>{g}'
        end += '</body>'
    ri, ro, nh = r['nut_ri'], r['nut_ro'], r['nut_h']; nut = ''; apo = ro*.93
    for i in range(6):
        a = i*np.pi/3; c = (ri + apo)/2; nut += f'<geom class="nut" type="box" size="{nh/2} {(apo-ri)/2} {(ri+apo)/2*np.tan(np.pi/6)}" pos="0 {c*np.cos(a)} {c*np.sin(a)}" euler="{np.degrees(a)} 0 0" mass="{par["m_nut"]/6}"/>'
    nc = at(sn); t = at(sn + .003) - at(sn - .003); na = np.degrees(np.arctan2(t[1], t[0]))
    arm = 'armature="50" damping="0"'
    X = f'''<mujoco><compiler angle="degree" autolimits="true"/><option timestep="{par['dt']}" integrator="implicitfast" cone="elliptic" impratio="{par['impr']}" iterations="15" ls_iterations="12" tolerance="1e-7"><flag autoreset="disable"/></option><size memory="60M"/>
<default><default class="jaw"><geom contype="2" conaffinity="1" condim="4" margin="0.0005"/></default>
<default class="rope"><geom contype="1" conaffinity="6" condim="4" friction="{par['mu_rope']} .002 .0001" solref="{par['tc_rope']} 1" solimp=".9 .97 .001"/></default>
<default class="nut"><geom contype="4" conaffinity="3" condim="3" friction="{par['mu_nut']} .002 .0001" solref="{par['tc_rope']} 1"/></default>
<default class="bend"><joint type="ball" stiffness="{par['EI']/h}" damping="{par['cb']/h}" frictionloss="{par['plast']}" armature="2e-8"/></default></default>
<asset>{mesh}</asset><worldbody>
<geom name="table" type="plane" size="2 2 .1" pos="0 0 {ZT}" contype="4" conaffinity="1" condim="4" friction="{par['mu_table']} .003 .0002" solref="{par['tc_rope']} 1"/>
<geom name="tablenut" type="plane" size="2 2 .1" pos="0 0 {ZT}" contype="0" conaffinity="4" condim="4" friction="{par['mu_table']} .003 .0002" solref="{par['tc_rope']} 1"/>
<body name="shoulder" pos="{par['dd']*VIEW[0]} {-.0452 + par['dd']*VIEW[1]} {.0165 + par['dz']}" quat=".707105 .707108 0 0" gravcomp="1"><joint name="j0" axis="0 1 0" {arm}/><inertial pos="0 0 0" mass="1" diaginertia=".01 .01 .01"/>
<body name="upper" pos="0 .1025 .0306" quat=".707109 .707105 0 0" gravcomp="1"><joint name="j1" axis="1 0 0" {arm}/><inertial pos="0 0 0" mass="1" diaginertia=".01 .01 .01"/>
<body name="lower" pos="0 .11257 .028" quat=".707109 -.707105 0 0" gravcomp="1"><joint name="j2" axis="1 0 0" {arm}/><inertial pos="0 0 0" mass="1" diaginertia=".01 .01 .01"/>
<body name="wrist" pos="0 .0052 .1349" quat=".707109 -.707105 0 0" gravcomp="1"><joint name="j3" axis="1 0 0" {arm}/><inertial pos="0 0 0" mass="1" diaginertia=".01 .01 .01"/>
<body name="gripper" pos="0 -.0601 0" quat=".707109 0 .707105 0" gravcomp="1"><joint name="j4" axis="0 1 0" {arm}/><inertial pos="0 0 0" mass="1" diaginertia=".01 .01 .01"/>{gf}
<body name="jaw" pos="-.0202 -.0244 0" quat="0 0 1 0" gravcomp="1"><joint name="j5" axis="0 0 1" {arm}/><inertial pos="0 0 0" mass="1" diaginertia=".01 .01 .01"/>{gm}</body>
</body></body></body></body></body>
{body}{end}
<body name="nut" pos="{nc[0]} {nc[1]} {ZT + apo + .0003}" euler="0 0 {na}"><freejoint name="nut"/>{nut}</body>
</worldbody></mujoco>'''
    return X, hd, N

def simulate(robot, ropeinit, par=PAR, r=R, frames=None):
    """returns body poses (pos, 3x3) of every body at every video frame"""
    X, hd, N = xml(par, ropeinit, r); m = mujoco.MjModel.from_xml_string(X); d = mujoco.MjData(m)
    t = robot['t'].astype(float); q = np.c_[np.radians(robot['joints'])*SGN + C['off'], C['jaw'][0]*robot['gripper'] + C['jaw'][1] - par['squeeze']]
    f = PchipInterpolator(t, q); df = f.derivative()
    ja = [m.joint(f'j{i}').qposadr[0] for i in range(6)]; jv = [m.joint(f'j{i}').dofadr[0] for i in range(6)]
    a = m.joint('rope').qposadr[0]; d.qpos[a+3:a+7] = [np.cos(hd[0]/2), 0, 0, np.sin(hd[0]/2)]
    for i in range(1, N):
        w = (hd[i] - hd[i-1])/2; b = m.joint(f'b{i}').qposadr[0]; d.qpos[b:b+4] = [np.cos(w), 0, 0, np.sin(w)]
        w *= par['set']; m.qpos_spring[b:b+4] = [np.cos(w), 0, 0, np.sin(w)]
    dt = m.opt.timestep; T = t + C['dt']; out = []; k = -int(round(.3/dt)); nb = m.nbody
    n = len(T) if frames is None else frames; t0 = t[0]
    for i in range(n):
        end = int(round((T[i] - t0)/dt)); ks = np.arange(k, end); tt = np.clip(t0 + ks*dt, t[0], t[-1])
        if len(ks):
            Q = f(tt); V = df(tt)*((t0 + ks*dt > t[0]) & (t0 + ks*dt < t[-1]))[:, None]
            for j in range(len(ks)):
                d.qpos[ja] = Q[j]; d.qvel[jv] = V[j]; mujoco.mj_step(m, d)
            d.qpos[ja] = f(np.clip(T[i], t[0], t[-1]))
        if not np.isfinite(d.qpos).all() or np.abs(d.qvel).max() > 1e4: raise FloatingPointError('unstable')
        k = max(k, end); mujoco.mj_kinematics(m, d); out.append((d.xpos.copy(), d.xmat.reshape(nb, 3, 3).copy()))
    return m, np.array([o[0] for o in out]), np.array([o[1] for o in out])
