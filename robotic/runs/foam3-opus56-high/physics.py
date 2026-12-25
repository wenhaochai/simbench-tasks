"""MuJoCo simulation. The arms follow the recorded joints, every arm joint has a stiff spring in series (the real arms give way under load); the foam box is a free body (rigid, with one elastic wall end) moved only by contact, friction, gravity and the spring of that wall."""
import numpy as np, mujoco
from scipy.interpolate import PchipInterpolator
from scene import AXES, OFFS, NFLAP, flap_line, foam_parts, robot_parts, base_pose
from scipy.spatial.transform import Rotation as Rot


def _isbox(V):
    return len(V) == 8 and all(len(np.unique(np.round(V[:, i], 9))) == 2 for i in range(3))


def _q(R):
    q = Rot.from_matrix(R).as_quat(); return f'{q[3]} {q[0]} {q[1]} {q[2]}'


# every arm joint has an elastic part in series with the recorded angle (gears, links and mount give way under load)
LINK_M = [1., 1., .8, .5, .4, .5]; LINK_I = [.004, .008, .006, .002, .002, .002]; LINK_C = [(0, 0, .03), (-.13, 0, 0), (.12, 0, .03), (.03, 0, 0), (.03, 0, 0), (.07, 0, 0)]; KG = [0, 1, 1, 2, 2, 2]


def joint_index(m, s):
    """addresses of the 6 recorded and the 6 elastic joints: qpos recorded, qpos elastic, dof recorded"""
    j = [m.joint(f'{s}_j{i}').id for i in range(6)]; e = [m.joint(f'{s}_e{i}').id for i in range(6)]
    return m.jnt_qposadr[j], m.jnt_qposadr[e], m.jnt_dofadr[j]


def build(P):
    ph = {"flap_max": .6, **P['physics']}; assets = []
    def geom(V, name, extra):
        if _isbox(V):
            c = (V.min(0) + V.max(0)) / 2; h = (V.max(0) - V.min(0)) / 2
            return f'<geom name="{name}" type="box" pos="{c[0]} {c[1]} {c[2]}" size="{h[0]} {h[1]} {h[2]}" {extra}/>'
        assets.append(f'<mesh name="{name}" vertex="{" ".join(f"{a:.6f}" for a in V.ravel())}"/>')
        return f'<geom name="{name}" type="mesh" mesh="{name}" {extra}/>'
    arms = ''
    for s in ('left', 'right'):
        B, t = base_pose(P, s); parts = robot_parts(P, s); by = {}
        for i, (l, V, n) in enumerate(parts): by.setdefault(l, []).append((f'{s}_{n}_{i}', V, n))
        arms += f'<body name="{s}_0" pos="{t[0]} {t[1]} {t[2]}" quat="{_q(B)}">'
        for i in range(6):
            o, a = OFFS[i], AXES[i]
            I, r, k = LINK_I[i], LINK_C[i], ph[f'arm_k{KG[i]}']
            arms += (f'<body name="{s}_{i+1}" pos="{o[0]} {o[1]} {o[2]}" gravcomp="1"><joint name="{s}_j{i}" type="hinge" axis="{a[0]} {a[1]} {a[2]}" armature="1000"/>'
                     f'<joint name="{s}_e{i}" type="hinge" axis="{a[0]} {a[1]} {a[2]}" stiffness="{k}" damping="{k * ph["arm_tau"]}"/><inertial pos="{r[0]} {r[1]} {r[2]}" mass="{LINK_M[i]}" diaginertia="{I} {I} {I}"/>')
            for name, V, n in by.get(i + 1, []):
                if i + 1 < 3: continue
                mu = ph['mu_finger'] * (ph.get('mu_left', 1.) if s == 'left' else 1.) if n == 'finger' else ph['mu_robot']
                g = geom(V, name, f'contype="2" conaffinity="4" friction="{mu} {ph["tors"]} 0.0001" priority="1" solref="{ph["tc_robot"]} {ph["dr"]}" solimp="{ph["imp0_r"]} {ph["imp1"]} {ph["impw_r"]}" condim="4"')
                arms += g
        arms += '</body>' * 7
    fz = flap_line(P)[1]; fp = foam_parts(P); hx = (P['foam']['xrf'] + P['foam']['xo']) / 2; fp = fp[:-NFLAP] + [V - np.array([hx, 0, fz]) for V in fp[-NFLAP:]]
    fg = [geom(V, f'foam_{i}', f'contype="4" conaffinity="3" density="{ph["density"]}" friction="{ph["mu_table"]} {ph["tors"]} 0.0001" solref="{ph["tc_table"]} {ph["dr"]}" solimp="{ph["imp0"]} {ph["imp1"]} {ph["impw"]}" condim="4"') for i, V in enumerate(fp)]
    foam = ''.join(fg[:-NFLAP]) + f'<body name="flap" pos="{hx} 0 {fz}"><joint name="flap" type="hinge" axis="0 1 0" stiffness="{ph["flap_k"]}" damping="{ph["flap_c"]}" armature="5e-4" limited="true" range="{-ph["flap_max"]} {ph["flap_max"]}" solreflimit="0.02 1"/>' + ''.join(fg[-NFLAP:]) + '</body>'
    xml = f'''<mujoco><compiler angle="radian" inertiafromgeom="auto"/><option timestep="{ph['dt']}" gravity="0 0 -9.81" cone="elliptic" impratio="{ph['impratio']}" integrator="implicitfast" iterations="50"/>
<asset>{''.join(assets)}</asset><worldbody>
<geom name="table" type="plane" pos="0 0 {P['table_z']}" size="3 3 .1" contype="1" conaffinity="4" friction="{ph['mu_table']} {ph['tors']} 0.0001"/>
{arms}<body name="foam" pos="0 0 1"><freejoint name="foam"/>{foam}</body></worldbody></mujoco>'''
    m = mujoco.MjModel.from_xml_string(xml)
    b = m.body('foam').id; m.body_ipos[b] += np.array([ph['com_x'], 0, ph['com_z']]); mujoco.mj_setConst(m, mujoco.MjData(m))
    return m


def simulate(P, t, joints, foam0, info=None):
    """joints: dict side->(n,6). foam0: (R,p) start pose. Returns foam poses and joints at each camera frame."""
    m = build(P); d = mujoco.MjData(m); ph = P['physics']
    dt = m.opt.timestep; t = np.asarray(t, float) - t[0]
    spl = {s: PchipInterpolator(t, joints[s], axis=0) for s in joints}; dsp = {s: spl[s].derivative() for s in spl}
    ix = {s: joint_index(m, s) for s in joints}
    fj = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, 'foam'); fq, fv = m.jnt_qposadr[fj], m.jnt_dofadr[fj]
    R, p = foam0; d.qpos[fq:fq + 3] = p; d.qpos[fq + 3:fq + 7] = np.roll(Rot.from_matrix(R).as_quat(), 1)
    step_f = float(np.median(np.diff(t))) if len(t) > 1 else .1
    tq = np.clip(t + P['lag'] * step_f, 0, None)      # the image shows the scene slightly before the robot sample
    n = int(np.ceil(tq[-1] / dt)) + 1; ts = np.arange(n + 1) * dt
    Q = {s: spl[s](np.minimum(ts, t[-1])) for s in spl}; V = {s: dsp[s](np.minimum(ts, t[-1])) * (ts < t[-1])[:, None] for s in spl}
    want = np.minimum(np.round(tq / dt).astype(int), n)
    out_R, out_p, defl, bend = [], [], {s: [] for s in Q}, []; k = 0; fl = m.jnt_qposadr[m.joint('flap').id]
    for i in range(n + 1):
        for s in Q: d.qpos[ix[s][0]] = Q[s][i]; d.qvel[ix[s][2]] = V[s][i]
        while k < len(want) and want[k] == i:
            q = d.qpos[fq + 3:fq + 7]; out_R.append(Rot.from_quat(np.roll(q, -1)).as_matrix()); out_p.append(d.qpos[fq:fq + 3].copy()); k += 1; bend.append(d.qpos[fl])
            for s in Q: defl[s].append(d.qpos[ix[s][1]].copy())
            if info is not None:
                mujoco.mj_forward(m, d); info.append([(m.geom(c.geom1).name, m.geom(c.geom2).name, c.pos.copy(), c.dist) for c in d.contact[:d.ncon]])
        mujoco.mj_step(m, d)
    q = {s: spl[s](np.minimum(tq, t[-1])) + np.array(defl[s]) for s in spl}      # recorded joints + elastic deflection
    q['flap'] = np.array(bend)
    return np.array(out_R), np.array(out_p), q
