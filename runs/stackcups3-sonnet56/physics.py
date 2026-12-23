"""MuJoCo model and the simulation run. The cups move only by gravity, contact and friction."""
import numpy as np, mujoco
from scipy.spatial.transform import Rotation as R, Slerp
from scene import fk, box, cyl, finger, gripper_parts

def frustum(P, n=40):
    th = np.linspace(0, 2*np.pi, n, endpoint=False); c = np.c_[np.cos(th), np.sin(th)]
    h = P['H']
    # mouth (rim) down at z=-h/2, closed base up
    return np.r_[np.c_[c*P['r1'], np.full(n, -h/2)], np.c_[c*(P['r1']-.0004), np.full(n, -h/2+.004)], np.c_[c*P['r2'], np.full(n, h/2)]]

def _v(a): return ' '.join(f'{x:.6f}' for x in np.ravel(a))

def build(P, cups):
    meshes, hand, fingers = [], [], {1: '', -1: ''}
    def mesh(name, pts): meshes.append(f'<mesh name="{name}" vertex="{_v(pts)}"/>')
    mesh('cup', frustum(P))
    yc = P['yoff']
    for k, (_, pts) in enumerate(gripper_parts()):
        if k in (6, 7): continue
        mesh(f'g{k}', pts)
        hand.append(f'<geom type="mesh" mesh="g{k}" class="rob"/>')
    for s, n in ((1, 'fp'), (-1, 'fm')):
        mesh(n, finger(s, P))
    fr = P['mu_finger']
    cupx = ''
    h = P['H']; m = P['mass']
    r = (P['r1']+P['r2'])/2
    ixy, iz = m*(r*r/2+h*h/12), m*r*r
    for i, q in enumerate(cups):
        cupx += f'''<body name="cup{i}" pos="{_v(q[:3])}" quat="{_v(q[3:])}"><freejoint/>
<inertial pos="0 0 0.004" mass="{m}" diaginertia="{ixy} {ixy} {iz}"/>
<geom type="mesh" mesh="cup" friction="{P['mu_cup']} 0.004 0.0002" condim="4" solref="{P['cup_tc']} 1" priority="0"/></body>'''
    arm = ''.join(f'<body name="arm{i}" mocap="true"><geom name="a{i}" type="capsule" size="{rad}" fromto="0 0 {-L/2} 0 0 {L/2}" class="rob"/></body>'
                  for i, (rad, L) in enumerate(((.027, .285), (.030, .22), (.035, .05))))
    xml = f'''<mujoco><option timestep="{P['dt']}" integrator="implicitfast" cone="elliptic" impratio="5"><flag multiccd="enable"/></option>
<size memory="10M"/>
<default><default class="rob"><geom friction="{fr} 0.01 0.0002" condim="4" priority="1" solref="0.004 1" contype="2" conaffinity="1"/></default></default>
<asset>{''.join(meshes)}</asset>
<worldbody>
<geom name="table" type="plane" size="2 2 .1" pos="0 0 {P['z0']}" friction="{P['mu_table']} 0.004 0.0002" condim="4" solref="0.004 1"/>
<body name="tgt" mocap="true"/>
<body name="hand" gravcomp="1"><freejoint/><inertial pos="0 0 .05" mass="0.6" diaginertia=".002 .002 .002"/>
{''.join(hand)}
<body name="fp"><joint name="jp" type="slide" axis="0 1 0" damping="8" armature="0.02"/><inertial pos="0 0 .1" mass="0.03" diaginertia="2e-5 2e-5 2e-5"/><geom type="mesh" mesh="fp" class="rob"/></body>
<body name="fm"><joint name="jm" type="slide" axis="0 -1 0" damping="8" armature="0.02"/><inertial pos="0 0 .1" mass="0.03" diaginertia="2e-5 2e-5 2e-5"/><geom type="mesh" mesh="fm" class="rob"/></body>
</body>
{arm}
{cupx}
</worldbody>
<contact><exclude body1="fp" body2="fm"/></contact>
<equality><weld body1="tgt" body2="hand" solref="0.006 1" solimp="0.95 0.99 0.001" relpose="0 0 0 1 0 0 0"/></equality>
<actuator>
<position joint="jp" kp="{P['kgrip']}" kv="10" forcerange="-{P['fmax']} {P['fmax']}"/>
<position joint="jm" kp="{P['kgrip']}" kv="10" forcerange="-{P['fmax']} {P['fmax']}"/>
</actuator></mujoco>'''
    return mujoco.MjModel.from_xml_string(xml)

def quat(M):
    q = R.from_matrix(M).as_quat(); return q[[3, 0, 1, 2]]

def run(P, cups, robot):
    """cups: list of (x,y,z,qw,qx,qy,qz). Returns per-frame states."""
    t = np.asarray(robot['t'], float); t = t - t[0]; J = np.asarray(robot['joints'], float); G = np.asarray(robot['gripper'], float)
    m = build(P, cups); d = mujoco.MjData(m)
    dt = P['dt']
    def mid(n): return m.body(n).mocapid[0]
    tgt = mid('tgt'); arms = [mid(f'arm{i}') for i in range(3)]
    hq = m.joint(m.body('hand').jntadr[0]).qposadr[0]
    cq = [m.joint(m.body(f'cup{i}').jntadr[0]).qposadr[0] for i in range(len(cups))]
    jp, jm = m.joint('jp').qposadr[0], m.joint('jm').qposadr[0]
    def joints(tt):
        tt = tt + P['tau']
        return np.array([np.interp(tt, t, J[:, i]) for i in range(6)]), np.interp(tt, t, G)
    def place(q):
        F = fk(q)
        M = F[6]; off = M[:3, :3] @ [P['xoff'], P['yoff'], 0]
        d.mocap_pos[tgt] = M[:3, 3] + off; d.mocap_quat[tgt] = quat(M[:3, :3])
        def pt(i, v=(0, 0, 0)): return F[i][:3, :3] @ np.asarray(v, float) + F[i][:3, 3]
        for k, (a, b) in enumerate(((pt(2), pt(3)), (pt(3), pt(4)), (pt(6, (0, 0, -.06)), pt(6, (0, 0, -.01))))):
            z = b-a; z /= np.linalg.norm(z); ax = np.cross([0, 0, 1], z); s = np.linalg.norm(ax); ang = np.arctan2(s, z[2])
            d.mocap_pos[arms[k]] = (a+b)/2
            qq = R.from_rotvec(ax/(s+1e-12)*ang).as_quat(); d.mocap_quat[arms[k]] = qq[[3, 0, 1, 2]]
    q0, g0 = joints(0); place(q0)
    d.qpos[hq:hq+3] = d.mocap_pos[tgt]; d.qpos[hq+3:hq+7] = d.mocap_quat[tgt]
    # joint ranges are measured from the closed position; the yoff shift applies to hand and fingers alike
    d.qpos[jp] = d.qpos[jm] = g0/2
    def states():
        mujoco.mj_kinematics(m, d)
        hb = d.body('hand')
        return dict(cups=[(d.body(f'cup{i}').xpos.copy(), d.body(f'cup{i}').xmat.reshape(3, 3).copy()) for i in range(len(cups))],
                    hand=(hb.xpos.copy(), hb.xmat.reshape(3, 3).copy()), fingers=(float(d.qpos[jp]), float(d.qpos[jm])))
    out = [states()]; now = 0.0
    for k in range(1, len(t)):
        n = max(1, int(round((t[k]-now)/dt)))
        for _ in range(n):
            now += dt
            q, g = joints(now); place(q)
            d.ctrl[:] = max(0.0, g/2 - P['squeeze'])
            mujoco.mj_step(m, d)
        out.append(states())
    return out
