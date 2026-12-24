"""Rigid-body contact simulation (MuJoCo). Robot: joints follow the recording. Cups: free bodies, contact forces only."""
import numpy as np, mujoco
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation as R
import robot_model as rm, scene as sc

DT = 0.002
PAR = dict(mu_finger=0.5, mu_table=0.5, mu_cup=0.35, mass=0.009, kwall=15000., bwall=375., dwall=0.9, fmax=12., kp=3000., nseg=24, nfeet=12, noslip=0)

def quat(M):
    q = R.from_matrix(M).as_quat(); return '%.8g %.8g %.8g %.8g' % (q[3], q[0], q[1], q[2])
def v(*a): return ' '.join('%.6g' % x for x in np.ravel(a))

def cup_xml(k, pos, P):
    """hollow upside-down plastic cup: wall and rolled rim from thin plates, recessed bottom disc on top. Origin = centre of the rim plane"""
    n = P['nseg']; H, rt, rb, rr, hr = sc.CUP_H, sc.R_TOP, sc.R_BOT, sc.R_RIM, sc.H_RIM; g = []
    m = P['mass']; It = m*(.036**2/2 + H*H/12); Ia = m*.036**2
    g.append(f'<body name="cup{k}" pos="{v(pos)}"><freejoint name="cup{k}"/><inertial pos="0 0 {H*.52:.5g}" mass="{m}" diaginertia="{It:.4g} {It:.4g} {Ia:.4g}"/>')
    tw = .0012; sl = np.arctan2(rb-rt, H-hr); L = np.hypot(rb-rt, H-hr); c = np.cos(np.pi/n)
    for i in range(n):
        a = 2*np.pi*(i+.5)/n; rz = R.from_euler('z', a).as_matrix()
        # wall plate: local x = outward normal, tilted by the cone angle
        M = rz @ R.from_euler('y', -sl).as_matrix(); rm_ = (rt+rb)/2*(1+c)/2; mid = np.array([rm_, 0, (H+hr)/2]); nrm = R.from_euler('y', -sl).as_matrix()[:, 0]
        p = rz @ (mid - nrm*tw); w = np.pi*(rt+rb)/2/n*1.02
        g.append(f'<geom class="cup" type="box" size="{tw} {w:.5g} {L/2:.5g}" pos="{v(p)}" quat="{quat(M)}"/>')
        q = rz @ np.array([rr*(1+c)/2-.0013, 0, hr/2])
        g.append(f'<geom class="cup" type="box" size=".0013 {np.pi*rr/n:.5g} {hr/2:.5g}" pos="{v(q)}" quat="{quat(rz)}"/>')
    # the same cup as the robot feels it: one closed convex cone. A finger cannot tunnel through the thin wall or get caught in a gap of it
    g.append('<geom class="skin" type="mesh" mesh="cone"/>')
    for a in (np.arange(P['nfeet'])+.5)*2*np.pi/P['nfeet']:       # the rim touches the table at these small feet
        g.append(f'<geom class="foot" pos="{v((rr-.0013)*np.cos(a), (rr-.0013)*np.sin(a), .0012)}"/>')
    g.append(f'<geom class="cup" type="cylinder" size="{rt-.002:.5g} .001" pos="0 0 {H-.007:.5g}"/></body>')
    return ''.join(g)

def model_xml(xy, P):
    # arm: DH chain, every joint turns about its z axis
    def dh_body(i):
        M = np.array(rm.dh(rm.DH_AL[i], rm.DH_A[i], rm.DH_TH[i]+rm.DQ[i], rm.DH_D[i])); return v(M[:3, 3]), quat(M[:3, :3])
    ine = '<inertial pos="0 0 0" mass="1" diaginertia=".01 .01 .01"/>'
    fing = ''
    for s, nme in ((1, 'fp'), (-1, 'fn')):
        geoms = ''.join(f'<geom class="finger" type="mesh" mesh="{nme}{k}"/>' for k in range(len(rm.FINGER)-1))
        fing += (f'<body name="{nme}" pos="0 {rm.Y0:.6g} 0"><inertial pos="0 0 .1" mass=".05" diaginertia="1e-5 1e-5 1e-5"/>'
                 f'<joint name="{nme}" type="slide" axis="0 {s} 0" range="0 .06" limited="true" armature=".3"/>{geoms}</body>')
    hand = ''.join(f'<geom class="hand" type="mesh" mesh="h{k}"/>' for k in range(len(rm.hand_parts())))
    meshes = ''.join(f'<mesh name="h{k}" vertex="{v(Pp)}"/>' for k, (_, Pp, _) in enumerate(rm.hand_parts()))
    for s, nme in ((1, 'fp'), (-1, 'fn')):
        meshes += ''.join(f'<mesh name="{nme}{k}" vertex="{v(Pp)}"/>' for k, Pp in enumerate(rm.finger_parts(s)))
    a = np.linspace(0, 2*np.pi, 48, endpoint=False); meshes += f'<mesh name="cone" vertex="{v([[r*np.cos(x), r*np.sin(x), z] for r, z in ((sc.R_BOT, .0015), (sc.R_TOP, sc.CUP_H)) for x in a])}"/>'
    arm, end = '', ''
    for i in range(6):
        p, q = dh_body(i); arm += f'<body name="l{i+1}" pos="{p}" quat="{q}"><joint name="j{i+1}" axis="0 0 1" armature="2000"/>{ine}'; end += '</body>'
    cups = ''.join(cup_xml(k, (*xy[k], sc.TABLE), P) for k in range(len(xy)))
    return f'''<mujoco><compiler angle="radian" autolimits="false"/><option timestep="{DT}" gravity="0 0 -9.81" cone="elliptic" impratio="20" integrator="implicitfast" noslip_iterations="{P["noslip"]}" iterations="50"><flag multiccd="enable"/></option>
<size memory="64M"/>
<default><geom condim="4"/><mesh inertia="convex"/>
<default class="cup"><geom friction="{P['mu_cup']} .001 .0001" solref=".006 1" solimp=".9 .98 .001" mass="0" rgba=".95 .95 .93 1" contype="1" conaffinity="1"/></default>
<default class="skin"><geom friction="{P['mu_finger']} .001 .0001" mass="0" contype="8" conaffinity="0" rgba=".95 .95 .93 1"/></default>
<default class="foot"><geom type="sphere" size=".0012" friction="{P['mu_table']} .001 .0001" solref=".006 1" solimp=".9 .98 .001" mass="0" contype="4" conaffinity="0" condim="3"/></default>
<default class="finger"><geom friction="{P['mu_finger']} .004 .0002" priority="2" solref="{-P['kwall']} {-P['bwall']}" solimp="{P['dwall']} {P['dwall']} .001" contype="0" conaffinity="8" rgba=".1 .1 .1 1" mass="0"/></default>
<default class="hand"><geom friction=".4 .002 .0002" priority="1" contype="0" conaffinity="8" rgba=".1 .1 .1 1" mass="0"/></default></default>
<asset>{meshes}</asset>
<worldbody><geom name="table" type="plane" size="2 2 .1" pos="0 0 {sc.TABLE}" friction="{P['mu_table']} .002 .0002" priority="1" solref=".006 1" solimp=".9 .98 .001" contype="0" conaffinity="4"/>
{arm}{hand}{fing}{end}
{cups}</worldbody>
<equality><joint joint1="fp" joint2="fn" polycoef="0 1 0 0 0" solref=".004 1"/></equality>
<actuator><position name="ap" joint="fp" kp="{P['kp']}" kv="{2*np.sqrt(P['kp']*.35):.4g}" forcerange="{-P['fmax']} {P['fmax']}" forcelimited="true"/>
<position name="an" joint="fn" kp="{P['kp']}" kv="{2*np.sqrt(P['kp']*.35):.4g}" forcerange="{-P['fmax']} {P['fmax']}" forcelimited="true"/></actuator></mujoco>'''

def simulate(rob, xy, par=None, trace=None):
    P = dict(PAR, **(par or {})); m = mujoco.MjModel.from_xml_string(model_xml(xy, P)); d = mujoco.MjData(m)
    t = np.asarray(rob['t'], float); q = np.asarray(rob['joints'], float); g = np.asarray(rob['gripper'], float)
    fq, fg = PchipInterpolator(t, q), PchipInterpolator(t, g); dq = fq.derivative()
    ja = np.array([m.joint(f'j{i+1}').qposadr[0] for i in range(6)]); da = np.array([m.joint(f'j{i+1}').dofadr[0] for i in range(6)])
    fa = [m.joint(n).qposadr[0] for n in ('fp', 'fn')]; ca = [m.joint(f'cup{k}').qposadr[0] for k in range(len(xy))]
    m.dof_damping[da] = 0; hand = [i for i in range(1, m.nbody) if not m.body(i).name.startswith('cup')]; m.body_gravcomp[hand] = 1
    d.qpos[ja] = q[0]; d.qpos[fa] = g[0]/2 + rm.GAP; d.ctrl[:] = g[0]/2 + rm.GAP
    poses = np.zeros((len(t), len(xy), 7)); fing = np.zeros((len(t), 2)); mujoco.mj_forward(m, d)
    nt = int(round((t[-1]-t[0])/DT))+2; tt = t[0]+DT*np.arange(nt); tt = np.minimum(tt, t[-1]); QT, DQ, GT = fq(tt), dq(tt), fg(tt)/2 + rm.GAP; k = 0
    for i, ti in enumerate(t):
        n = int(round((ti-t[0])/DT)) - k
        for _ in range(n):
            # the recording moves the robot (position and velocity of the arm joints, set point of the finger drives) and nothing else
            d.qpos[ja] = QT[k]; d.qvel[da] = DQ[k]; d.ctrl[:] = GT[k+1]
            mujoco.mj_step(m, d); k += 1
            if trace is not None: trace(t[0]+k*DT, m, d)
        poses[i] = [d.qpos[a:a+7] for a in ca]; fing[i] = d.qpos[fa]
    return dict(poses=poses, fingers=fing, xy=np.asarray(xy))
