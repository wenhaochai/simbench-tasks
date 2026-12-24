"""MuJoCo contact simulation: table + hexagonal block + two force-limited fingers on a kinematic gripper."""
import numpy as np, mujoco

U = 0.1  # one robot unit in metres

def hexpts(af, h):
    a = np.arange(6)*np.pi/3+np.pi/6; r = af/np.sqrt(3)
    v = np.stack([r*np.cos(a), r*np.sin(a)], 1)
    return np.vstack([np.c_[v, np.full(6, -h/2)], np.c_[v, np.full(6, h/2)]])

def smooth_traj(t, S, a, lag):
    """The recorded samples jitter in time against the evenly spaced frames: smooth lightly and shift."""
    S = np.asarray(S, float); P = np.pad(S, ((1, 1), (0, 0)), 'edge')
    Y = a*P[:-2]+(1-2*a)*P[1:-1]+a*P[2:]
    return np.stack([np.interp(t+lag, t, Y[:, k]) for k in range(Y.shape[1])], 1)

def half_gap(g, P):
    return np.maximum(P['af']/2+(g-P['g0'])/20*P['gk'], 0.0)

def tip_drop(g, P):
    """closing the parallel linkage lowers the tips a little"""
    return P['tipz']+P['tipk']*np.clip((g-3.4)/4.5, 0, 1.1)

XML = """<mujoco><option timestep="0.002" integrator="implicitfast" cone="elliptic" impratio="10" gravity="0 0 -9.81"/>
<asset><mesh name="hex" vertex="{verts}"/></asset>
<worldbody>
<geom name="table" type="plane" size="2 2 .1" pos="0 0 {zt}" friction="{mut} .002 .0001" condim="4" priority="1"/>
<body name="block" pos="{bx} {by} {bz}" quat="{q}"><freejoint/><geom name="block" type="mesh" mesh="hex" mass="{mass}" friction="{muf} .001 .0001" condim="4" solref=".006 1"/></body>
<body name="grip" gravcomp="1" pos="{gx} {gy} {gz}">
 <joint name="gx" type="slide" axis="1 0 0"/><joint name="gy" type="slide" axis="0 1 0"/><joint name="gz" type="slide" axis="0 0 1"/>
 <inertial pos="0 0 0" mass="5000" diaginertia="10 10 10"/>
 <body name="yaw" gravcomp="1" euler="0 0 {phi}">
 <geom name="palm" type="box" size=".045 .03 .03" pos="0 {yc} {pz}" mass=".1" friction=".3 .001 .0001"/>
 <body name="L" gravcomp="1"><inertial pos="0 0 0" mass=".1" diaginertia=".0001 .0001 .0001"/><joint name="fl" type="slide" axis="-1 0 0" damping="4"/><geom name="L" type="box" size="{th} {wy} .025" pos="-{th} {yc} .025" friction="{muf} .001 .0001" condim="4" priority="2" solref=".006 1"/></body>
 <body name="R" gravcomp="1"><inertial pos="0 0 0" mass=".1" diaginertia=".0001 .0001 .0001"/><joint name="fr" type="slide" axis="1 0 0" damping="4"/><geom name="R" type="box" size="{th} {wy} .025" pos="{th} {yc} .025" friction="{muf} .001 .0001" condim="4" priority="2" solref=".006 1"/></body>
 </body></body></worldbody>
<contact><exclude body1="L" body2="R"/><exclude body1="grip" body2="L"/><exclude body1="grip" body2="R"/><exclude body1="yaw" body2="L"/><exclude body1="yaw" body2="R"/></contact>
<actuator>
<position joint="fl" kp="1500" forcerange="-{fm} {fm}"/><position joint="fr" kp="1500" forcerange="-{fm} {fm}"/></actuator></mujoco>"""

def simulate(t, S, block0, P, mode='smooth', T=None):
    """block0=(x,y,yaw) in robot units.  Returns per-frame block pos, rotation, finger half gaps and trajectory."""
    T = smooth_traj(t, S, P['sm'], P['lag']) if T is None else T
    n = len(t); zt = P['zt']*U
    v = hexpts(P['af'], P['h'])*U
    def grip(i): return np.array([T[i, 0], T[i, 1], T[i, 2]+P['zt']+tip_drop(T[i, 6], P)])*U
    HG = np.array([half_gap(T[i, 6], P) for i in range(n)])*U
    G = np.array([grip(i) for i in range(n)])
    yaw = block0[2]
    f = lambda a: ' '.join('%.6f' % x for x in a)
    xml = XML.format(verts=f(v.ravel()), zt=zt, mut=P['mut'], muf=P['muf'], mass=P['mass'], fm=P['force'],
        bx=block0[0]*U, by=block0[1]*U, bz=zt+P['h']*U/2, q=f([np.cos(yaw/2), 0, 0, np.sin(yaw/2)]),
        gx=G[0, 0], gy=G[0, 1], gz=G[0, 2], phi=np.degrees(P['phi']), th=P['thick']*U/2, wy=P['fw']*U/2,
        yc=(P['yf']+P['fw']/2)*U, pz=.045+.03)
    m = mujoco.MjModel.from_xml_string(xml); d = mujoco.MjData(m)
    d.qpos[10:12] = HG[0]; d.ctrl[:] = HG[0]
    b = m.body('block').id; dt = m.opt.timestep
    gb, gl, gr = (m.geom(k).id for k in ('block', 'L', 'R'))
    out = dict(pos=np.zeros((n, 3)), rot=np.zeros((n, 3, 3)), hg=np.zeros((n, 2)), grip=np.zeros((n, 3)), touch=np.zeros((n, 2), bool), traj=T)
    mujoco.mj_forward(m, d)
    def rec(i):
        mujoco.mj_kinematics(m, d)
        out['pos'][i] = d.xpos[b]/U; out['rot'][i] = d.xmat[b].reshape(3, 3); out['hg'][i] = d.qpos[10:12]/U; out['grip'][i] = T[i, :3]
        for k in range(d.ncon):
            c = {int(d.contact[k].geom1), int(d.contact[k].geom2)}
            if gb in c: out['touch'][i] |= [gl in c, gr in c]
    rec(0)
    for i in range(1, n):
        ns = max(1, int(round((t[i]-t[i-1])/dt)))
        vel = (G[i]-G[i-1])/(ns*dt)
        for k in range(ns):
            a = (k+1)/ns
            d.qpos[7:10] = G[i-1]+(G[i]-G[i-1])*k/ns-G[0]; d.qvel[6:9] = vel
            hc = HG[i-1]+(HG[i]-HG[i-1])*a
            g = T[i-1, 6]+(T[i, 6]-T[i-1, 6])*a
            d.ctrl[:] = hc-P['squeeze']*U*np.clip((4.6-g)/.8, 0, 1)
            # recorded opening clearly narrower than the block: in reality it is no longer between the pads
            m.geom_friction[[gl, gr], 0] = P['muf'] if g > 2.7 else 0.01
            mujoco.mj_step(m, d)
        d.qpos[7:10] = G[i]-G[0]
        rec(i)
    return out
