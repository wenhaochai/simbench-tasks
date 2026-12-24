"""Physics of the scene: a MuJoCo model of counter, sink, faucet, pot and gripper.
Lengths in params are robot-frame units (1 unit = 0.1 m)."""
import numpy as np, mujoco
S = 0.1                      # robot unit -> metre
NWALL = 16

def rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])

def static_boxes(p):
    """[(name, centre, half sizes, yaw)] of the counter and sink, in units."""
    cx, cy, w, d = p['sink']; psi, zc, D = p['psi'], p['zc'], p['depth']
    Q = rz(psi)
    def box(name, x0, x1, y0, y1, z0, z1):
        c = Q @ [(x0+x1)/2, (y0+y1)/2, 0] + [cx, cy, (z0+z1)/2]
        return (name, c, np.array([(x1-x0)/2, (y1-y0)/2, (z1-z0)/2]), psi)
    hw, hd = w/2, d/2
    front, back, left, right = -1.6, 1.3, -6.0, 1.85
    z0 = zc - D - 0.2
    return [box('counter_l', left, -hw, front, back, z0, zc), box('counter_r', hw, right, front, back, z0, zc),
            box('counter_f', -hw, hw, front, -hd, z0, zc), box('counter_b', -hw, hw, hd, back, z0, zc),
            box('sink_floor', -hw, hw, -hd, hd, z0, zc-D),
            box('wall', left, right, back, back+0.2, z0, zc+3.2),
            box('side', -5.0, -4.5, -0.3, back, zc, zc+2.6)]

def pot_geoms(p):
    """Collision parts of the pot in its own frame (origin: centre of the underside)."""
    R, H, t = p['R'], p['H'], p['wall']
    out = [('cylinder', (0, 0, 0.04), (R*0.93, 0.04), 0.)]
    rm = R - t/2
    for i in range(NWALL):
        a = 2*np.pi*i/NWALL
        out.append(('box', (rm*np.cos(a), rm*np.sin(a), H/2), (t/2, rm*np.tan(np.pi/NWALL), H/2), a))
    for s in (1, -1):
        out.append(('box', (s*(R+p['hl']/2), 0, H*0.79), (p['hl']/2, p['hw'], H*0.11), 0.))
    return out

def build(p, pot0):
    f = lambda v: ' '.join(f'{x:.6g}' for x in np.ravel(v))
    q = lambda a: f([np.cos(a/2), 0, 0, np.sin(a/2)])
    x = [f'<mujoco><option timestep="0.002" integrator="implicitfast" cone="elliptic" impratio="10"/>'
         '<default><geom solref="0.006 1" solimp="0.95 0.99 0.001"/></default><worldbody>']
    for name, c, h, yaw in static_boxes(p):
        x.append(f'<geom name="{name}" type="box" pos="{f(c*S)}" size="{f(h*S)}" quat="{q(yaw)}" friction="{p["mu_counter"]} 0.005 0.0001"/>')
    fx, fy, fr, fh = p['faucet']
    x.append(f'<geom type="cylinder" pos="{f(np.array([fx,fy,p["zc"]+fh/2])*S)}" size="{fr*S} {fh/2*S}"/>')
    x.append(f'<body name="pot" pos="{f(np.array(pot0[:3])*S)}" quat="{q(pot0[3])}"><freejoint/>')
    geoms = pot_geoms(p)
    for typ, pos, size, yaw in geoms:
        x.append(f'<geom type="{typ}" pos="{f(np.array(pos)*S)}" size="{f(np.array(size)*S)}" quat="{q(yaw)}" '
                 f'mass="{p["mass"]/len(geoms):.6g}" condim="4" friction="{p["mu_counter"]} {p["tors"]} 0.0001"/>')
    x.append('</body>')
    # gripper: driven base (three slides) with two force-limited fingers
    x.append('<body name="grip" gravcomp="1">')
    for ax, v in zip('xyz', ('1 0 0', '0 1 0', '0 0 1')):
        x.append(f'<joint name="b{ax}" type="slide" axis="{v}"/>')
    L, w, d = p['finger_len'], p['finger_w'], p['finger_d']
    fr_ = f'condim="4" friction="{p["mu"]} {p["tors"]} 0.0001" priority="1"'
    hx, hy, z0, h = p['housing']
    x.append(f'<geom type="box" pos="0 0 {(z0+h/2)*S}" size="{hx*S} {hy*S} {h/2*S}" mass="5"/>')
    x.append(f'<geom type="cylinder" pos="0 0 {(z0+h+0.4)*S}" size="{0.3*S} {0.4*S}" mass="1"/>')
    for n, s in (('l', 1), ('r', -1)):
        x.append(f'<body name="f{n}" gravcomp="1"><joint name="f{n}" type="slide" axis="{s} 0 0" damping="8" armature="0.01"/>'
                 f'<geom type="box" pos="{s*w/2*S} 0 {L/2*S}" size="{w/2*S} {d/2*S} {L/2*S}" mass="0.05" {fr_}/></body>')
    x.append('</body></worldbody><actuator>')
    for n in 'lr':
        x.append(f'<position joint="f{n}" kp="{p["kp"]}" forcerange="-{p["force"]} {p["force"]}"/>')
    x.append('</actuator></mujoco>')
    return mujoco.MjModel.from_xml_string(''.join(x))

def simulate(p, t, state, pot0):
    """Run one simulation. Returns pot pose (n,7: pos in units, quat), gripper tip (n,3), finger positions (n,2)."""
    m = build(p, pot0); d = mujoco.MjData(m)
    t = np.asarray(t, float) - t[0]
    tip = state[:, :3] + np.array(p['tip'])
    half = p['gap'] * np.clip(state[:, 6], 0, 4) / 4 / 2      # commanded finger travel from the axis
    jid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)
    bq = [m.jnt_qposadr[jid(n)] for n in ('bx', 'by', 'bz')]; bv = [m.jnt_dofadr[jid(n)] for n in ('bx', 'by', 'bz')]
    fq = [m.jnt_qposadr[jid(n)] for n in ('fl', 'fr')]
    pq = m.jnt_qposadr[m.body_jntadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, 'pot')]]
    yaw = p['yaw']
    if abs(yaw) > 1e-9:
        gb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, 'grip')
        # rotate fingers and housing about the gripper axis
        m.body_quat[gb] = [np.cos(yaw/2), 0, 0, np.sin(yaw/2)]
        for i, v in enumerate(([1, 0, 0], [0, 1, 0], [0, 0, 1])):
            m.jnt_axis[jid('b'+'xyz'[i])] = rz(-yaw) @ v
    d.qpos[bq] = tip[0]*S; d.qpos[fq] = half[0]*S; d.ctrl[:] = half[0]*S
    mujoco.mj_forward(m, d)
    pose = [d.qpos[pq:pq+7].copy()]; fing = [d.qpos[fq].copy()]
    dt = m.opt.timestep
    for k in range(1, len(t)):
        n = max(1, int(round((t[k]-t[k-1])/dt)))
        vel = (tip[k]-tip[k-1])*S/(n*dt)
        for i in range(n):
            a = i/n
            d.qpos[bq] = (tip[k-1]*(1-a) + tip[k]*a)*S; d.qvel[bv] = vel
            d.ctrl[:] = (half[k-1]*(1-a) + half[k]*a)*S
            mujoco.mj_step(m, d)
        pose.append(d.qpos[pq:pq+7].copy()); fing.append(d.qpos[fq].copy())
    pose = np.array(pose); pose[:, :3] /= S
    return pose, tip, np.array(fing)/S
