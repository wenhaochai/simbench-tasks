"""python sim.py IN OUT [--render]"""
import sys, os, json
import numpy as np, cv2, mujoco
from scipy.optimize import minimize
import scene
from scene import Q, Z

F = json.load(open(os.path.join(scene.HERE, 'physics.json')))
CAM = scene.camera()
F_POSE = dict(Db=0.15, hw=0.012, hl=0.024, hdrop=0.006)    # fixed: the pose fit must not depend on fitted physics

def quat(R):
    q = np.zeros(4); mujoco.mju_mat2Quat(q, np.ascontiguousarray(R).ravel()); return q

# ------------------------------------------------------------ model
def box_frame(x, y, p):
    R = np.column_stack([[np.cos(p), -np.sin(p), 0], [np.sin(p), np.cos(p), 0], Z])
    return np.array([x, y, 0.]), R

def handle_offset():
    return np.array([0, Q['W']/2 + F['hu'], Q['Hd']*F['hz']])

def geom_xml(p, extra):
    if p['kind'] == 'box':
        return f'<geom type="box" pos="{" ".join(map(str, p["c"]))}" size="{" ".join(map(str, p["h"]))}" {extra}/>'
    return f'<geom type="capsule" fromto="{" ".join(map(str, [*p["a"], *p["b"]]))}" size="{p["r"]}" {extra}/>'

Q0 = dict(Q)
DELTA = ('L3', 'bx', 'by', 'h', 'lag', 'tm', 'g0', 'kg', 'o3', 'o1', 'o2', 'o4')
def apply_offsets():
    """small corrections to the camera-only calibration, fitted together with the physics (physics.json 'd_*')"""
    for k in DELTA:
        if k in Q0: Q[k] = Q0[k] + F.get('d_'+k, 0.0)

def build(pose0):
    parts = scene.box_parts(F) + scene.robot_parts()
    o, R = box_frame(*pose0)
    mu_t = F['mu_table']
    # contype bits: 1 table, 2 box/door, 4 handle, 8 robot
    ex = {'box': 'contype="2" conaffinity="9" friction="{} .005 .0001" priority="0"'.format(F['mu_wood']),
          'door': f'contype="2" conaffinity="8" friction="{F["mu_wood"]} .005 .0001"',
          'handle': f'contype="4" conaffinity="8" friction="{F["mu_grip"]} .02 .001" condim="4" priority="2" solref="{F["solref"]} 1"',
          'robot': f'contype="8" conaffinity="6" friction="{F["mu_wood"]} .005 .0001" solref=".008 1"'}
    G = lambda body: ''.join(geom_xml(p, ex[body] + ' mass="0.001"') for p in parts if p['body'] == body and p['collide'])
    W, Hb, Db = Q['W'], Q['Hb'], F['Db']
    M, md = F['box_mass'], F['door_mass']
    com = (-Db*F['com_x'], W/2, Hb*F['com_z'])
    inertia = M/12*np.array([W*W+Hb*Hb, Db*Db+Hb*Hb, Db*Db+W*W])
    # four feet on the table: the only support of the box
    feet = ''.join(f'<geom type="sphere" size=".004" pos="{x} {y} .004" contype="1" conaffinity="1" friction="{mu_t} .005 .0001" priority="1" mass="0.0001"/>'
                   for x in (-.004, -Db+.004) for y in (.004, W-.004))
    robot = ''
    for name in ('upper', 'fore', 'hand', 'jaw'):
        robot += (f'<body name="{name}" gravcomp="1"><freejoint/><inertial pos="0 0 0" mass="200" diaginertia="5 5 5"/>'
                  + ''.join(geom_xml(p, ex['robot']) for p in parts if p['body'] == name and p['collide']) + '</body>')
    xml = f'''<mujoco>
<option timestep="{F['dt']}" integrator="implicitfast" cone="elliptic" impratio="5" gravity="0 0 -9.81"/>
<worldbody>
 <geom type="plane" size="2 2 .1" contype="1" conaffinity="1" friction="{mu_t} .005 .0001"/>
 <body name="box" pos="{o[0]} {o[1]} 0" quat="{" ".join(map(str, quat(R)))}"><freejoint name="boxfree"/>
  <inertial pos="{com[0]} {com[1]} {com[2]}" mass="{M}" diaginertia="{inertia[0]} {inertia[1]} {inertia[2]}"/>
  {G('box')}{feet}
  <body name="door" pos="0 0 {Q['z0']}">
   <joint name="hinge" type="hinge" axis="0 1 0" pos="0 0 0" range="0 {F['stop']}" limited="true" damping="{F['damping']}" frictionloss="{F['hfric']}" solreflimit=".008 1"/>
   <inertial pos="-.004 {W/2} {Q['Hd']/2}" mass="{md}" diaginertia="{md*W*W/12} {md*Q['Hd']**2/12} {md*W*W/12}"/>
   {G('door')}
   <body name="handle" pos="{" ".join(map(str, handle_offset()))}">
    <joint name="hj" type="hinge" axis="0 1 0" range="-60 80" limited="true" stiffness="{F['hstiff']}" damping="{F['hdamp']}" armature="1e-5"/>
    <inertial pos="{F['hl']*.6} 0 0" mass=".008" diaginertia="2e-6 2e-6 2e-6"/>
    {G('handle')}
   </body>
  </body>
 </body>
 {robot}
</worldbody></mujoco>'''
    return mujoco.MjModel.from_xml_string(xml), parts

# ------------------------------------------------------------ simulation
_arm = {}
def simulate(t, joints, grip, pose0):
    """one continuous run; returns per frame the world frame of every body"""
    apply_offsets()
    m, parts = build(pose0)
    d = mujoco.MjData(m)
    n = len(t); idx = np.arange(n)
    dtf = float(np.median(np.diff(t))) if n > 1 else 0.1
    lag = Q['lag']*0.1                                    # the video runs behind the joint log
    key = (joints.tobytes(), grip.tobytes(), t.tobytes(), tuple(Q[k] for k in DELTA if k in Q))
    cache = _arm.setdefault(key, {})
    def arm(time):
        k_ = int(round(time*2000))
        if k_ not in cache: cache[k_] = arm_(time)
        return cache[k_]
    def arm_(time):
        j = [np.interp(time + lag, t - t[0], joints[:, k]) for k in range(5)]
        return scene.fk(j, np.interp(time + lag, t - t[0], grip))
    bid = {k: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, k) for k in ('box', 'door', 'handle', 'upper', 'fore', 'hand', 'jaw')}
    adr = {k: (m.jnt_qposadr[m.body_jntadr[bid[k]]], m.jnt_dofadr[m.body_jntadr[bid[k]]]) for k in ('upper', 'fore', 'hand', 'jaw')}
    jid = lambda s: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, s)
    hq, hv = m.jnt_qposadr[jid('hinge')], m.jnt_dofadr[jid('hinge')]
    dt = m.opt.timestep
    def drive(a, b):
        for k, (qa, va) in adr.items():
            (p0, R0), (p1, R1) = a[k], b[k]
            q0, q1 = quat(R0), quat(R1)
            w = np.zeros(3); mujoco.mju_subQuat(w, q1, q0)          # local angular velocity
            d.qpos[qa:qa+3] = p0; d.qpos[qa+3:qa+7] = q0
            d.qvel[va:va+3] = (p1-p0)/dt; d.qvel[va+3:va+6] = w/dt
    tc, th_c = F['catch'], np.radians(F['catch_deg'])
    def step(a, b):
        drive(a, b)
        th = d.qpos[hq]
        d.qfrc_applied[hv] = -tc*max(0., 1 - max(th, 0)/th_c)     # magnetic catch holding the door shut
        mujoco.mj_step(m, d)
    a = arm(0)
    for _ in range(int(0.3/dt)):
        step(a, a)
    out = []; now = 0.0
    for i in range(n):
        target = float(t[i] - t[0])
        while now < target - dt/2:
            b = arm(now + dt); step(a, b); a = b; now += dt
        mujoco.mj_kinematics(m, d)
        fr = {k: (d.xpos[bid[k]].copy(), d.xmat[bid[k]].reshape(3, 3).copy()) for k in ('box', 'door', 'handle')}
        fr.update(arm(target))
        fr['base'] = (fr['pan'][0], np.eye(3))
        fr['theta'] = float(d.qpos[hq])
        out.append(fr)
    return out, parts

# ------------------------------------------------------------ drawing
BODIES = ('box', 'door', 'handle', 'base', 'pan', 'upper', 'fore', 'hand', 'jaw', 'flap')
def assemble(parts, fr):
    tris, ids, pid = [], [], []
    for i, p in enumerate(parts):
        if '_m' not in p: p['_m'] = scene.mesh(p)
        o, R = fr[p['body']]
        T = p['_m'] @ R.T + o
        tris.append(T); ids += [BODIES.index('flap' if p['kind'] == 'fan' else p['body'])]*len(T); pid += [i]*len(T)
    return np.concatenate(tris), np.array(ids), np.array(pid)

def static_frames(pose, joints0, grip0):
    o, R = box_frame(*pose)
    fr = dict(scene.fk(joints0, grip0))
    fr['base'] = (fr['pan'][0], np.eye(3))
    fr['box'] = (o, R); fr['door'] = (o + Z*Q['z0'], R); fr['handle'] = (o + Z*Q['z0'] + R @ handle_offset(), R)
    return fr

def fit_pose(mask, joints0, grip0):
    """box position and yaw on the table from the upper door mask of the first frame"""
    Q.update(Q0)                                          # always with the dimensions of the camera calibration
    parts = scene.box_parts(F_POSE) + scene.robot_parts()
    def loss(v):
        T, ids, _ = assemble(parts, static_frames(v, joints0, grip0))
        p = scene.raster(T, ids, CAM)[0] == 1
        u = (p | mask).sum()
        prior = ((v[0]-x0[0])/.04)**2 + ((v[1]-x0[1])/.06)**2 + (v[2]/.15)**2
        return 1 - (p & mask).sum()/max(u, 1) + .002*prior
    x0 = np.array([np.mean([Q[f'x{c}'] for c in (1, 2, 3)]), np.mean([Q[f'y{c}'] for c in (1, 2, 3)]), 0.02])
    best = minimize(loss, x0, method='Nelder-Mead', options={'initial_simplex': [x0, x0+[.012, 0, 0], x0+[0, .025, 0], x0+[0, 0, .06]],
                                                            'maxiter': 160, 'xatol': 2e-4, 'fatol': 1e-4})
    apply_offsets()
    return best.x

def door_masks(frames, parts):
    out = np.zeros((len(frames), 480, 640), bool)
    for i, fr in enumerate(frames):
        T, ids, _ = assemble(parts, fr)
        out[i] = scene.raster(T, ids, CAM)[0] == 1
    return out

def run(indir, pose=None):
    z = np.load(os.path.join(indir, 'robot.npz'))
    t, j, g = z['t'].astype(float), z['joints'].astype(float), z['gripper'].astype(float).reshape(len(z['t']))
    mask = cv2.imread(os.path.join(indir, 'mask_door.png'), 0) > 127
    if pose is None: pose = fit_pose(mask, j[0], g[0])
    frames, parts = simulate(t, j, g, pose)
    return t, j, g, mask, pose, frames, parts

def main():
    cv2.setNumThreads(1)
    indir, outdir = sys.argv[1], sys.argv[2]
    os.makedirs(outdir, exist_ok=True)
    t, j, g, mask, pose, frames, parts = run(indir)
    masks = door_masks(frames, parts)
    np.savez_compressed(os.path.join(outdir, 'masks.npz'), door=masks)
    if '--render' in sys.argv:
        import render
        render.videos(indir, outdir, frames, parts, static_frames(pose, j[0], g[0]))

if __name__ == '__main__':
    main()
