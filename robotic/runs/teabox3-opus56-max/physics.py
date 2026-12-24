"""Contact simulation (MuJoCo).  The gripper follows the recorded motion; the box, its door and the strap are free and
move only by contact, friction, gravity, the hinge and the bending stiffness of the strap."""
import numpy as np, mujoco
import scene as S
P = S.C['phys']

def xml(ph):
    b = S.B; H, W, Dp = b['H'], b['w'] + 2 * b['side'], ph.get('depth', b['depth']); th = b['side']; tk = b['tk']
    pw, pz = (b['yf'] - b['yn']) / 2, (b['zt'] - b['zb']) / 2; py, pzc = (b['yf'] + b['yn']) / 2, (b['zt'] + b['zb']) / 2 - b['hz']; px = b['fx'] - b['hx'] - tk / 2
    M, Mz, Mx = ph['m_box'], ph['com_z'], ph['com_x']; I = [M * (W * W + H * H) / 9, M * (Dp * Dp + H * H) / 9, M * (W * W + Dp * Dp) / 9]
    md, Id = ph['m_door'], ph['I_door']; r_ = ph['door_T'] / (md * 9.81); dx, dz = r_ * np.sin(ph['door_bal'] * S.D), r_ * np.cos(ph['door_bal'] * S.D); a = ph['strap_ang'] * S.D; n = 3; ls = ph['strap_len'] / n
    st, jt = S.S_TIP, S.J_TIP; fl, fw, ft = .020, ph['pad_w'], ph['pad_t']
    seg = ''; end = ''
    thick = [.0035, .0050, .0045]
    for i in range(n):
        pos = f"{b['fx'] - b['hx']:.5f} {ph['strap_y']:.5f} {ph['strap_z'] - b['hz']:.5f}" if i == 0 else f'{ls:.5f} 0 0'
        eu = f'euler="0 {a:.5f} 0"' if i == 0 else ''
        st_ = f'<joint name="stretch" type="slide" axis="1 0 0" stiffness="{ph["stretch_k"]}" damping="{ph["stretch_d"]}" range="0 .02" armature="1e-3"/>' if i == 0 else ''
        tw = f'<joint name="sx{i}" type="hinge" axis="1 0 0" stiffness="{ph["strap_kx"]}" damping="{ph["strap_d"]}" armature="4e-6"/>' if i == 0 else ''      # the band twists and bends flat easily, but it hardly bends in its own plane
        seg += f'''<body name="strap{i}" pos="{pos}" {eu}>{st_}{tw}<joint name="sy{i}" type="hinge" axis="0 1 0" stiffness="{ph['strap_k']}" damping="{ph['strap_d']}" armature="2e-6"/><joint name="sz{i}" type="hinge" axis="0 0 1" stiffness="{ph['strap_kz']}" damping="{ph['strap_d'] + 2e-3 * ph['strap_kz'] ** .5}" armature="8e-6"/>
 <geom name="sg{i}" type="box" pos="{ls / 2:.5f} 0 0" size="{ls / 2:.5f} {ph['strap_w']:.5f} {thick[i]}" mass="{ph['strap_m'] / n}" class="strap"/>'''
        end += '</body>'
    hs = {'finger': S.C['gripper_shape'][28:34], 'jaw': S.C['gripper_shape'][34:40]}      # housing of the gripper, yoke of the jaw
    def finger(name, tip):
        q = hs[name]; hb = f'<geom class="finger" type="box" pos="{q[0]} {q[1]} {(q[4] + q[5]) / 2}" size="{abs(q[2])} {abs(q[3])} {abs(q[5] - q[4]) / 2}"/>'
        return f'''<body name="{name}" gravcomp="1"><freejoint/><inertial pos="0 0 0" mass="200" diaginertia="2 2 2"/>
 <geom class="finger" type="box" pos="{tip[0]} {tip[1]} {tip[2] - fl + .004}" size="{ft} {fw} {fl}"/>
 <geom class="finger" type="box" pos="{tip[0]} {tip[1]} {tip[2] - 2 * fl - .014}" size="{ft + .002} {fw + .003} .018"/>{hb}</body>'''
    return f'''<mujoco><compiler angle="radian" autolimits="true"/>
<option timestep="{ph['dt']}" gravity="0 0 -9.81" integrator="implicitfast" cone="elliptic" impratio="5" iterations="60" noslip_iterations="{ph.get('noslip', 8)}"/>
<default><geom solref="0.005 1" solimp="0.95 0.99 0.0005"/>
 <default class="strap"><geom contype="2" conaffinity="4" condim="4" friction="{ph['mu_grip']} 0.004 0.0001" solref="{ph['grip_tc']} 1" solimp="{ph['grip_d0']} {ph['grip_d1']} 0.003" priority="1"/></default>
 <default class="finger"><geom contype="4" conaffinity="10" condim="3" friction="0.4 0.005 0.0001"/></default>
 <default class="wood"><geom contype="8" conaffinity="4" condim="3" friction="0.4 0.005 0.0001" mass="0"/></default></default>
<worldbody>
 <geom name="table" type="plane" size="3 3 .1" contype="1" conaffinity="1" friction="{ph['mu_table']} 0.005 0.0001"/>
 <body name="box"><freejoint/><inertial pos="{-Mx} {ph['com_y']} {Mz}" mass="{M}" diaginertia="{I[0]} {I[1]} {I[2]}"/>
  <geom name="base" type="box" pos="{-Dp / 2} 0 .004" size="{Dp / 2} {W / 2} .004" contype="1" conaffinity="1" condim="4" friction="{ph['mu_table']} 0.005 0.0001" priority="1" mass="0"/>
  <geom class="wood" type="box" pos="{-Dp / 2} 0 {H - th / 2}" size="{Dp / 2} {W / 2} {th / 2}"/>
  <geom class="wood" type="box" pos="{-Dp / 2} {-W / 2 + th / 2} {H / 2}" size="{Dp / 2} {th / 2} {H / 2}"/><geom class="wood" type="box" pos="{-Dp / 2} {W / 2 - th / 2} {H / 2}" size="{Dp / 2} {th / 2} {H / 2}"/>
  <geom class="wood" type="box" pos="-.006 0 {b['z0'] + b['h'] / 2}" size=".005 {b['w'] / 2} {b['h'] / 2}"/>
  <body name="door" pos="{b['hx']} 0 {b['hz']}"><joint name="hinge" type="hinge" axis="0 1 0" range="0 {ph.get('phi_open', b['phi_open'])}" frictionloss="{ph['hinge_f']}" solreffriction="0.004 1" solimpfriction="0.999 0.9999 0.001" damping="{ph['hinge_d']}" solreflimit="{ph['stop_tc']} 1" armature="1e-6"/>
   <inertial pos="{-dx} 0 {dz}" mass="{md}" diaginertia="{Id} {Id} {Id}"/>
   <geom name="panel" class="wood" type="box" pos="{px} {py} {pzc}" size="{tk / 2} {pw} {pz}"/>
   {seg}{end}
  </body></body>
 {finger('finger', st)}{finger('jaw', jt)}
</worldbody></mujoco>'''

def quat(R):
    q = np.zeros(4); mujoco.mju_mat2Quat(q, np.ascontiguousarray(R).ravel()); return q
def path(R, p, dt):
    """free-joint positions and velocities of a body that is moved along a given path"""
    from scipy.spatial.transform import Rotation as Ro
    r = Ro.from_matrix(R); v = np.zeros((len(p), 6)); v[:-1, :3] = (p[1:] - p[:-1]) / dt; v[:-1, 3:] = (r[:-1].inv() * r[1:]).as_rotvec() / dt
    return np.c_[p, r.as_quat()[:, [3, 0, 1, 2]]], v
def robot_paths(t, J, G, dt):
    """paths of the two rigid parts of the gripper on the time grid of the simulation"""
    N = int(round((t[-1] - t[0]) / dt)) + 1; Jq, Gq = S.interp_joints(t, J, G, t[0] + np.arange(N + 2) * dt); L = S.arm_frames(Jq, Gq); return path(*L[5], dt), path(*L[6], dt)

def simulate(t, J, G, pose, ph=None):
    """one run from the first to the last frame -> per frame: box R, p, door angle, strap segment poses"""
    ph = dict(P, **(ph or {})); m = mujoco.MjModel.from_xml_string(xml(ph)); d = mujoco.MjData(m); dt = ph['dt']; n = len(t); warm = .3
    paths = robot_paths(t, J, G, dt)
    bid = lambda s: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, s); qa = lambda s: m.jnt_qposadr[m.body_jntadr[bid(s)]]; da = lambda s: m.jnt_dofadr[m.body_jntadr[bid(s)]]
    dr = [(slice(qa(s), qa(s) + 7), slice(da(s), da(s) + 6)) + q for s, q in zip(('finger', 'jaw'), paths)]
    # start state: box where the first frame shows it, door closed
    a = qa('box'); d.qpos[a:a + 3] = [pose[0], pose[1], 0.]; d.qpos[a + 3:a + 7] = quat(S.box_R(pose[2]))
    hj = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, 'hinge'); hq, hd = m.jnt_qposadr[hj], m.jnt_dofadr[hj]; lw = ph['latch_w'] * S.D
    fr = np.round((np.asarray(t) - t[0]) / dt).astype(int); out = dict(R=[], p=[], phi=[], strap=[]); box = bid('box'); sb = [bid(f'strap{i}') for i in range(3)]
    def rub():
        """friction of the hinge; the panel is a tight fit: nearly closed it rubs on the frame and slides out slowly under load"""
        x = min(max(1 - d.qpos[hq] / lw, 0.), 1.); m.dof_frictionloss[hd] = ph['hinge_f'] + ph['latch_f'] * x; m.dof_damping[hd] = ph['hinge_d'] + ph['latch_c'] * x
    def drive(k):
        """the two gripper bodies (and nothing else) follow the recorded motion"""
        for sq, sv, q, v in dr: d.qpos[sq] = q[k]; d.qvel[sv] = v[k]
    for i in range(int(warm / dt)):                                   # let the box settle under gravity, robot at its first pose
        for sq, sv, q, v in dr: d.qpos[sq] = q[0]; d.qvel[sv] = 0
        rub(); mujoco.mj_step(m, d)
    k = 0
    for f in range(n):
        while k < fr[f]: drive(k); rub(); mujoco.mj_step(m, d); k += 1
        drive(k); mujoco.mj_kinematics(m, d)                          # poses at the time of the frame
        out['R'].append(d.xmat[box].reshape(3, 3).copy()); out['p'].append(d.xpos[box].copy()); out['phi'].append(float(d.qpos[hq])); out['strap'].append([(d.xpos[s].copy(), d.xmat[s].reshape(3, 3).copy()) for s in sb])
    out = {k_: (v if k_ == 'strap' else np.array(v)) for k_, v in out.items()}; out['strap_len'] = ph['strap_len'] / 3; out['strap_w'] = ph['strap_w']; return out
