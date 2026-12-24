"""MuJoCo world: table, red cube, black cube, and the gripper as bodies that follow the recorded motion."""
import numpy as np, mujoco
from scipy.spatial.transform import Rotation as R
from scipy.spatial.transform import Slerp
import model as M

FPS = 30.0


def build(P, black):
    def mesh(h):
        return f'<mesh name="{h.name}" vertex="{" ".join(f"{x:.5f}" for x in h.v.ravel())}"/>'
    fr = P['fric_jaw']
    def jaw(h):
        return (f'<geom type="mesh" mesh="{h.name}" friction="{fr} {P["torsion"]} 0.0001" priority="2" '
                f'solref="{P["jaw_tc"]} 1" solimp="0.9 0.98 0.001" condim="4" contype="2" conaffinity="1"/>')
    off = np.array([P['off_x'], P['off_y'], P['off_z']])
    mz = P['moving_z']
    solids = [h.posed(np.eye(3), off + [0, 0, mz if h.name[0] == 'm' else 0]) for h in M.FIXED + M.MOVING if h.name[0] != 'v']
    cube = lambda name, mass, s: (
        f'<body name="{name}"><freejoint name="{name}"/><geom name="{name}" type="box" size="{s} {s} {s}" mass="{mass}" '
        f'friction="{P["fric_table"]} {P["torsion"]} {P["roll"]}" condim="6" contype="1" conaffinity="3" '
        f'solref="{P["tc"]} {P["damp"]}" solimp="0.9 0.95 0.001"/></body>')
    py, pz = M.PIVOT[1], M.PIVOT[2]
    xml = f'''<mujoco>
<option timestep="0.001" integrator="implicitfast" cone="elliptic" impratio="{P['impratio']}" iterations="50">
  <flag multiccd="enable"/></option>
<asset>{''.join(mesh(h) for h in solids)}</asset>
<worldbody>
 <geom type="plane" size="3 3 .1" pos="0 0 {M.TABLE_Z}" friction="{P['fric_table']} {P['torsion']} {P['roll']}"
   condim="6" priority="1" solref="{P['tc']} {P['damp']}" solimp="0.9 0.95 0.001" contype="1" conaffinity="1"/>
 <body name="grip" gravcomp="1"><freejoint name="grip"/>
  <inertial pos="0 .04 0" mass="100" diaginertia="10 10 10"/>
  {''.join(jaw(h) for h in solids if h.name[0]=='f')}
  <body name="jaw" pos="0 {py} {pz}" gravcomp="1">
   <joint name="jaw" type="hinge" axis="1 0 0" armature="0.0004" damping="{P['jaw_damp']}"/>
   <inertial pos="0 -.03 0" mass=".02" diaginertia="1e-5 1e-5 1e-5"/>
   {''.join(jaw(h).replace('<geom ', f'<geom pos="0 {-py} {-pz}" ') for h in solids if h.name[0]=='m')}
  </body>
 </body>
 {cube('red', P['mass'], M.CUBE / 2)}
 {cube('black', P['black_mass'], M.BLACK / 2) if black is not None else ''}
</worldbody>
<actuator><position name="servo" joint="jaw" kp="{P['jaw_kp']}" forcerange="-{P['jaw_tau']} {P['jaw_tau']}"/></actuator>
</mujoco>'''
    return mujoco.MjModel.from_xml_string(xml)


def yawquat(a):
    return [np.cos(a / 2), 0, 0, np.sin(a / 2)]


def simulate(arm, gripper, t, P, cube, black=None):
    """cube, black: (x, y, yaw) start poses. Returns per frame states of the red and black cube (pos, rotmat)
    and the moving jaw angle."""
    n = len(t)
    m = build(P, black)
    d = mujoco.MjData(m)
    adr = lambda name: (m.joint(name).qposadr[0], m.joint(name).dofadr[0])
    gq, gv = adr('grip'); jq, _ = adr('jaw'); rq, _ = adr('red')
    d.qpos[rq:rq + 7] = [cube[0] + P['cube_dx'], cube[1] + P['cube_dy'], M.TABLE_Z + M.CUBE / 2, *yawquat(cube[2])]
    if black is not None:
        bq, _ = adr('black')
        d.qpos[bq:bq + 7] = [black[0], black[1], M.TABLE_Z + M.BLACK / 2, *yawquat(black[2])]
    ang = np.asarray(gripper, float) * M.RAD_PER_UNIT * P['jaw_scale']
    # substep trajectory of the gripper; the video lags the recorded motion by P['lag'] seconds
    dt = m.opt.timestep
    T = np.asarray(t, float) - t[0]
    ts = np.arange(int(round(T[-1] / dt)) + 2) * dt
    tq = np.clip(ts - P['lag'], T[0], T[-1])
    pos = np.stack([np.interp(tq, T, arm.P[:, i]) for i in range(3)], 1)
    rots = Slerp(T, R.from_matrix(arm.R))(tq)
    q = rots.as_quat()[:, [3, 0, 1, 2]]
    w = (rots[:-1].inv() * rots[1:]).as_rotvec() / dt
    v = np.diff(pos, axis=0) / dt
    a = np.interp(np.clip(tq - P['jaw_lag'], T[0], T[-1]), T, ang)
    d.qpos[jq] = a[0] + P['jaw_off'] * M.RAD_PER_UNIT
    frame_step = np.round(T / dt).astype(int)
    states, k = [], 0
    bid = [m.body('red').id] + ([m.body('black').id] if black is not None else [])
    mujoco.mj_forward(m, d)
    for i in range(n):
        while k < frame_step[i]:
            d.qpos[gq:gq + 3] = pos[k]; d.qpos[gq + 3:gq + 7] = q[k]
            d.qvel[gv:gv + 3] = v[k]; d.qvel[gv + 3:gv + 6] = w[k]
            d.ctrl[0] = a[k] + (P['jaw_off'] - P['preload']) * M.RAD_PER_UNIT
            mujoco.mj_step(m, d)
            k += 1
        st = []
        for name, b in zip(('red', 'black'), bid):
            j = m.joint(name).qposadr[0]
            x = d.qpos[j:j + 7]
            st.append((x[:3].copy(), R.from_quat(x[[4, 5, 6, 3]]).as_matrix()))
        states.append((st, float(d.qpos[jq]), pos[k].copy(), R.from_quat(q[k][[1, 2, 3, 0]]).as_matrix()))
    return states
