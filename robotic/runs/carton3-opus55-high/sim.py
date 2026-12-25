"""Simulator of the xArm7 + LEAP hand + cardboard box scene.
usage: python sim.py IN OUT [--render]
The box moves only through MuJoCo contact/friction/gravity; the robot is driven by robot.npz."""
import os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault('MUJOCO_GL', 'egl')
import numpy as np, cv2, mujoco
from scipy.interpolate import PchipInterpolator
import model, masks as maskmod, boxinit, softrender
from camera import Cam
from params import PARAMS


def clean_robot(J, Fg):
    """The first rows of a recording can be stale (identical values, then a jump to the real
    trajectory). Replace such a constant prefix by the first fresh row."""
    J = J.copy(); Fg = Fg.copy()
    n = len(J); k = 0
    while k + 1 < n and np.abs(J[k + 1] - J[0]).max() < 1e-9: k += 1
    if 0 < k < n - 1 and k < 30 and np.abs(J[k + 1] - J[k]).max() > 0.08:
        J[:k + 1] = J[k + 1]; Fg[:k + 1] = Fg[k + 1]
    return J, Fg


def finger_targets(F):
    """recorded LEAP order per finger: [MCP side, MCP forward, PIP, DIP]; thumb 4 joints.
    model order per finger: [mcp(forward), rot(side), pip, dip]."""
    out = np.zeros_like(F)
    for k in range(3):
        c = F[:, 4 * k:4 * k + 4]
        out[:, 4 * k:4 * k + 4] = np.stack([c[:, 1], c[:, 0], c[:, 2], c[:, 3]], 1)
    out[:, 12:16] = F[:, 12:16]
    return np.clip(out, -np.pi, np.pi)   # motor goal range of the hardware


class Sim:
    def __init__(self, P, box_pos, box_R):
        self.P = P
        xml, self.hand_joints = model.build_xml(P)
        self.m = mujoco.MjModel.from_xml_string(xml)
        self.d = mujoco.MjData(self.m)
        m = self.m
        self.arm_qadr = [m.jnt_qposadr[m.joint(f'j{k+1}').id] for k in range(7)]
        self.arm_vadr = [m.jnt_dofadr[m.joint(f'j{k+1}').id] for k in range(7)]
        self.hand_qadr = [m.jnt_qposadr[m.joint(n).id] for n in self.hand_joints]
        self.box_q = m.jnt_qposadr[m.joint('box').id]
        self.box_body = m.body('box').id
        self.d.qpos[self.box_q:self.box_q + 3] = box_pos
        q = np.zeros(4); mujoco.mju_mat2Quat(q, np.asarray(box_R, float).ravel()); self.d.qpos[self.box_q + 3:self.box_q + 7] = q
        self.robot_geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] not in (0, self.box_body)]

    def set_robot(self, qa, va, qf=None):
        d = self.d
        d.qpos[self.arm_qadr] = qa; d.qvel[self.arm_vadr] = va
        if qf is not None:
            for a, v in zip(self.hand_qadr, qf): d.qpos[a] = v

    def box_pose(self):
        p = self.d.xpos[self.box_body].copy(); R = self.d.xmat[self.box_body].reshape(3, 3).copy()
        return p, R


def run(IN, OUT, render=False):
    t0 = time.time()
    P = dict(PARAMS)
    R = np.load(os.path.join(IN, 'robot.npz'))
    t = np.asarray(R['t'], float); J = np.asarray(R['joints'], float); Fg = np.asarray(R['fingers'], float)
    J_raw0 = J[0].copy()
    J, Fg = clean_robot(J, Fg)
    FT = finger_targets(Fg)
    n = len(t)
    cam = Cam(P['cam'])
    mask0 = cv2.imread(os.path.join(IN, 'mask_box.png'), 0) > 127
    # the box/table fit from images is known up to a scale about the camera centre (box_scale)
    bs = P.get('box_scale', 1.0)
    dims = np.array(P['box_dims']) * bs
    P['table_z'] = cam.C[2] + bs * (P['table_z'] - cam.C[2])
    P['box_dims'] = tuple(dims)
    box_pos, box_R, fitc = boxinit.fit_start(cam, mask0, dims, P['table_z'])
    sim = Sim(P, box_pos, box_R)
    m, d = sim.m, sim.d
    # robot trajectory (arm: smooth interpolation through the recorded samples, shifted by latency)
    lag = P.get('lag', 0.0)
    tt = t - t[0]
    if n >= 2:
        ja = PchipInterpolator(tt, J, axis=0, extrapolate=False); jv = ja.derivative()
        fa = PchipInterpolator(tt, FT, axis=0, extrapolate=False)
    T_end = tt[-1]
    def arm_at(s):
        s = np.clip(s - lag, 0, T_end)
        if n < 2: return J[0], np.zeros(7)
        v = jv(s) if 0 < s < T_end else np.zeros(7)
        return ja(s), v
    def fing_at(s):
        s = np.clip(s - lag, 0, T_end)
        return fa(s) if n >= 2 else FT[0]
    # initial state: robot at start pose, fingers at start targets, settle the box
    qa, _ = arm_at(0.0)
    sim.set_robot(qa, np.zeros(7), np.clip(fing_at(0.0), m.jnt_range[[m.joint(j).id for j in sim.hand_joints], 0], m.jnt_range[[m.joint(j).id for j in sim.hand_joints], 1]))
    d.ctrl[:] = fing_at(0.0)
    mujoco.mj_forward(m, d)
    dt = m.opt.timestep
    for _ in range(int(0.3 / dt)):   # let the box settle on the table (robot held at start)
        sim.set_robot(qa, np.zeros(7)); mujoco.mj_step(m, d)
    d.time = 0.0
    poses = []; robot_q = []
    nsub = int(round(0.1 / dt))
    for i in range(n):
        target_t = tt[i]
        while d.time < target_t - 1e-9:
            s = d.time + dt
            qa, va = arm_at(s)
            sim.set_robot(qa, va)
            d.ctrl[:] = fing_at(s)
            mujoco.mj_step(m, d)
        poses.append(sim.box_pose()); robot_q.append(d.qpos.copy())
        if os.environ.get('SIMDBG') and i % 5 == 0:
            cons = []
            for k in range(d.ncon):
                c = d.contact[k]; b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
                if sim.box_body in (b1, b2):
                    other = b2 if b1 == sim.box_body else b1
                    f6 = np.zeros(6); mujoco.mj_contactForce(m, d, k, f6)
                    cons.append(f'{m.body(other).name}:{f6[0]:.1f}')
            print(i, np.round(poses[-1][0], 3), ' '.join(cons))
    sim_time = time.time() - t0
    # masks
    rg = maskmod.RayGrid(cam)
    half = dims / 2
    out = np.zeros((n, 480, 640), bool)
    for i in range(n):
        d.qpos[:] = robot_q[i]; mujoco.mj_kinematics(m, d)
        polys, _ = softrender.collect(m, d, sim.robot_geoms)
        p, Rb = poses[i]
        out[i] = maskmod.visible_box(rg, p, Rb, half, polys)
    os.makedirs(OUT, exist_ok=True)
    np.savez_compressed(os.path.join(OUT, 'masks.npz'), box=out)
    if os.environ.get('SIMDBG'):
        np.save(os.path.join(OUT, 'box_traj.npy'), np.array([np.r_[p, Rb.ravel()] for p, Rb in poses]))
        np.save(os.path.join(OUT, 'qpos.npy'), np.array(robot_q))
    print(f'sim {sim_time:.1f}s total {time.time()-t0:.1f}s start-fit {fitc:.2f}px', flush=True)
    if render:
        import render as rmod
        q0 = robot_q[0].copy(); q0[sim.arm_qadr] = J_raw0   # pose actually shown in first.png
        rmod.render_videos(sim, robot_q, poses, cam, IN, OUT, P, q_first=q0)


if __name__ == '__main__':
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    run(args[0], args[1], '--render' in sys.argv)
