"""Rope + SO-100 simulator.  python sim.py IN OUT [--render]"""
import os
import sys
import time
import numpy as np
import cv2
import mujoco

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from scene import main_camera, hand_pose, TIME_OFFSET, JAW_PIVOT, JAW_AXIS, JAW_K  # noqa: E402
from robot import fixed_finger_boxes, moving_finger_boxes, HOUSING  # noqa: E402
from ropeinit import rope_from_first_frame  # noqa: E402

P = dict(
    dt=0.0005,
    table_z=0.0075,
    r_thin=0.0033,
    lin_density=0.03,      # kg/m of the plain rope
    knot_density=400.0,    # kg/m^3 for knot spheres
    knot_rmin=0.004, knot_rmax=0.0075, knot_snap=0.03, end_knot_r=0.0065,
    bead_mass=0.012,
    bead_r=0.0095, bead_half=0.005, bead_hole=0.0055, mu_bead=0.3,
    bend_k=0.004,          # N m / rad per joint
    bend_d=0.00015,        # N m s / rad
    knot_stiff=1.0,        # bending stiffness factor at knots
    armature=2e-7,
    mu_table=0.7,
    mu_finger=1.3,
    jaw_kp=10.0, jaw_tmax=1.0, jaw_squeeze=3.0,
    settle=0.3,
    rest_mem=1.0,
    tip_extra=0.0, finger_hw=0.009,
    core_r=0.0012, knot_core=0.45, g_offset=2.5,
    finger_solref=(0.004, 1.0), finger_solimp=(0.95, 0.99, 0.0005),
    ext=0.003,
)


if os.environ.get('SIMP'):
    import json
    P.update(json.loads(os.environ['SIMP']))


import robot as _robot  # noqa: E402
_robot.TIP_EXTRA[0] = P['tip_extra']
_robot.FINGER_HALF_W = P['finger_hw']


def quat_from_mat(R):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(R).ravel())
    return q


def mat_from_quat(q):
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, np.asarray(q, float))
    return R.reshape(3, 3)


def rest_quat(Rrel, alpha):
    """rest orientation between straight (alpha=0) and the initial bend (alpha=1)"""
    q = quat_from_mat(Rrel)
    if q[0] < 0:
        q = -q
    v = q[1:]; s = np.linalg.norm(v)
    if s < 1e-12:
        return np.array([1.0, 0, 0, 0])
    ang = 2 * np.arctan2(s, q[0]) * alpha
    return np.concatenate([[np.cos(ang / 2)], v / s * np.sin(ang / 2)])


def frames_along(nodes):
    """parallel-transport frames, x along each segment"""
    d = np.diff(nodes, axis=0)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    Rs = []
    up = np.array([0, 0, 1.0])
    y = np.cross(up, d[0]);
    if np.linalg.norm(y) < 1e-6:
        y = np.array([0, 1.0, 0])
    y /= np.linalg.norm(y)
    for k in range(len(d)):
        x = d[k]
        y = y - (y @ x) * x
        y /= np.linalg.norm(y)
        z = np.cross(x, y)
        Rs.append(np.stack([x, y, z], 1))
    return Rs


def rope_features(rope, p):
    """knot spheres [(arc length, radius)] and the bead placement (arc length) on the rope"""
    N = len(rope['nodes']) - 1
    L = np.linalg.norm(np.diff(rope['nodes'], axis=0), axis=1).sum()
    seg = L / N
    knots = []
    for i, w in enumerate(rope['seg_w']):
        r = min(w / 2, p['knot_rmax'])
        if rope['seg_dark'][i] < 0.35 and r > p['knot_rmin']:
            knots.append([(i + 0.5) * seg, r])
    bs = rope.get('bead_s')
    if bs is not None:
        bs = float(np.clip(bs, p['bead_half'] + 0.012, L - p['bead_half'] - 0.012))
        # knots overlapping the bead are dropped
        knots = [k for k in knots if abs(k[0] - bs) > p['bead_half'] + k[1] + 0.001]
        # the bead rests against the nearest knot cluster when it is close (the mask blurs the two together)
        for side in (-1, 1):
            ks = sorted([k for k in knots if side * (k[0] - bs) > 0], key=lambda k: abs(k[0] - bs))
            if not ks:
                continue
            cl = [ks[0]]
            for k in ks[1:]:
                if abs(k[0] - cl[-1][0]) < 1.6 * seg:
                    cl.append(k)
                else:
                    break
            gap = abs(cl[0][0] - bs) - (p['bead_half'] + cl[0][1] + 0.0005)
            if 0 < gap < p['knot_snap']:
                for k in cl:
                    k[0] -= side * gap
    # both rope ends are knotted (also a stopper that keeps the bead on the rope)
    re_ = p['end_knot_r']
    for se in ((0.6 * re_, L - 0.6 * re_) if re_ > 0 else ()):
        if not [k for k in knots if abs(k[0] - se) < 1.2 * re_]:
            knots.append([se, re_])
    knots = [(float(np.clip(k[0], 0.001, L - 0.001)), k[1]) for k in sorted(knots)]
    # attach each knot to the segment containing it: (segment, offset along it, radius)
    sn = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(rope['nodes'], axis=0), axis=1))])
    out = []
    for sk, r in knots:
        i = int(np.clip(np.searchsorted(sn, sk) - 1, 0, N - 1))
        out.append((i, float(sk - sn[i]), r))
    return out, bs


def build_xml(rope, p):
    nodes = rope['nodes']; N = len(nodes) - 1
    Ls = np.linalg.norm(np.diff(nodes, axis=0), axis=1)
    L = Ls.sum()
    rt = p['r_thin']
    knots, bead_s = rope_features(rope, p)
    knot_at = {}
    for i, x, r in knots:
        knot_at.setdefault(i, []).append((x, r))
    fr = lambda mu: f'friction="{mu} 0.005 0.0001"'
    fsol = (f'priority="3" solref="{p["finger_solref"][0]} {p["finger_solref"][1]}" '
            f'solimp="{p["finger_solimp"][0]} {p["finger_solimp"][1]} {p["finger_solimp"][2]}"')
    out = []
    A = out.append
    A('<mujoco model="rope_scene">')
    A('<compiler angle="radian"/>')
    A(f'<option timestep="{p["dt"]}" integrator="implicitfast" cone="elliptic" impratio="10" iterations="40" ls_iterations="20"/>')
    A('<size memory="20M"/>')
    A('<default><geom solref="0.004 1" solimp="0.95 0.99 0.0005"/></default>')
    A('<worldbody>')
    A(f'<geom name="table" type="plane" size="2 2 0.01" pos="0 0 {p["table_z"]}" contype="2" conaffinity="0" {fr(p["mu_table"])}/>')
    # gripper: kinematic free body
    A('<body name="hand" pos="0 0 0.3" gravcomp="1">')
    A('<freejoint name="hand"/>')
    A('<inertial pos="0 0 0" mass="5" diaginertia="0.05 0.05 0.05"/>')
    for k, (c, R, h) in enumerate(fixed_finger_boxes()):
        q = quat_from_mat(R)
        A(f'<geom name="fixed_finger{k}" type="box" pos="{c[0]} {c[1]} {c[2]}" quat="{q[0]} {q[1]} {q[2]} {q[3]}" size="{h[0]} {h[1]} {h[2]}" contype="4" conaffinity="24" condim="4" friction="{p["mu_finger"]} 0.01 0.0001" {fsol}/>')
    for k, (c, h) in enumerate(HOUSING):
        A(f'<geom name="housing{k}" type="box" pos="{c[0]} {c[1]} {c[2]}" size="{h[0]} {h[1]} {h[2]}" contype="4" conaffinity="25" {fr(0.5)}/>')
    pv = JAW_PIVOT; ax = JAW_AXIS
    A(f'<body name="jaw" pos="{pv[0]} {pv[1]} {pv[2]}" gravcomp="1">')
    A(f'<joint name="jaw" type="hinge" axis="{ax[0]} {ax[1]} {ax[2]}" damping="0.02" armature="0.0002" range="-1.2 0.3" limited="true"/>')
    A('<inertial pos="0.02 0 0" mass="0.03" diaginertia="1e-5 1e-5 1e-5"/>')
    for k, (c, Rl, h) in enumerate(moving_finger_boxes()):
        q = quat_from_mat(Rl)
        A(f'<geom name="moving_finger{k}" type="box" pos="{c[0]} {c[1]} {c[2]}" quat="{q[0]} {q[1]} {q[2]} {q[3]}" size="{h[0]} {h[1]} {h[2]}" contype="4" conaffinity="24" condim="4" friction="{p["mu_finger"]} 0.01 0.0001" {fsol}/>')
    A('</body></body>')
    # bead: a hexagonal nut threaded on the rope (free body made of six boxes around a hole)
    if bead_s is not None:
        sn = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(nodes, axis=0), axis=1))])
        c = rope['bead_c'].copy()
        i = int(np.clip(np.searchsorted(sn, bead_s) - 1, 0, N - 1))
        tdir = nodes[i + 1] - nodes[i]; tdir /= np.linalg.norm(tdir)
        Rb = frames_along(np.array([c, c + tdir]))[0]
        qb = quat_from_mat(Rb)
        A(f'<body name="bead" pos="{c[0]} {c[1]} {c[2]}" quat="{qb[0]} {qb[1]} {qb[2]} {qb[3]}">')
        A('<freejoint name="bead"/>')
        m6 = p['bead_mass'] / 6
        for k, (bc, bR, bh) in enumerate(nut_boxes(p)):
            qk = quat_from_mat(bR)
            A(f'<geom name="bead{k}" type="box" pos="{bc[0]} {bc[1]} {bc[2]}" quat="{qk[0]} {qk[1]} {qk[2]} {qk[3]}" size="{bh[0]} {bh[1]} {bh[2]}" mass="{m6}" contype="16" conaffinity="7" condim="3" priority="2" {fr(p["mu_bead"])}/>')
        A('</body>')
    # rope
    Rs = frames_along(nodes)
    q0 = quat_from_mat(Rs[0])
    depth = 0
    for i in range(N):
        if i == 0:
            A(f'<body name="r0" pos="{nodes[0][0]} {nodes[0][1]} {nodes[0][2]}" quat="{q0[0]} {q0[1]} {q0[2]} {q0[3]}">')
            A('<freejoint name="rope_root"/>')
        else:
            qr = rest_quat(Rs[i - 1].T @ Rs[i], p['rest_mem'])
            A(f'<body name="r{i}" pos="{Ls[i - 1]} 0 0" quat="{qr[0]} {qr[1]} {qr[2]} {qr[3]}">')
            kf = p['knot_stiff'] if (knot_at.get(i) or knot_at.get(i - 1)) else 1.0   # knotted parts are stiffer
            A(f'<joint name="j{i}" type="ball" stiffness="{p["bend_k"] * kf}" damping="{p["bend_d"] * kf}" armature="{p["armature"]}"/>')
        depth += 1
        A(f'<geom name="g{i}" type="capsule" fromto="0 0 0 {Ls[i]} 0 0" size="{rt}" mass="{p['lin_density'] * Ls[i]}" contype="1" conaffinity="19" condim="3" {fr(p["mu_table"])}/>')
        A(f'<geom name="c{i}" type="capsule" fromto="0 0 0 {Ls[i]} 0 0" size="{p['core_r']}" mass="0" contype="8" conaffinity="4" condim="4" {fr(p["mu_finger"])}/>')
        for kk, (x, r) in enumerate(knot_at.get(i, [])):
            m = p['knot_density'] * 4 / 3 * np.pi * r ** 3
            A(f'<geom name="k{i}_{kk}" type="sphere" pos="{x} 0 0" size="{r}" mass="{m}" contype="1" conaffinity="19" condim="3" {fr(p["mu_table"])}/>')
            A(f'<geom name="kc{i}_{kk}" type="sphere" pos="{x} 0 0" size="{max(p['core_r'], r * p['knot_core'])}" mass="0" contype="8" conaffinity="4" condim="4" {fr(p["mu_finger"])}/>')
    A('</body>' * depth)
    A('</worldbody>')
    A('<contact>')
    for i in range(N):
        for j in range(i + 2, min(N, i + 4)):
            A(f'<exclude body1="r{i}" body2="r{j}"/>')
    A('</contact>')
    A(f'<actuator><position name="jaw" joint="jaw" kp="{p["jaw_kp"]}" forcerange="{-p["jaw_tmax"]} {p["jaw_tmax"]}" forcelimited="true" ctrlrange="-2 2" ctrllimited="true"/></actuator>')
    A('</mujoco>')
    return '\n'.join(out), Ls, knots, bead_s


def make_rope(img, mask, cam, p=P):
    return rope_from_first_frame(img, mask, cam, r_thin=p['r_thin'], z0=p['table_z'], ext=p['ext'],
                                 bead_r=p['bead_r'], bead_drop=p['bead_hole'] - p['r_thin'] - 0.0002)


def rope_initial_qpos(model, rope):
    nodes = rope['nodes']
    Rs = frames_along(nodes)
    qpos = model.qpos0.copy()
    ja = model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, 'rope_root')]
    qpos[ja:ja + 3] = nodes[0]
    qpos[ja + 3:ja + 7] = quat_from_mat(Rs[0])
    for i in range(1, len(Rs)):
        a = model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f'j{i}')]
        Rrel = Rs[i - 1].T @ Rs[i]
        Rrest = mat_from_quat(rest_quat(Rrel, P['rest_mem']))
        qpos[a:a + 4] = quat_from_mat(Rrest.T @ Rrel)
    return qpos


def rot_log(R):
    """rotation vector of R"""
    q = quat_from_mat(R)
    v = q[1:]; s = np.linalg.norm(v)
    if s < 1e-12:
        return np.zeros(3)
    ang = 2 * np.arctan2(s, q[0])
    return v / s * ang


class Sim:
    step_hook = None   # analysis hook (not used by the simulator itself)
    xml_patch = None

    def __init__(self, rope, robot, p=P):
        self.p = p
        self.rope = rope
        xml, self.seg_len, self.knots, self.bead_s = build_xml(rope, p)
        if self.xml_patch is not None:
            xml = self.xml_patch(xml)
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)
        m = self.model
        self.hand_q = m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, 'hand')]
        self.hand_v = m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, 'hand')]
        self.jaw_q = m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, 'jaw')]
        self.bead_body = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, 'bead')
        self.rope_bodies = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f'r{i}') for i in range(len(rope['nodes']) - 1)]
        self.t_rec = robot['t']; self.J = robot['joints']; self.G = robot['gripper']
        self.data.qpos[:] = rope_initial_qpos(m, rope)

    def robot_at(self, t):
        t = np.clip(t, self.t_rec[0], self.t_rec[-1])
        J = np.stack([np.interp(t, self.t_rec, self.J[:, k]) for k in range(5)], -1)
        g = np.interp(t, self.t_rec, self.G)
        return J, g

    def run(self, frame_times, log=None):
        m, d, p = self.model, self.data, self.p
        dt = p['dt']
        t0 = -p['settle']
        nsteps = int(np.ceil((frame_times[-1] - t0) / dt)) + 2
        ts = t0 + dt * np.arange(nsteps + 1)
        tq = np.clip(ts, self.t_rec[0], None)
        J, g = self.robot_at(tq)
        Hp, HR = hand_pose(J)
        # velocities by central differences on the step grid
        Hv = np.gradient(Hp, dt, axis=0)
        W = np.zeros_like(Hp)
        for k in range(1, nsteps):
            W[k] = rot_log(HR[k + 1] @ HR[k - 1].T) / (2 * dt)
        quats = np.array([quat_from_mat(R) for R in HR])
        gcmd = np.maximum(g - p['g_offset'] - p['jaw_squeeze'], -4.0)
        ctrl = JAW_K * gcmd
        # start with the jaw where the recording says
        d.qpos[self.jaw_q] = JAW_K * (g[0] - p['g_offset'])
        out_states = []
        fi = 0
        self.recoveries = 0
        ck = (d.qpos.copy(), d.qvel.copy(), d.qacc_warmstart.copy())
        nb = len(self.rope_bodies)
        for k in range(nsteps):
            t = ts[k]
            d.qpos[self.hand_q:self.hand_q + 3] = Hp[k]
            d.qpos[self.hand_q + 3:self.hand_q + 7] = quats[k]
            d.qvel[self.hand_v:self.hand_v + 3] = Hv[k]
            d.qvel[self.hand_v + 3:self.hand_v + 6] = HR[k].T @ W[k]
            d.ctrl[0] = ctrl[k]
            while fi < len(frame_times) and frame_times[fi] <= t + 1e-9:
                out_states.append(self.snapshot(J[k], g[k]))
                fi += 1
            if fi >= len(frame_times):
                break
            if self.step_hook is not None:
                self.step_hook(t, J[k], g[k])
            if k % 200 == 0:
                ck = (d.qpos.copy(), d.qvel.copy(), d.qacc_warmstart.copy())
            mujoco.mj_step(m, d)
            if not (np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all()):
                # numerical blow-up (never seen on the dev data): go back to the last good state at rest
                self.recoveries += 1
                d.qpos[:] = ck[0]; d.qvel[:] = 0.0; d.qacc_warmstart[:] = 0.0
                mujoco.mj_forward(m, d)
        while fi < len(frame_times):
            out_states.append(self.snapshot(J[-1], g[-1])); fi += 1
        return out_states

    def snapshot(self, J, g):
        d = self.data
        xs = np.array([d.xpos[b] for b in self.rope_bodies])
        xm = np.array([d.xmat[b].reshape(3, 3) for b in self.rope_bodies])
        bead = None
        if self.bead_body >= 0:
            bead = (d.xpos[self.bead_body].copy(), d.xmat[self.bead_body].reshape(3, 3).copy())
        return dict(J=J.copy(), g=float(g), jaw=float(d.qpos[self.jaw_q]), pos=xs.copy(), mat=xm.copy(), bead=bead)


def nut_boxes(p):
    """six boxes of the hexagonal nut in its body frame (x = hole axis)"""
    ain, aout, hh = p['bead_hole'], p['bead_r'], p['bead_half']
    out = []
    for k in range(6):
        ang = np.pi / 6 + k * np.pi / 3   # one flat face at the bottom (-z)
        R = np.array([[1, 0, 0], [0, np.cos(ang), -np.sin(ang)], [0, np.sin(ang), np.cos(ang)]])
        c = np.array([0, np.cos(ang) * (ain + aout) / 2, np.sin(ang) * (ain + aout) / 2])
        out.append((c, R, np.array([hh, (aout - ain) / 2, aout * np.tan(np.pi / 6)])))
    return out


def rope_primitives(state, rope, seg_len, knots, p=P):
    """capsules / spheres / bead for drawing"""
    prims = []
    pos, mat = state['pos'], state['mat']
    for i in range(len(pos)):
        a = pos[i]; b = pos[i] + seg_len[i] * mat[i][:, 0]
        prims.append(('capsule', a, b, p['r_thin']))
    for i, x, r in knots:
        prims.append(('sphere', pos[i] + x * mat[i][:, 0], r))
    if state.get('bead') is not None:
        prims.append(('bead', state['bead'][0], state['bead'][1]))
    return prims


def draw_rope(ras, prims, ident=1, color=(120, 175, 185), bead_color=(30, 30, 30), p=P):
    for pr in prims:
        if pr[0] == 'capsule':
            ras.capsule(pr[1], pr[2], pr[3], ident, color)
        elif pr[0] == 'sphere':
            ras.sphere(pr[1], pr[2], ident, color)
        else:
            c, R = pr[1], pr[2]
            for (bc, bR, bh) in nut_boxes(p):
                ras.box(c + R @ bc, R @ bR, bh, ident, bead_color)


def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    render = '--render' in sys.argv
    IN, OUT = args[0], args[1]
    os.makedirs(OUT, exist_ok=True)
    T0 = time.time()
    img = cv2.imread(os.path.join(IN, 'first.png'))
    mask = cv2.imread(os.path.join(IN, 'mask_rope.png'), 0)
    rb = np.load(os.path.join(IN, 'robot.npz'))
    robot = dict(t=rb['t'].astype(float), joints=rb['joints'].astype(float), gripper=rb['gripper'].astype(float))
    cam = main_camera()
    rope = make_rope(img, mask, cam)
    if P.get('jitter_seed') is not None:  # only for robustness experiments
        rng = np.random.default_rng(P['jitter_seed'])
        rope['nodes'] = rope['nodes'] + np.r_[rng.normal(0, P.get('jitter', 0.0015), 2), 0]
    frame_times = np.maximum(robot['t'] + TIME_OFFSET, 0.0)
    if frame_times[-1] > 150:   # keep very long recordings inside the time limit
        P['dt'] = 0.001
    sim = Sim(rope, robot)
    states = sim.run(frame_times)
    print(f'simulated in {time.time()-T0:.1f}s', flush=True)
    from raster import Raster
    from robot import robot_parts, draw_parts
    H, W = img.shape[:2]
    masks = np.zeros((len(states), H, W), bool)
    for k, st in enumerate(states):
        ras = Raster(cam, want_color=False)
        draw_parts(ras, robot_parts(st['J'], st['jaw'] / JAW_K), ident=2)
        draw_rope(ras, rope_primitives(st, rope, sim.seg_len, sim.knots), ident=1)
        masks[k] = ras.id == 1
    np.savez_compressed(os.path.join(OUT, 'masks.npz'), rope=masks)
    print(f'masks done {time.time()-T0:.1f}s', flush=True)
    if render:
        import render as rmod
        rmod.render_videos(OUT, img, mask, cam, states, rope, sim, robot)
        print(f'render done {time.time()-T0:.1f}s', flush=True)


def fallback():
    """last resort if the simulation cannot be built: the rope stays as in the first frame"""
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    IN, OUT = args[0], args[1]
    os.makedirs(OUT, exist_ok=True)
    mask = cv2.imread(os.path.join(IN, 'mask_rope.png'), 0) > 0
    n = len(np.load(os.path.join(IN, 'robot.npz'))['t'])
    np.savez_compressed(os.path.join(OUT, 'masks.npz'), rope=np.repeat(mask[None], n, 0))


if __name__ == '__main__':
    try:
        main()
    except Exception:
        import traceback
        traceback.print_exc()
        if not os.path.exists(os.path.join([a for a in sys.argv[1:] if not a.startswith('--')][1], 'masks.npz')):
            fallback()
