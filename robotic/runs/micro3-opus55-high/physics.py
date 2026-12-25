"""MuJoCo model of the microwave (door on a spring-loaded hinge with damping and friction, latch barb on the
door held by a spring-loaded catch, push button that lifts the catch through a lever) and of the robot hands,
which are moved kinematically (mocap bodies) from robot.npz.
The door only moves through contact / joint forces computed by MuJoCo."""
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation as Rot, Slerp
import robot as RB

# physical parameters (fitted on dev videos, see NOTES.md)
PH = dict(
    door_mass=1.3, door_thick=0.022, door_front=-0.0254,  # front face y (door frame) relative to hinge plane
    hinge_fric=0.14, hinge_damp=0.78, hinge_arm=0.002, theta_max=1.1764, hinge_k=1.17, hinge_ref=1.53,
    hook_x=0.276, hook_z=0.11,
    btn_x=0.358, btn_z=0.027, btn_front=-0.0135, btn_hx=0.026, btn_hz=0.012, btn_k=150.0, btn_travel=0.012,
    lever_gain=3.0, lever_gap=0.002, catch_k=200.0, catch_pre=0.003,
    lim_ref='-12000 -220',  # compliant door stops (gasket): a hard press moves the door ~2 deg past closed
    timestep=0.001, rc_ref=0.01, rc_damp=1.0, reach_L=0.02, reach_R=0.0,
)

import os as _os, json as _json
PH.update(_json.loads(_os.environ.get('PHJ', '{}')))   # (experiments only)


def quat_of(R):
    q = Rot.from_matrix(R).as_quat()  # x y z w
    return np.array([q[3], q[0], q[1], q[2]])


def fmt(v):
    return ' '.join(f'{x:.6g}' for x in np.ravel(v))


def build_xml(mw_pos, mw_R, door_W, door_H, hinge_a, part_specs, ph=PH):
    W, H, a = door_W, door_H, hinge_a
    t = ph['door_thick']; yf = ph['door_front']
    hx, hz = ph['hook_x'], ph['hook_z']
    # door slab
    slab_c = [a + W / 2, yf + t / 2, H / 2]
    slab_h = [W / 2, t / 2, H / 2]
    yb = yf + t  # back face
    # thick collision box for the robot (extends into the microwave so that a hand pressing the closed
    # door far cannot pass through it)
    tc = ph.get('coll_thick', 0.08)
    slabc_c = [a + W / 2, yf + tc / 2, H / 2]; slabc_h = [W / 2, tc / 2, H / 2]
    # hook stem and barb (door frame, closed). barb: vertical back face, rounded top-front edge
    stem_c = [hx, yb + 0.014, hz + 0.004]; stem_h = [0.005, 0.014, 0.003]
    barbA_c = [hx, yb + 0.024, hz + 0.0055]; barbA_h = [0.005, 0.004, 0.0035]
    barbB_c = [hx, yb + 0.022, hz + 0.011]; barbB_h = [0.005, 0.002, 0.002]
    barbC_c = [hx, yb + 0.024, hz + 0.009]
    # catch (slides along z, rests at its lower limit): vertical back face at yb+0.018, rounded front-bottom edge
    catchA_c = [hx + 0.011, yb + 0.014, hz + 0.020]; catchA_h = [0.019, 0.004, 0.006]
    catchB_c = [hx, yb + 0.016, hz + 0.012]; catchB_h = [0.008, 0.002, 0.002]
    catchC_c = [hx, yb + 0.014, hz + 0.014]
    lever_c = [hx + 0.024, yb + 0.014, hz + 0.014 - ph['lever_gap'] - 0.002]; lever_h = [0.005, 0.004, 0.002]
    # button: slides along +y; front face at btn_front
    bf = ph['btn_front']
    btn_c = [ph['btn_x'], bf + 0.01, ph['btn_z']]; btn_h = [ph['btn_hx'], 0.01, ph['btn_hz']]
    door_vol = W * H * t
    piv = ph.get('btn_pivot', 'none')
    if piv == 'none':   # translating button
        btn_joint = (f'<joint name="button" type="slide" axis="0 1 0" range="0 {ph["btn_travel"]}" limited="true" '
                     f'stiffness="{ph["btn_k"]}" springref="-0.004" damping="2" solreflimit="0.004 1"/>')
        lever_c1 = ph['lever_gain']
    else:               # rocker button hinged at one vertical edge; the latch rod sits at the other edge
        L = 2 * ph['btn_hx']; xp = ph['btn_x'] + (ph['btn_hx'] if piv == 'right' else -ph['btn_hx'])
        ax = '0 0 -1' if piv == 'right' else '0 0 1'
        btn_joint = (f'<joint name="button" type="hinge" axis="{ax}" pos="{xp} {bf} {ph["btn_z"]}" range="0 {ph["btn_travel"] / L}" limited="true" '
                     f'stiffness="{ph["btn_k"] * L * L}" springref="{-0.004 / L}" damping="{2 * L * L}" solreflimit="0.004 1"/>')
        lever_c1 = ph['lever_gain'] * L
    parts_xml = '\n'.join(
        f'<body name="rp{i}" mocap="true" pos="0 0 -5"><geom name="rg{i}" type="{typ}" size="{fmt(size)}" '
        f'contype="1" conaffinity="0" friction="0.6 0.005 0.0001" solref="{ph['rc_ref']} {ph['rc_damp']}" solimp="0.9 0.95 0.002" rgba="0.1 0.1 0.1 1"/></body>'
        for i, (typ, size) in enumerate(part_specs))
    xml = f"""
<mujoco model="microwave">
  <compiler angle="radian"/>
  <option timestep="{ph['timestep']}" gravity="0 0 -9.81" integrator="implicitfast" cone="elliptic" impratio="2"/>
  <default>
    <geom solref="0.004 1" solimp="0.95 0.99 0.001"/>
  </default>
  <worldbody>
    <geom name="table" type="plane" size="2 2 0.1" contype="0" conaffinity="0" rgba="0.8 0.8 0.8 1"/>
    <body name="mw" pos="{fmt(mw_pos)}" quat="{fmt(quat_of(mw_R))}">
      <body name="door">
        <joint name="hinge" type="hinge" axis="0 0 -1" range="0 {ph['theta_max']}" limited="true"
               frictionloss="{ph['hinge_fric']}" damping="{ph['hinge_damp']}" armature="{ph['hinge_arm']}" solreflimit="{ph.get('lim_ref', '0.002 1')}" solimplimit="0.99 0.999 0.001"
               stiffness="{ph['hinge_k']}" springref="{ph['hinge_ref']}"/>
        <geom name="slab" type="box" pos="{fmt(slab_c)}" size="{fmt(slab_h)}" mass="{ph['door_mass']}"
              contype="0" conaffinity="0"/>
        <geom name="slab_c" type="box" pos="{fmt(slabc_c)}" size="{fmt(slabc_h)}" mass="0.001"
              contype="0" conaffinity="1" friction="0.6 0.005 0.0001" solref="{ph['rc_ref']} {ph['rc_damp']}" solimp="0.9 0.95 0.002"/>
        <geom name="stem" type="box" pos="{fmt(stem_c)}" size="{fmt(stem_h)}" mass="0.01" contype="0" conaffinity="0"/>
        <geom name="barbA" type="box" pos="{fmt(barbA_c)}" size="{fmt(barbA_h)}" mass="0.005" contype="4" conaffinity="0" friction="0.1 0.005 0.0001"/>
        <geom name="barbB" type="box" pos="{fmt(barbB_c)}" size="{fmt(barbB_h)}" mass="0.005" contype="4" conaffinity="0" friction="0.1 0.005 0.0001"/>
        <geom name="barbC" type="cylinder" pos="{fmt(barbC_c)}" size="0.004 0.005" euler="0 1.570796 0" mass="0.005" contype="4" conaffinity="0" friction="0.1 0.005 0.0001"/>
      </body>
      <body name="catch">
        <joint name="catch" type="slide" axis="0 0 1" range="0 0.03" limited="true" stiffness="{ph['catch_k']}"
               springref="{-ph['catch_pre']}" damping="2" solreflimit="0.004 1"/>
        <geom name="catchA" type="box" pos="{fmt(catchA_c)}" size="{fmt(catchA_h)}" mass="0.02" contype="0" conaffinity="20" friction="0.1 0.005 0.0001"/>
        <geom name="catchB" type="box" pos="{fmt(catchB_c)}" size="{fmt(catchB_h)}" mass="0.005" contype="0" conaffinity="4" friction="0.1 0.005 0.0001"/>
        <geom name="catchC" type="cylinder" pos="{fmt(catchC_c)}" size="0.004 0.008" euler="0 1.570796 0" mass="0.005" contype="0" conaffinity="4" friction="0.1 0.005 0.0001"/>
      </body>
      <body name="lever">
        <joint name="lever" type="slide" axis="0 0 1" range="-0.01 0.04" limited="true" damping="1"/>
        <geom name="lever" type="box" pos="{fmt(lever_c)}" size="{fmt(lever_h)}" mass="0.01" contype="16" conaffinity="0"/>
      </body>
      <body name="button">
        {btn_joint}
        <geom name="button" type="box" pos="{fmt(btn_c)}" size="{fmt(btn_h)}" mass="0.01" contype="0" conaffinity="1" friction="0.8 0.005 0.0001" priority="1" solref="0.004 1" solimp="0.95 0.99 0.001"/>
      </body>
    </body>
    {parts_xml}
  </worldbody>
  <equality>
    <joint joint1="lever" joint2="button" polycoef="0 {lever_c1} 0 0 0" solref="0.004 1"/>
  </equality>
</mujoco>
"""
    return xml


# collision parts of each hand: (side, name) -> index into hand_parts list
COLLIDE = tuple(__import__('os').environ.get('COLLIDE', 'palm,finger,wrist').split(','))


class Sim:
    def __init__(self, rb, mw_pos, mw_R, door_W, door_H, hinge_a, hand_frames_fn, ph=PH):
        self.rb = rb; self.ph = ph
        self.t = rb['t'] - rb['t'][0]
        self.HF = {s: hand_frames_fn(rb, s) for s in ('left', 'right')}
        # the sampled hand positions jitter from frame to frame (velocity alternates by +-50 %); the real hand
        # moves smoothly, so the positions are low-pass filtered (Savitzky-Golay, 5 samples, quadratic)
        if ph.get('smooth', 5) >= 5 and len(self.t) >= 7:
            from scipy.signal import savgol_filter
            for s in self.HF:
                self.HF[s][:, :3, 3] = savgol_filter(self.HF[s][:, :3, 3], int(ph.get('smooth', 5)), 2, axis=0, mode='interp')
        self.grip = {s: np.clip(rb['gripper_' + s] / 1000.0, 0, 1) for s in ('left', 'right')}
        # collision parts list
        self.parts = []
        for s in ('left', 'right'):
            for k, (kind, Tl, dims, col, name) in enumerate(RB.hand_parts(0.0)):
                if name in COLLIDE: self.parts.append((s, k, kind, dims))
        specs = []
        for i, (s, k, kind, dims) in enumerate(self.parts):
            if RB.hand_parts(0.0)[k][4] == 'finger':
                ext = ph['reach_L'] if s == 'left' else ph['reach_R']
                dims = (dims[0], dims[1] + ext / 2, dims[2]); self.parts[i] = (s, k, kind, dims)
            specs.append(('box', dims) if kind == 'box' else ('cylinder', dims[:2]))
        xml = build_xml(mw_pos, mw_R, door_W, door_H, hinge_a, specs, ph)
        self.m = mujoco.MjModel.from_xml_string(xml)
        self.d = mujoco.MjData(self.m)
        self.jh = self.m.joint('hinge').qposadr[0]
        # initial: door closed and latched, catch down, button out
        mujoco.mj_forward(self.m, self.d)
        self.mocap_ids = [self.m.body(f'rp{i}').mocapid[0] for i in range(len(self.parts))]
        # interpolators
        self.slerp = {}
        for s in ('left', 'right'):
            R = Rot.from_matrix(self.HF[s][:, :3, :3])
            self.slerp[s] = Slerp(self.t, R)

    def hand_pose(self, s, tt):
        tt = np.clip(tt, self.t[0], self.t[-1])
        p = np.array([np.interp(tt, self.t, self.HF[s][:, i, 3]) for i in range(3)])
        R = self.slerp[s]([tt]).as_matrix()[0]
        g = np.interp(tt, self.t, self.grip[s])
        return p, R, g

    def set_mocap(self, tt):
        cache = {}
        for s in ('left', 'right'):
            p, R, g = self.hand_pose(s, tt)
            cache[s] = (p, R, RB.hand_parts(g))
        for i, (s, k, kind, dims) in enumerate(self.parts):
            p, R, parts = cache[s]
            Tl = parts[k][1]
            mid = self.mocap_ids[i]
            self.d.mocap_pos[mid] = p + R @ Tl[:3, 3]
            self.d.mocap_quat[mid] = quat_of(R @ Tl[:3, :3])

    def settle(self, T=0.3):
        self.set_mocap(0.0)
        n = int(T / self.m.opt.timestep)
        for _ in range(n): mujoco.mj_step(self.m, self.d)

    def precompute(self):
        """mocap poses of all robot collision parts at every physics step (vectorised)"""
        dt = self.m.opt.timestep
        nstep = int(round(self.t[-1] / dt)) + 1
        ts = np.arange(nstep) * dt
        self.ts = ts
        npart = len(self.parts)
        self.MP = np.zeros((nstep, npart, 3)); self.MQ = np.zeros((nstep, npart, 4))
        for s in ('left', 'right'):
            p = np.stack([np.interp(ts, self.t, self.HF[s][:, i, 3]) for i in range(3)], 1)
            R = self.slerp[s](np.clip(ts, self.t[0], self.t[-1])).as_matrix()
            g = np.interp(ts, self.t, self.grip[s])
            # parts depend on gripper opening only through finger offsets: evaluate on a grid
            gl = np.linspace(0, 1, 21)
            tab = [RB.hand_parts(x) for x in gl]
            for i, (side, k, kind, dims) in enumerate(self.parts):
                if side != s: continue
                Tg = np.array([tab[j][k][1] for j in range(len(gl))])
                off = np.stack([np.interp(g, gl, Tg[:, r, 3]) for r in range(3)], 1)
                if tab[0][k][4] == 'finger':
                    ext = self.ph['reach_L'] if s == 'left' else self.ph['reach_R']
                    off = off + np.array([0, ext / 2, 0])
                self.MP[:, i] = p + np.einsum('nij,nj->ni', R, off)
                Rl = Tg[0, :3, :3]
                q = Rot.from_matrix(R @ Rl).as_quat()
                self.MQ[:, i] = q[:, [3, 0, 1, 2]]

    def run(self, callback=None):
        """simulate the whole recording; returns door angle (rad) at each frame time"""
        self.precompute()
        mp, mq = self.d.mocap_pos, self.d.mocap_quat
        ids = np.array(self.mocap_ids)
        mp[ids] = self.MP[0]; mq[ids] = self.MQ[0]
        for _ in range(int(0.3 / self.m.opt.timestep)): mujoco.mj_step(self.m, self.d)
        nf = len(self.t)
        theta = np.zeros(nf)
        theta[0] = self.d.qpos[self.jh]
        fidx = np.searchsorted(self.ts, self.t - 1e-9)
        k = 1
        for n in range(1, len(self.ts)):
            mp[ids] = self.MP[n]; mq[ids] = self.MQ[n]
            mujoco.mj_step(self.m, self.d)
            while k < nf and n >= fidx[k]:
                theta[k] = self.d.qpos[self.jh]
                if callback: callback(k, self)
                k += 1
        return theta
