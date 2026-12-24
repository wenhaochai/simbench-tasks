"""MuJoCo model of table, hexagonal block and gripper. The gripper base follows the recorded pose,
its two fingers follow the recorded opening through force-limited servos. The block is a free body:
only contact, friction and gravity move it. The fingers give way a little along the tool axis (a stiff
spring), as the real arm and jaws do, so that a finger coming down on the block does not crush it."""
import numpy as np
import mujoco
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation as Rot, Slerp
import scene as S

PARAMS = dict(
    mu_table=0.3, mu_finger=1.5, jaw_gain=1.08, jaw_offset=0.0038, kp=1500.0, fmax=8.0, yield_k=2000.0, yield_f=8.0,
    finger_hw=S.FINGER_HALF_WIDTH, finger_tip=S.FINGER_TIP, timestep=0.001,
)


class Trajectory:
    """Recorded robot motion, interpolated. Positions in metres, rotation = tool frame -> world."""

    def __init__(self, t, state):
        t = np.asarray(t, float)
        s = np.asarray(state, float)
        keep = np.r_[True, np.diff(t) > 1e-9]
        t, s = t[keep], s[keep]
        self.t0, self.t1 = t[0], t[-1]
        if len(t) == 1:
            t = np.r_[t, t + 1.0]
            s = np.r_[s, s]
        self._p = PchipInterpolator(t, s[:, :3] * S.POS_UNIT, axis=0)
        rots = Rot.from_euler('xyz', s[:, 3:6] * S.ANG_UNIT, degrees=True)
        self._r = Slerp(t, rots)
        self._o = PchipInterpolator(t, np.clip(s[:, 6] * S.OPEN_UNIT, 0.0, 0.085))
        self._tt = t

    def _clip(self, tau):
        return np.clip(tau, self._tt[0], self._tt[-1])

    def pos(self, tau):
        return self._p(self._clip(tau))

    def rot(self, tau):
        return self._r(self._clip(tau))

    def opening(self, tau):
        return self._o(self._clip(tau))


def _quat(R):
    q = R.as_quat()
    return np.r_[q[3], q[:3]]


def _box(name, x, y, z, extra=''):
    """box geom from three (lo, hi) ranges in the parent frame"""
    c = [(x[0] + x[1]) / 2, (y[0] + y[1]) / 2, (z[0] + z[1]) / 2]
    h = [(x[1] - x[0]) / 2, (y[1] - y[0]) / 2, (z[1] - z[0]) / 2]
    return f'<geom name="{name}" type="box" pos="{c[0]} {c[1]} {c[2]}" size="{h[0]} {h[1]} {h[2]}" {extra}/>'


def build_xml(block_xy, block_yaw, P):
    w, h, m = S.BLOCK_W, S.BLOCK_H, S.BLOCK_MASS
    r2 = w * w / 3.0 * 5.0 / 12.0                     # second moment of a regular hexagon about an in-plane axis
    Ix = m * (r2 + h * h / 12.0)
    Iz = m * 2 * r2
    hw, tip = P['finger_hw'], P['finger_tip']
    T = S.FINGER_THICK
    # tool frame: x = away from camera, y = closing axis, z = down (nominal pose)
    block_geoms = ''.join(
        f'<geom name="hex{k}" type="box" size="{w/2} {w/(2*np.sqrt(3))} {h/2}" euler="0 0 {60*k+30}" '
        f'friction="0.3 0.004 0.0001" condim="4" contype="1" conaffinity="1" mass="0"/>' for k in range(3))
    finger = f'friction="{P["mu_finger"]} 0.01 0.0001" condim="4" contype="2" conaffinity="1"'
    hull = 'friction="0.4 0.004 0.0001" condim="3" contype="2" conaffinity="1"'
    qz = np.r_[np.cos(block_yaw / 2), 0, 0, np.sin(block_yaw / 2)]
    return f'''
<mujoco>
  <compiler angle="degree"/>
  <option timestep="{P['timestep']}" cone="elliptic" impratio="10" noslip_iterations="4" integrator="implicitfast">
    <flag multiccd="enable"/>
  </option>
  <default><geom solref="0.004 1" solimp="0.95 0.99 0.0005"/></default>
  <worldbody>
    <geom name="table" type="plane" size="2 2 0.1" friction="{P['mu_table']} 0.004 0.0001" condim="4" contype="4" conaffinity="1"/>
    <body name="gripper" gravcomp="1">
      <freejoint name="base"/>
      <inertial pos="0 0 -0.1" mass="200" diaginertia="2 2 2"/>
      {_box('mount', (-0.011, 0.030), (-0.053, 0.056), (-0.082, -0.054), hull)}
      {_box('housing', (-0.014, 0.045), (-0.049, 0.052), (-0.181, -0.0705), hull)}
      <geom name="flange" type="cylinder" pos="0.008 0.002 -0.214" size="0.036 0.033" {hull}/>
      <geom name="wrist" type="cylinder" pos="0.008 0.002 -0.27" size="0.0435 0.024" {hull}/>
      <body name="fingerR" gravcomp="1">
        <joint name="yieldR" type="slide" axis="0 0 -1" stiffness="{P['yield_k']}" frictionloss="{P['yield_f']}" damping="40" armature="0.005" limited="true" range="0 0.03"/>
        <joint name="qR" type="slide" axis="0 1 0" damping="12" armature="0.005" limited="true" range="-0.001 0.045"/>
        {_box('padR', (-hw, hw), (0, T), (-S.FINGER_TOP, -tip), finger + ' mass="0.03"')}
      </body>
      <body name="fingerL" gravcomp="1">
        <joint name="yieldL" type="slide" axis="0 0 -1" stiffness="{P['yield_k']}" frictionloss="{P['yield_f']}" damping="40" armature="0.005" limited="true" range="0 0.03"/>
        <joint name="qL" type="slide" axis="0 -1 0" damping="12" armature="0.005" limited="true" range="-0.001 0.045"/>
        {_box('padL', (-hw, hw), (-T, 0), (-S.FINGER_TOP, -tip), finger + ' mass="0.03"')}
      </body>
    </body>
    <body name="block" pos="{block_xy[0]} {block_xy[1]} {h/2}" quat="{qz[0]} {qz[1]} {qz[2]} {qz[3]}">
      <freejoint name="blockfree"/>
      <inertial pos="0 0 0" mass="{m}" diaginertia="{Ix} {Ix} {Iz}"/>
      {block_geoms}
    </body>
  </worldbody>
  <equality><joint joint1="qR" joint2="qL" polycoef="0 1 0 0 0" solref="0.01 1"/></equality>
  <actuator>
    <position joint="qR" kp="{P['kp']}" forcerange="-{P['fmax']} {P['fmax']}"/>
    <position joint="qL" kp="{P['kp']}" forcerange="-{P['fmax']} {P['fmax']}"/>
  </actuator>
</mujoco>'''


class Diverged(RuntimeError):
    pass


def simulate(traj, frame_times, block_xy, block_yaw, params=None):
    """One run of the scene from the first frame to the last. Returns per video frame: block position and
    rotation matrix, gripper position and rotation, finger positions. Only if the integrator itself blows
    up (a numerical failure, whatever the block does) the run is redone with a smaller time step."""
    P = dict(PARAMS)
    P.update(params or {})
    for attempt in range(3):
        try:
            return _simulate(traj, frame_times, block_xy, block_yaw, P)
        except Diverged:
            if attempt == 2:
                raise
            P['timestep'] /= 2.5


def _simulate(traj, frame_times, block_xy, block_yaw, P):
    model = mujoco.MjModel.from_xml_string(build_xml(block_xy, block_yaw, P))
    data = mujoco.MjData(model)
    dt = model.opt.timestep
    gq, gv = model.joint('base').qposadr[0], model.joint('base').dofadr[0]
    qr, ql = model.joint('qR').qposadr[0], model.joint('qL').qposadr[0]
    yr, yl = model.joint('yieldR').qposadr[0], model.joint('yieldL').qposadr[0]
    bid = model.body('block').id

    sample = np.maximum(np.asarray(frame_times, float) + S.TIME_OFFSET, traj.t0)
    steps = np.round((sample - traj.t0) / dt).astype(int)
    n = int(steps.max()) + 1
    tau = traj.t0 + dt * np.arange(n + 1)
    pos = traj.pos(tau)
    rot = traj.rot(tau)
    quat = rot.as_quat()[:, [3, 0, 1, 2]]
    lin = np.diff(pos, axis=0) / dt
    ang = (rot[:-1].inv() * rot[1:]).as_rotvec() / dt          # in the body frame, as MuJoCo wants it
    # Finger servo target (half gap between the pads): one linear calibration of the logged jaw opening,
    # the same for every frame and recording. Open jaws sit where the images show them; at small openings
    # the target lies 2.5 mm inside the measured position, so that the servo presses on whatever is in the
    # way, as the real gripper motor does.
    half = np.clip(P['jaw_gain'] * traj.opening(tau) / 2 - P['jaw_offset'], -0.001, 0.045)
    data.qpos[gq:gq + 3], data.qpos[gq + 3:gq + 7] = pos[0], quat[0]
    data.qpos[qr] = data.qpos[ql] = max(half[0], 0)
    mujoco.mj_forward(model, data)

    out = dict(block_pos=[None] * len(steps), block_R=[None] * len(steps), grip_pos=[None] * len(steps),
               grip_R=[None] * len(steps), half_gap=[None] * len(steps), finger_lift=[None] * len(steps))
    want = {}
    for i, s in enumerate(steps):
        want.setdefault(int(s), []).append(i)
    for k in range(n):
        data.qpos[gq:gq + 3], data.qpos[gq + 3:gq + 7] = pos[k], quat[k]
        data.qvel[gv:gv + 3], data.qvel[gv + 3:gv + 6] = lin[k], ang[k]
        data.ctrl[:] = half[k]
        if k in want:
            mujoco.mj_forward(model, data)
            for i in want[k]:
                out['block_pos'][i] = data.xpos[bid].copy()
                out['block_R'][i] = data.xmat[bid].reshape(3, 3).copy()
                out['grip_pos'][i] = pos[k].copy()
                out['grip_R'][i] = rot[k].as_matrix()
                out['half_gap'][i] = 0.5 * (data.qpos[qr] + data.qpos[ql])
                out['finger_lift'][i] = (data.qpos[yr], data.qpos[yl])     # how far each finger has given way
        mujoco.mj_step(model, data)
        bad = (mujoco.mjtWarning.mjWARN_BADQPOS, mujoco.mjtWarning.mjWARN_BADQVEL, mujoco.mjtWarning.mjWARN_BADQACC)
        if any(data.warning[w].number for w in bad) or not np.all(np.isfinite(data.qpos)):
            raise Diverged('simulation diverged')
    return {k: np.array(v) for k, v in out.items()}
