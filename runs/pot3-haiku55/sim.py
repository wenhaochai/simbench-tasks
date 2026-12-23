"""Contact-driven simulator of the pot scene.

Usage: python sim.py IN OUT [--render]

The pot is a rigid cylinder in MuJoCo on a table plane. The robot hand is three
servo-driven slide joints (x, y, z) that follow the recorded hand position, with two
finger slides along y servoed to a gap set by the recorded gripper opening. The pot
moves only through contact, friction and gravity. Nothing attaches it to the hand.

Units: 1 unit = 0.1 m (the robot frame). The image mapping (affine in x, y, z) and the
pot size were fitted offline to the dev videos (see NOTES.md).
"""
import sys, os, math
import numpy as np
import cv2
import mujoco
import imageio.v2 as imageio

# ---- fitted constants (see NOTES.md) ----
# image (u, v) <- robot (x, y, z) affine camera, fitted to the pot centroid during grasped carries
W = np.array([[30.77, 3.01],
              [9.86, -7.61],
              [-4.21, -32.47],
              [9.14, 136.45]])
POT_R = 1.5          # pot radius, units
POT_HALF_H = 0.5     # pot half height, units
POT_MASS = 0.5       # kg (sim mass)
TABLE_Z = 0.9        # table plane height (robot frame units): pot centre at rest = 1.4
FINGER_HALF_Z = 0.2
FINGER_HALF_Y = 0.25
FINGER_HALF_X = 1.2
GRAV = -98.1         # 9.81 m/s^2 in units of 0.1 m
DT = 0.002
KP = 2000.0
HAND_KP = 3000.0
HAND_F = 2000.0
FORCE = 400.0
MU = 1.0


def build_xml(x0, y0, hand0):
    # hand = three slide joints (x, y, z) driven by position servos, so it has real velocity
    # and friction acts on the pot. Fingers are slide joints along y on the hand.
    return f"""
<mujoco model="pot_scene">
  <option timestep="{DT}" gravity="0 0 {GRAV}" integrator="implicitfast" cone="elliptic"/>
  <default>
    <geom condim="4" solref="0.01 1" solimp="0.95 0.99 0.001"/>
    <joint damping="60" armature="0.01"/>
  </default>
  <worldbody>
    <geom name="table" type="plane" pos="0 0 {TABLE_Z}" size="60 60 1" friction="{MU} 0.01 0.001"/>
    <body name="bx" pos="0 0 0">
      <inertial pos="0 0 0" mass="0.1" diaginertia="0.01 0.01 0.01"/>
      <joint name="jx" type="slide" axis="1 0 0" range="-50 50"/>
      <body name="by" pos="0 0 0">
        <inertial pos="0 0 0" mass="0.1" diaginertia="0.01 0.01 0.01"/>
        <joint name="jy" type="slide" axis="0 1 0" range="-50 50"/>
        <body name="bz" pos="0 0 0">
          <joint name="jz" type="slide" axis="0 0 1" range="-50 50"/>
          <geom type="sphere" size="0.05" mass="0.2" contype="0" conaffinity="0"/>
          <body name="fl" pos="0 0 0">
            <joint name="jl" type="slide" axis="0 1 0" range="-0.1 4.5"/>
            <geom type="box" size="{FINGER_HALF_X} {FINGER_HALF_Y} {FINGER_HALF_Z}" mass="0.05" friction="{MU} 0.01 0.001"/>
          </body>
          <body name="fr" pos="0 0 0">
            <joint name="jr" type="slide" axis="0 -1 0" range="-0.1 4.5"/>
            <geom type="box" size="{FINGER_HALF_X} {FINGER_HALF_Y} {FINGER_HALF_Z}" mass="0.05" friction="{MU} 0.01 0.001"/>
          </body>
        </body>
      </body>
    </body>
    <body name="pot" pos="{x0} {y0} {TABLE_Z + POT_HALF_H}">
      <freejoint name="pot_free"/>
      <geom name="pot_geom" type="cylinder" size="{POT_R} {POT_HALF_H}" mass="{POT_MASS}"
            friction="{MU} 0.01 0.001"/>
    </body>
  </worldbody>
  <actuator>
    <position name="ax" joint="jx" kp="{HAND_KP}" forcelimited="true" forcerange="-{HAND_F} {HAND_F}"/>
    <position name="ay" joint="jy" kp="{HAND_KP}" forcelimited="true" forcerange="-{HAND_F} {HAND_F}"/>
    <position name="az" joint="jz" kp="{HAND_KP}" forcelimited="true" forcerange="-{HAND_F} {HAND_F}"/>
    <position name="al" joint="jl" kp="{KP}" ctrlrange="-0.1 4.5" forcelimited="true" forcerange="-{FORCE} {FORCE}"/>
    <position name="ar" joint="jr" kp="{KP}" ctrlrange="-0.1 4.5" forcelimited="true" forcerange="-{FORCE} {FORCE}"/>
  </actuator>
</mujoco>
"""


def gap_target(opening):
    # recorded opening 4 = open, 0 = closed on the pot. Half gap in units.
    return 1.6 + 0.4 * float(np.clip(opening, 0, 4))


POT_Z_REST = TABLE_Z + POT_HALF_H
J = W[:2].T  # d(image)/d(x, y), the same at every height (affine camera)


def table_to_image(xy, z=POT_Z_REST):
    return np.array([xy[0], xy[1], z, 1.0]) @ W


def image_to_table(uv, z=POT_Z_REST):
    b = uv - np.array([z, 1.0]) @ W[2:]
    return np.linalg.solve(J, b)


def yaw_of(quat):
    w, x, y, z = quat
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def simulate(state, t, pot0_xy):
    hand0 = state[0, :3]
    model = mujoco.MjModel.from_xml_string(build_xml(pot0_xy[0], pot0_xy[1], hand0))
    data = mujoco.MjData(model)
    adr = lambda name: model.joint(name).qposadr[0]
    ja, jb, jc = adr("jx"), adr("jy"), adr("jz")
    jl, jr = adr("jl"), adr("jr")
    pot_q = adr("pot_free")
    data.qpos[ja], data.qpos[jb], data.qpos[jc] = hand0
    data.qpos[jl] = data.qpos[jr] = gap_target(state[0, 6])
    mujoco.mj_forward(model, data)

    n = len(t)
    pots = np.zeros((n, 3))
    yaws = np.zeros(n)
    steps_per_frame = max(1, int(round(0.2 / DT)))
    for k in range(n):
        if k > 0:
            for s in range(steps_per_frame):
                tau = t[k - 1] + (t[k] - t[k - 1]) * (s + 1) / steps_per_frame
                h = [np.interp(tau, t, state[:, i]) for i in range(3)]
                g = gap_target(np.interp(tau, t, state[:, 6]))
                data.ctrl[0:3] = h
                data.ctrl[3] = data.ctrl[4] = g
                mujoco.mj_step(model, data)
        q = data.qpos[pot_q:pot_q + 7]
        pots[k] = q[:3]
        yaws[k] = yaw_of(q[3:7])
    return pots, yaws


def pot_affine(yaw_t, pt_xy, z, c0):
    # rigid motion of the template: world rotation (yaw_t), then the image of the new centre
    R = np.array([[math.cos(yaw_t), -math.sin(yaw_t)], [math.sin(yaw_t), math.cos(yaw_t)]])
    L = J @ R @ np.linalg.inv(J)
    ck = table_to_image(pt_xy, z)
    return np.hstack([L, (ck - L @ c0)[:, None]])


def warp_mask(M0, c0, yaw_t, pt_xy, z):
    Mfwd = pot_affine(yaw_t, pt_xy, z, c0)
    out = cv2.warpAffine(M0.astype(np.uint8) * 255, Mfwd, (224, 224),
                         flags=cv2.INTER_NEAREST, borderValue=0)
    return out > 127


def main():
    inp, out = sys.argv[1], sys.argv[2]
    render = "--render" in sys.argv
    os.makedirs(out, exist_ok=True)
    img = cv2.imread(os.path.join(inp, "first.png"))
    m0 = cv2.imread(os.path.join(inp, "mask_pot.png"), 0) > 127
    r = np.load(os.path.join(inp, "robot.npz"))
    t = r["t"].astype(float)
    state = r["state"].astype(float)

    ys, xs = np.nonzero(m0)
    c0 = np.array([xs.mean(), ys.mean()])
    pot0_xy = image_to_table(c0)

    pots, yaws = simulate(state, t, pot0_xy)

    masks = np.zeros((len(t), 224, 224), bool)
    for k in range(len(t)):
        masks[k] = warp_mask(m0, c0, yaws[k], pots[k, :2], pots[k, 2])
    np.savez_compressed(os.path.join(out, "masks.npz"), pot=masks)

    if render:
        fps = 5
        cam_frames = []
        # background: first frame with the pot painted out, pot pasted at simulated pose
        bg = cv2.inpaint(img, cv2.dilate(m0.astype(np.uint8), np.ones((5, 5))) * 255, 5, cv2.INPAINT_TELEA)
        for k in range(len(t)):
            frame = bg.copy()
            ms = masks[k]
            # pot appearance taken from first frame, rigidly moved (colour only, from input)
            Mfwd = pot_affine(yaws[k], pots[k, :2], pots[k, 2], c0)
            moved = cv2.warpAffine(img, Mfwd, (224, 224), flags=cv2.INTER_LINEAR)
            frame[ms] = moved[ms]
            # gripper marker at its projected position on the table plane
            hu, hv = table_to_image(state[k, :2], state[k, 2]).astype(int)
            cv2.circle(frame, (hu, hv), 4, (60, 60, 60), -1)
            cam_frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        novel = []
        H = np.array([[1.0, 0.15, -20.0], [0.05, 1.0, 10.0], [0.0009, 0.0004, 1.0]])
        for f in cam_frames:
            novel.append(cv2.warpPerspective(f, H, (224, 224), borderMode=cv2.BORDER_REPLICATE))
        imageio.mimwrite(os.path.join(out, "camera.mp4"), cam_frames, fps=fps, macro_block_size=1)
        imageio.mimwrite(os.path.join(out, "novel.mp4"), novel, fps=fps, macro_block_size=1)


if __name__ == "__main__":
    main()
