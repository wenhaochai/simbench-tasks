"""Calibrated SO-100 robot, camera, and tabletop scene model for MuJoCo."""
from __future__ import annotations

import numpy as np
import mujoco
from scipy.spatial.transform import Rotation

# Exact canonical SO-100 URDF link offsets (verified to 0.0018 mm RMSE vs robot.npz hand)
O1 = float(np.arctan2(0.028, 0.11257))
O2 = float(-(O1 + np.arctan2(0.0052, 0.1349)))
O3 = float(-(O1 + O2))

# Default calibrated parameters (camera + geometry + physics)
DEFAULT_PARAMS = {
    # Camera intrinsics & extrinsics (fitted to SO-100 silhouettes across dev/1,2,3)
    "cam_pos": [-0.45887489, -0.36060654, 0.12758432],
    "cam_R": [
        [-0.06039274, -0.99694669, -0.04949763],
        [-0.06356887,  0.05332887, -0.99655157],
        [ 0.99614844, -0.05703797, -0.06659545],
    ],
    "cam_fovy": 46.4186,
    # Constant encoder-to-camera latency in frames (negative = video lags robot.npz)
    "lag_frames": -1.0,
    # Scene geometry (m)
    "z_table": -0.006,
    "s_red": 0.030,
    "s_blk": 0.020,
    # Physical / contact parameters
    "mass_red": 0.030,
    "mass_blk": 0.018,
    "mu_table": 0.125,
    "mu_table_spin": 0.005,
    "mu_table_roll": 0.001,
    "mu_jaw": 1.6,
    "mu_jaw_spin": 0.02,
    "mu_cube_cube": 0.35,
    "solref_table_t": 0.008,
    "solref_table_d": 0.14,
    "solref_jaw_t": 0.004,
    "solref_jaw_d": 1.0,
    # Parametric gripper jaw geometry (in gripper local frame: -Y = toward tip, +Z = toward moving jaw)
    "jaw_tip_len": 0.117,          # distance from wrist_roll flange to jaw tips (m)
    "jaw_top_len": 0.052,          # top of flat inner pad from wrist_roll flange (m)
    "jaw_center_z": 0.002,         # midline between pads at g = jaw_hold_deg (m)
    "jaw_gap_hold": 0.0295,        # unloaded gap between inner pad faces at g = jaw_hold_deg (m)
    "jaw_hold_deg": 16.1,          # recorded gripper angle when clamping the red cube (deg)
    "jaw_pad_half_t": 0.0025,      # pad half-thickness (m)
    "jaw_pad_half_w": 0.015,       # pad half-width along X (m)
    "jaw_mv_piv_y": -0.021,        # moving jaw pivot Y in gripper frame (m)
    "jaw_mv_piv_z": 0.025,         # moving jaw pivot Z in gripper frame (m)
    "jaw_scale": 1.5,              # deg of jaw angle per deg of recorded gripper value
    "jaw_bias_deg": 0.0,           # optional zero offset on jaw target (deg)
    "jaw_kp": 16.0,
    "jaw_kv": 0.08,
    "arm_kp": 800.0,
    "arm_kv": 16.0,
    "timestep": 0.001,
    "impratio": 5.0,
    "noslip_iters": 4,
    # Novel viewpoint for --render
    "novel_pos": [-0.45, -0.68, 0.45],
    "novel_target": [-0.04, -0.34, 0.05],
    "novel_fovy": 42.0,
}


def cam_intrinsics(params: dict = DEFAULT_PARAMS) -> tuple[float, float, float]:
    fovy = float(params["cam_fovy"])
    f_px = 240.0 / float(np.tan(np.radians(fovy / 2.0)))
    return f_px, 320.0, 240.0


def cam_quat_wxyz(R: np.ndarray) -> np.ndarray:
    """Convert OpenCV-style R (rows = right, down, fwd) to MuJoCo camera quat (w, x, y, z)."""
    R = np.asarray(R, dtype=float)
    cam_mat = np.column_stack([R[0], -R[1], -R[2]])
    q_xyzw = Rotation.from_matrix(cam_mat).as_quat()
    return np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]], dtype=float)


def novel_quat_wxyz(pos, target) -> np.ndarray:
    pos = np.asarray(pos, float)
    target = np.asarray(target, float)
    fwd = target - pos
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, np.array([0.0, 0.0, 1.0]))
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    R = np.vstack([right, down, fwd])
    return cam_quat_wxyz(R)


def jaw_target_rad(gripper_deg: float, params: dict = DEFAULT_PARAMS) -> float:
    return float(np.radians(max(0.0, float(gripper_deg) * float(params["jaw_scale"]) + float(params["jaw_bias_deg"]))))


def _fmt(arr) -> str:
    return " ".join(f"{float(v):.6f}" for v in arr)


def build_xml(
    red_pose: tuple[float, float, float],
    blk_pose: tuple[float, float, float] | None,
    params: dict = DEFAULT_PARAMS,
    render_mode: bool = False,
) -> str:
    """Build MuJoCo XML for the SO-100 + table + red cube + optional black cube."""
    p = params
    s_red = float(p["s_red"])
    h_red = s_red / 2.0
    s_blk = float(p["s_blk"])
    h_blk = s_blk / 2.0
    z_table = float(p["z_table"])

    cam_pos = np.asarray(p["cam_pos"], float)
    cam_R = np.asarray(p["cam_R"], float)
    cam_q = cam_quat_wxyz(cam_R)
    fovy = float(p["cam_fovy"])

    nov_pos = np.asarray(p["novel_pos"], float)
    nov_q = novel_quat_wxyz(nov_pos, p["novel_target"])
    nov_fovy = float(p["novel_fovy"])

    rx, ry, ryaw = red_pose
    rq = Rotation.from_euler("z", ryaw).as_quat()[[3, 0, 1, 2]]

    f_table_g = f"{p['mu_table']:.5f} {p['mu_table_spin']:.6f} {p['mu_table_roll']:.6f}"
    f_table_p = f"{p['mu_table']:.5f} {p['mu_table']:.5f} {p['mu_table_spin']:.6f} {p['mu_table_roll']:.6f} {p['mu_table_roll']:.6f}"
    f_jaw_g = f"{p['mu_jaw']:.5f} {p['mu_jaw_spin']:.6f} 0.0005"
    f_jaw_p = f"{p['mu_jaw']:.5f} {p['mu_jaw']:.5f} {p['mu_jaw_spin']:.6f} 0.0005 0.0005"
    f_cc_p = f"{p['mu_cube_cube']:.5f} {p['mu_cube_cube']:.5f} 0.005 0.001 0.001"
    f_table = f_table_g
    f_jaw = f_jaw_g
    sr_table = f"{p['solref_table_t']:.5f} {p['solref_table_d']:.4f}"
    sr_jaw = f"{p['solref_jaw_t']:.5f} {p['solref_jaw_d']:.4f}"

    # Parametric flat pads (exact parallel faces at jg = jaw_hold_deg * jaw_scale)
    tip_len = float(p["jaw_tip_len"])
    top_len = float(p["jaw_top_len"])
    jcz = float(p["jaw_center_z"])
    gap = float(p["jaw_gap_hold"])
    pad_t = float(p["jaw_pad_half_t"])
    pad_w = float(p["jaw_pad_half_w"])
    piv_y = float(p["jaw_mv_piv_y"])
    piv_z = float(p["jaw_mv_piv_z"])
    mv_tilt = float(np.radians(float(p["jaw_hold_deg"]) * float(p["jaw_scale"]) + float(p["jaw_bias_deg"])))

    # Fixed pad inner face at z = jcz - gap/2
    fx_inner_z = jcz - 0.5 * gap
    fx_center_z = fx_inner_z - pad_t
    fx_half_len = 0.5 * (tip_len - top_len)
    fx_center_y = -0.5 * (tip_len + top_len)

    # Moving pad inner face in rotated frame (so at jg = mv_tilt, rot_x(-mv_tilt)*rot_x(+mv_tilt) = I)
    mv_inner_z_local = (jcz + 0.5 * gap) - piv_z
    mv_center_z_local = mv_inner_z_local + pad_t
    # Y bounds in moving frame (matching fixed pad y bounds at jg = mv_tilt)
    mv_top_y = -(top_len + piv_y)
    mv_bot_y = -(tip_len + piv_y)
    mv_half_len = 0.5 * (mv_top_y - mv_bot_y)
    mv_center_y = 0.5 * (mv_top_y + mv_bot_y)

    blk_xml = ""
    if blk_pose is not None:
        bx, by, byaw = blk_pose
        bq = Rotation.from_euler("z", byaw).as_quat()[[3, 0, 1, 2]]
        blk_xml = f'''
    <body name="black_cube" pos="{bx:.6f} {by:.6f} {z_table + h_blk:.6f}" quat="{_fmt(bq)}">
      <freejoint name="black_free"/>
      <geom name="black_cube_g" type="box" size="{h_blk:.6f} {h_blk:.6f} {h_blk:.6f}" mass="{p['mass_blk']:.5f}"
            contype="1" conaffinity="7" condim="4" friction="{f_table}" solref="{sr_table}"
            rgba="0.08 0.07 0.06 1"/>
    </body>'''

    vis_extra = ""
    if render_mode:
        vis_extra = f'''
    <geom name="back_wall" type="box" pos="0.72 -0.30 0.45" size="0.02 2.0 0.85" contype="0" conaffinity="0" rgba="0.60 0.63 0.66 1"/>
    <geom name="floor_far" type="box" pos="0.0 -0.30 {z_table - 0.015:.6f}" size="2.0 2.0 0.012" contype="0" conaffinity="0" rgba="0.54 0.50 0.45 1"/>
    <light name="key" pos="-0.40 -0.25 1.15" dir="0.25 0.05 -0.95" diffuse="0.48 0.48 0.46" ambient="0.46 0.46 0.48" specular="0.12 0.12 0.12" castshadow="true"/>
    <light name="fill" pos="-0.75 -0.55 0.55" dir="0.80 0.35 -0.25" diffuse="0.26 0.27 0.29" castshadow="false"/>'''
    else:
        vis_extra = '<light pos="0 0 1" castshadow="false"/>'

    arm_kp = float(p["arm_kp"])
    arm_kv = float(p["arm_kv"])
    jaw_kp = float(p["jaw_kp"])
    jaw_kv = float(p["jaw_kv"])
    noslip = int(p["noslip_iters"])

    pairs = [
        f'<pair geom1="table" geom2="red_cube_g" condim="6" friction="{f_table_p}" solref="{sr_table}"/>',
        f'<pair geom1="fx_pad" geom2="red_cube_g" condim="4" friction="{f_jaw_p}" solref="{sr_jaw}"/>',
        f'<pair geom1="mv_pad" geom2="red_cube_g" condim="4" friction="{f_jaw_p}" solref="{sr_jaw}"/>',
    ]
    if blk_pose is not None:
        pairs += [
            f'<pair geom1="table" geom2="black_cube_g" condim="6" friction="{f_table_p}" solref="{sr_table}"/>',
            f'<pair geom1="red_cube_g" geom2="black_cube_g" condim="4" friction="{f_cc_p}" solref="{sr_table}"/>',
            f'<pair geom1="fx_pad" geom2="black_cube_g" condim="4" friction="{f_jaw_p}" solref="{sr_jaw}"/>',
            f'<pair geom1="mv_pad" geom2="black_cube_g" condim="4" friction="{f_jaw_p}" solref="{sr_jaw}"/>',
        ]
    pairs_xml = "\n    ".join(pairs)

    return f'''<mujoco model="so100_sim">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="{p['timestep']:.6f}" gravity="0 0 -9.81" integrator="implicitfast"
          cone="elliptic" impratio="{p['impratio']:.2f}" noslip_iterations="{noslip}" iterations="60"/>
  <visual>
    <global offwidth="640" offheight="480"/>
    <quality shadowsize="1024"/>
    <rgba haze="0.57 0.60 0.63 1"/>
  </visual>
  <worldbody>
    <camera name="cam" pos="{_fmt(cam_pos)}" quat="{_fmt(cam_q)}" fovy="{fovy:.4f}"/>
    <camera name="novel" pos="{_fmt(nov_pos)}" quat="{_fmt(nov_q)}" fovy="{nov_fovy:.4f}"/>
    {vis_extra}
    <geom name="table" type="plane" pos="0 0 {z_table:.6f}" size="2.0 2.0 0.05"
          contype="4" conaffinity="1" condim="4" friction="{f_table}" solref="{sr_table}"
          rgba="0.56 0.52 0.47 1"/>

    <body name="base" pos="0 0 0">
      <geom name="base_g" type="cylinder" pos="0 -0.02 0.0165" size="0.045 0.0165" contype="0" conaffinity="0" mass="0" rgba="0.58 0.08 0.08 1"/>
      <body name="pan" pos="0 -0.0452 0.0165">
        <joint name="j0" type="hinge" axis="0 0 -1" damping="0.05" armature="0.01"/>
        <geom type="box" pos="0 -0.015 0.055" size="0.022 0.024 0.05" contype="0" conaffinity="0" mass="0.15" rgba="0.08 0.20 0.48 1"/>
        <body name="sh_frame" pos="0 -0.0306 0.1025" euler="{O1:.8f} 0 0">
          <body name="upper_arm">
            <joint name="j1" type="hinge" axis="-1 0 0" damping="0.05" armature="0.01"/>
            <geom type="box" pos="0 -0.058 0" size="0.016 0.058 0.017" contype="0" conaffinity="0" mass="0.12" rgba="0.58 0.08 0.08 1"/>
            <geom type="cylinder" pos="0 0 0" size="0.018 0.018" euler="0 1.5708 0" contype="0" conaffinity="0" mass="0" rgba="0.58 0.08 0.08 1"/>
            <body name="el_frame" pos="0 -0.1160 0" euler="{O2:.8f} 0 0">
              <body name="lower_arm">
                <joint name="j2" type="hinge" axis="1 0 0" damping="0.05" armature="0.01"/>
                <geom type="cylinder" pos="0 0 0" size="0.017 0.017" euler="0 1.5708 0" contype="0" conaffinity="0" mass="0" rgba="0.58 0.08 0.08 1"/>
                <geom type="box" pos="0 -0.064 0" size="0.015 0.066 0.015" contype="0" conaffinity="0" mass="0.10" rgba="0.58 0.08 0.08 1"/>
                <geom type="box" pos="0 -0.095 -0.011" size="0.016 0.012 0.008" contype="0" conaffinity="0" mass="0" rgba="0.08 0.20 0.48 1"/>
                <geom type="box" pos="0 -0.055 0.012" size="0.015 0.055 0.005" contype="0" conaffinity="0" mass="0" rgba="0.08 0.20 0.48 1"/>
                <body name="wr_frame" pos="0 -0.1350 0" euler="{O3:.8f} 0 0">
                  <body name="wrist">
                    <joint name="j3" type="hinge" axis="1 0 0" damping="0.05" armature="0.01"/>
                    <geom type="cylinder" pos="0 0 0" size="0.019 0.019" euler="0 1.5708 0" contype="0" conaffinity="0" mass="0.08" rgba="0.58 0.08 0.08 1"/>
                    <geom type="box" pos="0 -0.032 0.002" size="0.017 0.025 0.019" contype="0" conaffinity="0" mass="0" rgba="0.58 0.08 0.08 1"/>
                    <geom type="box" pos="-0.016 -0.033 0.002" size="0.003 0.018 0.012" contype="0" conaffinity="0" mass="0" rgba="0.07 0.07 0.08 1"/>
                    <geom type="box" pos="0 -0.032 -0.018" size="0.012 0.020 0.004" contype="0" conaffinity="0" mass="0" rgba="0.09 0.09 0.10 1"/>
                    <geom type="box" pos="0 -0.036 0.018" size="0.016 0.022 0.008" contype="0" conaffinity="0" mass="0" rgba="0.08 0.20 0.48 1"/>
                    <body name="gripper" pos="0 -0.0601 0">
                      <joint name="j4" type="hinge" axis="0 -1 0" damping="0.02" armature="0.005"/>
                      <!-- palm housing -->
                      <geom type="box" pos="0 -0.014 -0.002" size="0.016 0.014 0.022" contype="2" conaffinity="1" mass="0.06"
                            condim="4" friction="{f_jaw}" solref="{sr_jaw}" rgba="0.08 0.20 0.48 1"/>
                      <!-- fixed jaw collision pad -->
                      <geom name="fx_pad" type="box" pos="0 {fx_center_y:.6f} {fx_center_z:.6f}" size="{pad_w:.6f} {fx_half_len:.6f} {pad_t:.6f}"
                            contype="2" conaffinity="1" mass="0.015" condim="4" friction="{f_jaw}" solref="{sr_jaw}" rgba="0.08 0.20 0.48 1"/>
                      <!-- fixed jaw visual shells -->
                      <geom type="box" pos="0 -0.056 {fx_inner_z - 0.008:.6f}" size="0.014 0.028 0.0055" contype="0" conaffinity="0" mass="0" rgba="0.08 0.20 0.48 1"/>
                      <geom type="box" pos="0 -0.030 {fx_inner_z - 0.014:.6f}" size="0.014 0.016 0.0075" contype="0" conaffinity="0" mass="0" rgba="0.58 0.08 0.08 1"/>
                      <geom type="box" pos="0 {-tip_len + 0.008:.6f} {fx_inner_z - 0.003:.6f}" size="0.009 0.008 0.003" contype="0" conaffinity="0" mass="0" rgba="0.08 0.20 0.48 1"/>
                      <!-- moving jaw (red), positive angle opens toward +Z -->
                      <body name="moving_jaw" pos="0 {piv_y:.6f} {piv_z:.6f}">
                        <joint name="jg" type="hinge" axis="-1 0 0" damping="0.02" armature="0.002"/>
                        <geom type="cylinder" pos="0 0 0" size="0.013 0.015" euler="0 1.5708 0" contype="0" conaffinity="0" mass="0.025" rgba="0.58 0.08 0.08 1"/>
                        <body name="mv_pad_frame" pos="0 0 0" euler="{mv_tilt:.6f} 0 0">
                          <geom name="mv_pad" type="box" pos="0 {mv_center_y:.6f} {mv_center_z_local:.6f}" size="{pad_w:.6f} {mv_half_len:.6f} {pad_t:.6f}"
                                contype="2" conaffinity="1" mass="0.015" condim="4" friction="{f_jaw}" solref="{sr_jaw}" rgba="0.62 0.08 0.08 1"/>
                          <geom name="mv_jaw_vis_neck" type="box" pos="0 -0.018 {mv_inner_z_local * 0.5 + 0.004:.6f}" size="0.012 0.022 {max(0.006, abs(mv_inner_z_local) * 0.5 + 0.004):.6f}"
                                contype="0" conaffinity="0" mass="0" rgba="0.62 0.08 0.08 1"/>
                          <geom name="mv_jaw_vis_main" type="box" pos="0 {mv_center_y + 0.008:.6f} {mv_inner_z_local + 0.006:.6f}" size="0.012 {max(0.01, mv_half_len + 0.008):.6f} 0.0045"
                                contype="0" conaffinity="0" mass="0" rgba="0.62 0.08 0.08 1"/>
                          <geom name="mv_jaw_vis_tip" type="box" pos="0 {mv_bot_y + 0.008:.6f} {mv_inner_z_local + 0.003:.6f}" size="0.009 0.008 0.003"
                                contype="0" conaffinity="0" mass="0" rgba="0.62 0.08 0.08 1"/>
                        </body>
                      </body>
                      <site name="hand" pos="0 -0.1000 0" size="0.003" rgba="0 1 0 0"/>
                    </body>
                  </body>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>

    <body name="red_cube" pos="{rx:.6f} {ry:.6f} {z_table + h_red:.6f}" quat="{_fmt(rq)}">
      <freejoint name="red_free"/>
      <geom name="red_cube_g" type="box" size="{h_red:.6f} {h_red:.6f} {h_red:.6f}" mass="{p['mass_red']:.5f}"
            contype="1" conaffinity="7" condim="4" friction="{f_table}" solref="{sr_table}"
            rgba="0.62 0.04 0.03 1"/>
    </body>{blk_xml}
  </worldbody>
  <contact>
    {pairs_xml}
  </contact>
  <actuator>
    <position name="a0" joint="j0" kp="{arm_kp:.2f}" kv="{arm_kv:.2f}" forcerange="-8 8"/>
    <position name="a1" joint="j1" kp="{arm_kp:.2f}" kv="{arm_kv:.2f}" forcerange="-8 8"/>
    <position name="a2" joint="j2" kp="{arm_kp:.2f}" kv="{arm_kv:.2f}" forcerange="-8 8"/>
    <position name="a3" joint="j3" kp="{arm_kp:.2f}" kv="{arm_kv:.2f}" forcerange="-8 8"/>
    <position name="a4" joint="j4" kp="{arm_kp:.2f}" kv="{arm_kv:.2f}" forcerange="-8 8"/>
    <position name="ag" joint="jg" kp="{jaw_kp:.3f}" kv="{jaw_kv:.4f}" forcerange="-1.5 1.5"/>
  </actuator>
</mujoco>'''
