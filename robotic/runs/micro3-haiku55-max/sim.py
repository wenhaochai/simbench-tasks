"""Physics simulator of the microwave door (AlphaBot 2 scene).

Model. All motion of the door comes from forces that MuJoCo computes:
  * the door is a rigid 0.44 x 0.33 x 0.02 m panel on a vertical hinge (one MuJoCo hinge joint),
    limited to 0..THMAX rad;
  * a torsion spring (inner force of the door) pushes it open; a friction latch holds it shut;
  * the latch is released when the right hand presses a sprung plunger on the control panel
    (a slide joint with its own spring); it re-engages when the door is shut again;
  * both hands are kinematic spheres (mocap bodies) that follow the recorded hand positions,
    mapped to the door frame by a fitted rotation, offset and scale. The door moves only through
    contact and friction with them;
  * masks: the observed closed door (mask_door.png) moved by the homography of the simulated
    front face (exact for a planar face). The camera is a fixed pinhole fitted on the dev videos.
    See NOTES.md.

usage: python sim.py IN OUT [--render]
"""
import os, sys, math
import numpy as np
import cv2
import mujoco

# ---- fitted constants -------------------------------------------------------------------
W_DOOR = 0.4376      # door width (m)
H_DOOR = 0.3310      # door height (m)
T_DOOR = 0.02        # door thickness (m)
THMAX = 1.2          # open stop (rad)
# camera (door frame): f, d, beta, roll, W, H, alpha, ty, tz, cx, cy (+ unused)
CAM = np.array([465.0371488191054, 0.7649572824692731, 0.6103925453262047, 0.019526389481258555, 0.4376269685357893, 0.33101328748331815, -0.0068900707982168415, 0.008674404046883017, -0.09325770848042274, 319.88654732565, 239.97945592141235, 1.18830452388999, 1.251561904247204, 1.1672868939207222])
# robot frame -> door frame: P_door = s * Rz(alpha)^T (P_robot - D)
PLACE = dict(alpha=-0.7448721240948559, D=np.array([-0.19967531069316335, 0.7015270410477579, 0.15473899640637392]), s=1.067378170731172)
PHYS = dict(rh=0.11407557326594552, k=0.2940847654640305, c=0.027868416198430022, FL=3.0, F0=0.05, d_th=0.011879373875115775,
            B_robot=np.array([-0.24903180736301558, -0.6354431958541821, 0.14288789643960545]), press_dir=np.array([0.0, -1.0, 0.0]),
            kb=20.0, rb=0.02, relatch_q=0.03, dt=0.002, hand_off=np.zeros(3))
# ----------------------------------------------------------------------------------------


def rotz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def cam_matrices(cp):
    f, d, be, roll, W, H, al, ty, tz, cx, cy = cp[:11]
    C = d * np.array([np.cos(be) * np.cos(al), np.cos(be) * np.sin(al), np.sin(be)])
    tgt = np.array([0.0, ty, tz])
    fwd = tgt - C
    fwd /= np.linalg.norm(fwd)
    up = np.array([0.0, 0.0, 1.0])
    xr = np.cross(fwd, up)
    xr /= np.linalg.norm(xr)
    yd = np.cross(fwd, xr)
    c_, s_ = np.cos(roll), np.sin(roll)
    xr2 = c_ * xr + s_ * yd
    yd2 = -s_ * xr + c_ * yd
    R = np.stack([xr2, yd2, fwd], 0)
    K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]])
    return K, R, C


K_CAM, R_CAM, C_CAM = cam_matrices(CAM)


def make_xml(p):
    W, H, T = W_DOOR, H_DOOR, T_DOOR
    fl = max(p['FL'], 1.3 * p['k'] * (THMAX + 0.5))
    p['FL_eff'] = fl
    return f"""<mujoco model="door">
<compiler angle="radian"/>
<option timestep="{p['dt']}" gravity="0 0 -9.81" integrator="Euler" iterations="50"/>
<worldbody>
  <body name="door" pos="0 {-W/2} 0">
    <joint name="hinge" type="hinge" axis="0 0 -1" range="-0.05 {THMAX}" stiffness="{p['k']}" springref="{THMAX+0.5}" damping="{p['c']}" frictionloss="{fl}" solimpfriction="0.99999 0.99999 0.00001" limited="true"/>
    <geom name="doorg" type="box" size="{T/2} {W/2} {H/2}" pos="0 {W/2} 0" mass="1.5" friction="0.6 0.005 0.0001" contype="1" conaffinity="1"/>
  </body>
  <body name="handL" mocap="true" pos="0 0 0"><geom name="hgL" type="sphere" size="{p['rh']}" contype="1" conaffinity="3" friction="0.6 0.005 0.0001"/></body>
  <body name="handR" mocap="true" pos="0 0 0"><geom name="hgR" type="sphere" size="{p['rh']}" contype="1" conaffinity="3" friction="0.6 0.005 0.0001"/></body>
  <body name="plunger" pos="{p['Bd'][0]} {p['Bd'][1]} {p['Bd'][2]}">
    <joint name="plg" type="slide" axis="{p['ad'][0]} {p['ad'][1]} {p['ad'][2]}" range="0 0.03" stiffness="{p['kb']}" damping="1" limited="true"/>
    <geom name="plgeom" type="sphere" size="{p['rb']}" mass="0.02" contype="2" conaffinity="0"/>
  </body>
</worldbody>
</mujoco>"""


def plunger_frame():
    Rz = rotz(PLACE['alpha'])
    s = PLACE['s']
    Bd = s * (Rz.T @ (PHYS['B_robot'] - PLACE['D']))
    ad = Rz.T @ PHYS['press_dir']
    return Bd, ad / np.linalg.norm(ad)


def hands_robot(robot):
    return np.asarray(robot['hand_left'], float) + PHYS['hand_off'], np.asarray(robot['hand_right'], float) + PHYS['hand_off']


def hands_in_door_frame(robot):
    Rz = rotz(PLACE['alpha'])
    HL, HR = hands_robot(robot)
    s = PLACE['s']
    return s * (Rz.T @ (HL - PLACE['D']).T).T, s * (Rz.T @ (HR - PLACE['D']).T).T


def simulate(robot, times):
    """Door opening angle (rad) at each requested time (seconds)."""
    p = dict(PHYS)
    p['Bd'], p['ad'] = plunger_frame()
    mdl = mujoco.MjModel.from_xml_string(make_xml(p))
    dat = mujoco.MjData(mdl)
    jid = mdl.joint('hinge').id
    dof = mdl.joint('hinge').dofadr[0]
    jpl = mdl.joint('plg').qposadr[0]
    mL = mdl.body('handL').mocapid[0]
    mR = mdl.body('handR').mocapid[0]
    HL, HR = hands_in_door_frame(robot)
    tr = np.asarray(robot['t'], float)
    released = False
    opened = False
    out = np.zeros(len(times))
    dt = mdl.opt.timestep

    def interp(A, tt):  # noqa: E301
        i = np.searchsorted(tr, tt, side='right') - 1
        if i < 0:
            return A[0]
        if i >= len(tr) - 1:
            return A[-1]
        w = (tt - tr[i]) / (tr[i + 1] - tr[i])
        return A[i] * (1 - w) + A[i + 1] * w

    mdl.dof_frictionloss[dof] = p['FL_eff']
    dat.mocap_pos[mL] = interp(HL, 0.0)
    dat.mocap_pos[mR] = interp(HR, 0.0)
    dat.qpos[jid] = 0.0
    dat.qpos[jpl] = 0.0
    mujoco.mj_forward(mdl, dat)
    tau = 0.0
    for k, T_end in enumerate(times):
        while tau < T_end - 1e-9:
            dat.mocap_pos[mL] = interp(HL, tau)
            dat.mocap_pos[mR] = interp(HR, tau)
            mujoco.mj_step(mdl, dat)
            tau += dt
            q = dat.qpos[jid]
            if not released:
                # the right-hand press depresses the sprung button on the control panel
                if dat.qpos[jpl] > PHYS['d_th']:
                    released = True
                    mdl.dof_frictionloss[dof] = PHYS['F0']
            else:
                if q > 0.2:
                    opened = True
                if opened and q < PHYS['relatch_q'] and abs(dat.qvel[dof]) < 0.3:
                    mdl.dof_frictionloss[dof] = p['FL_eff']
        out[k] = dat.qpos[jid]
    return out


def door_corners(q):
    """The 8 corners of the door box in the door frame, for hinge angle q."""
    W, H, T = W_DOOR, H_DOOR, T_DOOR
    loc = np.array([[sx * T / 2, y, sz * H / 2] for sx in (-1, 1) for y in (0, W) for sz in (-1, 1)])
    hinge = np.array([0, -W / 2, 0.0])
    return hinge + (rotz(-q) @ loc.T).T


def project(P):
    Xc = (R_CAM @ (P - C_CAM).T).T
    uv = (K_CAM @ Xc.T).T
    return uv[:, :2] / uv[:, 2:3], Xc[:, 2]


def silhouette(q, shape=(480, 640)):
    P = door_corners(q)
    uv, z = project(P)
    m = np.zeros(shape, np.uint8)
    if (z < 0.05).any():
        return m > 0
    h = cv2.convexHull(np.round(uv).astype(np.int32).reshape(-1, 1, 2))
    cv2.fillPoly(m, [h], 1)
    return m > 0


def _quad_from_mask(m):
    """4 outer corners (TL, TR, BR, BL) of a filled quadrilateral-like mask."""
    ys, xs = np.nonzero(m)
    pts = np.stack([xs, ys], 1).astype(float)
    s = pts[:, 0] + pts[:, 1]
    d = pts[:, 0] - pts[:, 1]
    tl = pts[np.argmin(s)]
    br = pts[np.argmax(s)]
    tr = pts[np.argmax(d)]
    bl = pts[np.argmin(d)]
    return np.array([tl, tr, br, bl], np.float32)


def alignment(mask_first):
    """Homography from the model's closed front face to the observed closed door in the first
    frame. It removes the static error of the fitted camera on the closed door."""
    q0 = door_corners(0.0)
    uv, z = project(q0)
    # front face (x = +T/2): corners with sx = +1 (indices 4..7 in door_corners order)
    idx = [4, 5, 7, 6]  # (y0,z-),(y0,z+),(y1,z+),(y1,z-) -> reorder to TL,TR,BR,BL below
    face = np.array([uv[i] for i in idx], np.float32)
    # order model face as TL, TR, BR, BL by image position
    s = face[:, 0] + face[:, 1]; d = face[:, 0] - face[:, 1]
    model4 = np.array([face[np.argmin(s)], face[np.argmax(d)], face[np.argmax(s)], face[np.argmin(d)]], np.float32)
    obs4 = _quad_from_mask(mask_first > 0)
    H, _ = cv2.findHomography(model4, obs4, 0)
    if H is None:
        return np.eye(3)
    return H


def warp_mask(m, H):
    if np.allclose(H, np.eye(3)):
        return m
    out = cv2.warpPerspective(m.astype(np.uint8), H, (m.shape[1], m.shape[0]), flags=cv2.INTER_NEAREST)
    return out > 0


def door_mask_from_first(first, q):
    """Door silhouette at hinge angle q: the observed closed door (first frame) moved by the
    homography of the simulated front face, which is exact for a planar face."""
    if abs(q) < 1e-3:
        return first.copy()
    f0 = project(door_corners(0.0))[0][4:8]
    fq = project(door_corners(q))[0][4:8]
    Hm, _ = cv2.findHomography(f0.astype(np.float32), fq.astype(np.float32), 0)
    if Hm is None:
        return silhouette(q)
    out = cv2.warpPerspective(first.astype(np.uint8), Hm, (first.shape[1], first.shape[0]), flags=cv2.INTER_NEAREST)
    return out > 0


def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    inp, out = args[0], args[1]
    render = '--render' in sys.argv
    os.makedirs(out, exist_ok=True)
    d = np.load(os.path.join(inp, 'robot.npz'))
    robot = {'hand_left': d['hand_left'], 'hand_right': d['hand_right'], 't': d['t']}
    times = np.asarray(d['t'], float)
    qs = simulate(robot, times)
    mask_first = cv2.imread(os.path.join(inp, 'mask_door.png'), cv2.IMREAD_GRAYSCALE)
    if mask_first is not None and (mask_first > 127).any():
        masks = np.stack([door_mask_from_first(mask_first > 127, q) for q in qs], 0)
    else:
        masks = np.stack([silhouette(q) for q in qs], 0)
    np.savez_compressed(os.path.join(out, 'masks.npz'), door=masks)
    if render:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import render_out
        render_out.write(inp, out, qs, robot, times)


if __name__ == '__main__':
    main()
