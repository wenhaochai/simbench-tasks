"""Forward simulation of the button, the latch hook and the door.

Only the robot is prescribed (kinematic spheres, from robot.npz).  The three
moving parts are integrated from forces:

  button   slide, return spring, damper; pushed by contact with the hand
  hook     slide, return spring, damper; lifted by the button's lever (contact),
           and pushed by the door's striker (contact with a 2-D tooth profile)
  door     hinge (vertical axis); pop-out spring acting near the closed position,
           Coulomb friction, viscous damping, contact with the hand and with the
           hook, body stop

Nothing looks at the gripper opening to decide anything; the opening only moves
the finger geometry.
"""
import numpy as np

from scene import C, door_axes, TILT
from robot import Arm

DT = 0.001

# door (spring constant, spring travel, friction torque, damping fitted to the dev videos)
K_SPRING, TH_SPRING, T_FRICTION, D_DOOR = [float(v) for v in C['dyn'][:4]]
INERTIA = 0.061                   # kg m^2  (about 1.5 kg, 0.35 m wide)
TH_MIN, TH_MAX = -0.008, 2.0      # closed stop (gasket overtravel) and hinge end stop
K_STOP, C_STOP = 8000.0, 20.0     # the case is hard: the door hardly gives beyond TH_MIN
# hand contact
K_HAND, C_HAND, MU, C_TAN = 2500.0, 25.0, 0.25, 25.0
# latch: striker radius on the door and the hook's tooth profile (arc position s, height y)
R_STRIKER = 0.30
PLAY = 0.0025                     # the hook's catch face sits this far out along the arc ...
TH_LATCHED = PLAY / R_STRIKER     # ... so this is the latched angle: the pose seen in the first frame
TOOTH = np.array([(PLAY, -0.005), (PLAY + 0.002, -0.005), (PLAY + 0.011, 0.004), (PLAY, 0.004)])
K_LATCH = 15000.0
M_HOOK, K_HOOK, F_HOOK, C_HOOK = 0.03, 40.0, 0.3, 1.6
# button (region on the control panel, microwave coordinates) and its lever
BUTTON_U, BUTTON_Z = (0.337, 0.413), (-0.230, -0.145)
M_BUTTON, K_BUTTON, F_BUTTON, C_BUTTON = 0.02, 150.0, 0.2, 3.0
K_PUSH, K_LEVER, LEVER_GAP = 1200.0, 4000.0, 0.002
# outward coordinate of the button face.  The best fit to the dev release times is -0.0018; 1 mm is added as
# margin, because a press that falls just short leaves the door shut for the whole video
BUTTON_FACE = -0.0008


def _tooth_edges():
    p = TOOTH
    q = np.roll(p, -1, axis=0)
    d = q - p
    n = np.c_[d[:, 1], -d[:, 0]] / np.linalg.norm(d, axis=1, keepdims=True)
    return [(float(a[0]), float(a[1]), float(b[0]), float(b[1])) for a, b in zip(p, n)]


EDGES = _tooth_edges()


def hand_spheres(robot, times):
    """world positions (T,K,3) and radii (K,) of the collision spheres of both hands"""
    t = np.asarray(robot['t'], float)
    idx = np.interp(times, t - t[0], np.arange(len(t)))
    pts, rad = [], []
    levels = np.linspace(0, 1, 41)
    for side in 'LR':
        arm = Arm(robot, side)
        R, p = arm.poses(idx)
        table = np.stack([arm.spheres(o)[0] for o in levels])
        opening = np.clip(np.interp(idx, np.arange(arm.n), arm.grip) / 1000.0, 0, 1)
        local = table[np.round(opening * 40).astype(int)]
        pts.append(np.einsum('tij,tkj->tki', R, local) + p[:, None, :])
        rad.append(arm.spheres(0)[1])
    return np.concatenate(pts, 1), np.concatenate(rad)


def simulate(robot, microwave, log=False):
    """returns the door angle (rad) at every frame of robot['t'], measured from the latched
    position; with log=True also a dict with button travel and hook height per frame"""
    t = np.asarray(robot['t'], float)
    t = t - t[0]
    n_steps = int(np.ceil(t[-1] / DT)) + 1
    times = np.arange(n_steps) * DT
    P, rad = hand_spheres(robot, times)

    # sphere coordinates in the closed-door frame of this microwave
    U, N, K = microwave.axes(0.0)
    hinge = microwave.pose[:3]
    q = P - hinge
    q0 = np.stack([q @ U, q @ N, q @ K], -1)                      # (T,K,3)
    v0 = np.gradient(q0, DT, axis=0)

    W, Hd, T, a, b = microwave.W, microwave.Hd, microwave.T, microwave.a, microwave.b
    ulo, uhi, nlo, nhi, zlo, zhi = -a, W - a - 0.022, b - T, b, -Hd, 0.0   # rounded free edge
    reach = np.hypot(q0[..., 0], q0[..., 1]) - rad[None, :]
    near_door = (reach < uhi + 0.02) & (q0[..., 2] > zlo - rad) & (q0[..., 2] < zhi + rad)

    # button: how far each sphere reaches past the undeflected button face
    Ub, Nb, Kb = door_axes(microwave.button_pose, TILT, 0.0)
    qb = P - microwave.button_pose[:3]
    ub, nb, zb = qb @ Ub, qb @ Nb, qb @ Kb
    face = b + BUTTON_FACE
    on_button = ((ub > BUTTON_U[0]) & (ub < BUTTON_U[1]) & (zb > BUTTON_Z[0]) & (zb < BUTTON_Z[1])
                 & (nb - rad > face - 0.05))
    press = np.where(on_button, face - (nb - rad[None, :]), 0.0).max(1)

    th, om = TH_LATCHED, 0.0
    but, vbut = 0.0, 0.0
    hook, vhook = 0.0, 0.0
    frame_steps = np.clip(np.round(t / DT).astype(int), 0, n_steps - 1)
    out = np.zeros((len(t), 3))
    k_out = 0
    for i in range(n_steps):
        while k_out < len(t) and frame_steps[k_out] == i:
            out[k_out] = th, but, hook
            k_out += 1
        torque = K_SPRING * max(TH_LATCHED + TH_SPRING - th, 0.0) - D_DOOR * om
        if th < TH_MIN:
            torque += K_STOP * (TH_MIN - th) - C_STOP * om
        if th > TH_MAX:
            torque += 150.0 * (TH_MAX - th) - 1.5 * om

        # ---- hand against door
        sel = near_door[i]
        if sel.any():
            c, s = np.cos(th), np.sin(th)
            u0, n0, z = q0[i, sel].T
            r = rad[sel]
            u = c * u0 + s * n0
            n = -s * u0 + c * n0
            cu, cn, cz = np.clip(u, ulo, uhi), np.clip(n, nlo, nhi), np.clip(z, zlo, zhi)
            du, dn, dz = u - cu, n - cn, z - cz
            d = np.sqrt(du * du + dn * dn + dz * dz)
            hit = np.nonzero(d < r)[0]
            if len(hit):
                vu0, vn0, vz = v0[i, sel].T
                for j in hit:
                    if d[j] > 1e-9:
                        nu, nn, nz = du[j] / d[j], dn[j] / d[j], dz[j] / d[j]
                        depth = r[j] - d[j]
                    else:  # centre inside the slab: leave through the nearest face
                        faces = ((nhi - n[j], (0, 1, 0)), (n[j] - nlo, (0, -1, 0)),
                                 (uhi - u[j], (1, 0, 0)), (zhi - z[j], (0, 0, 1)), (z[j] - zlo, (0, 0, -1)))
                        if n[j] > nhi - 0.75 * T:
                            faces = faces[:1]
                        dist, (nu, nn, nz) = min(faces)
                        depth = r[j] + dist
                    pu, pn = cu[j], cn[j]
                    # velocity of the sphere relative to the door surface
                    ru = c * vu0[j] + s * vn0[j] + pn * om
                    rn = -s * vu0[j] + c * vn0[j] - pu * om
                    rz = vz[j]
                    vn_ = ru * nu + rn * nn + rz * nz
                    fn = max(K_HAND * depth - C_HAND * vn_, 0.0)
                    tu, tn, tz = ru - vn_ * nu, rn - vn_ * nn, rz - vn_ * nz
                    vt = np.sqrt(tu * tu + tn * tn + tz * tz)
                    ft = min(MU * fn, C_TAN * vt) / vt if vt > 1e-9 else 0.0
                    fu = -fn * nu + ft * tu          # force on the door
                    fnn = -fn * nn + ft * tn
                    torque += pu * fnn - pn * fu

        # ---- striker against hook tooth
        sx = R_STRIKER * th
        f_hook = -K_HOOK * hook - F_HOOK - C_HOOK * vhook
        if -0.002 < sx < PLAY + 0.012:
            sy = -hook
            best, bn = -1e9, None
            for px, py, nx, ny in EDGES:
                dist = (sx - px) * nx + (sy - py) * ny
                if dist > best:
                    best, bn = dist, (nx, ny)
            if best < 0:
                force = -best * K_LATCH
                torque += force * bn[0] * R_STRIKER
                f_hook -= force * bn[1]
        if hook < 0:
            f_hook += -K_LEVER * hook - 3.0 * vhook

        # ---- button and lever
        lever = K_LEVER * max(but - LEVER_GAP - hook, 0.0)
        f_hook += lever
        push = K_PUSH * max(press[i] - but, 0.0)
        f_but = push - K_BUTTON * but - F_BUTTON - C_BUTTON * vbut - lever

        vbut += DT * f_but / M_BUTTON
        but += DT * vbut
        if but < 0:
            but, vbut = 0.0, 0.0
        elif but > 0.015:
            but, vbut = 0.015, 0.0
        vhook += DT * f_hook / M_HOOK
        hook += DT * vhook

        # ---- door (Coulomb friction can hold it still)
        om += DT * torque / INERTIA
        dw = DT * T_FRICTION / INERTIA
        om = om - dw if om > dw else om + dw if om < -dw else 0.0
        th += DT * om

    while k_out < len(t):
        out[k_out] = th, but, hook
        k_out += 1
    if log:
        return out[:, 0] - TH_LATCHED, {'button': out[:, 1], 'hook': out[:, 2]}
    return out[:, 0] - TH_LATCHED
