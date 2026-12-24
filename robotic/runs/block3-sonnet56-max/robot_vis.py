"""Visual model of the arm and gripper as ray-castable primitives (also the occluders of the masks).
Gripper parts are given as offsets from the TCP in the nominal tool-down pose. The arm links come from a
two-link inverse kinematics towards the robot base; they are a look-alike of the real arm, not its CAD."""
import numpy as np
import raycast as rc

M = np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1]], float)    # tool frame <-> nominal (dx, dy, dz)

WHITE = (0.96, 0.97, 0.93)
BLACK = (0.055, 0.058, 0.055)
DARK = (0.10, 0.105, 0.10)
SILVER = (0.90, 0.92, 0.91)
STRIP = (0.66, 0.66, 0.64)
SCREW = (0.55, 0.56, 0.54)
HOLE = (0.30, 0.30, 0.28)

SCREW_HOLES = [(-0.0325, 0.144), (0.0345, 0.144), (-0.040, 0.127), (0.042, 0.127), (-0.040, 0.094), (0.042, 0.094)]


def gripper_prims(pos, grip_R, half_gap, finger_hw=0.020, lift=(0.0, 0.0)):
    R = grip_R @ M
    q = float(max(half_gap, 0.0))
    P = []

    def add(pr):
        P.append(pr)

    def box(lo, hi, color, **kw):
        add(rc.box(lo, hi, R, pos, color=color, **kw))

    def ball(c, r, color, **kw):
        add(rc.Prim('sph', R, pos + R @ np.array(c, float), color=color, r=r, **kw))

    # fingers: black pads with the light front edge, and their links
    for s, dz in zip((1, -1), lift):                       # (right, left) finger
        def box(lo, hi, color, **kw):
            add(rc.box((lo[0], lo[1], lo[2] + dz), (hi[0], hi[1], hi[2] + dz), R, pos, color=color, **kw))

        box((min(s * q, s * (q + 0.012)), -finger_hw, -0.008), (max(s * q, s * (q + 0.012)), finger_hw, 0.060), BLACK)
        box((min(s * q, s * (q + 0.0045)), -finger_hw - 0.0012, 0.002),
            (max(s * q, s * (q + 0.0045)), -finger_hw + 0.0005, 0.054),
            STRIP, emit=0.25)
        a = np.array([s * (q + 0.009), 0.0, 0.052])
        b = np.array([s * 0.034, 0.0, 0.066])
        add(rc.Prim('cap', R, pos, color=DARK, r=0.0085, a=a, b=b))
        a2 = np.array([s * (q + 0.012), 0.004, 0.030])
        b2 = np.array([s * 0.038, 0.004, 0.062])
        add(rc.Prim('cap', R, pos, color=DARK, r=0.0065, a=a2, b=b2))
        ball((s * 0.0445, -0.012, 0.064), 0.0036, SCREW, emit=0.35)
        ball((s * 0.030, -0.014, 0.048), 0.0032, SCREW, emit=0.3)

    def box(lo, hi, color, **kw):
        add(rc.box(lo, hi, R, pos, color=color, **kw))

    # black mount below the housing: a plate and two side cheeks, open in the middle
    add(rc.chamfer_box((-0.047, -0.011, 0.060), (0.049, 0.030, 0.082), 0.010, R, pos, color=BLACK))
    for lo, hi in ((-0.040, -0.027), (0.029, 0.042)):
        box((lo, -0.011, 0.046), (hi, 0.030, 0.062), BLACK)
    # white housing
    add(rc.chamfer_box((-0.049, -0.0142, 0.0705), (0.052, 0.045, 0.181), 0.019, R, pos, color=WHITE, emit=0.8))
    for x, z in SCREW_HOLES:
        ball((x, -0.0130, z), 0.0019, HOLE, emit=0.3)
    # silver adapter with its side knob
    add(rc.Prim('cyl', R, pos + R @ np.array([0.002, 0.008, 0.214]), color=SILVER, r=0.0362, h=0.033, spec=0.55))
    add(rc.Prim('cyl', R, pos + R @ np.array([0.002, 0.008, 0.2125]), color=(0.78, 0.8, 0.79), r=0.0368, h=0.0022,
                spec=0.5))
    add(rc.Prim('cyl', R, pos + R @ np.array([0.002, 0.008, 0.182]), color=DARK, r=0.030, h=0.004))
    add(rc.Prim('cap', R, pos, color=STRIP, r=0.0052, a=np.array([-0.048, 0.0, 0.207]),
                b=np.array([-0.030, 0.0, 0.207]), spec=0.4))
    return P


def arm_prims(pos, grip_R):
    R = grip_R @ M
    P = []

    def cap(a, b, r, color=WHITE, emit=0.75, **kw):
        P.append(rc.Prim('cap', color=color, r=r, a=np.asarray(a, float), b=np.asarray(b, float), emit=emit, **kw))

    def at(x, y, z):
        return pos + R @ np.array([x, y, z], float)

    z = R[:, 2] / np.linalg.norm(R[:, 2])
    x = np.cross([0, 1, 0], z)
    if np.linalg.norm(x) < 1e-6:
        x = np.array([1.0, 0, 0])
    x /= np.linalg.norm(x)
    Rz = np.stack([x, np.cross(z, x), z], 1)
    # wrist: vertical housing on the flange, elbow piece back to the wrist pitch joint
    low, top = at(0.002, 0.008, 0.246), at(0.002, 0.008, 0.294)
    P.append(rc.Prim('cyl', Rz, (low + top) / 2, color=WHITE, r=0.0435, h=float(np.linalg.norm(top - low) / 2),
                     emit=0.75))
    P.append(rc.Prim('sph', p=top, color=WHITE, r=0.0435, emit=0.75))
    flange = at(0.0, 0.0, 0.172)
    horiz = np.array([flange[0], flange[1], 0.0])
    u = horiz / max(np.linalg.norm(horiz), 1e-6)
    j5 = flange + z * 0.104 - 0.078 * u                        # xArm6 wrist offsets
    cap(top, j5, 0.040)
    P.append(rc.Prim('sph', p=j5, color=WHITE, r=0.044, emit=0.75))
    shoulder = np.array([0.0, 0.0, 0.267])
    L1, L2 = 0.2895, 0.351                                     # xArm6 upper arm and forearm
    v = j5 - shoulder
    d = np.linalg.norm(v)
    d_c = np.clip(d, abs(L1 - L2) + 1e-3, L1 + L2 - 1e-3)
    ev = v / max(d, 1e-6)
    up = np.array([0, 0, 1.0]) - ev[2] * ev
    up /= max(np.linalg.norm(up), 1e-6)
    a = (L1 ** 2 - L2 ** 2 + d_c ** 2) / (2 * d_c)
    h = np.sqrt(max(L1 ** 2 - a ** 2, 0))
    elbow = shoulder + a * ev + h * up
    f = elbow - j5
    cap(j5, j5 + 0.3 * f, 0.033)
    cap(j5 + 0.29 * f, j5 + 0.315 * f, 0.0355, color=DARK, emit=0.0)
    cap(j5 + 0.33 * f, elbow, 0.045)
    cap(elbow, shoulder, 0.052)
    P.append(rc.Prim('sph', p=shoulder, color=WHITE, r=0.064, emit=0.75))
    P.append(rc.Prim('cyl', p=np.array([0.0, 0.0, 0.134]), color=WHITE, r=0.063, h=0.134, emit=0.75))
    P.append(rc.Prim('cyl', p=np.array([0.0, 0.0, 0.007]), color=DARK, r=0.076, h=0.007))
    return P
