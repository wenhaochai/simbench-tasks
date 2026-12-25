"""Fitted scene parameters (robot base frame, metres).  See NOTES.md for how they were found."""
import numpy as np

# pinhole camera: rodrigues(3), t(3), f, k1, k2, cx, cy
# fitted jointly with JOINT_OFFSETS to robot silhouettes, side-view fingertips and the three grasp points
CAMERA = [2.0761311894969134, 2.216596687916278, -0.1498060582389144, 0.019448725822145456,
          -0.22479450783260974, 0.41508450251962986, 627.0738301195155, -0.3118248738718741, 0.0, 320.0, 240.0]
JOINT_OFFSETS = np.array([4.382, -3.397, -1.439, 3.938, 60.068])   # deg, added to robot.npz joints
JOINT_DT = -0.03                                                   # s, video lags the joint log

GRAVITY = np.array([0.0, 0.0, -9.81])
TABLE_Z = -0.045            # top of the black mat (lowest fingertip reaches -0.044)
BOARD_X = 0.350             # vertical peg board, solid for x > BOARD_X

# pegs: horizontal cylinders sticking out of the board towards -x, cap at the free end
# (y, z) of axis, body radius, x of inner cap face, cap thickness, cap radius
PEGS = [
    (-0.07420, 0.00898, 0.01096, 0.29608, 0.01071, 0.01995),
    (-0.02806, 0.08732, 0.01096, 0.29956, 0.01071, 0.01995),
    (0.07037, 0.03788, 0.01096, 0.29238, 0.01071, 0.01995),
]

# band: a closed ladder of two rails (physics width narrower than the real 7 mm ribbon so it cannot
# straddle the 5 mm fixed jaw; the rendered ribbon is widened back by render_widen)
BAND = dict(
    n=80,                 # nodes per rail
    width=0.0025,         # rail spacing used by the physics (m)
    render_widen=1.8,     # rendered width = width * (1 + render_widen) ~ 7 mm
    thickness=0.003,      # contact radius = thickness/2
    mass=0.005,           # kg
    EA=0.5,               # axial stiffness of the whole section (N per unit strain)
    EI=1e-5,              # bending stiffness (N m^2)
    natural='initial',    # rest curvature = first-frame shape (the band keeps its shape on the table)
    lap_strides=(1, 4, 10),   # bending evaluated at several strides (energy-consistent split of EI)
    iters=3,              # internal solver iterations per substep
    bend_ratio=0.002,     # extra (i,i+2) bending spring relative to stretch
    width_comp=30,        # rungs/shear are 30x softer in compression (ribbon folds across its width)
    rest_scale=1.0,       # rest length / length in the first frame
    damping=5.0,          # 1/s velocity damping
    vmax=1.0,             # m/s, caps contact-driven velocity spikes
    substeps_per_s=600,
    mu_table=1.0, mu_peg=0.8, mu_robot=0.5,
    mu_jaw=4.942, mu_jaw_out=1.2,    # jaw friction (gripping side / outside)
    jaw_compliance=3.335e-5,
    pinch_gain=10.0,      # friction budget x10 for nodes squeezed by both jaws (grip force >> weight)
    seg_contacts=True,    # jaws also collide with rail segment midpoints
    avg_normal=True,      # average simultaneous contact corrections (two closed jaws)
    face_extent=0.0015,   # PadBox: a point that entered through the gripping face is pushed back out of it
    pad_legacy=False,
    pad_outer=False,      # PadBox: a point that entered through the back face is pushed back out of it
    fric_weighted=False,  # combine friction of several contacts weighted by their budgets mu*N
)

# fingertip (closed jaws) in the wrist-roll frame fr5
TIP = np.array([0.01577, 0.005357, -0.0898])
# moving jaw: rotates about +y of fr5 through JAW_PIVOT; angle (deg) = JAW_K * (gripper - JAW_G0)
# (positive = open, tip moves towards -x of fr5, away from the fixed jaw)
JAW_K = 0.9
JAW_G0 = 2.019
JAW_PIVOT_Z = -0.030       # moving jaw hinge height in fr5 (hinge at x = TIP.x - 0.005)
JAW_EXT = 0.008881          # jaw boxes reach this far below TIP
JAW_TOP = -0.030            # and up to this z of fr5
JAW_PAD = True              # jaws are PadBox colliders (see engine.PadBox)
FJ_T = 0.0025               # half thickness of the fixed jaw (x of fr5)
MJ_T = 0.004                # half thickness of the moving jaw
FJ_W = 0.013                # half widths (y of fr5); equal so a strand at the edge stays pinched
MJ_W = 0.013

# robot parts: (link, kind, geometry, collide, render)
#   kind 'cap': (p0, p1, r) segment in link frame;  kind 'box': (centre, half)
#   link 5 = wrist roll / gripper body, 'jaw' = moving jaw frame (jaws are added in sim.robot_parts from TIP)
ARM_PARTS = [
    (2, 'cap', ((0, 0, 0), (-0.11257, -0.028, 0), 0.033), True, True),      # upper arm
    (3, 'cap', ((0, 0, 0), (-0.1349, 0.0052, 0), 0.027), True, True),       # forearm
    (4, 'cap', ((0, 0, 0), (0, -0.0611, 0.0181), 0.034), True, True),       # wrist flex
    (5, 'cap', ((0, 0, -0.01), (0.008, 0.0, -0.05), 0.0345), False, True),  # gripper body (silhouette)
    (5, 'cap', ((0, 0, -0.005), (0.006, 0.001, -0.035), 0.024), True, False),  # gripper body (contact)
]
