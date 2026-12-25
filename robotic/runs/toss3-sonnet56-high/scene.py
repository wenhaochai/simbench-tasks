"""Fixed description of the scene: camera, table, arm kinematics, gripper shape.
Everything here was measured or fitted offline on the three dev videos (see NOTES.md).
Units: metres, radians. World = base frame of the arm, z up."""
import numpy as np
from scipy.spatial.transform import Rotation as R

# ---- camera (pinhole + one radial term), fitted to landmarks on the gripper and the resting cube ----
CAM = dict(rvec=np.array([1.23339259, -1.27873630, 1.15119395]), tvec=np.array([-0.35846102, 0.09662566, 0.48074675]),
           f=608.945, k1=0.00282, cx=309.527, cy=255.140)
W, H = 640, 480
# video frame k shows the arm as recorded at time index k + LAG_FRAMES
LAG_FRAMES = -1.23
TABLE_Z = -0.0052

# ---- arm chain; reproduces robot.npz `hand` to < 1e-7 m ----
PAN = np.array([0, -0.0452, 0.0]); PITCH = np.array([0, -0.0758, 0.119]); ELBOW = np.array([0, -0.11207, 0.22918])
WRIST = np.array([0, 0.02195, 0.21298]); ROLL = np.array([0, 0.08205, 0.19832]); HAND = np.array([0, 0.18138, 0.19832])
PTS = [PAN, PITCH, ELBOW, WRIST, ROLL, HAND]
AXES = np.array([[0, 0, 1], [1, 0, 0], [1, 0, 0], [1, 0, 0], [0, 1, 0]], float)
ROLL0 = np.deg2rad(174.75)


def chain(joints_deg, roll0=ROLL0):
    """joints (n,5) deg -> list of 5 (rotation matrices (n,3,3), joint origins (n,3)), hand points (n,3)."""
    q = np.deg2rad(np.atleast_2d(joints_deg))
    a = np.stack([-q[:, 0], -q[:, 1] + 1.49654, q[:, 2] + 1.72683, q[:, 3] + 0.0099, q[:, 4] + roll0], 1)
    n = len(a); Rm = R.identity(n); P = np.tile(PAN, (n, 1)); frames = []
    for i in range(5):
        Rm = Rm * R.from_rotvec(np.outer(a[:, i], AXES[i]))
        frames.append((Rm.as_matrix(), P.copy()))
        P = P + Rm.apply(PTS[i + 1] - PTS[i])
    return frames, P


# ---- gripper, in the frame of the roll link with its origin at the hand point:
#      y along the fingers, z the opening direction (fixed finger at -z), x the jaw pivot axis ----
PIVOT = np.array([0.0, -0.06380, 0.00390])
JAW_A0 = np.deg2rad(-9.40)          # jaw angle at gripper == 0
JAW_KA = np.deg2rad(1.190)           # per unit of the recorded gripper value


def jaw_angle(gripper):
    return JAW_A0 + JAW_KA * np.asarray(gripper, float)
