"""Constants of the scene. Lengths in metres, robot frame (z up, table surface at z = 0).
Camera, gripper offset, block size: fitted offline to the three dev recordings."""
import numpy as np

# ---- camera (pinhole, fitted to 900 observations of the six screw holes on the gripper face, then
# shifted by the gripper-face-to-TCP offset found from the block silhouettes) ----
CAM_R = np.array([[0.999322, 0.036631, -0.003574],
                  [0.013151, -0.446075, -0.894899],
                  [-0.034375, 0.894246, -0.446254]])       # world -> camera (x right, y down, z forward)
CAM_T = np.array([-0.420727, 0.012165, 1.171736])          # metres
CAM_F = np.array([435.68, 427.63])
CAM_C = np.array([112.5, 112.5])          # pixel j covers [j, j+1]
IMG = 224
TIME_OFFSET = -0.042          # video frame i shows the robot at t[i] + TIME_OFFSET

# ---- robot log units ----
POS_UNIT = 0.1                # state[0:3] * POS_UNIT = metres
ANG_UNIT = 100.0              # state[3:6] * ANG_UNIT = degrees (roll, pitch, yaw; R = Rz Ry Rx)
OPEN_UNIT = 0.01              # state[6] * OPEN_UNIT = distance between the finger pads in metres

# ---- block: upright hexagonal prism ----
BLOCK_W = 0.0344              # across the flats
BLOCK_H = 0.0439
BLOCK_MASS = 0.030

# ---- gripper (offsets from the TCP; dx = closing axis, dy = away from camera, dz = up, nominal pose) ----
FINGER_TIP = -0.008           # lowest point of the finger pads below the TCP
FINGER_TOP = 0.060
FINGER_THICK = 0.012          # along the closing axis
FINGER_HALF_WIDTH = 0.022     # front-to-back half width

# ---- how the recorded masks segment the block (appearance only, never moves anything) ----
SEG_SIDE = 0.0023             # the dark blurred rim around the block is segmented too
SEG_BOTTOM = 0.0030
SEG_TOP_SHADOW = 0.0022       # under the gripper the top face is dark and its far part is not segmented
SEG_RIM = 0.0045              # lit and on the table, the pale top face is left out except for this rim (usual value)
SEG_FINGER_HALF_WIDTH = 0.009 # pad half depth as an occluder: the masks' blurred rim shows over the pads, so less than
                              # the contact depth fits them best
