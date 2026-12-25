"""All fitted constants of the scene. Length unit: the robot frame unit (~0.1 m)."""
import numpy as np

# Camera (pinhole), fitted to tracked gripper positions and straight kitchen edges.
CAM_R = np.array([[ 0.93487457,  0.35489282,  0.00778681],
                  [ 0.12180004, -0.30009242, -0.94610216],
                  [-0.3334281 ,  0.88543528, -0.32377472]])
CAM_POS = np.array([6.85721676, -8.06468958, 3.72956373])
CAM_F = 394.098
CAM_C = (94.988, 94.185)
FRAME_LAG = 0.062           # image k shows the robot at state index k - FRAME_LAG

# Kitchen
Z_COUNTER = -0.196
Z_SINK = -1.0               # inside floor of the sink bowl
SINK = (3.91, 2.31, 6.20, 4.11, 0.35)   # x0, y0, x1, y1, corner radius
COUNTER = (-0.15, 1.26, 7.0, 5.35)       # x0, y0, x1, y1
FAUCET = (5.03, 4.83)

# Pot
POT_R = 0.608               # outer radius of the wall
POT_H = 0.625
POT_WALL = 0.06
POT_BAND = 0.028            # how far the wooden band stands out
BAND_Z = (0.55, 0.82)       # fraction of the height
BAND_Z_DRAWN = (0.67, 0.95)    # the band as seen in the images (BAND_Z is what contacts use)
TAB_Z = (0.69, 0.91)
TAB_LEN = 0.13
TAB_W = 0.13                # half width

# Gripper, relative to the recorded position. The tool is tilted: its axis leans from
# the vertical so that the finger tips point away from the camera (recorded pitch -0.2).
GRIP = np.array([-0.14, 0.438, -0.984])  # point midway between the finger pads
TILT = 26.61                 # degrees, about the x axis
FINGER_YAW = 0.254          # closing axis in the xy plane (radians)
TIP = 0.259                  # tips this far below GRIP, along the tool axis
FINGER_T = 0.086             # thickness along the closing axis
FINGER_W = 0.14             # width across
FINGER_LEN = 0.60
NOMINAL_RPY = np.array([1.8, -0.2, 0.9])   # units of 100 degrees
