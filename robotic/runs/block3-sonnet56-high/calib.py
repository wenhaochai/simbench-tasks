"""Fitted constants of the scene. Lengths are robot units (1 unit = 0.1 m), in the robot frame.

Camera: pinhole, fitted to 900 tracked screw positions on the gripper and the finger tips
of the three dev videos. The recorded gripper only translates, which leaves the camera's depth
offset against the tool point open; it was fixed with the contacts of the pushed block.
Table, block and gripper sizes: fitted to the silhouettes of the dev videos. Friction: chosen so
that the dev runs succeed for slightly perturbed start poses too.
"""
import numpy as np

# ---- camera -------------------------------------------------------------------------------
CAM_R = np.array([[0.99945, 0.03317, 0.00106], [0.01583, -0.44829, -0.89375], [-0.02917, 0.89327, -0.44857]])
CAM_C = np.array([4.551, -10.224, 5.374])
CAM_F = 430.0
CAM_CXY = 111.5
IMG = 224

# video frame i shows about MOTION_PREV * row(i-1) + rest * row(i) + MOTION_NEXT * row(i+1)
MOTION_PREV = 0.317
MOTION_NEXT = 0.170

# ---- scene --------------------------------------------------------------------------------
TABLE_Z = 0.012
WALL_Y = 0.65                      # backdrop curtain (rendering only)
BLOCK_W = 0.376                    # across flats of the hexagonal prism
BLOCK_H = 0.425
BLOCK_MASS = 0.03                  # kg (assumed: a small printed part)

# ---- gripper (tool frame at its nominal orientation: fingers open along x) ----------------
ROT_NOM = (1.8, 0.0, 0.9)          # roll, pitch, yaw of state[3:6]; units of 100 degrees
PAD_HALF_DEPTH = 0.17              # y
PAD_DY = 0.0                       # y of the pad centres relative to the tool point
PAD_THICK = 0.10                   # x
PAD_HEIGHT = 0.50                  # z
PAD_Z0 = -0.066                    # tip height = PAD_Z0 + PAD_ZK * opening (parallel linkage)
PAD_ZK = 0.174
PAD_GAP = 0.018                    # inner half gap = opening / 2 + PAD_GAP
