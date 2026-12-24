"""Measured constants of the scene: camera, table height, cup size (all fitted to the three example videos)."""
import numpy as np
from scipy.spatial.transform import Rotation as R
# world frame = base frame of the arm. x_cam = RC @ x + TC ; pixel = f * x_cam/z * (1+K1 r^2) + c
CAM = np.array([-2.383945, -2.402276, 0.5404956, 0.02037638, -0.2979063, 0.7780631, 619.0199, 310.5699, 234.8552, 0.01412898])
TABLE = -0.00922
CUP_H, R_TOP, R_BOT, R_RIM, H_RIM = 0.10818, 0.02976, 0.04127, 0.04395, 0.00725
RC = R.from_rotvec(CAM[:3]).as_matrix(); TC = CAM[3:6]; EYE = -RC.T @ TC
def project(X):
    Xc = X @ RC.T + TC; x, y = Xc[:, 0]/Xc[:, 2], Xc[:, 1]/Xc[:, 2]; s = 1 + CAM[9]*(x*x+y*y)
    return np.c_[CAM[6]*x*s + CAM[7], CAM[6]*y*s + CAM[8]], Xc[:, 2]
def set_camera(cam):
    global CAM, RC, TC, EYE
    CAM = np.asarray(cam, float); RC = R.from_rotvec(CAM[:3]).as_matrix(); TC = CAM[3:6]; EYE = -RC.T @ TC
