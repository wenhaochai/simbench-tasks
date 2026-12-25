"""Fitted constants: camera, table, ball, racket geometry (all in the robot frame, metres)."""
import numpy as np
# camera (pinhole, no distortion): world->camera rotation rows, camera centre, focal length (px)
RWC = np.array([[-0.08788786, -0.99595657,  0.01860715],
                [-0.73645298,  0.05238738, -0.67445724],
                [ 0.67075534, -0.0729799 , -0.7380794 ]])
CAM = np.array([0.16097626, 0.14884362, 1.61115025])
FOC = 920.05
CX, CY = 320.0, 240.0
W, H = 640, 480
Z_TABLE = 1.0234
BALL_R = 0.0268
# racket (frame: origin = head centre in string plane, +x toward handle, +z = face normal)
RK_AI, RK_BI = 0.094, 0.105      # inner hole semi-axes (along handle, across)
RK_RIM = 0.010                   # rim tube radius
RK_J = 0.165                     # grip/throat junction distance from head centre
RK_HANDLE_LEN = 0.105
RK_HANDLE_R = 0.012

def project(X):
    X = np.atleast_2d(X)
    Xc = (X - CAM) @ RWC.T
    z = Xc[:, 2]
    return np.c_[FOC * Xc[:, 0] / z + CX, FOC * Xc[:, 1] / z + CY], z

def backproject(u, v, zplane):
    d = np.c_[(np.asarray(u) - CX) / FOC, (np.asarray(v) - CY) / FOC, np.ones_like(np.asarray(u, float))] @ RWC
    s = (zplane - CAM[2]) / d[:, 2]
    return CAM + s[:, None] * d
