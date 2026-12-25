"""Forward kinematics of the two 6-joint arms (for drawing them; the physics only needs the wrists)."""
import numpy as np
from scipy.spatial.transform import Rotation as Rot
import params as P
import hands


def joint_points(side, q):
    """q (n, 6) -> (n, 7, 3): the six joint centres and the wrist, in the camera-calibrated robot frame"""
    p = np.asarray(P.ARM_L if side == 'left' else P.ARM_R, float)
    A = Rot.from_rotvec(p[:21].reshape(7, 3)).as_matrix()
    T = p[21:].reshape(8, 3)
    q = np.asarray(q, float)
    n = len(q)
    R = np.broadcast_to(A[0], (n, 3, 3))
    x = np.broadcast_to(T[0], (n, 3)).copy()
    pts = []
    for i in range(6):
        x = x + R @ T[i + 1]
        pts.append(x.copy())
        Z = np.zeros((n, 3, 3))
        c, s = np.cos(q[:, i]), np.sin(q[:, i])
        Z[:, 0, 0], Z[:, 0, 1], Z[:, 1, 0], Z[:, 1, 1], Z[:, 2, 2] = c, -s, s, c, 1
        R = R @ Z @ A[i + 1]
    pts.append(x + R @ T[7])
    pts = np.stack(pts, 1)
    pos, _ = hands.register(side, pts.reshape(-1, 3), Rot.identity())
    return pos.reshape(pts.shape)
