"""UR5 kinematics: joint angles that hold the stick upright at the recorded tip position (fixed hand orientation)."""
import numpy as np
D1, A2, A3, D4, D5, D6 = .089159, -.425, -.39225, .10915, .09465, .0823
ALPHA = [np.pi / 2, 0, 0, np.pi / 2, -np.pi / 2, 0]; AA = [0, A2, A3, 0, 0, 0]; DD = [D1, 0, 0, D4, D5, D6]

def dh(i, q):
    c, s, ca, sa = np.cos(q), np.sin(q), np.cos(ALPHA[i]), np.sin(ALPHA[i])
    return np.array([[c, -s * ca, s * sa, AA[i] * c], [s, c * ca, -c * sa, AA[i] * s], [0, sa, ca, DD[i]], [0, 0, 0, 1.]])

def fk(q):
    T = [np.eye(4)]
    for i in range(6): T.append(T[-1] @ dh(i, q[i]))
    return T

def ik(T, near):
    """analytic inverse kinematics, solution closest to `near`"""
    R, p = T[:3, :3], T[:3, 3]; sols = []; p5 = p - D6 * R[:, 2]; r = np.hypot(p5[0], p5[1])
    for s1 in (1, -1):
        q1 = np.arctan2(p5[1], p5[0]) + s1 * np.arccos(np.clip(D4 / r, -1, 1)) + np.pi / 2
        c5 = np.clip((p[0] * np.sin(q1) - p[1] * np.cos(q1) - D4) / D6, -1, 1)
        for s5 in (1, -1):
            q5 = s5 * np.arccos(c5); s = np.sin(q5)
            if abs(s) < 1e-6: continue
            q6 = np.arctan2((-R[0, 1] * np.sin(q1) + R[1, 1] * np.cos(q1)) / s, (R[0, 0] * np.sin(q1) - R[1, 0] * np.cos(q1)) / s)
            T14 = np.linalg.inv(dh(0, q1)) @ T @ np.linalg.inv(dh(4, q5) @ dh(5, q6)); x, y = T14[0, 3], T14[1, 3]
            c3 = (x * x + y * y - A2 ** 2 - A3 ** 2) / (2 * A2 * A3)
            if abs(c3) > 1: c3 = np.clip(c3, -1, 1)
            for s3 in (1, -1):
                q3 = s3 * np.arccos(c3); q2 = np.arctan2(y, x) - np.arctan2(A3 * np.sin(q3), A2 + A3 * np.cos(q3)); T34 = np.linalg.inv(dh(1, q2) @ dh(2, q3)) @ T14
                sols.append([q1, q2, q3, np.arctan2(T34[1, 0], T34[0, 0]), q5, q6])
    S = np.array(sols); S = near + (S - near + np.pi) % (2 * np.pi) - np.pi
    return S[np.argmin((np.abs(S - near) * [1, 1, 1, 1, 1, .3]).sum(1))]

HOME = np.radians([0, -90, -90, -90, 90, 0])
def hand_rotation(yaw=0.):
    R = fk(HOME)[-1][:3, :3]; c, s = np.cos(yaw), np.sin(yaw); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ R
