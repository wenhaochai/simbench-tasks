"""Arm kinematics fitted to the recorded joints (product of exponentials); used only to draw the arms."""
import numpy as np
FK={
  "left": np.array([-2.3486789, 3.1356383, -1.4490035, 1.5261787, 4.3613508, 1.5101541, 2.3404595, -3.11315, 0.7666203, 0.0260704, 2.3509125, 3.1552752, -0.7056569, 1.7720752, -1.7334131, -0.5740601, -0.5230851, 1.302205, 0.1226218, 0.2261218, 0.2506783, 0.0438857, 0.4947237, 0.29446, 0.2206233, 0.2426165, 1.3156062, 0.3320758, 0.3376873, 1.3199728, -1.2062176, 1.6843588, 1.3418515, 0.3969746, 0.0684995, 1.3114817]),
  "right": np.array([-0.7930794, 0.0011563, -1.5966792, -1.5402219, -8.2447395, -1.5355865, 3.9260616, -3.1222577, -3.9271931, 3.1511979, 0.7916672, -0.0349713, -1.0820003, -2.5128443, -2.4831195, -1.1277669, 1.1067338, 1.3048155, 0.1481994, -0.2176891, 0.2331932, 0.0286693, -0.4650099, 0.114867, 0.6600615, 0.1903444, 1.2958345, 0.5434724, -0.5226465, 1.3001089, 0.7893352, 0.3285013, 1.2822918, 0.4189922, -0.061808, 1.3014827]),
}
from scipy.spatial.transform import Rotation as _Rot
def _axis(a, b):
    return np.array([np.cos(a) * np.cos(b), np.sin(a) * np.cos(b), np.sin(b)])
def _chain(x, q):
    R = np.eye(3); p = np.zeros(3); out = []
    for i in range(6):
        w = _axis(x[2 * i], x[2 * i + 1]); r = x[15 + 3 * i:18 + 3 * i]
        out.append((R @ r + p, R @ w))
        Ri = _Rot.from_rotvec(w * q[i]).as_matrix(); ti = r - Ri @ r
        p = p + R @ ti; R = R @ Ri
    M = _Rot.from_rotvec(x[12:15]).as_matrix(); pm = x[33:36]
    return out, (R @ M, p + R @ pm)
def _closest(p1, d1, p2, d2):
    w0 = p1 - p2; a = d1 @ d1; b = d1 @ d2; c = d2 @ d2; d = d1 @ w0; e = d2 @ w0; den = a * c - b * b
    if abs(den) < 1e-9:
        return p1
    s = (b * e - c * d) / den
    return p1 + s * d1
def skeleton(side, q):
    """shoulder, elbow, wrist centre, hand point (world)"""
    x = FK[side]; ax, (Rf, pf) = _chain(x, q)
    S = _closest(ax[0][0], ax[0][1], ax[1][0], ax[1][1])
    p, d = ax[2]; E = p + ((S - p) @ d) * d
    Wc = _closest(ax[3][0], ax[3][1], ax[4][0], ax[4][1])
    return np.array([S, E, Wc, pf])
