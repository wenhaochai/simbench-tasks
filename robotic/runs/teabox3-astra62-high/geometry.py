import numpy as np
UP = np.array([0.0, 0.0, 1.0])


def project(p, cam):
    f, pitch, roll, k1 = cam[:4]
    x, y, z = np.moveaxis(p, -1, 0)
    cp, sp = (np.cos(pitch), np.sin(pitch))
    d = np.maximum(y * cp + z * sp, 0.025)
    u = x / d
    v = (y * sp - z * cp) / d
    r = 1 + k1 * (u * u + v * v)
    cr, sr = (np.cos(roll), np.sin(roll))
    return np.stack([320 + f * r * (u * cr - v * sr), 240 + f * (cam[29] if len(cam) > 29 else 1.0) * r * (u * sr + v * cr)], axis=-1)


def arm(q, param):
    # The radial plane contains the three pitch axes. T is the axle direction.
    base = param[4:7]
    yaw, a, b, c, roll = np.deg2rad((q[..., :5] + param[7:12]).T)
    yaw = -yaw
    a, b, c = (a, a - b, a - b - c)
    radial = np.stack([np.cos(yaw), np.sin(yaw), 0 * yaw], -1)
    T = np.stack([-np.sin(yaw), np.cos(yaw), 0 * yaw], -1)

    def direction(a):
        return radial * np.cos(a)[..., None] + UP * np.sin(a)[..., None]
    shoulder = base + param[12] * radial + param[13] * T
    elbow = shoulder + 0.12 * direction(a) + (param[27] if len(param) > 27 else 0.0) * T
    wrist = elbow + param[14] * direction(b) + (param[28] if len(param) > 28 else 0.0) * T
    D = direction(c)
    normal = direction(c + np.pi / 2)
    N = normal * np.cos(roll)[..., None] + T * np.sin(roll)[..., None]
    S = T * np.cos(roll)[..., None] - normal * np.sin(roll)[..., None]
    hub = wrist + param[15] * T + param[16] * normal

    def point(v):
        return hub + v[0] * D + v[1] * N + v[2] * S
    tipB = point(param[17:20])
    tipA = point(param[20:23])
    g = np.deg2rad(q[..., 5]) * param[23] + param[24]
    tipA = tipA + param[25] * ((np.cos(g) - np.cos(param[24]))[..., None] * D + (np.sin(g) - np.sin(param[24]))[..., None] * N)
    return (shoulder, elbow, wrist, tipA, tipB, D, N, S, T, hub)


def image_rays(uv, P):
    t = (np.asarray(uv) - [320, 240]) / [P[0], P[0] * P[29]]
    cr, sr = (np.cos(P[2]), np.sin(P[2]))
    dist = t @ np.array([[cr, -sr], [sr, cr]])
    t = dist
    for _ in range(5):
        t = dist / (1 + P[3] * (t * t).sum(-1, keepdims=True))
    u, v = t.T
    cp, sp = (np.cos(P[1]), np.sin(P[1]))
    return np.stack([u, cp + sp * v, sp - cp * v], -1)
