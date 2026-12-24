"""Constants fitted on the three dev videos (camera, arm/finger geometry)."""
import numpy as np, cv2
F, K1 = 506.637, -0.10456
RVEC = np.array([1.79378, -1.00718, 0.64345]); TVEC = np.array([-0.21267, -0.05597, 0.45800])
R = cv2.Rodrigues(RVEC)[0]; CAMPOS = -R.T @ TVEC
PAPER = (0.14866, -0.15793, -3.12585)   # far-left corner x, y and heading; letter size
ROLL0, C, KJ = 2.60697, 0.00087, 0.00568
DA, DN, DS = 0.00328, 0.00274, -0.00386
DJ = (-0.00102, -0.07564, 0.06349, -0.00255)
LAG = -0.418          # video frame k shows the robot at recorded index k+LAG
GREEN = (0.00705, 0.05196, 0.01423)

def project(X, R=R, t=TVEC, f=F, k1=K1, c=(320, 240)):
    Xc = X @ R.T + t; z = Xc[..., 2:]
    x = Xc[..., :2] / np.maximum(z, 0.03); r = np.minimum((x**2).sum(-1, keepdims=True), 1.2)
    return f * x * (1 + k1 * r) + c, z[..., 0]

def unproject(uv, h=0.0):
    """pixel -> point on the plane z=h"""
    xd = (np.asarray(uv, float) - [320, 240]) / F; x = xd.copy()
    for _ in range(12): x = xd / (1 + K1 * (x**2).sum(-1, keepdims=True))
    ray = np.concatenate([x, np.ones(x.shape[:-1] + (1,))], -1) @ R
    s = (h - CAMPOS[2]) / ray[..., 2:]
    return CAMPOS + s * ray
