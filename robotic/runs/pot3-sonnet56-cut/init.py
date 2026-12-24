"""Start state of the pot from the first frame: position and heading on the counter."""
import numpy as np, cv2
from render import Camera, pot_mesh

def silhouette(cam, T, k):
    uv = (cam.project(T)[0]*8).astype(np.int32)
    m = np.zeros((cam.H, cam.W), np.uint8)
    for t in uv:
        cv2.fillConvexPoly(m, t, 255, cv2.LINE_8, 3)
    return cv2.resize(m, (cam.W//k, cam.H//k), interpolation=cv2.INTER_AREA)/255.

def initial_pose(p, camp, mask, image=None):
    cam = Camera.from_params(camp, 4)
    T, C = pot_mesh(p)
    tan = (C[:, 0] > 180) & (C[:, 2] < 150)
    target = (mask > 127).astype(float)
    ys, xs = np.nonzero(target)
    # back-project the mask centre onto the counter at half pot height
    one = Camera.from_params(camp)
    d = one.rays(xs.mean(), ys.mean())
    t = (p['zc']+p['H']*0.6-one.C[2])/d[2]
    x0 = (one.C + t*d)[:2]
    z = p['zc']+0.005
    def world(x, y, a):
        c, s = np.cos(a), np.sin(a)
        return T @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]).T + [x, y, z]
    def cost(x, y, a):
        m = silhouette(cam, world(x, y, a), 4)
        return np.abs(m-target).sum()
    best = min((cost(x0[0], x0[1], a), x0[0], x0[1], a) for a in np.linspace(0, np.pi, 12, endpoint=False))
    steps = np.array([0.16, 0.16, 0.3]); x = np.array(best[1:]); f = best[0]
    while steps[0] > 0.008:
        moved = False
        for i in range(3):
            for s in (1, -1):
                y = x.copy(); y[i] += s*steps[i]
                c = cost(*y)
                if c < f:
                    x, f, moved = y, c, True
        if not moved:
            steps /= 2
    # heading: the silhouette barely shows it, the tan handles and band do
    if image is not None:
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        tanpix = ((hsv[..., 0] >= 5) & (hsv[..., 0] <= 30) & (hsv[..., 1] > 30) & (hsv[..., 2] > 80))
        tanpix &= cv2.dilate((mask > 127).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        def agree(a):
            c, s = np.cos(a), np.sin(a)
            W = world(x[0], x[1], a)
            hand = np.zeros(len(T), bool); hand[-24:] = True
            m = silhouette(cam, W[hand], 4) > 0.5
            body = silhouette(cam, W[~hand], 4) > 0.5
            tip = m & ~body          # handle parts that stick out of the body
            return (tip & (mask > 127)).sum() + 0.5*(m & tanpix).sum() - (tip & ~(mask > 127)).sum()
        angs = np.linspace(0, np.pi, 36, endpoint=False)
        scores = [agree(a) - 0.02*cost(x[0], x[1], a) for a in angs]
        x[2] = angs[int(np.argmax(scores))]
    return [float(x[0]), float(x[1]), z, float(x[2])]
