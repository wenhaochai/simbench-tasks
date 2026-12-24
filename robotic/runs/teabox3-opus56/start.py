"""Start pose of the box (x, y, yaw on the table) from first.png and mask_door.png."""
import numpy as np, cv2
from scipy.optimize import minimize
from scene import *
def start_pose(p, img, mask):
    cam = Camera.real(p); m, W, r = p['m'], p['W'], p['rec']; mask = cv2.dilate((mask > 0).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_CROSS, (3,3))) > 0    # masks are cut slightly inside
    h = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    B = ((h[...,0] > 85) & (h[...,0] < 108) & (h[...,1] > 90) & (h[...,2] > 70)).astype(np.uint8); B[:195] = 0; B[385:] = 0; B[:,320:] = 0
    B = cv2.morphologyEx(B, cv2.MORPH_CLOSE, np.ones((9,9)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(B)
    if n > 1: B = (lab == 1+np.argmax(st[1:,4])).astype(np.uint8)
    B = cv2.dilate(B, np.ones((3,3), np.uint8)); use = 3000 < B.sum() < 60000
    D = np.array([(m,r,p['dT']),(W-m,r,p['dT']),(W-m,r,p['dB']),(m,r,p['dB'])]); L = np.array([(m,r,p['zT']),(W-m,r,p['zT']),(W-m,r,p['zB']),(m,r,p['zB'])])
    dm = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)+cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 5)
    db = cv2.distanceTransform(B, cv2.DIST_L2, 5)+cv2.distanceTransform(1-B, cv2.DIST_L2, 5)
    def fill(P):
        I = np.zeros((480,640), np.uint8); cv2.fillPoly(I, [np.round(P*16).astype(np.int32).reshape(-1,1,2)], 1, shift=4); return I > 0
    def cost(x):
        o, R = box_pose(p, x); c = np.minimum(dm, 6)[fill(cam.proj(D@R.T+o)) ^ mask].sum()
        if use: c += .5*np.minimum(db, 6)[fill(cam.proj(L@R.T+o)) ^ (B > 0)].sum()
        return c+20*(((np.array(x)-p['pose0'])/[.02,.02,.1])**2).sum()
    x = np.array(p['pose0'], float); best = None
    for s in (.03, .01, .004):
        for sg in (1, -1):
            S = x+sg*np.vstack([np.zeros(3), np.diag([s, s, s*5])]); q = minimize(cost, x, method='Nelder-Mead', options=dict(initial_simplex=S, maxfev=250, xatol=1e-5, fatol=.5))
            if best is None or q.fun < best.fun: best = q
        x = best.x
    return tuple(best.x)
if __name__ == '__main__':
    import sys
    p = load()
    for v in sys.argv[1:]: print(v, start_pose(p, cv2.imread(v+'/first.png'), cv2.imread(v+'/mask_door.png', 0)))
