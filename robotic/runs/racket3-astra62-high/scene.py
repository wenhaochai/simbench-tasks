from pathlib import Path
import numpy as np
import cv2
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
with np.load(Path(__file__).with_name('calibration.npz')) as calibration:
    params = dict(calibration)
CAM = params['camera']
EYE = params['eye']
FOCAL = 607.0
PP = np.array([320.0, 246.0])
RADIUS = float(params['radius'])
TABLE = 0.98555
RB = RADIUS * 0.2392
HEAD = RADIUS * 1.064
REST_PITCH = np.arctan((.0105-.0015-.0051)/(.043+1.987*RADIUS+HEAD))
DOTS = np.c_[-np.cos(np.arange(9) * 2 * np.pi / 9), np.sin(np.arange(9) * 2 * np.pi / 9)]

def project(points):
    p = (points - EYE) @ CAM.T
    return p[..., :2] * FOCAL / p[..., 2:] + PP

def unproject(uv, height):
    uv = np.asarray(uv)
    ray = np.concatenate([(uv - PP) / FOCAL, np.ones((*uv.shape[:-1], 1))], axis=-1) @ CAM
    return EYE + ray * ((height - EYE[2]) / ray[..., 2])[..., None]

def locate_racket(im):
    b, g, r = cv2.split(im.astype(np.float32))
    intensity = (b + g + r) / 3
    resp = cv2.GaussianBlur(intensity, (0, 0), 3.7) - cv2.GaussianBlur(intensity, (0, 0), 0.9)
    resp[(b - r < 9) | (b - g < 0)] = 0
    y, x = np.nonzero((resp >= cv2.dilate(resp, np.ones((9, 9), np.uint8)) - 0.001) & (resp > 5))
    pts = np.c_[x, y]
    strength = resp[y, x]
    order = np.argsort(-strength)[:220]
    pts = pts[order]
    strength = strength[order]
    world = unproject(pts, TABLE + 0.01)[:, :2]
    tree = cKDTree(world)
    best = -1
    answer = None
    for yaw in np.arange(-2.12, -1.02, 0.018) if len(world) else ():
        m = Rotation.from_euler('z', yaw).as_matrix()[:2, :2]
        ring = DOTS @ m.T * RADIUS
        centers = (world[:85, None] - ring).reshape(-1, 2)
        distance, idx = tree.query(centers[:, None] + ring)
        score = (np.maximum(0, 1 - distance / 0.0048) * np.clip(strength[idx] / 28, 0.55, 1)).sum(axis=1)
        i = np.argmax(score)
        if score[i] > best:
            best = score[i]
            answer = (centers[i], yaw)
    if answer is None or best < 3.4:
        # Fall back to the colored annulus if glare or a hand obscures the fasteners.
        pix = np.stack(np.meshgrid(np.arange(40, 620, 5), np.arange(70, 411, 5)), axis=-1).reshape(-1, 2)
        candidates = unproject(pix, TABLE + 0.01)
        a = np.arange(64) * 2 * np.pi / 64
        circle = RADIUS * np.c_[np.cos(a), np.sin(a), np.zeros_like(a)]
        sample = project(candidates[:, None, :] + circle).round().astype('int32')
        u = np.clip(sample[..., 0], 0, 639)
        v = np.clip(sample[..., 1], 0, 479)
        quality = (np.clip((b - r)[v, u] - 8, 0, 36) * np.clip(((b - g)[v, u] + 2) / 9, 0, 1)).mean(axis=1)
        answer = (candidates[np.argmax(quality), :2], -np.pi / 2)
    xy, yaw = answer
    # Subpixel translation and yaw from the matched marks.
    for _ in range(3):
        m = Rotation.from_euler('z', yaw).as_matrix()[:2, :2]
        ring = DOTS @ m.T * RADIUS
        if len(world) < 3:
            break
        d, idx = tree.query(xy + ring)
        ok = d < 0.0048
        if ok.sum() < 3:
            break
        a = DOTS[ok]
        matched = world[idx[ok]]
        u, s, v = np.linalg.svd((a - a.mean(0)).T @ (matched - matched.mean(0)))
        mat = u @ v
        yaw = np.arctan2(mat[0, 1], mat[0, 0])
        xy = matched.mean(0) - a.mean(0) @ mat * RADIUS
    # The marks give orientation modulo 40 degrees. Identify the fork in the
    # image to resolve that symmetry independently of how the racket is placed.
    along = np.linspace(0, 1, 19)
    fork = np.vstack([np.c_[
        (-1.62 + 0.79 * along) * RADIUS, side * (0.006 + 0.052 * along ** 2.3)
    ] for side in [-1, 1]])
    angles = yaw + np.arange(9) * 2 * np.pi / 9
    symmetry = []
    for angle in angles:
        local = fork @ Rotation.from_euler('z', angle).as_matrix()[:2, :2].T + xy
        uv = project(np.c_[local, np.full(len(local), TABLE + 0.01)]).round().astype(int)
        inside = (uv[:, 0] >= 0) & (uv[:, 0] < 640) & (uv[:, 1] >= 0) & (uv[:, 1] < 480)
        u, v = uv[inside].T
        blue = np.clip(((b - r)[v, u] - 4) / 38, 0, 1) * np.clip(((b - g)[v, u] + 5) / 14, 0, 1)
        symmetry.append(blue.sum() / len(fork) + 0.08 * np.cos(angle + np.pi / 2))
    yaw = angles[np.argmax(symmetry)]
    head_height = TABLE+.0052+HEAD*np.sin(REST_PITCH)
    local = np.c_[DOTS*RADIUS, np.full(9,.0053)] @ Rotation.from_euler('y',REST_PITCH).as_matrix().T
    if len(pts) >= 3:
        pixels = cKDTree(pts)
        for _ in range(3):
            rotation = Rotation.from_euler('z',yaw).as_matrix()
            predicted = project(local@rotation.T+[*xy,head_height])
            distance, index = pixels.query(predicted)
            ok = distance < 5.
            if ok.sum() < 3:
                break
            measured = unproject(pts[index[ok]],head_height+local[ok,2])[:,:2]
            source = local[ok,:2]
            u,_,vt = np.linalg.svd((source-source.mean(0)).T @ (measured-measured.mean(0)))
            r = u@vt
            if np.linalg.det(r)<0:
                break
            yaw = np.arctan2(r[0,1],r[0,0])
            xy = measured.mean(0)-source.mean(0)@r
    return np.r_[xy, TABLE+.0052], yaw

def locate_ball(mask, image=None):
    if not np.any(mask) and image is not None:
        # A partially hidden ball may have a missing initial annotation.
        hsv = cv2.cvtColor(image,cv2.COLOR_BGR2HSV)
        yellow = cv2.inRange(hsv,np.array([15,79,55]),np.array([37,255,255]))
        candidates = cv2.findContours(yellow,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]
        best = None
        quality = -np.inf
        for contour in candidates:
            area = cv2.contourArea(contour)
            if area < 35:
                continue
            uv,rad = cv2.minEnclosingCircle(contour)
            xy = unproject(uv,TABLE+RB)
            depth = ((xy-EYE)@CAM.T)[2]
            score = area/(np.pi*rad**2)-abs(np.log(rad*depth/(FOCAL*RB)))
            if score > quality:
                quality,best = score,contour
        if best is not None:
            mask = np.zeros(mask.shape,np.uint8)
            cv2.drawContours(mask,[best],0,1,-1)
    if not np.any(mask):
        return unproject(PP,TABLE+RB),RB
    contours = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    p = max(contours, key=cv2.contourArea)[:, 0]
    (u, v), (a, b), ang = cv2.fitEllipse(p) if len(p) >= 5 else (p.mean(0), (2.0, 2.0), 0.0)
    uv = np.array([u, v])
    pos = unproject(uv, TABLE + RB)
    for _ in range(3):
        q = (pos - EYE) @ CAM.T
        radius = np.clip(
            np.sqrt(a * b) * 0.5 * q[2] / FOCAL / (1 + (uv - PP) / FOCAL @ ((uv - PP) / FOCAL)) ** 0.25,
            0.016, 0.028
        )
        # Projected sphere silhouette center is slightly farther off axis than its center.
        pos = unproject(PP + (uv - PP) * (1 - (radius / q[2]) ** 2), TABLE + radius)
    if abs(radius/RB-1) > .05 or min(a,b)/max(a,b,1.e-6) < .83:
        # Fit a sphere tangent to the visible circular arc when a finger or
        # the image boundary truncates the initial silhouette.
        from scipy.optimize import least_squares
        pixels = p[np.linspace(0,len(p)-1,min(84,len(p))).astype(int)]
        rays = np.c_[(pixels-PP)/FOCAL,np.ones(len(pixels))] @ CAM
        rays /= np.linalg.norm(rays,axis=1,keepdims=True)
        rpx = RB*FOCAL/((pos-EYE) @ CAM[2])
        i,j = np.triu_indices(len(pixels),1)
        vector = pixels[j]-pixels[i]
        length = np.linalg.norm(vector,axis=1)
        ok = (length>.45*rpx) & (length<2*rpx)
        mid = .5*(pixels[i[ok]]+pixels[j[ok]])
        perp = vector[ok,::-1]*[-1,1] / length[ok,None]
        shift = perp*np.sqrt(np.maximum(0.,rpx**2-.25*length[ok]**2))[:,None]
        centers = unproject(np.vstack([uv,mid+shift,mid-shift]),TABLE+RB)
        relative = centers-EYE
        axial = relative @ rays.T
        d = np.sqrt(np.maximum(0.,np.sum(relative**2,axis=1)[:,None]-axial**2))-RB
        residual = d*(FOCAL/(relative@CAM[2]))[:,None]
        scores = np.minimum(np.abs(residual),2.5).sum(1)+2*np.maximum(0.,residual-1).sum(1)
        k = np.argmin(scores)
        pos = centers[k]
        radius = RB
        inliers = abs(residual[k])<2.5
        if inliers.sum()>=3:
            def distances(xy):
                relative = np.r_[xy,TABLE+RB]-EYE
                return np.linalg.norm(np.cross(rays[inliers],relative),axis=1)-RB
            pos[:2] = least_squares(distances,pos[:2],loss='soft_l1',f_scale=.0007).x
    return pos,radius
