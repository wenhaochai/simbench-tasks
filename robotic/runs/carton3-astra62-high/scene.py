import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

VERT = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)])


class Camera:
    def __init__(self, center, rot, focal, principal):
        self.center = np.asarray(center)
        self.rot = np.asarray(rot)
        self.f = focal
        self.principal = np.asarray(principal)

    def coords(self, points):
        return (points - self.center) @ self.rot.T

    def project(self, points):
        v = self.coords(points)
        return self.principal + self.f * v[..., :2] / v[..., 2, None]

    def unproject(self, pixel, height):
        ray = np.r_[(np.asarray(pixel) - self.principal) / self.f, 1] @ self.rot
        return self.center + ray * (height - self.center[2]) / ray[2]


base = np.array([[0, 1, 0], [0, 0, -1], [-1, 0, 0]])
rotation = Rotation.from_rotvec([.340989752, .0294259495, .0120504374]).as_matrix() @ base
camera = Camera([1.45203811, .006680812, .783537964], rotation, 562.5093, [319.593, 239.277])


def orient_panels(center, axes, half, first, mask):
    """Identify the long panel and the printed lid, including starts on a side."""
    long_index = int(np.argmax(half))
    transverse_axes = [i for i in range(3) if i != long_index]
    gray = cv2.cvtColor(first,cv2.COLOR_BGR2GRAY) if first is not None else None
    interior = cv2.erode(mask.astype(np.uint8),np.ones((3,3),np.uint8))
    # Sample the white stock around the barcode and unprinted paper on the same face.
    # Coordinates are fractions of each panel's half lengths, in the carton frame.
    x,y = np.meshgrid(np.linspace(.47,.85,7),np.linspace(-.81,-.59,5))
    sticker = np.column_stack([x.ravel(),y.ravel(),np.ones(x.size)])
    x,y = np.meshgrid(np.linspace(-.71,.20,9),np.linspace(-.80,.73,9))
    board = np.column_stack([x.ravel(),y.ravel(),np.ones(x.size)])
    samples = np.vstack([sticker,board]);n=len(sticker)
    best = None
    for lid in transverse_axes:
        width = next(k for k in transverse_axes if k != lid)
        size = half[[long_index,width,lid]]
        for top_sign in (-1,1):
            top = top_sign*axes[:,lid]
            visible = (camera.center-center)@top-size[2]
            for long_sign in (-1,1):
                long = long_sign*axes[:,long_index]
                frame = np.column_stack([long,np.cross(top,long),top])
                # Measured panel proportions and the usual initial lid-up orientation
                # resolve the remaining ambiguities when the printed face is hidden.
                score = -abs(size[2]/size[1]-.051/.0466)*34 + 1.4*top[2]+.12*long[0]
                if gray is not None and visible>.045:
                    uv = camera.project((samples*size)@frame.T+center).round().astype(int)
                    px,py = uv.T
                    inside = (px>=0)&(py>=0)&(px<mask.shape[1])&(py<mask.shape[0])
                    px=px.clip(0,mask.shape[1]-1);py=py.clip(0,mask.shape[0]-1)
                    inside &= interior[py,px]>0
                    if inside[:n].mean()>.4 and inside[n:].mean()>.3:
                        colors = gray[py,px]
                        contrast = np.percentile(colors[:n][inside[:n]],75)-np.median(colors[n:][inside[n:]])
                        score += np.clip(contrast-14,-3,90)*min(1.,visible/.15)
                if best is None or score>best[0]:
                    best = (score,frame,size)
    return center,best[1],best[2]


def fit_box(mask, table, first=None):
    contours = cv2.findContours(mask.astype('uint8'), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    contour = max(contours, key=cv2.contourArea)
    # A foreground finger may split the silhouette into multiple visible islands.
    area = cv2.contourArea(contour)
    principal = contour.reshape(-1,2).mean(0)
    extent = max(np.ptp(contour.reshape(-1,2),axis=0))
    components = [c for c in contours if cv2.contourArea(c)>=max(2,.006*area)
                  and np.linalg.norm(c.reshape(-1,2).mean(0)-principal)<max(180,2*extent)]
    if len(components)>1:
        contour = np.concatenate(components)
    outline = contour.reshape(-1,2)[::2]
    # Single-view reconstruction is invariant under scaling about the optical center.
    reference = .12
    center = camera.unproject(outline.mean(0) + [0, 22], reference)

    def residual(state):
        x, y, yaw = state[:3]
        half = state[3:]
        pose = Rotation.from_euler('z', yaw).as_matrix()
        world = [x, y, reference + half[2]] + (VERT * half) @ pose.T
        corners = camera.project(world)
        hull = corners[ConvexHull(corners).vertices]
        edge = np.roll(hull, -1, axis=0) - hull
        relative = outline[:, None] - hull
        along = (relative * edge).sum(-1) / (edge * edge).sum(-1)
        distance = relative - along.clip(0, 1)[..., None] * edge
        return np.linalg.norm(distance, axis=2).min(1)

    fits = []
    for yaw in (.65, -.75):
        estimate = np.r_[center[:2], yaw, .075, .046, .051]
        fit = least_squares(residual, estimate, loss='soft_l1', max_nfev=80,
                            bounds=([-.5, -.8, -3.2, .025, .02, .02],
                                    [1.5, .8, 3.2, .13, .10, .10]))
        fits.append(fit)
    state = min(fits, key=lambda result: result.cost).x
    nominal = np.array([.0751,.0466,.0510])
    outer = cv2.convexHull(contour)
    border = (outline[:,0]==0)|(outline[:,1]==0)|(outline[:,0]==mask.shape[1]-1)|(outline[:,1]==mask.shape[0]-1)
    incomplete = len(components)>1 or cv2.contourArea(contour)<.966*cv2.contourArea(outer) or np.any(border)
    if incomplete or np.max(abs(np.sort(state[3:])-np.sort(nominal)))>.004:
        # A finger can introduce a deep notch, or hide an entire carton corner.
        # Use the exterior support still observed and the measured panel dimensions.
        outer_distance = np.array([cv2.pointPolygonTest(outer,tuple(map(float,xy)),True) for xy in outline])
        keep = (outer_distance<1.65)&(~border)
        if keep.sum()>12:
            outline = outline[keep]
        candidates = []
        for height_axis in (2,1,0):
            sizes = np.r_[np.sort(np.delete(nominal,height_axis))[::-1],nominal[height_axis]]
            def constrained(x):
                size_error = (x[3:]-sizes)*420
                return np.r_[residual(x),np.tile(size_error,max(3,len(outline)//8))]
            for angle in (-.79,0.,.77,1.54):
                estimate = np.r_[state[:2],angle,sizes]
                fit = least_squares(constrained,estimate,loss='soft_l1',max_nfev=55,
                                    bounds=([-.5,-.8,-3.2,.02,.02,.02],[1.5,.8,3.2,.13,.13,.13]))
                candidates.append((fit.cost+(0 if height_axis==2 else .2),fit.x))
        state = min(candidates,key=lambda item:item[0])[1]
    scale = (camera.center[2] - table) / (camera.center[2] - reference)
    center = np.r_[state[:2], reference + state[5]]
    center = camera.center + (center-camera.center)*scale
    axes = Rotation.from_euler('z',state[2]).as_matrix()
    half = state[3:]*scale
    return orient_panels(center,axes,half,first,mask)
