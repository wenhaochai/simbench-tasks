"""Fit the rest configuration to the first RGB/silhouette pair only."""
import numpy as np
import cv2
from scipy.optimize import least_squares
from scipy.spatial.distance import cdist
from scipy.ndimage import map_coordinates


def setup(im, mask, props, camera):
    # Locate dark, compact, approximately nut-sized regions at the cord.
    mask = np.uint8(mask > 0)
    near = cv2.dilate(mask, np.ones((13,13), np.uint8)) != 0
    blue, green, red = im.astype(float).transpose(2,0,1)
    dark = np.uint8(near & ((red+green+blue) < 180))
    comp, labs, stats, centers = cv2.connectedComponentsWithStats(dark)
    best = 0.
    center = np.argwhere(mask).mean(axis=0)[::-1]
    for k in range(1,comp):
        x,y,w,h,area = stats[k]
        score = area * min(w/h,h/w)**.35
        if score > best:
            best = score
            center = np.array([x+(w-1)*.5, y+(h-1)*.5])
    radius = props['nut_radius']
    bead = camera.unproject([center], radius)[0]
    L = props['spacing']
    # Colour supports fitting the centre even when the cutout misses tufts.
    yellow = near & ((red+green)/2-blue > 19) & (green>79) & (abs(red-green)<24)
    cord = np.uint8(yellow | ((mask!=0) & (dark==0)))
    coord = np.argwhere(cord)[:,::-1].copy()
    if len(coord)<40:
        coord = np.argwhere(mask)[:,::-1].copy()
    if len(coord)<2:
        coord = np.array([center+[-40,0],center+[40,0]])
    points = camera.unproject(coord, 8.)[:,:2]
    cov = np.cov(points.T)
    axis = np.linalg.eigh(cov)[1][:,-1]
    u = (points-bead[:2]) @ axis
    lo,hi = np.percentile(u,[2,98])
    if -lo > hi:
        axis=-axis;lo,hi=-hi,-lo
    angle = np.arctan2(axis[1],axis[0])
    limit = 7.+props['stop']/L
    estimate = np.clip((-lo+2)/L,limit,15)
    # Piecewise smooth polar angles and bead position parameterize a fixed
    # arc length, near-horizontal spline. Account for perspective and for
    # the cord being elevated to go through the bore of the nut.
    samples = np.linspace(0,len(coord)-1,min(len(coord),500)).astype(int)
    pixels = coord[samples].astype(float)
    sample_id = np.arange(31.)
    line_id = np.arange(30.)+.5
    radii = np.full(31,3.05)
    radii[[0,30]]=5.9
    radii[[1,29]]=5.2
    radii[[2,7,23,28]]=7.2
    radii[[3,6,8,22,24,27]]=4.25
    # Signed distance field regularizes the fit at the very tips.
    fg = cv2.morphologyEx(cord | mask,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
    sdf = cv2.distanceTransform(1-fg,cv2.DIST_L2,5) - cv2.distanceTransform(fg,cv2.DIST_L2,5)
    def layout(q):
        s = q[0]
        b = bead + [q[1],q[2],0]
        ph = np.interp(line_id, [1,4,8,15,22,26,29], q[3:10]+angle)
        z = 7.55 + (radius-7.55)*np.exp(-((sample_id-s)/4.45)**2)
        z[:2] += np.array([1.,.5])*q[10]
        z[-2:] += np.array([.5,1.])*q[11]
        lengths = np.sqrt(np.maximum(.01,L*L-np.diff(z)**2))
        xy = np.r_[[[0.,0.]], np.cumsum(lengths[:,None]*np.c_[np.cos(ph),np.sin(ph)],axis=0)]
        i=int(s)
        xy += b[:2]-((1.-s+i)*xy[i]+(s-i)*xy[i+1])
        return np.vstack((np.c_[xy,z],b))
    def residual(q):
        uv,_,sc = camera.project(layout(q), True)
        rs = sc[:-1]*radii
        d = cdist(pixels,uv[:-1])-rs
        # soft symmetric fit to outline: cover the measured yellow pixels,
        # keep each projected disc near/inside the initial silhouette.
        outside = np.maximum(d.min(axis=1)+1.,0.)
        sd=map_coordinates(sdf,uv[:-1,::-1].T,order=1,mode='nearest')
        miss=np.maximum(sd+rs*.83,0.)
        return np.r_[outside*.36,miss*.87,(uv[-1]-center)*2.1,
                     (q[0]-estimate)*2.0,q[3:10]*5.,np.diff(q[3:10])*4.5,q[10:]*.48]
    q0 = np.r_[estimate,0.,0., np.zeros(9)]
    bounds = (np.r_[limit,-10.,-10.,np.full(7,-1.6),-2.,-2.],
              np.r_[30-limit,10.,10.,np.full(7,1.6),10.,10.])
    fit = least_squares(residual, q0, bounds=bounds, diff_step=1.e-4,
                        method='trf', loss='soft_l1', f_scale=2.,max_nfev=40)
    return layout(fit.x),fit.x[0]
