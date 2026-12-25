"""Estimate a metric, knotted cord and its threaded nut from one masked view."""
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree

from scene import CAM, FLOOR


def spine(mask):
    # Thin without cutting branches. The diameter along the skeleton then
    # follows the main strand through enlarged stopper knots and end tufts.
    img = np.pad(mask.astype('uint8'),1)
    neighbors = [(-1,0),(-1,1),(0,1),(1,1),(1,0),(1,-1),(0,-1),(-1,-1)]
    while True:
        count = 0
        for part in range(2):
            p = [np.roll(img,(-dy,-dx),axis=(0,1)) for dy,dx in neighbors]
            n = sum(p)
            jumps = sum((a==0)&(b>0) for a,b in zip(p,p[1:]+p[:1]))
            if part==0:
                a,b = p[0]*p[2]*p[4], p[2]*p[4]*p[6]
            else:
                a,b = p[0]*p[2]*p[6], p[0]*p[4]*p[6]
            remove = (img>0)&(n>=2)&(n<=6)&(jumps==1)&(a==0)&(b==0)
            count += remove.sum()
            img[remove] = 0
        if not count:
            break
    pts = np.argwhere(img)
    ids = np.full(img.shape,-1)
    ids[tuple(pts.T)] = np.arange(len(pts))
    edges = []
    for dy,dx in ((0,1),(1,-1),(1,0),(1,1)):
        other = ids[pts[:,0]+dy,pts[:,1]+dx]
        here = np.flatnonzero(other>=0)
        edges.extend(zip(here,other[here],np.full(len(here),np.hypot(dy,dx))))
    if edges:
        a,b,c = np.array(edges).T
        graph = coo_matrix((c,(a.astype(int),b.astype(int))),shape=(len(pts),)*2).tocsr()
        d = dijkstra(graph,directed=False,indices=0)
        if np.isfinite(d).sum() < len(pts)*.5:
            _,component = connected_components(graph,directed=False)
            largest = np.bincount(component).argmax()
            seed = np.flatnonzero(component==largest)[0]
            d = dijkstra(graph,directed=False,indices=seed)
        start = np.where(np.isfinite(d),d,-1).argmax()
        d,prev = dijkstra(graph,directed=False,indices=start,return_predecessors=True)
        end = np.where(np.isfinite(d),d,-1).argmax()
        path = [end]
        while path[-1]!=start:
            path.append(prev[path[-1]])
        if len(path)>2:
            return pts[path,::-1].astype(float)-1
    # In a compact, heavily occluded component the skeleton may be one dot.
    points = np.argwhere(mask)[:,::-1].astype(float)
    center = points.mean(0)
    _,_,axes = np.linalg.svd(points-center,full_matrices=False)
    axis = axes[0] if len(points)>1 else np.array([1.,0.])
    extent = max(2.,np.ptp((points-center)@axis)*.5)
    return center+np.linspace(-extent,extent,9)[:,None]*axis


def cumulative(x):
    return np.r_[0,np.cumsum(np.linalg.norm(np.diff(x,axis=0),axis=1))]


def linear(s,t,values):
    return np.stack([np.interp(s,t,c) for c in values.T],axis=-1)


def centerline(image, given):
    hsv = cv2.cvtColor(image,cv2.COLOR_BGR2HSV)
    near = cv2.dilate(given.astype('uint8'),np.ones((25,25),np.uint8))>0
    fiber = (hsv[:,:,0]>18)&(hsv[:,:,0]<41)&(hsv[:,:,1]>30)&(hsv[:,:,2]>84)
    support = cv2.GaussianBlur(fiber.astype('float32'),(7,7),1.4)>.52
    mask = given | (near&support)
    if not mask.any():
        mask = support.copy()
        mask[:135] = False
    if not mask.any():
        raise ValueError('No visible cord in the initial image or its mask')
    _,lab,stats,_ = cv2.connectedComponentsWithStats(mask.astype('uint8'))
    largest = stats[1:,4].argmax()+1
    # Bridge short occlusions only for separately sizeable parts of the input
    # silhouette. Small neighboring granite flecks cannot extend the strand.
    merged = (lab==largest).astype('uint8')
    for j in np.argsort(-stats[1:,4])+1:
        if j==largest or stats[j,4]<max(65,stats[largest,4]*.045):
            continue
        material = np.argwhere((lab==j)&given)
        if len(material)<48:
            continue
        existing = np.argwhere(merged)
        dist,ids = cKDTree(existing).query(material)
        k = dist.argmin()
        if dist[k]<=24:
            cv2.line(merged,tuple(material[k,::-1]),tuple(existing[ids[k],::-1]),1,3)
            merged[lab==j] = 1
    x,y,w,h = cv2.boundingRect(merged)
    roi = np.pad(merged[y:y+h,x:x+w],4)
    roi = cv2.morphologyEx(roi,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    uv = spine(roi)+[x-4,y-4]
    dark = ((cv2.dilate(mask.astype('uint8'),np.ones((11,11),np.uint8))>0)
            & (np.max(image,axis=2)<75)).astype('uint8')
    _,labels,stats,centers = cv2.connectedComponentsWithStats(dark)
    if len(centers)>1:
        # Speckles in the granite also pass a darkness threshold. Favor a
        # substantial dark component on the strand and inside its given mask.
        overlap = np.bincount(labels[given],minlength=len(centers))[1:]
        separation = cKDTree(uv).query(centers[1:])[0]
        support = (overlap+.22*stats[1:,4])*np.exp(-.5*(separation/14.)**2)
        bead = centers[1+support.argmax()]
    else:
        bead = uv[len(uv)//4]
    return uv,np.argmin(np.linalg.norm(uv-bead,axis=1))


def initial(image,mask):
    uv,bead_pixel = centerline(image,mask)
    pixels = cumulative(uv)
    depth = CAM.project(CAM.on_plane(uv,np.full(len(uv),FLOOR+.005)),True)[1]
    uv = gaussian_filter1d(uv,2.,axis=0,mode='nearest')
    arc = cumulative(uv)
    arc /= arc[-1]
    bead_arc = arc[bead_pixel]
    length = .187
    n = 31
    target_s = np.linspace(0,length,n)
    ends = np.minimum(target_s,length-target_s)
    radius = (.00335 + .0039*np.exp(-((ends-.042)/.0064)**2)
              + .0033*np.exp(-((ends-.012)/.0059)**2) + .0022*np.exp(-(ends/.0055)**2))
    bead_radius = .01125
    ray = CAM.rays(uv)
    ray /= ray[:,2:]
    metric = max(1.,depth[bead_pixel]/CAM.f*pixels[-1]*1000)/1000
    near_end = target_s if bead_arc<.5 else length-target_s
    height_sd = np.where(near_end<.055,.0014,.0085)

    def unpack(params):
        coord = np.r_[0,params[:n-2],1]
        height = params[n-2:]
        u = linear(coord,arc,ray)
        x = CAM.eye+u*(FLOOR+height-CAM.eye[2])[:,None]
        return coord,height,x

    def residuals(params):
        coord,height,x = unpack(params)
        segment = np.diff(x,axis=0)
        lengths = np.linalg.norm(segment,axis=1)
        nut_profile = bead_radius*np.exp(-.5*(np.maximum(abs(coord-bead_arc)*metric-.004,0)/.014)**2)
        bead_s = np.interp(bead_arc,coord,np.r_[0,np.cumsum(lengths)])
        clearance = min(bead_s,lengths.sum()-bead_s)
        return np.r_[min(0,clearance-.050)/.001, (lengths-length/(n-1))/.00055,
                     np.diff(segment,axis=0).ravel()/.0016,
                     (height-np.maximum(radius,nut_profile))/height_sd,
                     np.minimum(height-nut_profile,0)/.0006,
                     (np.interp(bead_arc,coord,height)-bead_radius)/.00045,
                     np.minimum(np.diff(coord)-.001,0)*600]

    # Equidistant material samples are constrained to the observed rays. The
    # table, the nut and uniform link length resolve some of the depth ambiguity.
    u0 = np.linspace(0,1,n)
    h0 = np.maximum(radius+.001,bead_radius*np.exp(-.5*((u0-bead_arc)/.085)**2))
    lower = np.r_[np.zeros(n-2),radius]
    upper = np.r_[np.ones(n-2),np.full(n,.038)]
    fit = least_squares(residuals,np.r_[u0[1:-1],h0],bounds=(lower,upper),
                        max_nfev=100,ftol=2e-5,xtol=2e-6)
    # Locate the two stopper bulges at each end in the photograph. The
    # initial uniform-length fit supplies the search window along the rays.
    coord,_,x = unpack(fit.x)
    metric_s = cumulative(x)
    sigma = max(1., arc.size/160)
    hsv = cv2.cvtColor(image,cv2.COLOR_BGR2HSV)
    fiber = (hsv[:,:,0]>16)&(hsv[:,:,0]<43)&(hsv[:,:,1]>24)&(hsv[:,:,2]>80)
    near = cv2.dilate(mask.astype('uint8'),np.ones((13,13),'uint8'))>0
    visible = mask | (near&(cv2.GaussianBlur(fiber.astype('f'),(5,5),1.3)>.42))
    visible &= np.max(image,axis=2)>68
    sil = cv2.morphologyEx(visible.astype('uint8'),cv2.MORPH_CLOSE,np.ones((3,3),'uint8'))
    dt = cv2.distanceTransform(sil,cv2.DIST_L2,5)
    vv = cv2.remap(dt,uv[None].astype('f'),None,cv2.INTER_LINEAR).ravel()
    width = gaussian_filter1d(vv*depth/CAM.f,sigma)
    ms = np.interp(arc,coord,metric_s)
    targets,observed = [],[]
    for reverse in (False,True):
        end_s = metric_s[-1]-ms if reverse else ms
        # Simultaneous fit keeps the two maxima ordered with core between.
        inner_score = width/.0018 - .5*((end_s-.042)/.016)**2
        outer_score = width/.0018 - .5*((end_s-.012)/.011)**2
        score = inner_score[:,None]+outer_score
        gap = end_s[:,None]-end_s
        score[(gap<.018)|(gap>.055)] = -1e8
        score[(end_s<.021)|(end_s>.072),:] = -1e8
        score[:,(end_s<.002)|(end_s>.030)] = -1e8
        if score.max()<=-1e7:
            continue
        inner,outer = np.unravel_index(score.argmax(),score.shape)
        for idx,desired in [(inner,.042),(outer,.012)]:
            if width[idx]<.0042:
                continue
            targets.append(length-desired if reverse else desired)
            observed.append(arc[idx])
    if targets:
        def knot_error(params):
            coord,_,x = unpack(params)
            measured = np.interp(observed,coord,cumulative(x))
            return np.r_[residuals(params),(measured-targets)/.0036]
        fit = least_squares(knot_error,fit.x,bounds=(lower,upper),
                            max_nfev=80,ftol=2e-5,xtol=2e-6)
    coord,_,x = unpack(fit.x)
    s = cumulative(x)
    q = np.linspace(0,s[-1],max(10,round(s[-1]/.004)+1))
    bead = np.interp(bead_arc,coord,s)/q[1]
    return linear(q,s,x),np.interp(q,s,radius),float(bead),bead_radius


def fiber_spread(image, mask, xyz, radii, bead_index):
    """Infer the visible envelope of the yarn beyond the collision core."""
    from scene import unit
    uv = CAM.project(xyz)
    s = cumulative(xyz)
    bead_s = np.interp(bead_index,np.arange(len(s)),s)
    interior = (np.minimum(s,s[-1]-s)>.051) & (abs(s-bead_s)>.020)
    tangent = unit(np.gradient(xyz,axis=0))
    normal = unit(np.cross(tangent,unit(xyz-CAM.eye)))
    plus = CAM.project(xyz+radii[:,None]*normal)
    minus = CAM.project(xyz-radii[:,None]*normal)
    expected = .5*np.linalg.norm(plus-minus,axis=1)
    offset = np.arange(-20.,20.01,.5)
    strips = uv[:,None]+offset[None,:,None]*unit(plus-minus)[:,None]
    hsv = cv2.cvtColor(image,cv2.COLOR_BGR2HSV)
    dyed = (hsv[:,:,0]>18)&(hsv[:,:,0]<41)&(hsv[:,:,1]>30)&(hsv[:,:,2]>84)
    near = cv2.dilate(mask.astype('uint8'),np.ones((15,15),np.uint8))>0
    refined = mask | (near & (cv2.GaussianBlur(dyed.astype('f'),(7,7),1.4)>.52))
    observed = .5*(refined.astype('f')+mask.astype('f'))
    profile = cv2.remap(observed,strips.astype('f'),None,cv2.INTER_LINEAR)
    center = len(offset)//2
    inside = profile>.36
    left = np.logical_and.accumulate(inside[:,:center+1][:,::-1],axis=1)[:,::-1]
    right = np.logical_and.accumulate(inside[:,center:],axis=1)
    good = interior & inside[:,center] & ~left[:,0] & ~right[:,-1] & (expected>.5)
    if good.sum()<4:
        return 1.
    run = np.concatenate([left[:,:-1],right],axis=1)
    estimates = .25*(profile[good]*run[good]).sum(1)/expected[good]
    return np.clip(np.median(estimates),.89,1.15)
