"""Estimate diffuse light from the known sphere in the supplied initial image."""
import cv2
import numpy as np
from scipy.optimize import least_squares

from scene import CAM, EYE, FOCAL, PP


def sphere_normals(x, y, axes, eye, center, radius, focal, principal):
    rays = np.stack([(x-principal[0])/focal, (y-principal[1])/focal, np.ones_like(x)], axis=-1) @ axes
    rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
    relative = center - eye
    axial = rays @ relative
    near = axial - np.sqrt(np.maximum(0., axial*axial + radius*radius - relative@relative))
    normal = rays*near[:,None] - relative
    return normal / np.maximum(1.e-9, np.linalg.norm(normal, axis=-1, keepdims=True))


class SphereLight:
    def __init__(self, first, mask, center, radius):
        interior = cv2.erode(mask.astype('uint8'), np.ones((5,5),np.uint8)) > 0
        y,x = np.nonzero(interior)
        normal = sphere_normals(x,y,CAM,EYE,center,radius,FOCAL,PP)
        observed = first[y,x].astype(float)
        self.radius = radius
        # Broad source plus sky fill. The fitted colors are in camera BGR space.
        initial = np.array([.51,.38,.77, .12, 19,74,96, 4,145,181, 3,8,9])
        lower = [-1,-1,.18, .02, 0,0,0, 0,0,0, -48,-48,-48]
        upper = [1,1,1, .75, 230,230,230, 340,340,340, 85,85,85]

        def residual(params):
            rgb = self.color(normal, params)
            return np.r_[(np.clip(rgb,0,255)-observed).ravel(),
                         50*(np.linalg.norm(params[:3])-1), (params[10:]-initial[10:])*.35]

        self.params = initial
        if len(normal) >= 20:
            self.params = least_squares(residual, initial, bounds=(lower,upper),
                                        loss='soft_l1',f_scale=4.,max_nfev=55).x
        self.direction = self.params[:3]/np.linalg.norm(self.params[:3])

    @staticmethod
    def color(normal, params):
        incidence = normal @ (params[:3]/np.linalg.norm(params[:3]))
        diffuse = .5*(incidence + np.sqrt(incidence**2 + params[3]**2))
        return params[4:7] + diffuse[:,None]*params[7:10] + normal[:,2:3]*params[10:13]

    def fingers(self,model):
        # Approximate each finger or palm by small overlapping occluding spheres.
        # The positions are evaluated on the current link transforms in both views.
        import mujoco as mj
        bodies,offsets,radii = [],[],[]
        for body in range(1,model.nbody):
            name = model.body(body).name
            if not name.startswith(('left','right')) or 'grippad' in name or name.endswith('arm'):
                continue
            g = model.body_geomadr[body]
            if g<0 or model.geom_type[g] != mj.mjtGeom.mjGEOM_ELLIPSOID:
                continue
            size = model.geom_size[g].copy()
            order = np.argsort(size)
            radius = .93*np.sqrt(size[order[0]]*size[order[1]])
            length = max(0.,size[order[2]]-radius)
            count = int(np.ceil(length/max(.004,radius)))+1
            for distance in np.linspace(-length,length,count):
                offset = model.geom_pos[g].copy()
                offset[order[2]] += distance
                offsets.append(offset)
                bodies.append(body)
                radii.append(radius)
        self.bodies = np.array(bodies)
        self.offsets = np.array(offsets)
        self.radii = np.array(radii)

    def paint(self, image, ids, ball, data, camera, center, focal):
        y,x = np.where(ids == ball)
        if not len(y):
            return
        axes = data.cam_xmat[camera].reshape(3,3).T * np.array([[1],[-1],[-1]])
        n = sphere_normals(x+.5,y+.5,axes,data.cam_xpos[camera],center,self.radius,focal,[320,240])
        origins = data.xpos[self.bodies]+np.einsum('nij,nj->ni',data.xmat[self.bodies].reshape(-1,3,3),self.offsets)
        delta = origins-center
        nearby = np.sum(delta**2,axis=1) < (.085+self.radii)**2
        ambient = np.ones(len(x))
        source = np.ones(len(x))
        points = center+n*self.radius
        for origin,rad in zip(origins[nearby],self.radii[nearby]):
            ray = origin-points
            distance = np.maximum(rad,np.linalg.norm(ray,axis=1))
            cosine = np.sum(n*ray,axis=1)/distance
            ambient *= 1-.80*np.maximum(0.,cosine)*(rad/distance)**2
            along = ray@self.direction
            transverse = np.sqrt(np.maximum(0.,np.sum(ray*ray,axis=1)-along*along))
            spread = .002+.23*np.maximum(.0,along)
            block = np.clip(.5+(rad-transverse)/(2*spread),0,1)*(along>0)
            source = np.minimum(source,1-block)
        params = self.params
        fill = params[4:7]+n[:,2:3]*params[10:13]
        direct = self.color(n,params)-fill
        rgb = fill*(.40+.60*ambient[:,None])+direct*(.37+.63*source[:,None])
        image[y,x] = np.clip(rgb,0,255).astype(np.uint8)
