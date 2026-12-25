import cv2 as cv
import numpy as np
from scipy.ndimage import gaussian_filter1d
from geometry import CAM, normalize
from mesh import quadmesh, triangles


class RibbonSurface:
    """A material-space surface on the three simulated rails of the ribbon."""

    def __init__(self, rest, mask, first):
        n=len(rest)
        # Smooth through the material sections with a periodic cubic spline.
        samples=np.arange(n*5)/5
        self.indices=(np.floor(samples).astype(int)[:,None]+[-1,0,1,2])%n
        t=samples%1
        self.weights=np.column_stack([-.5*t*(1-t)**2,1-2.5*t*t+1.5*t**3,
            .5*t+2*t*t-1.5*t**3,-.5*t*t*(1-t)])
        p=self.refine(rest)
        c=CAM.project(p[:,1])
        uv=CAM.project(p)
        tang=normalize(np.roll(c,-1,0)-np.roll(c,1,0))
        normal=tang[:,[1,0]]*[1,-1]
        along,across,face=self.frame(p)
        # Fit the hems to the two observed edges. All fitted offsets are kept
        # in the local material frame and travel with the corresponding fibres.
        dr=np.arange(-22.,22.1,.5)
        q=c[:,None]+normal[:,None]*dr[None,:,None]
        samples=cv.remap(mask.astype('float32'),q[:,:,0].astype('float32'),q[:,:,1].astype('float32'),cv.INTER_LINEAR)
        observed=np.column_stack([np.where(samples>.48,dr[None],30).min(1),np.where(samples>.48,dr[None],-30).max(1)])
        edges=((uv[:,[0,2]]-c[:,None])*normal[:,None]).sum(2)
        sort=np.argsort(edges,axis=1)
        jac=np.stack([((CAM.project(p[:,1]+a*.001)-c)*normal).sum(1) for a in [across,face]],axis=1)
        self.offset=np.zeros((len(c),2,2))
        spread=.58*np.abs(jac[:,1])
        valid=observed[:,1]>observed[:,0]
        for k in range(2):
            sign=2*k-1
            edge=sort[:,k]
            ind=np.arange(len(c))
            delta=observed[:,k]-edges[ind,edge]-sign*spread
            strength=np.array([1.,.37])
            coef=.001*jac*strength/((jac**2*strength).sum(1)[:,None]+.20)
            shift=coef*np.where(valid,np.clip(delta,-5.5,7.5),0)[:,None]
            self.offset[ind,edge]=np.clip(shift,[-.0032,-.0018],[.0032,.0018])
        self.offset=gaussian_filter1d(self.offset,.85,axis=0,mode='wrap')
        self.fractions=np.linspace(0,1,7)
        m=len(self.fractions)
        self.faces=quadmesh(len(c),2*m+1,True)
        # Estimate diffuse colour at interior material points. Regularise the
        # samples nearest the dark fixture using an eroded input silhouette.
        q=(uv[:,0,None]*(1-self.fractions[None,:,None])+uv[:,2,None]*self.fractions[None,:,None]).astype('float32')
        interior=cv.erode(mask.astype('uint8'),np.ones((3,3),np.uint8))
        mat=cv.remap(first,q[:,:,0],q[:,:,1],cv.INTER_LINEAR).astype(float)
        valid=cv.remap(interior,q[:,:,0],q[:,:,1],cv.INTER_NEAREST)>0
        median=np.median(first[interior>0],axis=0) if np.any(interior) else np.array([252.,250.,217.])
        median=np.clip(median,[205,196,173],[255,255,250])
        mat=np.where(valid[:,:,None],np.clip(mat,median-30,median+28),median)
        rng=np.random.default_rng(7812)
        weave=rng.normal(0,1.9,mat.shape[:2])
        self.color=.45*mat+.55*median+weave[:,:,None]
        self.phase=np.arange(len(c))*2*np.pi/len(c)
        self.light=normalize(np.array([-.53,-.34,.87]))
        self.root_indices=np.empty(0,int)
        self.fit_threads(rest,mask,first)

    def fit_threads(self,rest,mask,first):
        # Isolate narrow tufts that project beyond the fitted, continuous hems.
        # Store their geometry in a local frame of the material at the root.
        v,f,c=self.mesh(rest)
        dep=np.full(mask.shape,1000,np.float32)
        ids=np.zeros(mask.shape,np.uint8)
        triangles(CAM,dep,ids,None,1,v,f)
        expanded=cv.dilate(ids,np.ones((3,3),np.uint8))
        near=cv.distanceTransform((~mask).astype('uint8'),cv.DIST_L2,5)<11
        blue,green,red=first.astype(float).transpose(2,0,1)
        yarn=near & (green>124) & (blue>147) & (green>blue*.72) & (red<green*1.04)
        count,components=cv.connectedComponents((yarn|mask).astype('uint8'))
        attached=np.zeros(count,bool)
        attached[np.unique(components[mask])]=True
        attached[0]=False
        extra=(attached[components] & (expanded==0)).astype('uint8')
        num,lab,stats,_=cv.connectedComponentsWithStats(extra)
        p=self.refine(rest)
        t,w,n=self.frame(p)
        edge=p[:,[0,2]]+w[:,None]*self.offset[:,:,0:1]+n[:,None]*self.offset[:,:,1:2]
        uv=CAM.project(edge)
        roots=[]
        sides=[]
        local_points=[]
        faces=[]
        for label in range(1,num):
            x,y,bx,by,area=stats[label]
            if area<3 or area>75 or max(bx,by)>29:
                continue
            points=np.argwhere(lab[y:y+by,x:x+bx]==label)[:,::-1]+[x,y]
            nearest=np.linalg.norm(uv-points.mean(0),axis=2)
            k,side=np.unravel_index(np.argmin(nearest),nearest.shape)
            origin=uv[k,side]
            d=points-origin
            length=np.linalg.norm(d,axis=1)
            tip=d[np.argmax(length)]
            length=length.max()
            if length<3.5 or length>23 or area/length>4.1:
                continue
            u=tip/length
            normal=np.array([-u[1],u[0]])
            sx=d@u
            sy=d@normal
            # Invert the local projection. Give most of the lateral motion to
            # the tangent plane of the textile, leaving slack for a curled yarn.
            basis=np.stack([t[k],w[k],n[k]])
            jac=(CAM.project(edge[k,side]+.001*basis)-origin).T
            stiffness=np.diag([1.,1.,.46])
            inverse=.001*stiffness@jac.T@np.linalg.inv(jac@stiffness@jac.T+.07*np.eye(2))
            world=[]
            for fraction in [0.,.36,.72,1.]:
                band=abs(sx-length*fraction)<max(2.,length*.21)
                offset=np.median(sy[band]) if np.any(band) and fraction<1 and fraction>0 else 0.
                world.append(inverse@(fraction*tip+normal*offset))
            world=np.array(world)
            tan=normalize(np.gradient(world,axis=0))
            right=normalize(np.cross(tan,[.42,-.61,.81]))
            other=np.cross(tan,right)
            radius=np.clip(.00024+.00012*area/length,.00024,.00065)*np.array([1.04,.91,.69,.20])
            phi=np.arange(5)*2*np.pi/5
            tube=world[:,None]+radius[:,None,None]*(right[:,None]*np.cos(phi)[None,:,None]+other[:,None]*np.sin(phi)[None,:,None])
            rings=np.arange(20).reshape(4,5)
            ia=rings[:-1].ravel()
            ib=np.roll(rings[:-1],-1,1).ravel()
            faces.append(np.vstack([np.stack([ia,ib,ia+5],1),np.stack([ib,ib+5,ia+5],1)])+len(local_points)*20)
            roots.append(k)
            sides.append(side)
            local_points.append(tube.reshape(20,3))
        if roots:
            self.root_indices=np.array(roots)
            self.root_sides=np.array(sides)
            self.thread_points=np.array(local_points)
            self.thread_faces=np.vstack(faces)


    def refine(self,p):
        return np.einsum('ij,ijkd->ikd',self.weights,p[self.indices])

    @staticmethod
    def frame(p):
        tangent=normalize(np.roll(p[:,1],-1,0)-np.roll(p[:,1],1,0))
        across=normalize(p[:,2]-p[:,0])
        face=normalize(np.cross(tangent,across))
        return tangent,across,face

    def mesh(self,state):
        p=self.refine(state)
        along,across,face=self.frame(p)
        edges=p[:,[0,2]]+across[:,None]*self.offset[:,:,0:1]+face[:,None]*self.offset[:,:,1:2]
        u=self.fractions[None,:,None]
        q=edges[:,:1]*(1-u)+edges[:,1:] * u
        q+=4*u*(1-u)*(p[:,1:2]-(p[:,:1]+p[:,2:])*.5)
        # Rounded selvages and a slight uneven weave through the thickness.
        thick=(.00048+.00026*np.sin(self.fractions*np.pi))[None,:,None]
        pleat=.00014*np.sin(self.phase[:,None]*29+self.fractions[None,:]*9)*np.sin(self.fractions[None,:]*np.pi)
        q+=face[:,None]*pleat[:,:,None]
        front=q+thick*face[:,None]
        back=q-thick*face[:,None]
        vertices=np.concatenate([front,back[:,::-1],front[:,:1]],axis=1)
        n=normalize(np.cross(np.roll(q,-1,0)-np.roll(q,1,0),np.gradient(q,axis=1)))
        light=n@self.light
        l1=.94+.08*np.maximum(light,0)
        l2=.94+.08*np.maximum(-light,0)
        c1=self.color*l1[:,:,None]
        c2=self.color*l2[:,:,None]
        color=np.concatenate([c1,c2[:,::-1],c1[:,:1]],axis=1)
        vertices=vertices.reshape(-1,3)
        color=color.reshape(-1,3)
        faces=self.faces
        if len(self.root_indices):
            k=self.root_indices
            s=self.root_sides
            frame=np.stack([along[k],across[k],face[k]],1)
            hair=self.thread_points@frame+edges[k,s,None,:]
            hair_col=self.color[k,s*(len(self.fractions)-1)]
            fiber_colors=np.broadcast_to(hair_col[:,None,:]*.985,hair.shape)
            faces=np.concatenate([faces,self.thread_faces+len(vertices)])
            vertices=np.concatenate([vertices,hair.reshape(-1,3)])
            color=np.concatenate([color,fiber_colors.reshape(-1,3)])
        return vertices,faces,color
