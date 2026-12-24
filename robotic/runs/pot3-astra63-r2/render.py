"""Small CPU triangle renderer shared by the object IDs and the two cameras."""
import numpy as np
import cv2
from shapes import moving, unit
from kitchen import kitchen_mesh
from scene import KITCHEN, Camera, cam, hand, DEPTH


def look_at(eye, target, f, n):
    eye=np.array(eye); z=unit(target-eye);x=unit(np.cross(z,[0.,0.,1.]))
    r=np.stack([x,np.cross(z,x),z])
    return Camera(r,-r@eye,[f,f],[(n-1)/2]*2,size=n)


novel=look_at([-1.3,-7.44,5.7],np.array([3.08,2.68,.76]),810,480)


def ranges(lo,hi):
    """Indices and values of concatenated inclusive integer intervals."""
    count=np.maximum(hi-lo+1,0)
    ids=np.repeat(np.arange(count.size,dtype=np.int32),count)
    values=np.arange(len(ids),dtype=np.int32)+(lo-np.cumsum(count,dtype=np.int32)+count)[ids]
    return ids,values


def project_mesh(mesh,camera,ss):
    z=mesh.v@camera.R[2]+camera.t[2]
    # Reject faces behind the eye or closer than the near plane before
    # converting screen coordinates to integer span bounds.
    near=(z<.08).any(axis=1)
    safe=mesh.v.copy()
    safe[near]=camera.eye+camera.R[2]
    p=(camera.image(safe)+.5)*ss-.5
    z[near]=-1.
    return p,1./z


def visible(p,iz,n,depth):
    """Scan-convert triangles; return winning flat pixel indices, faces and
    perspective-correct barycentric weights. `depth` is a reciprocal z-buffer.
    """
    # Sort the three screen-space endpoints vertically, then interpolate
    # x along the long and short edges to generate spans, not bounding boxes.
    ix=np.argsort(p[:,:,1],axis=1)
    y=np.take_along_axis(p[:,:,1],ix,axis=1)
    x=np.take_along_axis(p[:,:,0],ix,axis=1)
    lo=np.maximum(0,np.ceil(y[:,0]).astype(np.int32)); hi=np.minimum(n-1,np.floor(y[:,2]).astype(np.int32))
    hi[(np.min(iz,axis=1)<=0)|(y[:,2]-y[:,0]<1e-7)]=-1
    tri,yy=ranges(lo,hi)
    a=(yy-y[tri,0])/(y[tri,2]-y[tri,0])
    xl=x[tri,0]+a*(x[tri,2]-x[tri,0])
    s=(yy>=y[tri,1]).astype(np.int32)
    b=(yy-y[tri,s])/np.maximum(1e-10,y[tri,s+1]-y[tri,s])
    xr=x[tri,s]+b*(x[tri,s+1]-x[tri,s])
    lo=np.maximum(0,np.ceil(np.minimum(xl,xr)).astype(np.int32));hi=np.minimum(n-1,np.floor(np.maximum(xl,xr)).astype(np.int32))
    hi[np.abs(xl-xr)<1e-8]=-1
    k,xx=ranges(lo,hi)
    pix=yy[k]*n+xx
    u=(xx-xl[k])/(xr[k]-xl[k])
    mid=s[k]
    bw=np.column_stack([(1-a[k])*(1-u)+(1-mid)*u*(1-b[k]), u*np.where(mid,1-b[k],b[k]), a[k]*(1-u)+mid*u*b[k]])
    tri=tri[k]
    inv=np.argsort(ix,axis=1)
    w=np.take_along_axis(bw,inv[tri],axis=1)*iz[tri]
    d=w.sum(axis=1)
    keep=d>depth[pix]
    d=d[keep];w=w[keep];tri=tri[keep];pix=pix[keep]
    np.maximum.at(depth,pix,d)
    hit=d==depth[pix]
    return pix[hit],tri[hit],w[hit]/d[hit,None]


def interpolate(x,t,w):
    return np.einsum('ij,ijk->ik',w,x[t])


def light(mesh,camera,pix,tri,w):
    """Two broad studio lights, ambient bounce and brushed metal highlights."""
    v=interpolate(mesh.v,tri,w)
    normal=unit(interpolate(mesh.n,tri,w))
    view=unit(camera.eye-v)
    dot=lambda a,b:np.einsum('ij,ij->i',a,b)
    nd=dot(view,normal)
    normal[nd<0]*=-1
    nd=np.abs(nd)
    base=mesh.rgb[tri]
    gloss=mesh.gloss[tri]
    L=unit(np.array([3.,-5.,8.])-v)
    rim=unit(np.array([7.,4.,5.5])-v)
    fill=unit(np.array([-.7,-.8,.12]))
    hemi=normal[:,2]*.06
    brightness=.597+hemi+.318*np.maximum(0,dot(normal,L))+.276*nd+.115*np.maximum(0,normal@fill)
    brightness+=.107*np.maximum(0,dot(normal,rim))
    spec=np.maximum(0,dot(unit(view+L),normal))**38
    spec+=.76*np.maximum(0,dot(unit(view+rim),normal))**60
    spec+=.25*(1-nd)**3
    # Slender highlights from two extended reflectors. A vertically
    # elongated light is particularly visible on the silver wrist.
    reflection=2*normal*nd[:,None]-view
    gloss_line=np.exp(-((reflection[:,0]+.44)/.14)**2-((reflection[:,1]+.87)/.4)**2)
    spec+=.87*gloss_line
    spec+=.55*np.exp(-((reflection[:,0]-.67)/.085)**2-((reflection[:,1]+.74)/.4)**2)
    colors=base*brightness[:,None]+(spec*gloss*155.)[:,None]
    return v,colors


def background(n):
    # Cool neutral cyclorama, with a soft patch of reflected light.
    y,x=np.indices((n,n),np.float32)/n
    a=22.*np.exp(-((x-.63)**2/.14+(y+.17)**2/.08))-12.*y
    return np.array([50.,61.,67.])+a[:,:,None]


def static_shading(v,rgb,group):
    x,y,z=(v@KITCHEN).T
    # Nonuniform illumination, side wall and rear of counter in shadow.
    intensity=1.017-.073*(y-1.)-.26*np.exp(-.5*((x-.43)/.69)**2)
    intensity-=.38*np.exp(-((x-5.46)**2+(y-4.31)**2)/.155)
    intensity-=.11*np.exp(-((x-5.78)**2+(y-4.48)**2)/.44)
    wood=group==3
    grain=np.sin(43*y+.59*np.sin(3*x))+.4*np.sin(125*y+1.67*np.sin(3*x))
    rgb[wood]*=(intensity[wood]+grain[wood]*.009)[:,None]
    # Faint reflections on the flat black glass of the stove.
    hob=group==5
    rgb[hob]*=intensity[hob,None]
    rgb[hob]+=np.maximum(0,1.87-x[hob,None])*np.array([29.,21.,14.])
    rgb[hob]+=(14.*np.exp(-((x[hob]-1.37)/.32)**2))[:,None]
    sink=group==4
    rgb[sink]*=(.85-.17*np.clip(-z[sink]/DEPTH,0,1))[:,None]
    rgb[sink]+=np.exp(-((x[sink]-5.28)**2/1.1+((z[sink]+.54)/.071)**2+.35*(y[sink]-3.5)**2))[:,None]*[90.,91.,96.]
    rgb[group==6]*=.945
    cab=group==0
    a=1.006-.178*np.exp(-((x-.26)/.46)**2)-.09*np.exp(-((x-6.8)/.49)**2)
    a-=.26*np.exp(-((z+.149)/.075)**2)
    a-=.40*(y>1.26)*(z<0)*np.clip((y-1.26)*1.85,0,1)
    for xc in [2.08,5.146]:
        a-=.25*np.exp(-((np.maximum(0,np.abs(x-xc)-.56)/.12)**2+((z+1.088)/.11)**2))
    rgb[cab]*=a[cab,None]
    # Light wood side panels. The left panel is bright near the work surface.
    upright=cab&(z>0)
    glow=17*np.exp(-z[upright]**2/.46)+10*np.cos(2*y[upright]-.8*z[upright])
    grain=1.7*np.sin(y[upright]*37+np.sin(z[upright]*6))
    rgb[upright]+=np.column_stack([glow+grain]*3)+[13,12,11]
    side=cab&(x>6.7)&(z<0)
    rgb[side]+=np.column_stack([12+4*np.sin(22*y[side]+.1*z[side])]*3)
    return np.clip(rgb,0,255)


def camera_plate(first,mask,synthetic):
    """Use the given photo where it sees fixed scenery. The initially
    obscured stove and upper left are supplied by the 3-D reconstruction.
    """
    n=synthetic.shape[0]
    y,x=np.indices((224,224))
    # Erase the initial pot, its shadow and the starting arm. Replace the
    # entire glass plate (so both burners remain continuous under the pot).
    region=cv2.dilate(mask.astype(np.uint8),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(13,13)))
    region[(x<54)&(y<81)]=1
    cv2.fillConvexPoly(region,np.int32([[12,94],[54,65],[114,71],[81,103]]),1)
    alpha=cv2.GaussianBlur(region.astype(np.float32),(7,7),1.1)
    rgb=cv2.resize(first[:,:,::-1],(n,n),interpolation=cv2.INTER_CUBIC)
    a=cv2.resize(alpha,(n,n))[:,:,None]
    synthetic=cv2.GaussianBlur(synthetic.astype(np.float32),(0,0),.66*n/224.)
    return rgb*(1-a)+synthetic*a


class View:
    def __init__(self, camera, kitchen, ss=2, photo=None, mask=None, render=True):
        self.camera,self.ss,self.render=camera,ss,render
        self.n=n=camera.size*ss
        self.depth=np.zeros(n*n)
        self.group=np.full(n*n,-1,np.int16)
        pix,t,w=visible(*project_mesh(kitchen,camera,ss),n,self.depth)
        self.group[pix]=kitchen.id[t]
        if not render:return
        static=background(n).reshape(-1,3)
        v,rgb=light(kitchen,camera,pix,t,w)
        static[pix]=static_shading(v,rgb,kitchen.id[t])
        self.use_plate=photo is not None
        if self.use_plate:
            static=camera_plate(photo,mask,static.reshape(n,n,3)).reshape(-1,3)
        self.base=static.astype(np.float32)
        idx=np.isin(kitchen.id[t],[3,4,5])
        self.surface=pix[idx];self.xyz=v[idx]

    def shadows(self, frame, pos, robot):
        # Soft shadows and local occlusion on the three receiving surfaces,
        # evaluated at the visible world point (including the sink floor).
        tip,_,_=hand.pose(robot)
        x,y,z=self.xyz.T
        dz=np.maximum(.0,pos[2]-.26-z)
        u=x-pos[0]-.06*dz; v=y-pos[1]-.31*dz
        r=np.sqrt(u*u+v*v)
        pot=.54/(1+np.exp(np.clip((r-.558)/(.041+.074*dz),-30,30)))
        pot+=.13*np.exp(-((r-.514)/(.112+.05*dz))**2-dz*5)
        pot*=np.clip((pos[2]+.48-z)/.4,0,1)
        bowl=self.group[self.surface]==4
        pot[bowl]=np.minimum(.61,pot[bowl]+.15*np.exp(-r[bowl]**2/1.5))
        hz=np.maximum(0,tip[2]+.89-z)
        arm=.35*np.exp(-((x-tip[0]-.09*hz)**2+(y-tip[1]-.12*hz)**2)/(.36+.28*hz))
        # Diffuse fill limits contrast on dark glass.
        factor=((1-pot)*(1-arm))[:,None]
        floor=np.minimum(frame[self.surface],np.array([33.,39.,46.]))
        frame[self.surface]=floor+(frame[self.surface]-floor)*factor

    def draw(self, mesh, pos, robot, get_mask=False):
        n=self.n
        depth=self.depth.copy()
        pix,t,w=visible(*project_mesh(mesh,self.camera,self.ss),n,depth)
        mask=None
        if get_mask:
            indices=np.zeros(n*n,np.uint8)
            indices[pix]=mesh.id[t]==1
            coverage=cv2.resize(indices.reshape(n,n).astype(np.float32),(224,224),interpolation=cv2.INTER_AREA)
            mask=coverage>=.5
        if not self.render: return mask,None
        rgb=self.base.copy()
        self.shadows(rgb,pos,robot)
        v,c=light(mesh,self.camera,pix,t,w)
        ispot=mesh.id[t]==1
        h=v[ispot,2]
        # Ambient occlusion in the bowl, light reflected by the countertop,
        # and the shadow of the wrist. Use a separate fill for the basin.
        tip,_,_=hand.pose(robot)
        xy=v[ispot,:2]
        shadow=np.exp(-np.sum((xy-tip[:2])**2,axis=1)/.40)
        inside=mesh.rgb[t[ispot],0] < 105
        in_sink=np.clip((.09-h)/.40,0,1)
        depth=np.clip((pos[2]+.27-h)/.36,0,1)
        lightness=1.035-.14*shadow-.17*in_sink
        lightness*=np.where(inside,1.-(.10+.30*depth)*(1.-in_sink),1.)
        # The elevated white housing shades the interior from the key
        # light. The outer wall picks up more blue from the steel sink.
        overhead=np.exp(-np.sum((pos[:2]-tip[:2])**2)/1.42)
        steel=np.clip((xy[:,0]-3.68)/.91,0.,1.)
        c[ispot]*=lightness[:,None]
        fill=np.exp(-((xy[:,0]-3.34)**2/.79+(xy[:,1]-2.26)**2/1.44))
        c[ispot]+=fill[:,None]*[22.,18.,12.]
        c[ispot]+=np.exp(-np.sum((xy-[1.95,3.72])**2,axis=1)/.73)[:,None]*[8.,9.,9.]
        c[ispot]+=((1.-overhead)*fill*inside)[:,None]*[34.,32.,25.]
        c[ispot]*=np.where(inside[:,None], [0.915,0.956,0.967], [0.902,0.925,0.942])
        c[ispot]+=((~inside)*steel)[:,None]*[-6.,-1.,4.]
        c[~ispot]*=np.clip(.898+.043*(v[~ispot,0]-2.2)/2.,.845,.977)[:,None]
        if self.use_plate:
            c[~ispot]+=np.array([-2.,2.,5.])
        rgb[pix]=np.clip(c,0,255)
        rgb=rgb.reshape(n,n,3)
        size=self.camera.size
        if self.use_plate:
            # Modest lens blur on rendered objects only; the plate is a
            # photograph and already includes the original blur kernel.
            alpha=np.zeros(n*n,np.float32);alpha[pix]=1.
            alpha=cv2.GaussianBlur(alpha.reshape(n,n),(0,0),1.4*self.ss)
            alpha=np.clip(3.2*alpha,0,1)[:,:,None]
            rgb+=alpha*(cv2.GaussianBlur(rgb,(0,0),.62*self.ss)-rgb)
        rgb=cv2.resize(rgb,(size,size),interpolation=cv2.INTER_AREA)
        return mask,np.uint8(np.clip(rgb+.5,0,255))


def views(first,mask,render):
    kitchen=kitchen_mesh()
    main=View(cam,kitchen,ss=3,photo=first,mask=mask,render=render)
    second=View(novel,kitchen,ss=2) if render else None
    return main,second
