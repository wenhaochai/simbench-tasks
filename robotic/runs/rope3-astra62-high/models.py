from functools import lru_cache
from pathlib import Path
import numpy as np
from scene import unit


HAND = np.load(Path(__file__).with_name('gripper.npz'))
JAW = [tuple(HAND[f'{key}{j}'] for key in 'vtc') for j in range(2)]
BODY_DATA = np.load(Path(__file__).with_name('arm.npz'))
BODY = [tuple(BODY_DATA[f'{key}{j}'] for key in 'vtc') for j in range(5)]
LIGHT = unit(np.array([-.48,-.25,1.]))
FILL = unit(np.array([.35,.85,.25]))


@lru_cache(64)
def grid_faces(n,m):
    a = np.arange((n-1)*m).reshape(n-1,m)
    b = np.roll(a,-1,axis=1)
    return np.stack([a,b,b+m,a,b+m,a+m],axis=-1).reshape(-1,3).astype('i')


def surface(points,colors):
    n,m = points.shape[:2]
    return (points.reshape(-1,3),grid_faces(n,m),
            np.broadcast_to(colors,points.shape).reshape(-1,3))


def combine(groups):
    vertices,triangles,colors = [],[],[]
    offset = 0
    for v,t,c in groups:
        vertices.append(v)
        triangles.append(t+offset)
        colors.append(c)
        offset += len(v)
    return np.vstack(vertices),np.vstack(triangles),np.vstack(colors)


def shade(normal,base):
    intensity = .71+.26*np.maximum(0,normal@LIGHT)+.085*np.maximum(0,normal@FILL)
    return np.clip(intensity[...,None]*base,0,255)


def tube(a,b,r0,r1,color,count=12,shape=1,side=None):
    """Rounded rectangular or circular tube between two points."""
    a,b = np.asarray(a),np.asarray(b)
    d = unit(b-a)
    if side is None:
        side = np.array([1,0,0]) if abs(d[0])<.8 else np.array([0,1,0])
    u = unit(side-d*(side@d))
    w = np.cross(d,u)
    theta = np.arange(count)*2*np.pi/count
    cc,ss = np.cos(theta),np.sin(theta)
    uv = np.stack([np.sign(cc)*abs(cc)**shape,np.sign(ss)*abs(ss)**shape],axis=1)

    def ring(center,radius,fraction):
        rr = np.broadcast_to(radius,(2,))
        return center + uv[:,0,None]*u*(rr[0]*fraction) + uv[:,1,None]*w*(rr[1]*fraction)

    vertices = np.array([ring(a,r0,.001),ring(a,r0,.93),ring(a+(b-a)*.035,r0,1),
                         ring(b-(b-a)*.035,r1,1),ring(b,r1,.93),ring(b,r1,.001)])
    normal = unit((np.sign(cc)*abs(cc)**(2-shape))[:,None]*u
                  +(np.sign(ss)*abs(ss)**(2-shape))[:,None]*w)
    normals = np.stack([np.tile(-d,(count,1)),unit(normal-d),normal,normal,
                        unit(normal+d),np.tile(d,(count,1))])
    return surface(vertices,shade(normals,np.array(color)))


def arm(positions,orientations,links,lateral):
    shoulder,elbow,wrist,_ = links
    radial = np.array([lateral[1],-lateral[0],0.])
    up = np.array([0.,0.,1.])
    origins = [shoulder-radial*.0306-up*.119,shoulder,elbow,positions[0]]
    axes = [np.stack([radial,lateral,up],axis=1)]
    for start,end in [(shoulder,elbow),(elbow,wrist)]:
        forward = unit(end-start)
        axes.append(np.stack([forward,lateral,np.cross(forward,lateral)],axis=1))
    axes.append(orientations[0])
    groups = [(v@R.T+o,t,c) for (v,t,c),o,R in zip(BODY[1:],origins,axes)]
    # Shoulder servo and its pivot bridge the two side cheeks.
    anchor = shoulder-up*.030
    groups.append(tube(anchor,shoulder+up*.004,[.019,.019],[.019,.019],[42,39,37],16,.22,lateral))
    for sign in [-1,1]:
        offset = lateral*(.0205*sign)
        groups.append(tube(anchor+offset,shoulder+offset,[.003,.020],[.003,.015],
                           [207,207,205],14,.46,lateral))
    for j,(v,t,c) in enumerate(JAW):
        groups.append((v@orientations[j].T+positions[j],t,c))
    return combine(groups)


def base_model():
    return BODY[0]


def fringe(end, tangent, normal, side, color, spread_scale):
    # Individual pieces of the twisted bundle splay out where it has been cut.
    strand_count, stations, sides = 29, 9, 7
    j = np.arange(strand_count)
    theta = j*2.39996323
    rho = np.sqrt((j+.4)/strand_count)
    t = np.linspace(0.,1.,stations)[None,:]
    angle = theta[:,None] + (.7+.25*np.sin(1.7*theta))[:,None]*t
    offset = np.cos(angle)[:,:,None]*normal + np.sin(angle)[:,:,None]*side
    spread = spread_scale*rho[:,None]*(.0028 + .0036*t**.85)
    length = .0099 + .0023*np.sin(theta*2.21) + .0008*np.cos(theta*3.4)
    centers = end + (length[:,None]*t-.0044)[:,:,None]*tangent + spread[:,:,None]*offset
    az = np.arange(sides)*2*np.pi/sides
    directions = np.cos(az)[None,:,None]*normal + np.sin(az)[None,:,None]*side
    thick = spread_scale*(.00154+.00023*np.cos(theta))[:,None]*(1-.16*t-.60*t**8)
    points = centers[:,:,None,:]+thick[:,:,None,None]*directions[:,None,:,:]
    c = shade(directions,color)
    colors = np.broadcast_to(c[:,None,:,:],points.shape)*(.99+.065*np.cos(theta*1.72))[:,None,None,None]
    faces = grid_faces(stations,sides)[None,:,:] + j[:,None,None]*stations*sides
    return points.reshape(-1,3),faces.reshape(-1,3),colors.reshape(-1,3)


def rope_mesh(x, radii, material_normal, color, spread_scale):
    length = np.r_[0.,np.cumsum(np.linalg.norm(np.diff(x,axis=0),axis=1))]
    s = np.linspace(0.,length[-1],max(24,3*(len(x)-1)+1))
    def sample(a):
        return np.stack([np.interp(s,length,c) for c in a.T],axis=1)
    path = sample(x)
    tangent = unit(np.gradient(path,axis=0))
    normal = sample(material_normal)
    normal = unit(normal - tangent*np.sum(normal*tangent,axis=1)[:,None])
    side = np.cross(tangent,normal)
    angle = np.arange(18)*2*np.pi/18
    base = np.array([133.,178.,186.]) if color is None else color

    def yarn(centers,n,b,radius,phase,tint=1.):
        directions = n[:,None]*np.cos(angle)[None,:,None]+b[:,None]*np.sin(angle)[None,:,None]
        weave = np.cos(3*angle+phase[:,None])
        radius = spread_scale*np.broadcast_to(radius,(len(n),))
        points = centers[:,None] + directions*(radius[:,None]*(1+.052*weave))[:,:,None]
        colors = shade(directions,base*(tint*(.978+.071*weave))[:,:,None])
        return surface(points,colors)

    radius = np.interp(s,length,radii)
    groups = [yarn(path,normal,side,np.minimum(radius,.0037),s*1990)]
    # A stopper has a crossing and return of the yarn around its core. Its
    # collision envelope is the corresponding thickened region of the rod.
    for reverse in (False,True):
        ends = length[-1]-s if reverse else s
        for lo,hi,half in ((.005,.023,.0048),(.024,.054,.0072)):
            window = np.flatnonzero((ends>=lo)&(ends<hi))
            k = window[np.argmax(radius[window])]
            local = np.linspace(-1,1,30)
            pos = np.clip(s[k]+local*half,0,length[-1])
            def at_knot(a):
                return np.stack([np.interp(pos,s,c) for c in a.T],axis=1)
            n,b,d = unit(at_knot(normal)),unit(at_knot(side)),unit(at_knot(tangent))
            phase = 1.65*np.pi*local + (.7 if reverse else .28)
            radial = np.cos(phase)[:,None]*n + np.sin(phase)[:,None]*b
            profile = np.cos(np.pi*.5*local)**.5
            centers = at_knot(path) + radial*(profile*(radius[k]-.0023))[:,None]
            centers += d*(.0017*np.sin(phase*2))[:,None]
            tt = unit(np.gradient(centers,axis=0))
            nn = unit(radial-tt*np.sum(tt*radial,axis=1)[:,None])
            groups.append(yarn(centers,nn,np.cross(tt,nn),.0030,local*13,.97))
        k = -1 if reverse else 0
        outward = tangent[k] if reverse else -tangent[k]
        groups.append(fringe(x[k],outward,normal[k],side[k],base,spread_scale))
    return combine(groups)


def nut_mesh(center,axis,up,side,radius):
    # Twelve outline vertices give each flat of the hex nut a corner bevel.
    vertices = []
    for j in range(6):
        a = np.array([np.cos(j*np.pi/3),np.sin(j*np.pi/3)])
        b = np.array([np.cos((j+1)*np.pi/3),np.sin((j+1)*np.pi/3)])
        vertices.extend((.975*a+.025*b,.025*a+.975*b))
    outline = np.array(vertices)
    outer = outline[:,:1]*up + outline[:,1:]*side
    groups = []
    # Profiles from the negative end through the bore and back along the outer flats.
    profile = [(-.0035,1.,0),(.0035,1.,0),(.0048,.89,.6),(.0048,.51,1.),
               (.0037,.46,-.5),(-.0037,.46,-.5),(-.0048,.51,-1.),
               (-.0048,.89,-1.),(-.0035,1.,-.6)]
    for j in range(len(outer)):
        pair = outer[[j,(j+1)%len(outer)]]
        face = unit(pair.mean(0))
        rings,colors = [],[]
        tint = .95 + .06*np.cos(3.91*j)
        for z,r,cap in profile:
            rings.append(center+pair*(radius*r)+axis*z)
            norm = np.sign(cap)*axis if abs(cap)==1 else unit(face+cap*axis)
            if r<=.51:
                norm = unit(-face+np.sign(z)*axis*.32)
            highlight = 12*max(0.,norm@LIGHT)**7
            color = tint*shade(norm,np.array([39.,42.,43.]))+highlight
            if r<.50:
                color *= .62
            colors.extend([color,color])
        q = 2*np.arange(len(profile)-1)
        tris = np.stack([q,q+1,q+2,q+1,q+3,q+2],axis=1).reshape(-1,3)
        groups.append((np.stack(rings).reshape(-1,3),tris,np.array(colors)))
    return combine(groups)
