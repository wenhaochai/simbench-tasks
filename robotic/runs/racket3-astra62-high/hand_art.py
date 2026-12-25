import numpy as np

from appearance import mesh
from physics import el
from hands import PALM_RADII, PALM_SCREWS


SHELL = (.76, .755, .735)
JOINT = (.13, .14, .15)
PAD = (.095, .101, .107)
METAL = (.39, .405, .405)


def molded_shell(asset, body, assets, name, center, dims, color, exponent=.52, taper=.0):
    """Closed, beveled rectangular shell. Rings run from the wrist to the tip."""
    cx, cy, cz = center
    width, depth, length = dims
    theta = np.arange(32) * (2 * np.pi / 32)
    x = np.sign(np.cos(theta)) * abs(np.cos(theta)) ** exponent
    y = np.sign(np.sin(theta)) * abs(np.sin(theta)) ** exponent
    profile = [(-1., .72), (-.96, .90), (-.85, .98), (-.6, 1.), (.55, 1.),
               (.84, .97), (.96, .87), (1., .69)]
    if taper>=.10:
        profile = [(-1.,.70),(-.96,.89),(-.84,.98),(-.54,1.),(.32,1.),
                   (.58,.96),(.76,.87),(.89,.73),(.97,.51),(1.,.28)]
    vertices = []
    faces = []
    for z, r in profile:
        r *= 1 - taper * z
        vertices.extend(np.c_[cx + r * width * x, cy + r * depth * y,
                              np.full(len(x), cz + length * z)])
    n = len(theta)
    for i in range(len(profile) - 1):
        for j in range(n):
            a = i*n+j
            b = i*n+(j+1)%n
            faces.extend([(a,b,a+n), (b,b+n,a+n)])
    last = len(vertices) - n
    for j in range(1,n-1):
        faces.extend([(0,j+1,j), (last,last+j,last+j+1)])
    mesh(asset,body,assets,name,vertices,faces,color,group=0)


def detail(body, typ, where, size, color, **kw):
    el(body,'geom',type=typ,pos=where,size=size,rgba=[*color,1],group=0,
       contype=0,conaffinity=0,**kw)


def arm_covers(asset,body,assets,name,geoms):
    # Link z points from the wrist towards the shoulder. The exposed round
    # ends are the rotary joint housings, with inset motor covers on both sides.
    size = np.fromstring(geoms[0].get('size'),sep=' ')
    forearm = name.endswith('forearm')
    length = 2*(size[1]+(.027 if forearm else .032))
    for geom in geoms:
        geom.set('group','3')
    w = .030 if forearm else .033
    molded_shell(asset,body,assets,name+'core',[0,0,0],
                 [w*.93,w*.90,length*.455],(.28,.29,.295),.82)
    molded_shell(asset,body,assets,name+'case',[0,0,.016*length],
                 [w,w*.95,length*.365],(.73,.75,.75) if forearm else (.58,.60,.61),.72,-.06)
    for t in [-.35,.36]:
        detail(body,'cylinder',[0,0,t*length],[w*.97,.0021],(.32,.34,.35))
    if forearm:
        detail(body,'cylinder',[0,0,-.425*length],[.029,.017],(.16,.17,.18))
        detail(body,'cylinder',[0,0,-.47*length],[.0285,.0055],(.44,.46,.46))
        for side in [-1,1]:
            detail(body,'box',[side*w*.97,0,-.021],[.0008,.009,.044],(.58,.60,.60))
            for z in [-.053,.013]:
                detail(body,'ellipsoid',[side*(w+.0001),0,z],[.0007,.0017,.0017],JOINT)
    joint = (.43 if forearm else -.46)*length
    detail(body,'cylinder',[0,0,joint],[w*1.12,w*1.04],(.37,.39,.40),euler=[0,np.pi/2,0])
    for side in [-1,1]:
        detail(body,'cylinder',[side*w*1.08,0,joint],[w*.89,.0036],(.66,.67,.66),euler=[0,np.pi/2,0])
        detail(body,'cylinder',[side*w*1.18,0,joint],[w*.52,.0017],(.41,.43,.44),euler=[0,np.pi/2,0])
        for a in range(3):
            phi=a*2*np.pi/3
            detail(body,'ellipsoid',[side*w*1.22,.69*w*np.cos(phi),joint+.69*w*np.sin(phi)],
                   [.0008,.00155,.00155],JOINT)


def add_hand_art(asset, world, assets):
    el(asset,'material',name='statusLens',emission=.22,specular=.18)
    for body in world.findall('body'):
        name = body.get('name')
        if name.startswith(('left','right')) and name.endswith('arm'):
            arm_covers(asset,body,assets,name,body.findall('geom'))
            continue
        if not name.startswith(('left','right')) or name.endswith('pad') or 'grippad' in name:
            continue
        geoms = body.findall('geom')
        for geom in geoms:
            geom.set('group', '3')
        if name == 'rightpalm':
            molded_shell(asset,body,assets,'rightChassis',[0,-.004,-.018],[.040,.016,.054],JOINT)
            molded_shell(asset,body,assets,'rightCover',[0,.012,-.018],[.039,.013,.053],SHELL)
            for x,z in [(.012,.003),(.008,-.023)]:
                detail(body,'ellipsoid',[x,.025,z],[.00165,.00065,.00165],PAD)
            detail(body,'box',[-.016,.025,-.027],[.013,.0003,.0004],(.52,.52,.51))
            detail(body,'box',[-.029,.024,-.009],[.0004,.0003,.018],(.53,.53,.52))
        elif name == 'leftpalm':
            rx,ry = PALM_RADII
            molded_shell(asset,body,assets,'leftChassis',[0,0,-.011],
                         [rx*1.02,ry*1.02,.013],JOINT,.76)
            molded_shell(asset,body,assets,'leftCover',[0,0,-.0037],
                         [rx,ry,.0074],SHELL,.72)
            for x,y,_ in PALM_SCREWS:
                detail(body,'ellipsoid',[x,y,.0038],[.00165,.00165,.00055],JOINT)
            detail(body,'box',[-.003,.006,.0038],[.010,.00032,.0003],(.51,.51,.50))
        else:
            w,h,length = np.fromstring(geoms[0].get('size'),sep=' ')
            terminal = name.endswith('tip') or name=='rightthumb'
            # Narrow exposed hinges separate the white molded covers of adjoining links.
            length = max(.007, length - min(w,h)*.25)
            molded_shell(asset,body,assets,name+'pad',[0,0,0],
                         [w,h,length],PAD,.84,.16 if terminal else .04)
            sign = -1 if name=='rightthumb' else 1
            left_digit = name.startswith('leftfinger')
            offset, depth = (.70,.46) if left_digit else (.48,.74)
            cover_color = (.30,.31,.31) if left_digit and name.endswith('base') else SHELL
            molded_shell(asset,body,assets,name+'cap',[0,sign*offset*h,-.06*length],
                         [.94*w,depth*h,.87*length],cover_color,.76,.20 if terminal else .04)
            detail(body,'cylinder',[0,0,-.75*length],[.48*h,w+.0005],METAL,euler=[0,np.pi/2,0])
            for side in [-1,1]:
                detail(body,'ellipsoid',[side*(w+.0007),0,-.75*length],[.0008,.002,.002],JOINT)
            if terminal:
                detail(body,'ellipsoid',[0,sign*1.02*h,.57*length],
                       [.0033,.00155,.0040],(.46,.66,.48),material='statusLens')
                detail(body,'ellipsoid',[0,sign*1.13*h,.58*length],
                       [.0019,.0010,.0025],(.44,.80,.48),material='statusLens')
