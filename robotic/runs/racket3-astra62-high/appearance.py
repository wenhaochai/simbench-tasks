import struct
import numpy as np
import cv2
from scene import TABLE, RADIUS, CAM, EYE, project
from physics import el
from backdrop import table_xyz, H, W

def mesh(asset, parent, assets, name, verts, faces, color, uv=None, mat=None, group=1):
    v = np.asarray(verts, dtype=np.float32)
    f = np.asarray(faces, dtype=np.int32)
    n = len(v)
    tex = np.asarray(uv, dtype=np.float32) if uv is not None else np.empty((0, 2), np.float32)
    assets[name + '.msh'] = struct.pack('<4i', n, 0, len(tex), len(f)) + v.tobytes() + tex.tobytes() + f.tobytes()
    el(asset, 'mesh', name=name, file=name + '.msh', inertia='shell')
    kw = {} if mat is None else {'material': mat}
    el(
        parent, 'geom', name=name, type='mesh', mesh=name, contype=0, conaffinity=0, group=group,
        rgba=[*color, 1], **kw
    )

def visible(parent, typ, color, **kw):
    el(parent, 'geom', type=typ, rgba=[*color, 1], contype=0, conaffinity=0, group=1, **kw)

def surface(asset, rack, assets, name, points, color, group=1):
    p = np.asarray(points)
    n, k = p.shape[:2]
    i, j = np.mgrid[:n - 1, :k]
    a = i * k + j
    b = i * k + (j + 1) % k
    c = a + k
    d = b + k
    faces = np.stack([np.stack([a, b, c], -1), np.stack([c, b, d], -1)], -2).reshape(-1, 3)
    mesh(asset, rack, assets, name, p.reshape(-1, 3), faces, color, group=group)

def racket_art(asset, rack, assets):
    rad = RADIUS
    rimc = (0.43, 0.57, 0.69)
    dark = (0.135, 0.32, 0.49)
    th = np.linspace(0, 2*np.pi, 145)
    # Molded rim section measured normal to the fastener circle. The lower
    # lip projects farther out than the curved face carrying the screws.
    profile = np.array([[.0097,-.0013],[.0093,.0002],[.0084,.0017],[.0068,.0033],
                        [.0046,.0046],[.0021,.0053],[-.0002,.00545],[-.0024,.0050],
                        [-.0040,.0041],[-.0055,.0028],[-.0068,.0011],[-.0077,-.0011],
                        [-.0074,-.0032],[-.0061,-.0046],[-.0042,-.0050],[.0052,-.0051],
                        [.0081,-.0047],[.0093,-.0036],[.00985,-.0025],[.0097,-.0013]])
    def rim_band(name, section, color):
        radius = rad+section[:,0]
        points = np.stack(np.broadcast_arrays(np.cos(th[:,None])*radius,
                          np.sin(th[:,None])*radius, section[None,:,1]),axis=-1)
        n = len(section)
        i,j = np.mgrid[:len(th)-1,:n-1]
        a = i*n+j
        faces = np.stack([np.stack([a,a+n,a+1],-1),
                          np.stack([a+1,a+n,a+n+1],-1)],-2).reshape(-1,3)
        mesh(asset,rack,assets,name,points.reshape(-1,3),faces,color)
    rim_band('rim',profile[:12],rimc)
    rim_band('rimSkirt',profile[11:],(.245,.39,.51))
    for a in np.arange(9) * np.pi * 2 / 9:
        visible(
            rack, 'ellipsoid', dark, pos=[-rad * np.cos(a), rad * np.sin(a), 0.0053],
            size=[0.0015, 0.0015, 0.00045]
        )
    # The two repeat vectors and aperture were measured on the rectified sheet.
    basis = np.array([[.00381067,-.00022342],[.00138288,.00356942]])
    inner = rad-.0048
    verts,faces = [],[]
    angle = np.arange(16)*np.pi/8
    direction = np.c_[np.cos(angle),np.sin(angle)]
    edge = .5*direction/np.max(np.abs(direction),axis=1,keepdims=True)
    opening = .355*direction/np.sum(np.abs(direction)**3.0,axis=1,keepdims=True)**(1/3)
    template = np.vstack([edge,opening]) @ basis
    for j in range(-26,27):
        for i in range(-34,35):
            center = (np.array([i,j])+[-.022,.180])@basis
            if np.linalg.norm(center)>inner+.0016:
                continue
            p = center+template
            p *= np.minimum(1.,inner/np.maximum(1.e-8,np.linalg.norm(p,axis=1)))[:,None]
            z = -.0015-.0025*(1-np.sum(p*p,axis=1)/inner**2)
            off = len(verts)
            verts.extend(np.c_[p,z]); ncell=len(angle)
            for k in range(ncell):
                l=(k+1)%ncell
                faces.extend([(off+k,off+l,off+k+ncell),(off+l,off+l+ncell,off+k+ncell)])
    mesh(asset,rack,assets,'stringbed',verts,faces,(.75,.745,.72))
    for s in [-1, 1]:
        t = np.linspace(0, 1, 24)
        theta = .68
        end = rad*np.array([-np.cos(theta), np.sin(theta)])
        control = np.array([[-1.65*rad,.0059],[-1.29*rad,.0059],
                            end-.022*np.array([np.sin(theta),np.cos(theta)]),end])
        bezier = np.c_[(1-t)**3,3*t*(1-t)**2,3*t*t*(1-t),t**3]
        x,y = (bezier@control).T
        y *= s
        a = np.arctan2(np.gradient(y), np.gradient(x))
        v = np.linspace(0, 2 * np.pi, 12, endpoint=False)
        w = .0062 + .0013*(1-t)**2 - .0019*t**3
        height = .0063-.0024*t**3
        pos = np.stack(
            np.broadcast_arrays(x[:, None] - np.sin(a[:, None]) * np.cos(v) * w[:, None], y[:, None] + np.cos(a[:, None]) * np.cos(v) * w[:, None], height[:,None] * np.sin(v)),
            axis=-1
        )
        surface(asset, rack, assets, 'fork' + str(s), pos, rimc)
    v = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    x = np.linspace(-.207, -.141, 86)
    t = np.linspace(0, 1, len(x))
    w = 0.0125 + 0.0015 * np.exp(-((t - 0.95) / 0.06) ** 2) + 0.00055 * np.cos(t * 65)
    w[:4] *= [0.6, 0.8, 0.92, 0.99]
    pts = np.stack(
        np.broadcast_arrays(x[:, None], np.cos(v) * w[:, None], np.sin(v) * w[:, None] * 0.84 + 0.002),
        axis=-1
    )
    surface(asset, rack, assets, 'rubber', pts, (0.08, 0.265, 0.38))
    visible(rack, 'ellipsoid', (0.36, 0.52, 0.66), pos=[-.2115, 0, .0015], size=[.012,.0128,.0095])

def texture(asset, assets, name, bgr, emission=0.22):
    file = name + '.png'
    assets[file] = cv2.imencode('.png', bgr)[1].tobytes()
    el(asset, 'texture', name=name, type='2d', file=file)
    el(
        asset, 'material', name=name, texture=name, texuniform='false', rgba=[1, 1, 1, 1], specular=0.03,
        shininess=0.1, emission=emission
    )

def background(asset, w, assets, plate, cloth, items):
    texture(asset, assets, 'fabric', cloth)
    texture(asset, assets, 'photo', plate, 0.27)
    # Planar table and dark tray walls, with image-based relief for the toys.
    q = np.array([[131, 164], [860, 164], [889, 931], [154, 931]], float)
    xyz = table_xyz(q)
    verts = np.concatenate([xyz, xyz - [0, 0, 0.035]])
    uv = np.tile(np.c_[q[:, 0] / W, q[:, 1] / H], (2, 1))
    faces = [[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7]]
    for i in range(4):
        j = (i + 1) % 4
        faces.extend([[i, j, j + 4], [i, j + 4, i + 4]])
    mesh(asset, w, assets, 'cloth', verts, faces, [1, 1, 1], uv, 'fabric', 5)
    for i, j in [[0, 1], [1, 2], [3, 0]]:
        a, b = (xyz[i], xyz[j])
        mid = (a + b) * 0.5
        dx = b - a
        el(
            w, 'geom', type='box', pos=mid + [0, 0, -0.044], size=[np.linalg.norm(dx) / 2, 0.006, 0.045],
            euler=[0, 0, np.arctan2(dx[1], dx[0])], rgba=[0.12, 0.107, 0.105, 1], group=5, contype=0,
            conaffinity=0
        )
    el(
        w, 'geom', type='box', pos=[0.53, 0, TABLE - 0.07], size=[0.245, 0.232, 0.035],
        rgba=[0.2, 0.19, 0.17, 1], group=5, contype=0, conaffinity=0
    )
    # Solid sides for the toys let their silhouette and mutual occlusion change
    # with viewpoint. The top faces retain the printing from the input image.

    def toygeom(typ, col, **kw):
        el(w, 'geom', type=typ, rgba=[*np.clip(col, 0, 1), 1], group=2, contype=0, conaffinity=0, **kw)
    for it, (kind, center, radius, height, poly, col) in enumerate(items):
        x, y = center
        name = 'prop' + str(it)
        if kind == 'cake':
            th = np.linspace(0, 2 * np.pi, 64, endpoint=False)
            levels = np.array([0, 0.003, 0.022, 0.026])
            radii = radius * np.array([0.58, 0.69, 0.91, 0.87])
            p = np.empty((4, len(th), 3))
            p[:, :, 0] = x + np.cos(th) * radii[:, None] * (1 + 0.036 * np.cos(13 * th))
            p[:, :, 1] = y + np.sin(th) * radii[:, None] * (1 + 0.036 * np.cos(13 * th))
            p[:, :, 2] = TABLE + levels[:, None]
            surface(asset, w, assets, name, p, (0.65, 0.39, 0.16), group=2)
            toygeom(
                'ellipsoid', (0.86, 0.64, 0.32), pos=[x, y, TABLE + 0.025],
                size=[radius * 0.9, radius * 0.9, 0.011]
            )
            toygeom(
                'ellipsoid', (0.88, 0.84, 0.72), pos=[x + 0.002, y, TABLE + 0.034],
                size=[radius * 0.68, radius * 0.73, 0.009]
            )
            red = (0.68, 0.085, 0.066)
            toygeom(
                'ellipsoid', red, pos=[x + 0.004, y + 0.002, TABLE + 0.044], size=[0.009, 0.01, 0.013],
                euler=[-0.27, 0.21, 0.1]
            )
            toygeom(
                'ellipsoid', (0.22, 0.36, 0.13), pos=[x + 0.006, y + 0.003, TABLE + 0.056],
                size=[0.008, 0.005, 0.0028], euler=[0.1, -0.3, 0.5]
            )
            toygeom(
                'ellipsoid', (0.91, 0.5, 0.065), pos=[x - 0.008, y + 0.008, TABLE + 0.039],
                size=[0.009, 0.013, 0.005], euler=[-0.35, 0.17, 0.21]
            )
            continue
        if kind in ['stack', 'button', 'biscuit']:
            a = np.linspace(0, 2 * np.pi, 48, endpoint=False)
            poly = center + radius * np.c_[np.cos(a), np.sin(a)]
            nlayer = 3 if kind == 'stack' else 1
            for k in range(nlayer):
                toygeom(
                    'cylinder',
                    col * (0.64 + 0.1 * k) if kind != 'stack' or k == 2 else [(0.28, 0.38, 0.45), (0.8, 0.59, 0.19)][k],
                    pos=[x, y, TABLE + height * (k + 0.5) / nlayer], size=[radius, height * 0.5 / nlayer]
                )
        else:
            poly = cv2.convexHull(poly.astype('f'))[:, 0]
            nv = len(poly)
            v = np.c_[poly, np.full(nv, TABLE + 0.0006)]
            v = np.r_[v, v + [0, 0, height - 0.0007]]
            face = []
            for k in range(nv):
                l = (k + 1) % nv
                face.extend([[k, l, l + nv], [k, l + nv, k + nv]])
            face.extend([[0, k + 1, k] for k in range(1, nv - 1)])
            face.extend([[nv, nv + k, nv + k + 1] for k in range(1, nv - 1)])
            mesh(asset, w, assets, name + 'base', v, face, col * 0.77, group=2)
        xy = np.r_[center[None], poly]
        top = np.c_[xy, np.full(len(xy), TABLE + height + 0.0003)]
        v = np.r_[top, top[:1] - [0, 0, 0.0015]]
        n = len(poly)
        faces = [[0, i + 1, (i + 1) % n + 1] for i in range(n)] + [[n + 1, (i + 1) % n + 1, i + 1] for i in range(n)]
        uv = project(v)
        mesh(
            asset, w, assets, name + 'top', v, faces, [1, 1, 1], np.c_[uv[:, 0] / 639, uv[:, 1] / 479],
            'photo', 2
        )
    el(w,'geom',type='box',pos=[0,2.2,1.40],size=[4,.014,2.5],group=5,
       rgba=[.46,.465,.46,1],contype=0,conaffinity=0)
    # Plain studio floor and rear wall outside the close camera's field of view.
    for xx in [0.335, 0.73]:
        for yy in [-0.16, 0.195]:
            el(
                w, 'geom', type='box', pos=[xx, yy, TABLE - 0.245], size=[0.016, 0.016, 0.175], group=5,
                rgba=[0.27, 0.26, 0.25, 1], contype=0, conaffinity=0
            )
    el(
        w, 'geom', type='box', pos=[-0.9, 0, 1.47], size=[0.015, 10.0, 1.2], group=5,
        rgba=[0.44, 0.445, 0.44, 1], contype=0, conaffinity=0
    )
    el(
        w, 'geom', type='plane', size=[10, 10, 0.1], pos=[0, 0, TABLE - 0.42], group=5,
        rgba=[0.28, 0.29, 0.3, 1], contype=0, conaffinity=0
    )
    # The outboard camera sees the front of the lift column, shoulders and RGB-D head.

    def shell(typ, col, where, size, **kw):
        el(
            w, 'geom', type=typ, rgba=[*col, 1], pos=where, size=size, group=5, contype=0, conaffinity=0,
            **kw
        )
    shell('box', (0.26, 0.275, 0.285), [0.255, 0, 0.9], [0.061, 0.081, 0.24])
    shell('box', (0.78, 0.79, 0.79), [0.3, 0, 1.045], [0.042, 0.078, 0.19])
    shell('ellipsoid', (0.75, 0.76, 0.74), [0.284, 0, 1.21], [0.08, 0.178, 0.083])
    shell('box', (0.22, 0.23, 0.24), [0.294, 0, 1.258], [0.047, 0.167, 0.032])
    shell('cylinder', (0.18, 0.19, 0.2), [0.279, 0, 1.3], [0.045, 0.038])
    # Lift-carriage ways, shoulder gear covers, and the tilt yoke below the head.
    for sign in [-1,1]:
        shell('box',(.34,.36,.37),[.335,sign*.066,1.073],[.006,.006,.127])
        shell('box',(.63,.65,.65),[.340,sign*.066,1.078],[.002,.003,.112])
        shell('cylinder',(.31,.33,.34),[.305,sign*.173,1.248],[.043,.014],euler=[np.pi/2,0,0])
        shell('cylinder',(.57,.59,.59),[.308,sign*.188,1.248],[.034,.005],euler=[np.pi/2,0,0])
        shell('box',(.37,.39,.4),[.278,sign*.038,1.318],[.014,.005,.024])
    shell('box',(.45,.46,.47),[.278,0,1.321],[.022,.040,.010])
    # Aim the sensor housing along the same calibrated optical axis as the main camera.
    ahead = CAM[2]
    across = CAM[0]
    up = -CAM[1]
    sensor_axes = np.r_[ahead, -across]
    face = EYE + .003*ahead
    shell('ellipsoid', (.76,.77,.75), EYE - .025*ahead, [.041,.084,.045], xyaxes=sensor_axes)
    shell('ellipsoid', (.10,.105,.115), face, [.022,.079,.027], xyaxes=sensor_axes)
    for sign in [-1,1]:
        shell('ellipsoid', (.2,.215,.22), face+.020*ahead+sign*.041*across,
              [.0025,.0113,.0113], xyaxes=sensor_axes)
        shell('ellipsoid', (.05,.075,.085), face+.022*ahead+sign*.041*across,
              [.002,.0075,.0075], xyaxes=sensor_axes)
        shell('ellipsoid', (.49,.57,.60), face+.024*ahead+sign*.041*across+.003*up,
              [.0008,.002,.002], xyaxes=sensor_axes)
        shell('ellipsoid', (.655,.69,.70), [.295,sign*.194,1.253], [.046,.047,.049])
        shell('box', (.36,.375,.38), [.345,sign*.065,1.02], [.0015,.0025,.145])
    for i in range(6):
        shell('box', (.33,.345,.35), [.359,-.02+i*.008,1.226], [.002,.002,.009])
    shell('cylinder', (.46,.47,.475), [.276,0,1.31], [.046,.008])

def make_art(plate, cloth, items=()):

    def add(root, asset, w, rack, assets):
        from hand_art import add_hand_art
        add_hand_art(asset, w, assets)
        racket_art(asset, rack, assets)
        if plate is not None:
            background(asset, w, assets, plate, cloth, items)
    return add
