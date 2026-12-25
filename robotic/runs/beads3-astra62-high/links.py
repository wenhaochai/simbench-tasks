import ctypes as ct

import numpy as np
from scipy.spatial.transform import Rotation
from model import ROOT, FIT, MOUNT, REFERENCE, optics


def normalized(v):
    return v / np.maximum(1.e-12, np.linalg.norm(v, axis=-1, keepdims=True))


def lathe(profile, style, sections=40):
    t, radius = np.array(profile).T
    theta = np.arange(sections)*2*np.pi/sections
    u, angle = np.meshgrid(t, theta, indexing='ij')
    co, si = np.cos(angle), np.sin(angle)
    points = np.stack([radius[:,None]*co, radius[:,None]*si, u], axis=-1)
    normals = np.stack([co, si, -np.gradient(radius,t)[:,None]*np.ones_like(angle)], axis=-1)
    normals[0], normals[-1] = [0,0,-1], [0,0,1]
    rings = np.arange(len(t)-1)[:,None]*sections
    k = np.arange(sections)
    a, b = rings+k, rings+(k+1)%sections
    faces = np.concatenate([np.stack([a,b,b+sections],-1).reshape(-1,3),
                            np.stack([a,b+sections,a+sections],-1).reshape(-1,3)])
    value = 40 + np.cos(angle*4)*2.5
    value[(u < .12) | (u > .90)] -= 10
    if style == 'joint':
        value += 6
        value[(u > .15) & (u < .22)] = 17
        value[(u > .84) & (u < .90)] = 20
        value[(u == 1) | (u == 0)] = 45
    elif style == 'forearm':
        value += 5
        value[(u > .58) & (u < .61)] -= 13
    color = value[:,:,None] * np.array([1.09,1.015,.92])
    label = (style == 'forearm') & (u > .62) & (u < .74) & (co > .84)
    color[label] = [43,147,172]
    return points.reshape(-1,3), normals.reshape(-1,3), color.reshape(-1,3), np.ascontiguousarray(faces, dtype='i')


class Links:
    def __init__(self, robot, lib):
        self.lib = lib
        ptr = ct.c_void_p
        lib.triangles.argtypes = [ct.c_int, ptr, ptr, ptr, ct.c_int, ct.c_int, ptr, ptr]
        data = np.load(ROOT/'kinematics.npz')
        axes, points = data['axis'], data['points'].copy()
        points[3] = points[5] = points[4]
        self.chain = []
        t = robot['t']
        for side, name in enumerate(('left','right')):
            joints = np.unwrap(robot['joints_'+name], axis=0)
            angles = np.array([np.interp(t+FIT[4]*.1, t, col) for col in joints.T]).T
            rr = np.tile(np.eye(3), (len(t),1,1))
            tr = np.zeros((len(t),3))
            origins, directions = [], []
            mount = Rotation.from_rotvec(MOUNT[side,:3]).as_matrix() @ REFERENCE
            for j in range(6):
                origins.append((tr+rr@points[j]) @ mount.T + MOUNT[side,3:6])
                directions.append((rr@axes[j]) @ mount.T)
                new = rr @ Rotation.from_rotvec(angles[:,j:j+1]*axes[j]).as_matrix()
                tr += (rr-new) @ points[j]
                rr = new
            wrist = (tr+rr@data['homeT']) @ mount.T + MOUNT[side,3:6]
            origins.append(wrist)
            self.chain.append((np.stack(origins,1), np.stack(directions,1)))
        self.mesh = {
            'base': lathe([(0,.001),(.001,.066),(.08,.066),(.10,.061),(.24,.057),(.34,.048),
                           (.9,.042),(.999,.040),(1,.001)], 'joint'),
            'upper': lathe([(0,.002),(.009,.042),(.09,.045),(.15,.044),(.16,.041),(.48,.038),
                            (.76,.031),(.87,.034),(.99,.034),(1,.001)], 'arm'),
            'fore': lathe([(0,.001),(.01,.036),(.13,.037),(.18,.034),(.58,.030),(.605,.028),
                           (.64,.029),(.71,.029),(.75,.028),(.88,.028),(.99,.03),(1,.001)], 'forearm'),
            'joint': lathe([(0,.001),(.003,.028),(.02,.036),(.10,.041),(.17,.041),(.19,.038),(.21,.041),
                            (.84,.041),(.87,.038),(.89,.041),(.98,.038),(.997,.031),(1,.001)], 'joint')}

    def render(self, i, scale, view, im, depth):
        h, w = depth.shape
        focal, center = optics(view)
        light = np.array([-.40,-.49,-.77])
        if view is not None:
            light = view[0] @ light
        for origins, directions in self.chain:
            joint, axis = origins[i], directions[i]
            pieces = [('upper',joint[1],joint[2],axis[1]), ('fore',joint[2],joint[4],axis[2])]
            # The main camera already sees the static pedestals in the first image.
            if view is not None:
                pieces.append(('base',joint[0]-.026*axis[0],joint[1],axis[1]))
            for j, width in [(1,.086),(2,.080),(4,.062)]:
                pieces.append(('joint',joint[j]-axis[j]*width/2,joint[j]+axis[j]*width/2,axis[j+1]))
            for tag, a, b, guide in pieces:
                if view is not None:
                    a, b, guide = view[0]@a+view[1], view[0]@b+view[1], view[0]@guide
                if max(a[2], b[2]) < .001:
                    continue
                points, normals, albedo, faces = self.mesh[tag]
                length = max(1.e-6, np.linalg.norm(b-a))
                z = (b-a)/length
                x = guide-z*np.dot(guide,z)
                if np.linalg.norm(x) < 1.e-5:
                    x = np.cross(z, np.eye(3)[np.argmin(abs(z))])
                x = normalized(x)
                rot = np.array([x, np.cross(z,x), z])
                pts = (points*np.array([1,1,length])) @ rot + a
                uv = (pts[:,:2]/np.maximum(.001, pts[:,2:])*focal+center)*scale + .5*(scale-1)
                if np.any(uv.max(0) < 0) or np.any(uv.min(0) > [w,h]):
                    continue
                normal = normalized(normals*np.array([1,1,1/length])) @ rot
                reflect = 2*normal*(normal@light)[:,None]-light
                highlight = np.maximum(0, np.sum(reflect*-normalized(pts), axis=1))**20
                shade = albedo*(.64+.72*np.maximum(0,normal@light))[:,None] + 37*highlight[:,None]
                pix = np.ascontiguousarray(np.c_[uv,pts[:,2]], dtype='f')
                color = np.ascontiguousarray(np.clip(shade,0,255), dtype='uint8')
                self.lib.triangles(len(faces), faces.ctypes.data, pix.ctypes.data, color.ctypes.data,
                                   w, h, im.ctypes.data, depth.ctypes.data)
