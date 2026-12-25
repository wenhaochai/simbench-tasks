"""Surface-nets meshing on a regular signed occupancy grid."""
import numpy as np


def surface(values, axes, spacing):
    inside = values > 0
    shape = tuple(np.array(values.shape)-1)
    corners = np.array([[x,y,z] for x in (0,1) for y in (0,1) for z in (0,1)])

    def shifted(offset):
        return tuple(slice(start,start+length) for start,length in zip(offset,shape))

    samples = np.array([values[shifted(corner)] for corner in corners])
    boundary = (samples.min(0)<=0) & (samples.max(0)>0)
    cells = np.where(boundary)
    vertices = np.zeros((len(cells[0]),3))
    crossings = np.zeros(len(vertices))
    samples = samples[:,boundary]
    for i, corner in enumerate(corners):
        for axis in range(3):
            if corner[axis]:
                continue
            j = i + 2**(2-axis)
            a,b = samples[i],samples[j]
            intersects = (a>0)!=(b>0)
            fraction = a[intersects]/(a[intersects]-b[intersects])
            vertices[intersects] += corner+fraction[:,None]*(corners[j]-corner)
            crossings += intersects
    vertices = vertices/crossings[:,None]+np.array(cells).T
    vertex_id = np.full(shape,-1)
    vertex_id[cells] = np.arange(len(vertices))
    faces = []
    for axis in np.eye(3,dtype=int):
        u,v = np.roll(axis,1),np.roll(axis,2)
        lower = inside[shifted(u+v)]
        active = np.array(np.where(lower!=inside[shifted(u+v+axis)])).T
        quad = np.array([vertex_id[tuple((active+offset).T)] for offset in (0,u,u+v,v)]).T
        reverse = ~lower[tuple(active.T)]
        quad[reverse] = quad[reverse,::-1]
        faces.extend([quad[:,[0,1,2]],quad[:,[0,2,3]]])
    origin = np.array([axis[0] for axis in axes])
    return origin+vertices*spacing,np.concatenate(faces).astype('int32')
