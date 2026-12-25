"""Object dimensions and the height of the table.

One camera cannot tell the height of the table: moving the table plane along the viewing rays and scaling
everything on it gives the same image. The dimensions were fitted at height REF_Z; scaled() moves a scene that
was measured there to the height that the robot motion says is right (TABLE_Z, the point of the grasp)."""
import numpy as np
import meshes
from camera import Camera

REF_Z = 0.012
TABLE_Z = 0.00723
_C = Camera().pos


def scale(table_z):
    return (_C[2] - table_z) / (_C[2] - REF_Z)


def mug_dims(table_z, shape=None):
    """The mug's dimensions at the given table height (shape: meshes.MUG, the visible one, or meshes.MUG_CONTACT)."""
    k = scale(table_z)
    return {key: v * k for key, v in (shape or meshes.MUG).items()}


def tree_dims(table_z):
    k = scale(table_z)
    out = dict(meshes.TREE)
    for key in ('plate', 'thick', 'post', 'height', 'peg', 'r'):
        out[key] = meshes.TREE[key] * k
    out['h'] = [v * k for v in meshes.TREE['h']]
    return out


def scaled(pose, table_z):
    """(x, y, yaw) of an object measured at REF_Z, moved to the plane table_z."""
    k = scale(table_z)
    return np.array([_C[0] + k * (pose[0] - _C[0]), _C[1] + k * (pose[1] - _C[1]), pose[2]])
