import numpy as np
import physics as ph, geom, draw
from calib import *

def masks(p, joints, nodes, rots, jaws, frames_=None):
    cam = draw.Cam()
    frames_ = range(len(joints)) if frames_ is None else frames_
    out = []
    for f in frames_:
        prims, bead = geom.rope_prims(nodes[f], rots, f, p)
        items = draw.items_solid(cam, geom.arm_parts(joints[f], jaws, f), 0)
        items += draw.items_rope(cam, prims)
        items += draw.items_solid(cam, [bead], 1)
        im = np.zeros((480, 640), np.uint8)
        draw.paint(im, items, colour=False)
        out.append(im > 0)
    return np.array(out)
