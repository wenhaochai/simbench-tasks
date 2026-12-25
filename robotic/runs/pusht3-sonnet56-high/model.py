"""The fitted numbers, and the one call that runs the simulation."""
import numpy as np

import geometry as G
from physics import PushSim

# fitted to the three dev examples (see NOTES.md)
PARAMS = {
    'mu_stick': 0.189,        # friction stick - block
    'mu_table': 0.134,        # friction block - table
    'stick_radius': 0.0116,   # m, contact radius (the visible stick: 0.0119)
    'stick_dx': 0.0001,       # m, correction of the recorded stick position
    'stick_dy': -0.0002,
    'time_offset': 0.0,       # s, robot clock relative to the video
    'push_height': 0.0235,    # m above the table at which the push acts
    'stiffness': 953.0,       # N/m, stick contact
    'com_x': -0.0012,         # m, centre of mass relative to the geometric centroid
    'com_y': -0.0019,
    'uniform_share': 0.03,    # share of the weight spread over the whole bottom face
}
FOOT_INSET = 0.0053           # m, feet sit this far inside the corner
# (corner of geometry.OUTLINE, direction of the inset, share of the weight)
FEET = ((0, (1, 1), 0.288),       # left end of the bar
        (2, (1, 1), 0.255),       # end of the stem
        (4, (1, 1), 0.061),       # inner corner between stem and bar
        (6, (-1, -1), 0.335))     # right end of the bar


def block():
    """Rectangles (bar, stem) and feet, about the geometric centroid."""
    bar = (-G.L1 / 2, -G.YC, G.L1 / 2, G.W1 - G.YC)
    stem = (-G.W2 / 2, -G.L2 - G.YC, G.W2 / 2, -G.YC)
    feet = [(G.OUTLINE[i][0] + FOOT_INSET * d[0], G.OUTLINE[i][1] + FOOT_INSET * d[1], w)
            for i, d, w in FEET]
    return [bar, stem], feet


def simulate(t, tip, pose0, params=None):
    """(len(t), 3) poses of the block, from the start pose and the recorded stick path."""
    rects, feet = block()
    sim = PushSim(rects, feet, dict(PARAMS, **(params or {})))
    return np.array(sim.run(t, tip, pose0))
