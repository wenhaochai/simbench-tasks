"""Visual geometry of the robot, gripper, mug and tree as lists of (triangles, BGR colour)."""
import numpy as np
from scipy.spatial.transform import Rotation as Rot
import scene as S
from raster import triangles

GREY, DARK, BLUE, SILVER = (120, 122, 122), (45, 45, 48), (222, 190, 150), (185, 185, 185)
ORANGE, WHITE, BLACK = (25, 125, 240), (235, 238, 240), (35, 35, 35)
GREEN, WOOD = (70, 215, 145), (130, 195, 235)

def pack(items):
    tris = [(triangles(v), c) for v, c in items]
    return (np.concatenate([t for t, _ in tris]),
            np.concatenate([np.tile(c, (len(t), 1)) for t, c in tris]).astype(float))

def mug_model():
    return pack([(v, GREEN) for v in S.mug_parts(n=28)])

def tree_model(pose):
    return pack([(v, WOOD) for v in S.tree_parts(*pose)[0]])

def arm_model(q):
    T = S.fk(q)
    O = [t[:3, 3] for t in T]; Z = [t[:3, 2] for t in T]
    n1 = Z[1]                       # common axis of shoulder, elbow, wrist 1
    c = S.cyl
    items = [(c([0, 0, 0], [0, 0, .04], .075), SILVER), (c([0, 0, .04], [0, 0, .09], .06), GREY),
             (c(O[1] - .065 * n1, O[1] + .09 * n1, .06), GREY), (c(O[1] + .09 * n1, O[1] + .1 * n1, .061), BLUE)]
    a, b = O[1] + .136 * n1, O[2] + .136 * n1
    items += [(c(O[1] + .06 * n1, O[1] + .195 * n1, .06), GREY), (c(a, b, .043), SILVER),
              (c(O[2] + .075 * n1, O[2] + .185 * n1, .06), GREY), (c(O[1] + .195 * n1, O[1] + .205 * n1, .058), BLUE)]
    a, b = O[2] + .016 * n1, O[3] + .016 * n1
    items += [(c(O[2] - .045 * n1, O[2] + .08 * n1, .048), GREY), (c(O[2] - .055 * n1, O[2] - .045 * n1, .046), BLUE),
              (c(a, b, .039), SILVER)]
    items += [(c(O[3] - .03 * n1, O[4] + .045 * n1, .045), GREY), (c(O[3] - .042 * n1, O[3] - .03 * n1, .046), BLUE),
              (c(O[4] - .05 * Z[4], O[4] + .045 * Z[4], .045), GREY), (c(O[4] - .062 * Z[4], O[4] - .05 * Z[4], .046), BLUE),
              (c(O[5] - .03 * Z[5], O[5] + .043 * Z[5], .045), GREY), (c(O[5] + .043 * Z[5], O[5] + .053 * Z[5], .046), BLUE)]
    return pack(items)

def gripper_model(pos, R, finger):
    """finger = (2,) simulated finger positions."""
    y = S.FINGER_OFF; L = S.FINGER_L
    items = [(S.cyl([0, 0, -.012], [0, 0, .02], .046), SILVER),
             (S.box([0, 0, .042], [.05, .033, .022]), DARK), (S.box([0, 0, .09], [.082, .03, .028]), DARK),
             (S.box([.035, -.035, .072], [.008, .008, .012]), (90, 160, 60))]
    for s, g in ((1, finger[0]), (-1, finger[1])):
        x = lambda a: s * (g + a)
        bracket = np.array([[x(a), y + b, z] for a, b, z in [(.0, -.017, .15), (.0, .017, .15), (.034, -.017, .128),
                            (.034, .017, .128), (.002, -.015, .185), (.002, .015, .185), (.026, -.015, .175), (.026, .015, .175)]])
        tip = np.array([[x(a), y + b, z] for a, b, z in [(0, -.011, .17), (0, .011, .17), (.022, -.011, .17),
                        (.022, .011, .17), (0, -.01, L), (0, .01, L), (.008, -.01, L), (.008, .01, L)]])
        items += [(bracket, WHITE), (tip, ORANGE)]
    tris, col = pack(items)
    return tris @ R.T + pos, col
