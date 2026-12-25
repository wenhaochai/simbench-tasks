import numpy as np
from scipy.spatial.transform import Rotation
from dynamics import TOP, HOB, FLOOR, SINK, finger_rot
from raster import unit, move, joined, lathe, rectprofile, box, cyl

# Material ids. The first few are reserved for the pot.
ENAMEL, INNER, EDGE, BAND, GRIP = 1, 2, 3, 4, 5
WHITE, BLACK, RUBBER, STEEL, SCREW, TRIM, LIGHT, GRAY = 6, 7, 8, 9, 10, 11, 12, 13
WOOD, WALL, GLASS, HOT, RING, ALUM, DARK, CHROME, IVORY, CAVITY, SIDE = range(14, 25)

def rx(a):
    return Rotation.from_euler('x', a)

def ry(a):
    return Rotation.from_euler('y', a)

def rz(a):
    return Rotation.from_euler('z', a)

def pot():
    # rolled edge, thin shell with an open mouth, wrapped upper band
    prof = [(0, 0), (0, .49), (.005, .522), (.017, .541), (.038, .55), (.085, .553), (.392, .574), (.41, .575),
        (.412, .59), (.422, .595), (.529, .599), (.536, .595), (.537, .588), (.55, .588), (.558, .581), (.557, .573), (.545, .565), (.081, .534), (.048, .524), (.029, .493), (.027, 0)]
    main = lathe(prof, [ENAMEL]*7+[BAND]*5+[EDGE]*4+[INNER]*4, sides=64, sharp=(7, 8, 11, 12))
    handle = box((.661, 0, .472), (.165, .35, .126), GRIP, .024, rad=.058, n=6)
    return joined(main, handle, move(handle, rot=rz(np.pi)))

def basin():
    # metal bowl and flange
    l, r, b, t = SINK
    cx = (l+r)/2
    cy = (b+t)/2
    w = r-l
    d = t-b
    prof = [(TOP+.003, w+.19, d+.19, .34), (TOP+.024, w+.17, d+.17, .33), (TOP+.033, w+.10, d+.1, .32), (TOP+.03, w+.035, d+.035, .3),
          (TOP+.008, w, d, .296), (TOP-.04, w-.02, d-.02, .29), (FLOOR+.19, w-.102, d-.102, .29), (FLOOR+.10, w-.15, d-.15, .28),
          (FLOOR+.042, w-.23, d-.23, .26), (FLOOR+.011, w-.36, d-.36, .25), (FLOOR, w-.52, d-.52, .19), (FLOOR, .0001, .0001, .00004)]
    return rectprofile(prof, ALUM, (cx, cy, 0), n=10)

def deck():
    l, r, b, t = SINK

    def slab(x1, x2, y1, y2):
        return box(((x1+x2)/2, (y1+y2)/2, TOP-.077), (x2-x1, y2-y1, .154), WOOD, .003)
    return joined(slab(.3, l, 1.07, 4.86), slab(r, 6.88, 1.07, 4.86),
                  slab(l-.012, r+.012, 1.07, b-.01), slab(l-.012, r+.012, t+.01, 4.86),
                  box((1.81, 2.98, (TOP+HOB)/2), (2.095, 2.97, HOB-TOP), GLASS, .015, rad=.13), basin())

def fingers_mesh(cfg):
    height = .35
    d = cfg.get('depth', .185)
    w = .1
    fingers = []
    for sign in [-1, 1]:
        fingers.append(move(joined(
            box([sign*.009, 0, 0], [w-.015, d-.012, height], BLACK, .027),
            box([-sign*.039, 0, -.012], [.023, d, height-.07], RUBBER, .008),
            box([sign*.016, .022, .298], [.085, .195, .323], BLACK, .018),
            cyl([0, -d*.5, .145], .019, .014, SCREW, rx(np.pi/2), 12)), rot=finger_rot(cfg.get('yaw', -.07))))
    return fingers

def palm():
    # Tapered white shell and black bottom plate. Reference is the reported pose.
    outer = [(-.04, .001, .001, .0002), (-.04, .83, .45, .065), (-.01, .963, .534, .064), (.04, 1.018, .545, .06), (.19, 1.043, .55, .08), (.55, 1.036, .55, .069), (.67, .99, .55, .072), (.81, .866, .536, .1), (.843, .793, .527, .122), (.86, .48, .4, .105), (.86, .0004, .0004, .00012)]
    items = [rectprofile(outer, WHITE, n=7, sharp=[2, 8]), box((0, 0, -.078), (.89, .44, .09), BLACK, .035, rad=.075),
        box((0, -.046, -.153), (.87, .258, .079), BLACK, .015),
        cyl((0, 0, .851), .343, .08, BLACK), cyl((0, 0, .88), .334, .062, GRAY),
        lathe([(.902, 0), (.902, .335), (.919, .349), (1.08, .35), (1.1, .341), (1.119, .341), (1.122, .35), (1.43, .354), (1.452, .34), (1.46, 0)], STEEL, sharp=(1, 3, 4, 5, 6, 7)),
        cyl((0, 0, 1.106), .349, .018, TRIM), cyl((0, 0, 1.44), .336, .035, GRAY),
        lathe([(1.446, 0), (1.446, .317), (1.496, .37), (1.8, .36), (1.936, .337), (2.06, .251), (2.13, .138), (2.15, 0)], WHITE)]
    for sign in [-1, 1]:
        for z, x in [(.165, .424), (.507, .422), (.699, .347)]:
            items.append(cyl((sign*x, -.276, z), .033, .012, SCREW, rx(np.pi/2), 12))
            items.append(cyl((sign*x, -.284, z), .013, .003, DARK, rx(np.pi/2), 6))
        items.append(box((sign*.507, .013, .21), (.045, .19, .43), GRAY, .019, rad=.021))
        items.append(cyl((sign*.367, 0, 1.225), .051, .108, CHROME, ry(np.pi/2), 16))
    return move(joined(*items), [.038, .323, .144], rx(.36)*rz(-.07)*ry(-.036))

def link(a, b, r1, r2, mat):
    direction = np.array(b)-a
    length = np.linalg.norm(direction)
    axis = unit(np.cross([0, 0, 1], direction))
    rot = Rotation.from_rotvec(axis*np.arccos(direction[2]/length))
    return lathe([(0, .001), (.07*r1, .4*r1), (.25*r1, .71*r1), (.55*r1, .91*r1), (r1, r1), (length-r2, r2), (length-.52*r2, .89*r2), (length-.22*r2, .66*r2), (length-.06*r2, .36*r2), (length, 0)], mat, a, rot, 32)

class Objects:
    def __init__(self, cfg):
        self.p = pot()
        self.hand = palm()
        self.jaws = fingers_mesh(cfg)
        self.pivot = np.array([cfg['fx'], cfg['fy'], cfg['fz']])

    def dynamic(self, position, q):
        bowl = move(self.p, q[:3], Rotation.from_quat(np.roll(q[3:7], -1)))
        rotation = Rotation.identity() if len(position) == 4 else Rotation.from_rotvec(position[4:])
        jaws = joined(*[move(f, p, rotation) for f, p in zip(self.jaws, q[7:].reshape(2, 3))])
        p = position[:3]+self.pivot-rotation.apply(self.pivot)
        palm_model = move(self.hand, p, rotation)
        # Two-link inverse kinematics for the arm upstream of the recorded wrist.
        base = np.array([-2.26, .14, 2.92])
        wrist = p+rotation.apply([-.405, -.253, 1.71])
        v = wrist-base
        forward = unit(v)
        up = unit([0, 0, 1]-forward*forward[2])
        elbow = (wrist+base)/2+up*np.sqrt(max(0, 4.15**2-v @ v/4))
        axis = unit(elbow-wrist)
        a = wrist+axis*.21
        links = [link(wrist+[.38, 0, .015], a+axis*.49, .327, .411, WHITE),
               link(a, elbow, .436, .369, WHITE), link(elbow, base, .44, .46, WHITE)]
        for center, rad in [(elbow, .46), (wrist, .32)]:
            for sign in [-1, 1]:
                for delta, r, h, mat in [(0, rad, .13, GRAY), (.06, rad*.902, .055, STEEL), (.085, rad*.74, .045, WHITE), (.114, rad*.116, .019, STEEL)]:
                    links.append(cyl(center+[0, sign*(rad*.79+delta), 0], r, h, mat, rx(np.pi/2)))
        arm = joined(*links)
        return joined(bowl, jaws, palm_model, arm)

def kitchen():
    # Cabinet, glass-ceramic cooktop and faucet
    items = [deck(), box((3.56, 4.97, .6), (16, .18, 12), WALL),
           box((.32, 3.775, 1.85), (.169, 2.18, 3.12), SIDE, .019),
           box((3.59, 2.95, -2.065), (6.54, 3.68, 3.40), IVORY, .025),
           box((6.76, 2.924, -.155), (.186, 3.639, .845), IVORY, .018),
           box((3.59, 1.045, -1.814), (6.5, .07, 3.93), GRAY),
           box((3.6, 1.013, -.072), (6.44, .095, .505), IVORY, .012)]
    for x in (2., 5.2):
        items.append(box((x, 1.016, -1.79), (3.168, .114, 2.914), IVORY, .026))
        for xs in (x-.663, x+.663):
            items.append(cyl((xs, .907, -.65), .145, .211, STEEL, rx(np.pi/2)))
            items.append(cyl((xs, .931, -.65), .175, .073, GRAY, rx(np.pi/2)))
        items.append(link((x-.75, .77, -.65), (x+.75, .77, -.65), .094, .094, ALUM))
    items.extend([box((2, .956, -1.882), (2.48, .029, 1.673), CAVITY, .013), box((2, .932, -1.881), (2.46, .03, .032), STEEL)])
    for x in (6.832, .35):
        for y in (1.38, 4.38):
            for z in (-.18, -3.34):
                items.append(cyl((x+.023, y, z), .048, .015, STEEL, ry(np.pi/2), 12))
    for x in [1.08, 1.44]:
        items.append(cyl((x, .926, -.06), .115, .107, STEEL, rx(np.pi/2)))
    for y in (2.34, 3.59):
        for r, dr, mat in [(.532, .018, RING), (.243, .023, HOT), (.174, .026, HOT), (.098, .045, HOT)]:
            items.append(lathe([(HOB+.003, r), (HOB+.003, r-dr)], mat, (1.76, y, 0), sides=64))
    # Cooker indicators and screen-printed power symbol
    for y in (2.61, 2.91, 3.21):
        items.append(cyl((2.516, y, HOB+.001), .059, .006, HOT))
    items.append(lathe([(HOB+.004, .059), (HOB+.004, .046)], RING, (2.516, 2.32, 0), sides=24))
    items.append(box((2.516, 2.36, HOB+.004), (.02, .084, .007), RING))
    # Small strainer
    items.append(cyl((5.31, 2.77, FLOOR+.003), .187, .015, CHROME))
    items.append(cyl((5.31, 2.77, FLOOR+.01), .141, .014, GRAY))
    for angle in np.arange(7)*2*np.pi/7:
        items.append(cyl((5.31+.087*np.sin(angle), 2.77+.087*np.cos(angle), FLOOR+.018), .022, .002, DARK, sides=10))
    # Single lever mixer
    x, y = 5.25, 4.272
    items.extend([lathe([(TOP, 0), (TOP, .25), (TOP+.073, .246), (.51, .185), (1.145, .18), (1.206, .131), (1.222, 0)], ALUM, (x, y, 0), sharp=(1, 2, 3, 4)),
        cyl((x+.215, y, .879), .141, .51, ALUM, ry(np.pi/2)), cyl((x+.408, y, .879), .16, .092, CHROME, ry(np.pi/2)),
        link((x+.408, y, .87), (x+.408, y, 1.25), .046, .051, CHROME), cyl((x, y, 1.41), .093, .485, CHROME)])
    for a, b in zip(np.linspace(0, np.pi, 20)[:-1], np.linspace(0, np.pi, 20)[1:]):
        def arc(t):
            return np.array([x, y-.321+.321*np.cos(t), 1.64+.321*np.sin(t)])
        items.append(cyl((arc(a)+arc(b))*.5, .094, .076, CHROME, rx((a+b)*.5), 24))
    items.extend([cyl((x, y-.642, 1.509), .111, .35, ALUM), cyl((x, y-.642, 1.315), .114, .044, TRIM)])
    return joined(*items)
