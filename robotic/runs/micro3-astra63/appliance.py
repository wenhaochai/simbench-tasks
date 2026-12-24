"""Countertop, enamel appliance, cavity, turntable and front and back of lid."""
import numpy as np
from geometry import W, H, D, BUTTON, rx, rz
from mesh import Build, X, Y, Z, rounded_rect, I

ENAMEL = (143, 151, 159, 14., 27.)
PEARL = (132, 147, 158, 16., 26.)
WHITE = (144, 147, 147, 7., 19.)
SEAM = (62, 65, 70, 4, 13)
SEAL = (26, 26, 26, 8, 24)
TABLE_Z = -565.
WIDTH = W + 79.
DEPTH = 325.


def surround(b, l, r, t, bottom, depth, thick, mat, holes):
    # Fill a panel in XZ except for rectangular openings.
    xl, xr, top, bot = holes
    for a, e, u, v in [(l, r, t, top), (l, r, bot, bottom),
                        (l, xl, top, bot), (xr, r, top, bot)]:
        b.box([(a+e)/2, depth+thick/2, (u+v)/2], [e-a, thick, u-v], mat)


def cabinet(oven, lamp=True):
    b = Build()
    # The deep recess in the front needs separate sides, top and back.
    b.box([WIDTH/2, (DEPTH+D)/2, -3.7], [WIDTH, DEPTH-D, 7.4], WHITE, 3.)
    b.box([WIDTH/2, (DEPTH+D)/2, -229.], [WIDTH, DEPTH-D, 15.], SEAM, 3.)
    for x in (5., WIDTH-5.):
        b.box([x, (DEPTH+D)/2, -118.], [10., DEPTH-D, 234.], WHITE, 4.)
    b.box([WIDTH/2, DEPTH-10, -115.], [WIDTH-5, 20, 225], WHITE, 3.)
    for x in (33, WIDTH-33):
        for y in (53, DEPTH-49):
            b.rod([x, y, -249.6], [x, y, -232], 14.2, SEAL, 18, 2.)
    # Fascia, hinge, recess and dark latch slots.
    lip = (121, 126, 132, 8, 17)
    surround(b, 1., W+5, -2., -235., D+1., 9., lip, (36., 310., -32., -205.))
    for z in (-74., -153.):
        b.box([338., D+.8, z], [10., 2.1, 23.], (12, 10, 10), .8)
    for z in (-5., -232.):
        b.box([19., D+1., z], [29., 22., 6.], SEAM, 2.)
        b.rod([14, 10, z-6], [14, 10, z+5], 4.5, SEAL, 14)
    for x in (42., 304.):
        b.box([x, D+1, -12], [26., 5., 7.4], WHITE, 1.5)
    b.box([W+1., 16., -H/2], [3., 23., H-2.], (87, 93, 102), 1.)
    # Leave room for the button to slide into its guide. The front face
    # is perforated by an oval annulus and a cylindrical counterbore.
    around = [W+8.75, W+72.25, -197., -230.]
    surround(b, W+1., WIDTH, 0., -H, .25, 45., PEARL, around)
    center = BUTTON[[0, 2]]
    outline = rounded_rect(60., 28.4, 12.6, n=8)+center
    outer = rounded_rect(63.5, 33., .05, n=8)+center
    for i, v in enumerate(outline):
        u = outline[i-1]
        quad = np.array([[x, .25, z] for x, z in (u, outer[i-1], outer[i], v)])
        b.surface(quad, -Y, [(0, 1, 2), (0, 2, 3)], PEARL)
        du = np.array([v[0]-u[0], 0., v[1]-u[1]])
        b.plane([u[0], .25, u[1]], du, 30.*Y, (68, 76, 85), -Y)
    b.box([W+40., 57., -H/2], [78., 42., H-1], ENAMEL, 2.5)
    b.box([WIDTH-21., 160., -120.], [39., 280., 224.], ENAMEL, 3.)
    for y in range(76, 210, 7):
        b.box([WIDTH+.2, y, -68.], [1.3, 2.9, 62.], (65, 65, 60), .6)
    # Turntable, cavity, spindle, and incandescent lamp. Use prelit values
    # for the diffuse, multiply reflected warm light inside the box.
    def glow(col):
        return (*[int(x * (1. if lamp else .27)) for x in col], 0, -1)
    sides = glow([89, 111, 153])
    b.plane([36, 30, -205], 274*X, 270*Y, glow([95, 116, 161]))
    b.plane([36, 30, -32], 274*X, 270*Y, glow([53, 72, 99]))
    for x in (36, 310):
        b.plane([x, 30, -205], 270*Y, 173*Z, sides)
    b.plane([36, 300, -205], 274*X, 173*Z, glow([61, 79, 111]))
    b.box([308., 83., -84.], [6, 80, 71], glow([134, 168, 195]), 2.8)
    b.box([304, 83., -84.], [3, 63, 60], glow([190, 228, 255]), 1.)
    for y in range(58, 113, 9):
        b.box([302, y, -84], [2, 2, 60], glow([151, 188, 223]))
    ctr = np.array([173., 157., -205.])
    def disk(r, a, depth, col):
        b.rod(ctr+a*Z, ctr+(a+depth)*Z, r, glow(col), 80, .35)
    disk(126., 0., .35, (78, 99, 136))
    disk(120., .35, .3, (87, 110, 149))
    disk(85., .66, .25, (61, 74, 110))
    disk(80., .95, .3, (51, 61, 91))
    disk(72., 1.3, .27, (87, 111, 150))
    for t in (-1.5, .6, 2.7):
        q = ctr+83*np.array([np.cos(t), np.sin(t), 0])
        b.rod(q+Z, q+9*Z, 5., glow([99, 128, 172]), 16)
        b.rod(q+8*Z, q+10*Z, 2., glow([51, 63, 97]), 16)
    # A thin glass rim and a three-spoke drive boss.
    b.lathe(ctr, Z, [(116, 3), (121, 4.5), (123, 7), (122, 8), (121, 8),
                     (120, 6), (116, 5)], glow([105, 128, 168]), 84)
    disk(16., 1.65, 5., (104, 125, 165))
    disk(14., 6.6, 2., (90, 112, 155))
    for t in (0, 2.094, 4.189):
        b.box(ctr+rz(t)@[9., 0., 9.], [11., 6., 3.], glow([125, 150, 192]), 1., rz(t))
    m = b.done()
    # Interior contact shadow towards the rear and the porcelain edges.
    pts = m.p
    lit = (m.mat[:, 4]<0) & (m.mat[:, 2]<200)
    v = pts[lit]
    fade = .72 + .39*np.clip((277.-v[:, 1])/200., 0, 1.)
    fade *= .88 + .12*np.clip(np.minimum(v[:, 0]-36., 310.-v[:, 0])/29., 0, 1)
    m.mat[lit, :3] *= fade[:, None]
    return m.at(oven.axes, oven.base)


def cap(oven):
    b = Build()
    b.chamfer(rounded_rect(57.6, 26., 11.6)+BUTTON[[0, 2]], 0., 17., (139, 149, 161, 8., 54.),
              np.array([X, Z, Y]).T)
    b.chamfer(rounded_rect(54., 22.4, 10.)+BUTTON[[0, 2]], -.65, .1, PEARL,
              np.array([X, Z, Y]).T)
    return b.done().at(oven.axes, oven.base)


def swinging_panel():
    b = Build()
    b.box([W/2, D/2, -H/2], [W-1.6, D, H-1.], PEARL, 4.9, steps=3)
    # Gasket and inside window.
    a = np.array([X, Z, Y]).T
    for w, h, radius, y, mat in [(319., 213., 13., D+.7, (88, 91, 95)),
                                 (310., 207., 12., D+1.4, (116, 117, 110)),
                                 (278., 164., 13., D+2., SEAL),
                                 (262., 151., 12., D+2.7, (46, 53, 47, 28., 28.)),
                                 (235., 129., 9., D+3., (31, 35, 30, 38., 23.))]:
        b.chamfer(rounded_rect(w, h, radius)+[170., -118.], D-.2, y, mat, a)
    # Two striker hooks are hinged to the inside edge.
    for z in (-74., -153.):
        b.box([339., D+1., z], [12., 6., 21.], SEAM, 2.)
        b.box([339., D+15., z], [7., 32., 10.], (12, 10, 9, 6, 35), 1.3)
        b.box([339., D+29., z-4.], [7., 6., 14.], (12, 10, 9), 1.3, rx(.23))
    return b.done()


def cord(oven):
    # Black cable draped over the tabletop off to the side.
    b = Build()
    p = np.array([[-2, 269, -223], [-63, 283, -235], [-103, 301, -237],
                  [-162, 339, -240], [-193, 348, -243], [-226, 346, -246],
                  [-246, 331, -242], [-249, 301, -237], [-242, 279, -230]])
    b.pipe(p, 3.2, (19, 18, 18), 12)
    b.box([-243, 267, -228], [17, 32, 24], SEAL, 6.)
    b.box([-239, 208, -236], [58, 159, 25], WHITE, 6.)
    return b.done().at(oven.axes, oven.base)
