"""visual shape of the arm, made from simple solids measured in the dev videos. Frames: 0 base, 1..6 links, 'fl','fr' fingers."""
import numpy as np
from raster import *
BLK = (27, 27, 23); DK = (19, 20, 17); SIL = (150, 147, 140); WHT = (178, 178, 172); MET = (150, 153, 150); CAB = (38, 39, 38)

G = dict(yo=-0.0003, fw=0.80, ftip=-0.006, fin=0.0013, fx=0.0009, fhx=0.0067, oz0=0.0081, oz1=0.001, oy=0.0036, ox0=0.0042, ox1=-0.0087, bw=-0.0061, bz0=-0.0003, bx=0.0014, wr=-0.0003, hr=-0.004, hl=-0.0096, fr=-0.0007, cy0=-0.0021, cy1=-0.0075, cz0=0.002, cz1=-0.001, px=-0.0062, pz=0.0001, bf=-0.0124, by=0.0072, bs=-0.0072)
def finger(s, xo=0.):
    # moving finger: y is measured from the pad face, outward
    P = np.array([[0, .092], [0, .148], [.002, .1505], [.0085, .1505], [.0100, .147], [.0125, .136], [.018, .122], [.026, .108], [.033, .098], [.035, .088], [.034, .078], [.018, .074], [.004, .080]])
    xo = G['fx']; hx = G['fhx']; P[:, 0] = np.maximum(P[:, 0]*G['fw'], 0)+G['fin']; P[:, 1] += G['ftip']*np.clip((P[:, 1]-.07)/.08, 0, 1); P = P*[s, 1]+[G['yo'], 0]
    return [(extrude(P, -hx+xo, hx+xo), BLK, .25), (box(np.array([-.012+xo, min(s*.004, s*.030)+G['yo'], .066]), np.array([.012+xo, max(s*.004, s*.030)+G['yo'], .080])), DK, .15),
            (cyl([-hx-.0015+xo, s*.022+G['yo'], .084], [-hx+.001+xo, s*.022+G['yo'], .084], .0035, 10), MET, .5)]

def parts():
    w = G['wr']; yo = G['yo']; oy = G['oy']; z0 = G['oz0']; z1 = G['oz1']; bw = G['bw']; Y = np.array([0, yo, 0]); mv = lambda m: (m[0]+Y, m[1])
    L = []; add = lambda f, m, col, sp=.2: L.append(dict(frame=f, mesh=m, col=col, spec=sp))
    # wrist (link 5 -> flange), white ring, flange
    add(6, lathe([(.029+w, -.075), (.0295+w, -.060), (.0290+w, -.026)], 32), BLK, .3)
    add(6, lathe([(.0294+w, -.0245), (.0294+w, -.0065)], 32), WHT, .1)
    add(6, lathe([(.0282+w, -.0065), (.0275+w, .012)], 32), DK, .2)
    rg = np.random.default_rng(3)
    for a, z, da, dz in zip(rg.uniform(1.6, 4.7, 46), rg.uniform(-.0225, -.0085, 46), rg.uniform(.01, .045, 46), rg.uniform(.0004, .0016, 46)):
        c = lambda r, b: [r*np.cos(b), r*np.sin(b)]; r0 = .0298
        add(6, (np.array([[*c(r0, a-da), z-dz], [*c(r0, a+da), z-dz], [*c(r0, a+da), z+dz], [*c(r0, a-da), z+dz]]), np.array([[0, 1, 2], [0, 2, 3]])), (70, 72, 72), 0)
    # gripper body
    add(6, mv(box([-.030-G['bx'], -.033-bw, .014+G['bz0']], [.030, .033+bw, .060])), BLK, .2)
    add(6, mv(box([-.036-G['bx'], -.020, .016+G['bz0']], [-.029-G['bx'], .020, .066])), DK, .3)
    for s in (1, -1):
        add(6, mv(extrude(np.array([[.031, .034+z0], [.060, .040+z0], [.078+oy, .043+z0], [.078+oy, .064+z1], [.073+oy, .064+z1], [.072+oy, .057+z1], [.031, .064+z1]])*[s, 1], -.020+G['ox0'], .016+G['ox1'])), BLK, .25)
        add(6, mv(box([-.012, min(s*.034, s*.072), .052], [.010, max(s*.034, s*.072), .060])), DK, .2)
    add(6, mv(box([-.016, -.034, .058], [.016, .034, .072])), DK, .15)
    # camera bracket and camera
    add(6, extrude([[-.074, .010], [-.066, .006], [.022+G['px'], .004], [.022+G['px'], .022+G['pz']], [.010+G['px'], .034+G['pz']], [-.066, .034+G['pz']], [-.074, .030+G['pz']], [-.077, .020]], -.082, -.078), (47, 46, 41), .25)
    add(6, extrude([[-.040, -.002], [.018, -.002], [.018, .012], [-.040, .012]], -.080, -.028), BLK, .2)
    add(6, rbox([-.084, -.078+G['cy0'], .029+G['cz0']], [-.060, .012+G['cy1'], .054+G['cz1']], .0085, 1), SIL, .5)
    for y in np.linspace(-.068, 0, 19): add(6, box([-.0846, y, .0400], [-.0836, y+.0018, .0455]), (40, 41, 40), 0)
    for y in (-.0603, -.0158): add(6, cyl([-.0850, y, .0222], [-.0815, y, .0222], .0068, 16, .0068), MET, .9); add(6, cyl([-.0856, y, .0222], [-.0849, y, .0222], .0036, 12), (105, 107, 106), .3)
    add(6, tube(np.array([[-.072, -.078, .042], [-.072, -.100, .041]]), .0052, 10), CAB)
    # joint 5 housing and forearm
    add(5, cyl([0, 0, -.032], [0, 0, .030], .0325+G['hr'], 32), BLK, .35)
    for z0, z1 in ((-.040-G['hl'], -.0325), (.0305, .038+G['hl'])): add(5, cyl([0, 0, z0], [0, 0, z1], .0365+G['hr'], 32), (36, 37, 36), .4)
    add(4, lathe([(.036+G['fr'], -.215), (.036+G['fr'], -.150), (.033+G['fr'], -.060), (.031+G['fr'], -.030)], 32), BLK, .3)
    for x in (-.012, .012): add(4, cyl([-.0305, x, -.055], [-.0345, x, -.055], .004, 10), MET, .6)
    # elbow, upper arm, shoulder, base
    add(3, cyl([0, 0, -.050], [0, 0, .050], .045, 28), BLK, .3)
    add(2, extrude([[0, -.045], [.285, -.040], [.285, .040], [0, .045]], -.035, .035, (0, 1, 2)), BLK, .3)
    add(2, cyl([0, 0, -.055], [0, 0, .055], .052, 28), BLK, .3)
    add(0, cyl([0, 0, .0], [0, 0, .075], .052, 32), BLK, .3)
    add(0, rbox([-.09, -.0975+G['by']-G['bs'], -.012], [.056+G['bf'], .0925+G['by']+G['bs'], .006], .008, 2), (34, 32, 28), .2)
    for s, n in ((1, 'fl'), (-1, 'fr')):
        for m, c, sp in finger(s): add(n, m, c, sp)
    return L
