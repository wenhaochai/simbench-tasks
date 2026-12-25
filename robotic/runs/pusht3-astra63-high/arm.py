"""Approximate UR arm dimensions and elbow-up inverse kinematics."""
import numpy as np
from math import sin, cos, atan2, asin, acos, hypot, pi
from optics import Z, unit
from constants import RADIUS

BASE = np.array([0., -.55, 0.])


def joints(tip):
    # Tool to wrist offset estimated from the blue housing centers.
    end = np.r_[tip+[.0046, -.0108], .289]
    x, y = end[:2]-BASE[:2]
    dist = max(.113, hypot(x, y))
    a = atan2(x, y)+asin(.112/dist)
    forward = np.array([sin(a), cos(a), 0.])
    right = np.array([cos(a), -sin(a), 0.])
    mid = end-.087*forward
    wrist = mid+.112*right
    shoulder = BASE+.089*Z
    delta = wrist-shoulder
    r = np.linalg.norm(delta)
    phi = atan2(delta[2], delta @ forward)+acos(np.clip((r*r+.425**2-.39225**2)/(2*.425*r), -1, 1))
    elbow = shoulder+.425*(cos(phi)*forward+sin(phi)*Z)
    return end, mid, wrist, elbow, shoulder, forward, right


def arm(view, tip):
    tube = view.tube
    end, mid, wrist, elbow, shoulder, f, h = joints(tip)
    p = np.r_[tip, 0.]
    def part(origin, axis, l, r, width, material, bevel=.001, ao=1.):
        tube(origin+axis*l, origin+axis*r, width, material, bevel, ao)
    def cap(origin, axis, start, radius):
        part(origin, axis, start-.003, start, radius+.001, 'black')
        part(origin, axis, start, start+.005, radius, 'blue', .002)
        part(origin, axis, start+.005, start+.034, radius*.936, 'blue', .015)
        tangent = h if abs(axis[2]) > .9 else Z
        across = np.cross(axis, tangent)
        for i in range(3):
            a = i*2*pi/3+1.3
            p = origin+.74*radius*(sin(a)*across+cos(a)*tangent)
            part(p, axis, start+.033, start+.0345, .0034, 'body')
            part(p, axis, start+.0345, start+.035, .0022, 'bolt')
    # Stick and mounting plate. The wrist is slightly eccentric.
    part(p, Z, .002, .193, RADIUS, 'tip', .002)
    p = end-.267*Z
    part(p, Z, .153, .173, .025, 'black')
    part(p, Z, .161, .187, .041, 'rubber', .002)
    part(p, Z, .185, .190, .040, 'black')
    part(p, Z, .190, .211, .0385, 'bolt', .001, .91)
    part(p, Z, .210, .215, .039, 'black')
    for i in range(8):
        a = i*pi/4
        vec = np.array([sin(a), cos(a), 0.])
        part(p+.199*Z, vec, .037, .041, .005, 'bolt')
    part(p+np.array([-.041, 0, 0]), Z, .165, .186, .008, 'bolt')
    part(p+np.array([-.045, 0, 0]), Z, .133, .169, .002, 'black')
    # three wrist revolutes
    part(end, Z, -.055, .013, .0375, 'shell', .002, .85)
    cap(end, Z, .013, .037)
    part(end, f, -.044, .018, .0375, 'shell', .004)
    part(end, f, -.045, -.041, .040, 'bolt')
    part(mid, f, -.012, .044, .0375, 'shell', .003)
    cap(mid, -f, .013, .0375)
    part(mid, h, -.017, .046, .0375, 'shell', .004)
    part(mid, h, .043, .048, .040, 'bolt')
    part(mid, h, .048, .112, .0375, 'shell', .003)
    cap(mid, h, .112, .0375)
    # forearm
    fore = unit(elbow-wrist)
    root = mid+.096*h
    length = np.linalg.norm(elbow-wrist)
    part(root, fore, -.014, .052, .0385, 'shell', .004)
    part(root, fore, .05, length-.043, .036, 'tube')
    part(root, fore, .05, .055, .0375, 'black')
    part(root, fore, .056, .086, .0368, 'tube')
    part(root, fore, .088, .111, .038, 'band')
    part(root, fore, length-.082, length+.018, .041, 'shell', .003)
    # upper arm, shoulder and base
    part(elbow, h, -.128, .007, .052, 'shell', .004)
    cap(elbow, h, .007, .05)
    cap(elbow, -h, .128, .051)
    upper = unit(shoulder-elbow)
    link = elbow-.105*h
    part(link, upper, -.015, .075, .051, 'shell', .003)
    part(link, upper, .072, .35, .043, 'tube')
    part(link, upper, .337, .36, .051, 'black')
    part(link, upper, .343, .357, .052, 'tube')
    part(link, upper, .36, .451, .057, 'body', .008)
    part(shoulder, h, -.137, .022, .060, 'body', .004)
    cap(shoulder, -h, .137, .056)
    cap(shoulder, h, .022, .056)
    part(BASE, Z, .008, .096, .059, 'body', .003)
    part(BASE, Z, .022, .027, .060, 'black')
    part(BASE, Z, -.009, .01, .067, 'bolt', .002, .65)
    part(BASE, Z, -.7, -.009, .049, 'stand', .002)
    part(BASE, Z, .009, .017, .063, 'tube', .001, .57)
    # service loop from the wrist sensor to the cable band
    a = p+.197*Z+.036*np.array([1., 0., 0.])
    d = root+.10*fore+.036*h
    b = a+.201*h+.038*Z-.038*f+.007*(np.array([1., 0., 0.])-h)
    c = d+.029*h-.068*fore+.057*f-.005*(np.array([1., 0., 0.])-h)
    part(p+.197*Z, np.array([1., 0., 0.]), .036, .06, .007, 'rubber')
    last = a
    for t in np.linspace(0, 1, 15)[1:]:
        q = (1-t)**3*a+3*(1-t)**2*t*b+3*t*t*(1-t)*c+t**3*d
        delta = unit(q-last)*.001
        tube(last-delta, q+delta, .00285, 'rubber')
        last = q
