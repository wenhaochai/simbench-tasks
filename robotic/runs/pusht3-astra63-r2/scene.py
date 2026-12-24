"""Geometry of the arm, tool and block for the two cameras."""
import numpy as np
from raster import X, Y, Z, unit
from dynamics import RADIUS, BOXES

# Material numbers for the deferred shader.
RED, ROD, GRAY, BLUE, LINK, SILVER, BLACK, WIRE, DARK, POST, HEX, RIM, BASE = range(1, 14)


def block(buf, pose):
    x, y, a = pose
    c, s = np.cos(a), np.sin(a)
    ax = np.array([c, s, 0])
    ay = np.array([-s, c, 0])
    center = np.array([x, y, 15.])
    axes = np.array([ax, ay, Z])
    for half_width, lo, hi in BOXES:
        buf.box(center + .5*(lo+hi)*ay, [2.*half_width, hi-lo, 30.], RED, axes)


def kinematics(tip):
    # Analytic, elbow-up IK. The shoulder and forearm axes are offset
    # sideways, with a pair of perpendicular axes in the wrist. Keeping the
    # last axis vertical leaves a 2-link problem in the rotating reach plane.
    base = np.array([80., -520., 122.])
    tool = np.array([tip[0], tip[1], 0.])
    delta = tool - base * [1., 1., 0.]
    reach = np.linalg.norm(delta)
    yaw = np.arctan2(delta[0], delta[1]) + np.arcsin(min(.999, 109.15/max(reach, 1.)))
    right = np.array([np.cos(yaw), -np.sin(yaw), 0.])
    front = np.array([np.sin(yaw), np.cos(yaw), 0.])
    wrist3 = tool + 304.*Z
    wrist2 = wrist3 - 94.65*front
    wrist1 = wrist2 + 109.15*right
    line = wrist1 - base
    span = np.linalg.norm(line)
    along = unit(line)
    dist = (span**2 + 425.**2 - 392.25**2)/(2.*max(span, 1.))
    rise = np.sqrt(max(0., 425.**2 - dist**2))
    elbow = base + dist*along + rise*np.cross(right, along)
    return tool, front, right, wrist3, wrist2, wrist1, elbow, base


def robot(buf, joints):
    tool, d, r, w3, w2, w1, elbow, base = joints
    tube, ball = buf.tube, buf.sphere

    def ring(center, axis, lo, hi, radius, material, end_radius=None):
        tube(center + lo*axis, center + hi*axis, radius, material, end_radius)

    def cap(center, axis, size=1., screws=False):
        # Slightly domed motor covers with seam and rounded edge.
        ring(center, axis, -2*size, 1*size, 38.8*size, DARK)
        ring(center, axis, 0., 4*size, 39.2*size, RIM)
        ring(center, axis, 4*size, 25*size, 38.5*size, BLUE, 37.3*size)
        ring(center, axis, 25*size, 31*size, 37.3*size, BLUE, 35.8*size)
        ring(center, axis, 31*size, 36*size, 35.8*size, BLUE, 31.*size)
        ring(center, axis, 36*size, 38*size, 31.*size, BLUE, 24.*size)
        if screws:
            for t in [0., 2.0944, -2.0944]:
                a = center+36*axis+30.5*(np.cos(t)*Y+np.sin(t)*X)
                ring(a, axis, -4., .5, 4.6, DARK)
                ring(a, axis, 0., 1., 3.5, SILVER)
                ring(a, axis, 1., 1.5, 2.1, HEX)

    # Upright support, turntable and shoulder.
    ring(base, Z, -560, -95, 41, POST)
    ring(base, Z, -96, -88, 59, DARK)
    ring(base, Z, -88, -79, 65, BASE)
    ring(base, Z, -79, -76, 62, SILVER)
    for t in np.arange(6)*np.pi/3.:
        a = base+55.*(np.cos(t)*X+np.sin(t)*Y)
        ring(a, Z, -77, -71, 5., DARK)
    ring(base, Z, -76, -69, 49, BLACK)
    ring(base, Z, -69, -61, 49, BASE)
    ring(base, Z, -61, 12, 49, GRAY)
    ball(base+Z*12, 49, GRAY)
    cap(base+18*Z, Z, 1.27)
    ring(base, r, -82, -40, 48, GRAY)
    ring(base, r, -81, -78, 49, SILVER)
    ring(base, r, -154, -81, 48, GRAY)
    cap(base-154*r, -r, 1.22)

    # Offset upper arm and forearm, including the cable clamp.
    shoulder_joint = base-135*r
    elbow_joint = elbow-135*r
    upper = unit(elbow-base)
    lower = unit(elbow-w1)
    ring(shoulder_joint, upper, -7, 85, 46, GRAY)
    ring(shoulder_joint, upper, 84, 89, 46.6, DARK)
    tube(shoulder_joint+89*upper, elbow_joint-59*upper, 44, LINK)
    ring(elbow_joint, upper, -60, 12, 45, GRAY)
    ring(elbow, r, -160, -80, 45, GRAY)
    ring(elbow, r, -81, -76, 45.5, SILVER)
    ring(elbow, r, -76, 8, 44, GRAY)
    cap(elbow+7*r, r, 1.13)
    ring(elbow, lower, -58, 4, 42, GRAY)
    tube(w1+45*lower, elbow-57*lower, 34.5, LINK, 37.)
    ring(w1, lower, 78, 104, 37.5, BLACK)
    ring(w1, lower, 77, 80, 37.7, DARK)
    ring(w1, lower, 103, 105, 37.7, DARK)
    ring(w1, lower, 44, 49, 36., SILVER)
    ring(w1, lower, 41, 45, 36., BLACK)
    ring(w1, lower, -2, 42, 35, GRAY)

    # Three wrist joints. The wrist-to-tool transform is fixed.
    ring(w1, r, -53, 14, 37., GRAY)
    cap(w1+14*r, r, .96)
    ring(w1, r, -56, -53, 37.3, BLACK)
    ring(w1, r, -60, -56, 37.8, SILVER)
    ring(w2, r, -6, 50, 35.5, GRAY)
    ring(w2, d, -15, 51, 37., GRAY)
    cap(w2-14*d, -d, .96)
    ring(w2, d, 48, 51, 37.5, BLACK)
    ring(w2, d, 51, 54, 37., SILVER)
    ring(w3, d, -41, 4, 36., GRAY)
    ring(w3, Z, -56, 3, 37., GRAY)
    cap(w3+2.*Z, Z, 1., True)
    ring(tool, Z, 246, 249, 36., DARK)
    ring(tool, Z, 242, 246, 36.5, BLACK)
    ring(tool, Z, 218, 244, 37., SILVER)
    ring(tool, Z, 212, 219, 38., BLACK)
    ring(tool, Z, 190, 215, 41.5, BLACK)
    ring(tool, Z, 185, 190, 35, DARK, 41.5)
    ring(tool, Z, 175, 186, 18, DARK, 25)
    # Black cylindrical pusher; the lower tip is just above the desk.
    ring(tool, Z, 4.5, 183, RADIUS, ROD)
    ring(tool, Z, 2., 4.5, RADIUS-2., ROD, RADIUS)
    for t in np.arange(6)*np.pi/3.:
        dr = np.cos(t)*Y+np.sin(t)*X
        screw = tool+231*Z+37*dr
        ring(screw, dr, -2, 1.3, 5.5, DARK)
        ring(screw, dr, 1., 2., 3.7, LINK)
        ring(screw, dr, 2., 2.4, 1.9, HEX)
    # Small latch, tool cable socket and cable between flange and forearm.
    latch = tool - 42*X + 199*Z
    ring(latch, Z, -8, 20, 10, BASE)
    ring(latch, Z, 19, 22, 10.5, SILVER)
    buf.wire([latch+13*Z, latch-6*X+15*Y, latch+14*X+38*Y-20*Z], 2., SILVER)
    socket = tool+229*Z
    ring(socket, X, 34, 53, 8, DARK)
    ring(socket, X, 53, 63, 6, WIRE)
    start = socket+62*X
    end = w1+90*lower+34*r
    a = start + 128*X + 3*Y + 40*Z
    b = end + 108*r - 86*lower
    u = np.linspace(0., 1., 19)[:, None]
    line = (1-u)**3*start + 3*(1-u)**2*u*a + 3*(1-u)*u**2*b + u**3*end
    buf.wire(line, 3.05, WIRE)
