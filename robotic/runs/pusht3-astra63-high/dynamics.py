"""Impulse dynamics for planar pushing. All impulses are per unit mass."""
from math import sin, cos, exp, copysign, hypot
import numpy as np
from scipy.interpolate import CubicSpline
from constants import (L, W, B, S, RADIUS, MU_STICK, MU_TABLE, BAR_PAD_Y, FRICTION_X,
    FRICTION_Y, STEM_PAD_Y, BAR_PAD_X, GYRATION, COMPLIANCE, TABLE_SLOW,
    STICK_SLIDE, LATENCY, OFFSET)

INV_I = 1 / GYRATION**2
COM = .054
BOXES = ((B/2-COM, W/2, B/2), ((L+B)/2-COM, S/2, (L-B)/2))

# Three regions carrying the normal load. Uneven friction is parameterized
# by the center of friction in the pure translation limit.
bar = (STEM_PAD_Y-FRICTION_Y)/(STEM_PAD_Y+BAR_PAD_Y)
diff = FRICTION_X/BAR_PAD_X
SUPPORT = ((-BAR_PAD_X, -BAR_PAD_Y, (bar-diff)*.5),
           ( BAR_PAD_X, -BAR_PAD_Y, (bar+diff)*.5), (0., STEM_PAD_Y, 1-bar))


def step(state, tip, next_tip, dt):
    x, y, angle, dx, dy, w = state
    c, s = cos(angle), sin(angle)
    # Work in the axes of the block for contact and friction.
    vx, vy = c*dx+s*dy, c*dy-s*dx
    tx, ty = tip[0]-x, tip[1]-y
    px, py = c*tx+s*ty, c*ty-s*tx
    ux, uy = (next_tip[0]-tip[0])/dt, (next_tip[1]-tip[1])/dt
    ux, uy = c*ux+s*uy, c*uy-s*ux

    # Dry friction at each support with a Stribeck effect. Limit the
    # small-speed slope so even a very slow final slide decays stably.
    drag = MU_TABLE*9.81*dt
    dvx = dvy = dw = 0.
    for rx, ry, weight in SUPPORT:
        a, b = vx-w*ry, vy+w*rx
        speed = hypot(a, b)
        k = weight*drag*(1+TABLE_SLOW*exp(-speed/.062))
        k /= max(speed, 2.1*drag*(1+TABLE_SLOW))
        dvx -= a*k
        dvy -= b*k
        dw -= (rx*b-ry*a)*k*INV_I
    vx += dvx
    vy += dvy
    w += dw

    # Circle vs two rectangles, with simultaneous contacts possible at
    # reentrant corners. Include speculative contacts over this time step.
    contacts = []
    soft = COMPLIANCE**2/(dt*(dt+1.7*COMPLIANCE))
    scale = dt/(dt+1.7*COMPLIANCE)
    for center, hx, hy in BOXES:
        rx = min(hx, max(-hx, px))
        ry = center+min(hy, max(-hy, py-center))
        nx, ny = rx-px, ry-py
        length = hypot(nx, ny)
        if length < 1.e-10:
            # Initial overlap with the tip center inside a rectangle.
            # Use the nearest face and the signed (negative) separation.
            if hx-abs(px) < hy-abs(py-center):
                nx, ny = -copysign(1., px), 0.
                rx = -nx*hx
                length = abs(px)-hx
            else:
                nx, ny = 0., -copysign(1., py-center)
                ry = center-ny*hy
                length = abs(py-center)-hy
        else:
            nx, ny = nx/length, ny/length
        gap = length-RADIUS
        # Moment arms for the normal and tangent impulses
        mn, mt = rx*ny-ry*nx, rx*nx+ry*ny
        if gap > .0004 and (ux-vx)*nx+(uy-vy)*ny-w*mn < gap/dt:
            continue
        bias = -gap/dt*(1. if gap > 0 else scale)
        contacts.append((nx, ny, mn, mt, bias, 1+mn*mn*INV_I+soft,
                         mn*mt*INV_I, 1+mt*mt*INV_I, [0., 0.]))

    # Solve the 2x2 effective mass system. Keep a sticking solution only
    # inside the Coulomb cone. Otherwise solve on the sliding boundary.
    # Complementarity disallows pulling. Compliance is an implicit spring
    # and dashpot in the normal direction.
    for _ in range(6 if len(contacts) == 2 else 1):
        for nx, ny, mn, mt, bias, nn, nt, tt, imp in contacts:
            fn, ft = imp
            un = (ux-vx)*nx+(uy-vy)*ny-w*mn+bias-soft*fn
            ut = (uy-vy)*nx-(ux-vx)*ny-w*mt
            det = nn*tt-nt*nt
            pn = fn+(tt*un-nt*ut)/det
            pt = ft+(nn*ut-nt*un)/det
            if abs(pt) > MU_STICK*pn:
                slip = abs(pt)*det/nn
                k = copysign(MU_STICK*(1+STICK_SLIDE*exp(-slip/.095)), pt)
                pn = max(0., (fn*nn+un+ft*nt)/(nn+k*nt))
                pt = k*pn
            vx += nx*(pn-fn)-ny*(pt-ft)
            vy += ny*(pn-fn)+nx*(pt-ft)
            w += INV_I*((pn-fn)*mn+(pt-ft)*mt)
            imp[:] = pn, pt
    dx, dy = vx*c-vy*s, vx*s+vy*c
    return x+dx*dt, y+dy*dt, angle+w*dt, dx, dy, w


def simulate(pose, t, tip):
    """The only driven body is the cylindrical robot tool."""
    tip = np.asarray(tip, dtype=float)[:, ::-1]-[0., .55]
    if len(t) == 1:
        return np.array([pose]), tip
    spline = CubicSpline(t, tip)
    samples = spline(np.clip(t+LATENCY, t[0], t[-1]))
    x, y, a = map(float, pose)
    state = x-OFFSET*sin(a), y+OFFSET*cos(a), a, 0., 0., 0.
    poses = [pose]
    for i, duration in enumerate(np.diff(t)):
        # Increase resolution if the tool is driven unusually fast.
        travel = hypot(*(samples[i+1]-samples[i]))
        n = max(1, round(float(duration)*350), int(travel/.002))
        times = np.linspace(t[i], t[i+1], n+1)+LATENCY
        path = spline(np.clip(times, t[0], t[-1])).tolist()
        for j in range(n):
            state = step(state, path[j], path[j+1], float(duration)/n)
        x, y, a = state[:3]
        poses.append([x+OFFSET*sin(a), y-OFFSET*cos(a), a])
    return np.array(poses), samples
