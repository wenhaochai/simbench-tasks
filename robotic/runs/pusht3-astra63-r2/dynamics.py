"""Planar rigid body with dry friction and a kinematically driven cylinder.

Mass-normalized equations in mm and seconds. Normal constraint impulses are
inelastic. The two boxes are parts of one body with one inertia; in a notch
there can be two contacts, coupled through its velocity.
"""
from math import cos, sin, sqrt, ceil
import numpy as np
from scipy.interpolate import CubicSpline

G = 9810.
I_INV = 1. / (59. ** 2)   # inverse squared radius of gyration
RADIUS = 12.35
BEVEL = 1.
MU_ROD = .124265
MU_TABLE = .87348
REG_SPEED = 9.683
# Fitted symmetric table friction tensor with trace 2 (absolute scale in MU_TABLE).
AXX, AXY, AYY = .96434, .057851, 1.03566
CONTACT_HEIGHT = 28.
MAX_DT = .002
# Half width, lower and upper y in body coordinates. The origin is 54 mm
# below the outer edge of the cross bar.
BOXES = ((80., -54., -14.), (20., -14., 106.))

# Effective quadrature for the pressure distribution. Each tuple gives a
# support position on the bottom of the T and its share of the friction load.
PATCHES = ((-70.6466, -34.8335, .3533594), (70.6466, -34.8335, .3444584),
           (-8.8604, 104.1605, .1510911), (8.8604, 104.1605, .1510911))
# A linear change of pressure across the footprint models load transfer when
# pushing above the table. Use the inverse second moment about the mean so
# the first moment of the change is the requested shift (and the sum is 0).
_points = np.array(PATCHES)
_mean = _points[:, 2] @ _points[:, :2]
_dev = _points[:, :2] - _mean
_grad = _dev @ np.linalg.inv(_dev.T @ (_points[:, 2:] * _dev))
SUPPORT = tuple((*pt, float(ax), float(ay)) for pt, (ax, ay) in zip(PATCHES, _grad))

def contact(x, y, hw, low, high):
    """Circle vs. a rounded rectangle, in the T's body frame."""
    w, lo, hi = hw-BEVEL, low+BEVEL, high-BEVEL
    qx, qy = min(w, max(-w, x)), min(hi, max(lo, y))
    dx, dy = qx-x, qy-y
    d2 = dx*dx + dy*dy
    if d2 > (RADIUS+BEVEL+5.)**2:
        return None
    if d2 > 1.e-16:
        d = sqrt(d2)
        nx, ny = dx/d, dy/d
    else:
        # Can occur if the estimated initial shapes interpenetrate.
        d, nx, ny = max((x-w, -1., 0.), (-x-w, 1., 0.),
                        (lo-y, 0., 1.), (y-hi, 0., -1.))
        qx, qy = x+d*nx, y+d*ny
    rx, ry = qx-BEVEL*nx, qy-BEVEL*ny
    rn, rt = rx*ny - ry*nx, rx*nx + ry*ny
    # 2x2 contact space inverse mass J M^-1 J^T, basis n and t=(-ny,nx).
    a = 1. + rn*rn*I_INV
    b = rn*rt*I_INV
    c = 1. + rt*rt*I_INV
    return [nx, ny, rx, ry, a, b, c, d-RADIUS-BEVEL, 0., 0.]


def impulse(z, du, dv, vx, vy, omega, dt):
    nx, ny, rx, ry, a, b, c, gap, old_n, old_t = z
    ux, uy = du-vx+ry*omega, dv-vy-rx*omega
    # Include the initial gap: a normal impulse is admissible only on impact
    # within this step or when already touching. Stabilize small penetrations
    # with a capped separating velocity, never by translating the body.
    bias = (gap if gap >= 0 else .35*max(gap, -.6)) / dt
    normal = ux*nx + uy*ny - bias + a*old_n + b*old_t
    j = k = 0.
    if normal > 0.:
        tangent = uy*nx - ux*ny + b*old_n + c*old_t
        # Sticking trial. If outside the friction cone, solve at a sliding
        # edge instead, still satisfying the normal constraint.
        j0, k0 = normal*c-tangent*b, tangent*a-normal*b
        if abs(k0) <= MU_ROD*j0:
            det = a*c-b*b
            j, k = j0/det, k0/det
        else:
            f = MU_ROD if k0 >= 0. else -MU_ROD
            j = normal / (a+b*f)
            k = f*j
    ix = (j-old_n)*nx - (k-old_t)*ny
    iy = (j-old_n)*ny + (k-old_t)*nx
    z[8], z[9] = j, k
    return vx+ix, vy+iy, omega+(rx*iy-ry*ix)*I_INV


def simulate(q0, time, tip):
    """Integrate one trajectory. The only input to the body is via contact."""
    x, y, theta = map(float, q0)
    out = np.empty((len(time), 3))
    out[0] = q0
    if len(time) < 2:
        return out
    path = CubicSpline(time, tip)
    u = v = omega = 0.             # world linear velocity, angular velocity
    lx = ly = 0.                    # pressure shift in body coordinates
    for frame, (t0, t1) in enumerate(zip(time, time[1:]), 1):
        # Subdivide by both duration and travel for stick motions at other speeds.
        n = max(1, ceil((t1-t0)/MAX_DT-1e-7),
                ceil(np.linalg.norm(tip[frame]-tip[frame-1])/1.5))
        dt = float((t1-t0)/n)
        rod = path(np.linspace(t0, t1, n+1)).tolist()
        for (sx, sy), (ex, ey) in zip(rod, rod[1:]):
            c, s = cos(theta), sin(theta)
            dx, dy = sx-x, sy-y
            bx, by = c*dx+s*dy, c*dy-s*dx
            contacts = []
            if abs(bx) < 80.+RADIUS+5. and -54.-RADIUS-5. < by < 106.+RADIUS+5.:
                for box in BOXES:
                    z = contact(bx, by, *box)
                    if z is not None:
                        contacts.append(z)
            if not contacts and u*u+v*v+omega*omega < 1.e-14:
                u = v = omega = lx = ly = 0.
                continue

            vx, vy = c*u+s*v, c*v-s*u
            oldx, oldy = vx, vy
            # Oppose the local velocity at each support with regularized
            # Coulomb friction; small measured anisotropy in the table frame.
            fx = fy = torque = 0.
            for px, py, load, ax, ay in SUPPORT:
                ux, uy = vx-omega*py, vy+omega*px
                h = load*max(.05, 1.+ax*lx+ay*ly) / sqrt(ux*ux+uy*uy+REG_SPEED**2)
                gx, gy = h*ux, h*uy
                wx, wy = c*gx-s*gy, s*gx+c*gy
                wx, wy = AXX*wx+AXY*wy, AXY*wx+AYY*wy
                gx, gy = c*wx+s*wy, c*wy-s*wx
                fx += gx
                fy += gy
                torque += px*gy - py*gx
            # Limit to the impulse that minimizes kinetic energy along this
            # friction wrench. This keeps dry friction from overshooting rest.
            scale = G*MU_TABLE*dt
            power = fx*fx+fy*fy+torque*torque*I_INV
            if power > 1e-16:
                scale = min(scale, (fx*vx+fy*vy+torque*omega)/power)
            vx -= scale*fx
            vy -= scale*fy
            omega -= scale*torque*I_INV
            free_x, free_y = vx, vy

            if contacts:
                dx, dy = (ex-sx)/dt, (ey-sy)/dt
                du, dv = c*dx+s*dy, c*dy-s*dx
                # Projected Gauss-Seidel for contacts sharing the same body.
                for it in range(7 if len(contacts) == 2 else 1):
                    for z in contacts:
                        vx, vy, omega = impulse(z, du, dv, vx, vy, omega, dt)
                    if it and contacts[0][8]*contacts[1][8] == 0.:
                        break

            # Pitch/roll moment balance: rod force minus inertial force at
            # the 15 mm center height. Limit and smooth the load transfer.
            tx = (CONTACT_HEIGHT*(vx-free_x) - 15.*(vx-oldx))/(G*dt)
            ty = (CONTACT_HEIGHT*(vy-free_y) - 15.*(vy-oldy))/(G*dt)
            norm = sqrt(tx*tx+ty*ty)
            if norm > 20.:
                tx, ty = tx*20./norm, ty*20./norm
            a = min(1., dt/.009)
            lx, ly = lx+a*(tx-lx), ly+a*(ty-ly)
            u, v = c*vx-s*vy, s*vx+c*vy
            x += dt*u
            y += dt*v
            theta += dt*omega
        out[frame] = x, y, theta
    return out
