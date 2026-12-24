"""Reduced-coordinate contact simulation. SI for dynamics, mm for geometry.

Two rigid kinematic hands; one spring plunger; one rotor and a catch. In the
oven basis the closed panel extends along +X, the user is on the -Y side,
and positive hinge displacement rotates the panel about -Z.
"""
import math
import numpy as np
from geometry import W, H, D, PIVOT, BUTTON, fingers

# Mass properties and passive parts. The short-throw spring bears on the
# inside of the door only while compressed. All rotational units are radians.
INERTIA = .046
THROW = .055
SPRING = 52.90        # N m / rad
DRY = .06016          # N m
VISCOUS = .00636      # N m s
CATCH_ARC = .0185
BUTTON_MASS = .041
BUTTON_K = 670.
BUTTON_B = 475.       # includes dissipation in the release linkage
RELEASE = .01194      # m of plunger travel
PAD_K = 3200.         # N/m incl. compliance in tool chain
PAD_B = 82.
MAX_STEP = .001


def proxies(arm, oven):
    """Rounded contact pads, knuckle, palm, wrist. In hinge coordinates."""
    spread, reach = fingers(arm.g)
    shape, radii = [], []
    def sphere(x, y, z, radius):
        p = np.column_stack(np.broadcast_arrays(x, y, z, arm.g)[:3])
        shape.append(p)
        radii.append(radius)
    for sign in (-1, 1):
        # Pad corners (the gripper sensor drives only this linkage).
        for a in (-1, 1):
            for b in (-1, 1):
                sphere(sign*spread+a*1.4, 3.+5.5*b, reach+5., 5.)
        sphere(sign*spread, 3., reach-5., 6.)
        sphere(sign*(spread*.65+13), 1., 116., 7.)
        sphere(sign*33., 0., 88., 12.)
    sphere(0., 0., 80., 20.)
    sphere(0., 0., 46., 22.)
    sphere(0., 0., 9., 24.)
    sphere(0., 0., -25., 27.)
    p = np.stack(shape, 1) @ arm.r.transpose(0, 2, 1) + arm.p[:, None, :]
    return (p - oven.pivot) @ oven.axes, np.array(radii)


def plunger_surface(xyz, radii):
    # Support height of all colliders over the (rounded) button footprint.
    p = xyz + (PIVOT - BUTTON)
    dx = np.maximum(0., abs(p[:, :, 0]) - 24.)
    dz = np.maximum(0., abs(p[:, :, 2]) - 9.7)
    h2 = (radii + 3.)**2 - dx*dx - dz*dz
    extension = p[:, :, 1] + np.sqrt(np.maximum(h2, 0.)) - 3.
    # Finite rear extent: a proxy beyond the back of the button guide
    # cannot bear on the front surface. There is no adhesive force.
    active = (h2 > 0.) & (p[:, :, 1] - radii < 34.)
    return np.where(active, extension, -1000.).max(1)*.001


def door_contact(xyz, velocity, radii, angle, omega):
    """Unilateral compliant sphere/box manifold. Collapse to deepest point.

    The damping uses relative normal velocity including the rotation of the
    door. The torque is the moment of the normal load about the pin. There
    is no adhesion or grasp; the tool can freely slide or lose contact.
    """
    c, s = math.cos(angle), math.sin(angle)
    x = c*xyz[:, 0] - s*xyz[:, 1] + PIVOT[0]
    y = s*xyz[:, 0] + c*xyz[:, 1] + PIVOT[1]
    z = xyz[:, 2]
    if y.max() < -27. or y.min() > D+27.:
        return 0.
    dx = np.clip(x, 0., W) - x
    dy = np.clip(y, 0., D) - y
    dz = np.clip(z, -H, 0.) - z
    length = np.sqrt(dx*dx + dy*dy + dz*dz)
    depth = radii - length
    j = int(depth.argmax())
    if depth[j] <= 0.:
        return 0.
    if length[j] > 1e-8:
        nx, ny, nz = dx[j]/length[j], dy[j]/length[j], dz[j]/length[j]
        gap = depth[j]
    else:
        # Deep compression; continue along the nearest surface normal.
        walls = [x[j], W-x[j], y[j], D-y[j], -z[j], z[j]+H]
        k = int(np.argmin(walls))
        nx, ny, nz = ((1,0,0),(-1,0,0),(0,1,0),(0,-1,0),(0,0,-1),(0,0,1))[k]
        gap = radii[j] + walls[k]
    lever = ((y[j] - PIVOT[1])*nx - (x[j] - PIVOT[0])*ny)*.001
    vx, vy, vz = velocity[j]
    approach = (nx*(c*vx-s*vy) + ny*(s*vx+c*vy) + nz*vz)*.001 - omega*lever
    strength = max(0., PAD_K*gap*.001 + PAD_B*approach)
    return strength*lever


def simulate(t, arms, oven):
    """Semi-implicit Euler, with a Coulomb friction impulse and joint stops."""
    n = len(t)
    theta = omega = stroke = speed = 0.
    caught = True
    angles, plungers = np.zeros(n), np.zeros(n)
    locked = np.ones(n, bool)
    shapes = [proxies(a, oven) for a in arms]
    for i in range(1, n):
        duration = float(t[i] - t[i-1])
        if duration <= 0.:
            angles[i], plungers[i], locked[i] = theta, stroke*1000., caught
            continue
        steps = max(1, math.ceil(duration/MAX_STEP - 1e-8))
        dt = duration / steps
        # Linear motion of the kinematic collision primitives between samples.
        samples = (np.arange(steps)/steps)[:, None, None]
        touches = []
        button = np.full(steps, -1.)
        for shape, radius in shapes:
            p = shape[i-1]
            dp = shape[i] - p
            coords = p + samples*dp
            button = np.maximum(button, plunger_surface(coords, radius))
            # Broad phase: sweep against the entire hinge cylinder.
            distance = np.linalg.norm(p[:, :2], axis=1)
            sweep = np.linalg.norm(dp, axis=1) + radius
            ids = (distance < W+1.+sweep) & (p[:, 2] < sweep) & (p[:, 2] > -H-sweep)
            if ids.any():
                touches.append((coords[:, ids], dp[ids]/duration, radius[ids]))

        for sub in range(steps):
            # Button slide with return spring, dashpot, and end stops.
            compression = max(0., button[sub] - stroke)
            push = PAD_K * compression
            force = push - BUTTON_K*stroke
            # Backward Euler for the stiff plunger dashpot.
            speed = (BUTTON_MASS*speed + dt*force) / (BUTTON_MASS + dt*BUTTON_B)
            speed = max(-stroke/dt, min(speed, (.017-stroke)/dt))
            stroke += dt*speed
            if stroke >= RELEASE:
                caught = False
            elif theta < CATCH_ARC and omega < 0. and stroke < .005:
                caught = True

            # A seated catch is a bilateral constraint. It reacts the ejector
            # spring and external loads without doing work on the panel.
            if caught and theta <= 0. and omega == 0.:
                continue
            torque = SPRING * max(0., THROW-theta) - VISCOUS*omega
            if caught:
                # Closing face of the over-centre catch pulls the seal tight.
                torque -= 3.45
            for coords, vel, radius in touches:
                torque += door_contact(coords[sub], vel, radius, theta, omega)
            free = omega + dt*torque/INERTIA
            # Dry friction limited by available angular momentum, so the
            # hinge can stick at rest. Inelastic normal impulses at the stops.
            omega = math.copysign(max(0., abs(free)-dt*DRY/INERTIA), free)
            if omega < -theta/dt:
                omega = -theta/dt
            elif omega > (1.62-theta)/dt:
                omega = (1.62-theta)/dt
            theta += dt*omega
            if theta <= 0. and omega < 0.:
                omega = 0.
        angles[i], plungers[i], locked[i] = theta, stroke*1000., caught
    return angles, plungers, locked
