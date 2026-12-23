"""A small rigid-body simulation of the microwave: a hinged door (1 DoF), a button on a slide (1 DoF), a latch and an
ejector spring. The robot is kinematic (capsules moving as recorded) and acts on the two bodies only through contact
forces (penalty normal force + damping + Coulomb friction)."""
import numpy as np
import robot

DT = 0.002
# fitted to the three dev videos (see NOTES.md)
DYN = dict(eject_torque=1.6035, eject_angle=0.13611, viscous=0.036828, coulomb=0.0298, inertia=0.036912,
           contact_k=1500.0, contact_c=12.0, mu=0.03,
           button_front=0.5842, button_release=0.0023, button_k=60.0, button_c=2.0, button_mass=0.02,
           latch_k=160.0, latch_c=2.0, catch_angle=0.045, max_angle=2.0,
           shrink=0.0022)                    # collision radius = visual radius - shrink
BUTTON_X, BUTTON_Z, BUTTON_HALF = 0.195, -0.455, (0.030, 0.014)     # centre and half size (x, z) of the button face


class Door:
    """Door box in hinge coordinates. theta > 0 swings the free edge toward the camera (and the robot)."""

    def __init__(self):
        y0, yaw, xl, xr, zb, zt, _r, thick, hx, hy, roll = robot.P['door']
        cy, sy = np.cos(yaw), np.sin(yaw)
        self.base = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
        self.origin = np.array([xl, y0, zb])
        self.hinge = np.array([hx, hy, 0.0])
        self.lo = np.array([0.0, 0.0, 0.0])
        self.hi = np.array([xr - xl, thick, zt - zb])
        self.roll = roll

    def rot(self, th):
        c, s = np.cos(th), np.sin(th)
        return np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])

    def pivot(self):
        return self.origin + self.base @ self.hinge

    def to_local(self, pts, th):
        """world points -> closed-door coordinates of the door at angle th"""
        q = (pts - self.pivot()) @ (self.base @ self.rot(th))
        q = q + self.hinge
        q[:, 2] -= self.roll * (q[:, 0] - self.hi[0] / 2)
        return q


def box_contact(q, radius, lo, hi):
    """Spheres (centres q in box coordinates) against a box. Returns depth (n,) and outward normals (n, 3)."""
    near = np.clip(q, lo, hi)
    d = q - near
    dist = np.linalg.norm(d, axis=1)
    out = dist > 1e-9
    depth = np.where(out, radius - dist, 0.0)
    n = np.zeros_like(q)
    n[out] = d[out] / dist[out, None]
    ins = np.where(~out)[0]
    if len(ins):                                    # centre inside: push out through the nearest face
        faces = np.concatenate([q[ins] - lo, hi - q[ins]], 1)
        j = np.argmin(faces, 1)
        depth[ins] = radius[ins] + faces[np.arange(len(ins)), j]
        n[ins, j % 3] = np.where(j < 3, -1.0, 1.0)
    return depth, n


def robot_spheres(rob):
    """Every capsule of both arms (upper arm excluded: it never reaches the oven) as a row of spheres, per frame.
    Returns centres (frames, n, 3) and radii (n,)."""
    frames = len(rob['t'])
    P, R, count = [], [], None
    for i in range(frames):
        pts, rad, k = [], [], 0
        for side in robot.SIDES:
            for name, p0, p1, r, _ in robot.capsules(rob, i, side):
                if name == 'upper':
                    continue
                if count is None or len(count) <= k:
                    n = int(np.ceil(np.linalg.norm(p1 - p0) / (0.6 * r))) + 1
                    if count is None:
                        count = []
                    count.append(max(n, 2) + 1)
                pts.append(p0 + (p1 - p0) * np.linspace(0, 1, count[k])[:, None])
                rad.append(np.full(count[k], r))
                k += 1
        P.append(np.concatenate(pts))
        R = np.concatenate(rad)
    return np.array(P), R


def simulate(rob, theta0, dyn=None, spheres=None, log=None):
    """One run over the whole motion. Returns door angle (frames,) and button travel (frames,)."""
    D = dict(DYN, **(dyn or {}))
    door = Door()
    t = np.asarray(rob['t'], float)
    C, rad = spheres if spheres is not None else robot_spheres(rob)
    rad = rad - D['shrink']
    pivot = door.pivot()
    reach = door.hi[0] + 0.03
    btn_lo = np.array([BUTTON_X - BUTTON_HALF[0], 0.0, BUTTON_Z - BUTTON_HALF[1]])
    btn_hi = np.array([BUTTON_X + BUTTON_HALF[0], 0.03, BUTTON_Z + BUTTON_HALF[1]])

    th, om = float(theta0), 0.0
    bx, bv = 0.0, 0.0
    latched = th < D['catch_angle']
    angles, travel = np.zeros(len(t)), np.zeros(len(t))
    angles[0] = th
    for i in range(1, len(t)):
        steps = max(1, int(round((t[i] - t[i - 1]) / DT)))
        dt = (t[i] - t[i - 1]) / steps
        vel = (C[i] - C[i - 1]) / (t[i] - t[i - 1])
        # broad phase: only spheres that can come near the door or the button during this frame
        xy = np.minimum(np.linalg.norm(C[i][:, :2] - pivot[:2], axis=1), np.linalg.norm(C[i - 1][:, :2] - pivot[:2], axis=1))
        nd = np.where(xy < reach + rad)[0]
        if len(nd):                     # keep the spheres that can touch the door before the next frame
            move = np.linalg.norm(C[i][nd] - C[i - 1][nd], axis=1) + (abs(om) + 1.0) * door.hi[0] * (t[i] - t[i - 1])
            d0, _ = box_contact(door.to_local(C[i - 1][nd], th), rad[nd], door.lo, door.hi)
            nd = nd[d0 > -move - 0.01]
        nb = np.where((np.abs(C[i][:, 0] - BUTTON_X) < 0.09) & (C[i][:, 1] > D['button_front'] - 0.09))[0]
        for s in range(steps):
            a = (s + 1) / steps
            torque = 0.0
            # robot -> door
            if len(nd):
                c = C[i - 1][nd] * (1 - a) + C[i][nd] * a
                q = door.to_local(c, th)
                depth, n = box_contact(q, rad[nd], door.lo, door.hi)
                hit = depth > 0
                if hit.any():
                    frame = door.base @ door.rot(th)
                    nw = n[hit] @ frame.T                             # normal from door to robot, world
                    pt = c[hit] - nw * (rad[nd][hit] - depth[hit] / 2)[:, None]
                    arm = pt - pivot
                    vdoor = om * np.cross(np.array([0, 0, -1.0]), arm)
                    rel = vel[nd][hit] - vdoor
                    vn = np.sum(rel * nw, 1)
                    fn = np.maximum(D['contact_k'] * depth[hit] - D['contact_c'] * vn, 0.0)
                    vt = rel - vn[:, None] * nw
                    ft = D['mu'] * fn[:, None] * vt / (np.linalg.norm(vt, axis=1)[:, None] + 0.005)
                    force = -fn[:, None] * nw + ft                    # force on the door
                    # several overlapping spheres describe one touch: average over the spheres in contact
                    tq = -(arm[:, 0] * force[:, 1] - arm[:, 1] * force[:, 0])
                    torque += float(tq.sum()) / max(1.0, hit.sum() / 3.0)
            # robot -> button
            fb = 0.0
            if len(nb):
                c = C[i - 1][nb] * (1 - a) + C[i][nb] * a
                q = c - np.array([0.0, D['button_front'] + bx, 0.0])
                depth, n = box_contact(q, rad[nb], btn_lo, btn_hi)
                hit = depth > 0
                if hit.any():
                    vn = np.sum((vel[nb][hit] - np.array([0, bv, 0])) * n[hit], 1)
                    fn = np.maximum(D['contact_k'] / 3 * depth[hit] - D['contact_c'] / 4 * vn, 0.0)
                    fb = float(np.max(fn * np.maximum(-n[hit][:, 1], 0.0)))
            bv += dt * (fb - D['button_k'] * bx - D['button_c'] * bv) / D['button_mass']
            bx += dt * bv
            if bx < 0.0 or bx > 0.012:                                # end stops of the slide
                bx, bv = min(max(bx, 0.0), 0.012), 0.0
            # the button lifts the latch hook
            if latched and bx > D['button_release']:
                latched = False
            # internal forces of the oven: latch, ejector spring, hinge friction
            if latched:
                torque += -D['latch_k'] * th - D['latch_c'] * om
            if th < D['eject_angle']:
                torque += D['eject_torque'] * (1.0 - max(th, 0.0) / D['eject_angle'])
            torque -= D['viscous'] * om
            I = D['inertia']
            w = om + dt * torque / I
            fr = dt * D['coulomb'] / I                                # dry friction can stop but never reverse
            om = 0.0 if abs(w) <= fr else w - np.sign(w) * fr
            new = th + dt * om
            if new < 0.0:                                             # door meets the oven front
                new, om = 0.0, 0.0
            if new > D['max_angle']:
                new, om = D['max_angle'], 0.0
            if not latched and th >= D['catch_angle'] > new and bx <= D['button_release']:
                latched = True                                        # the hook snaps in as the door passes it
            th = new
        angles[i], travel[i] = th, bx
        if log is not None:
            log.append((i, th, bx, latched))
    return angles, travel
