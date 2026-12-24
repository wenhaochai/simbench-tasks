"""Planar rigid-body pushing: a T-shaped block on a table, pushed by the robot's vertical stick.

The stick is the only driven body: it follows the recorded tip positions.  The block has a state
(position, angle, velocity) that changes only through forces computed here:
  * stick -> block: at each of the T's two convex parts, a spring-damper along the contact normal and
    Coulomb friction along the tangent (a tangential spring that slips at mu_stick * normal force);
  * table -> block: Coulomb friction with stick-slip at support points, each carrying a share of the
    block's weight (gravity).  A push applied above table height moves weight between the points.
Nothing else touches the block; there is no correction before, during or after the run."""
import math
import numpy as np

G, MASS = 9.81, 0.2       # gravity; block mass in kg (only ratios of forces to weight matter much)
DT = 0.002                # time step (s)
KB = 3000.0               # total stiffness of the table-friction springs (N/m)


def _centroid_y(dims):
    L, w1, Ls, w2 = dims
    A, B = L*w1, w2*Ls
    return (A*w1/2 - B*Ls/2)/(A+B)


def t_outline(dims):
    """T outline (8 x 2, counter-clockwise) in the body frame, origin at the area centroid.
    dims = bar length, bar width, stem length, stem width (m)."""
    L, w1, Ls, w2 = dims
    v = np.array([[-L/2,0],[-w2/2,0],[-w2/2,-Ls],[w2/2,-Ls],[w2/2,0],[L/2,0],[L/2,w1],[-L/2,w1]], float)
    return v - [0, _centroid_y(dims)]


def t_boxes(dims):
    """the two convex parts (bar, stem) of the T as x0, x1, y0, y1 in the body frame"""
    L, w1, Ls, w2 = dims
    yc = _centroid_y(dims)
    return [(-L/2, L/2, -yc, w1-yc), (-w2/2, w2/2, -Ls-yc, -yc)]


def support_points(dims, com=(0.0, 0.0), feet=0.0, spacing=0.012, inset=0.006):
    """Where the block's weight rests on the table: rows x, y, share of the weight (sum 1).  A share
    1-feet is spread over the whole face; a share `feet` rests on the three ends of the T (a print that
    is not quite flat).  Both parts are in static equilibrium with the centre of mass `com`."""
    L, w1, Ls, w2 = dims
    yc = _centroid_y(dims)
    pts = []
    for x0, x1, y0, y1 in ((-L/2, L/2, 0, w1), (-w2/2, w2/2, -Ls, 0)):
        nx, ny = max(1, round((x1-x0)/spacing)), max(1, round((y1-y0)/spacing))
        area = (x1-x0)*(y1-y0)/(nx*ny)
        pts += [(x0+(i+.5)*(x1-x0)/nx, y0+(j+.5)*(y1-y0)/ny - yc, area) for i in range(nx) for j in range(ny)]
    p = np.array(pts); p[:, 2] /= p[:, 2].sum()
    com = np.asarray(com, float)
    M = (p[:, :2].T*p[:, 2])@p[:, :2]
    p[:, 2] *= 1 + p[:, :2]@np.linalg.solve(M, com); p[:, 2] /= p[:, 2].sum()
    if feet <= 0:
        return p
    F = np.array([(-L/2+inset, w1/2-yc), (L/2-inset, w1/2-yc), (0.0, -Ls+inset-yc)])
    w = np.clip(np.linalg.solve(np.vstack([np.ones(3), F.T]), np.r_[1.0, com]), 0, None); w /= w.sum()
    p[:, 2] *= 1 - feet
    return np.vstack([p, np.c_[F, feet*w]])


def gyration2(dims):
    """squared radius of gyration of the uniform T about its centroid"""
    L, w1, Ls, w2 = dims
    A, B = L*w1, w2*Ls; yc = _centroid_y(dims)
    return (A*((L*L + w1*w1)/12 + (w1/2-yc)**2) + B*((w2*w2 + Ls*Ls)/12 + (-Ls/2-yc)**2))/(A+B)


def simulate(params, dims, t, tip, q0):
    """Run once from the start pose q0 = (x, y, angle) with the recorded stick positions tip (len(t), 2).
    Returns the poses (len(t), 3) of the block: x, y of its area centroid, and its angle."""
    P = {k: float(v) for k, v in params.items()}
    mu_t, mu_c, rc = P['mu_table'], P['mu_stick'], P['r_contact']           # friction; stick radius
    comx, comy = P['com_x'], P['com_y']                                     # centre of mass in the T
    offx, offy = P['off_x'], P['off_y']                                     # calibration: stick = tip + off
    kn, cn, kt = P['kn'], P['cn'], P['kt']                                  # contact springs and damper
    load = P['load']                                                        # height of the push (m)
    t = np.asarray(t, float); tip = np.asarray(tip, float)
    if P.get('lag', 0.0):                               # delay between the robot log and the video (s)
        tip = np.stack([np.interp(t + P['lag'], t, tip[:, k]) for k in (0, 1)], 1)
    B = t_boxes([float(d) for d in dims])

    # support points, relative to the centre of mass (spread, spread_y: fitted scale of lever arms, about 1)
    sup = support_points(dims, (comx, comy), P['feet'], inset=P.get('inset', 0.006))
    rx = [P['spread']*(float(x)-comx) for x, _, _ in sup]
    ry = [P['spread_y']*(float(y)-comy) for _, y, _ in sup]
    w = [float(s) for _, _, s in sup]
    kb = [KB*s for s in w]
    ns = len(w)
    Mxx = Mxy = Myy = 0.0                               # second moments of the support
    for i in range(ns):
        Mxx += w[i]*rx[i]*rx[i]; Mxy += w[i]*rx[i]*ry[i]; Myy += w[i]*ry[i]*ry[i]
    idet = 1.0/(Mxx*Myy - Mxy*Mxy)
    I = MASS*float(gyration2(dims))*P['inertia']        # moment of inertia about the centre of mass
    cb = 1.4*math.sqrt(KB*MASS)                         # damping of the friction springs

    th = float(q0[2]); c = math.cos(th); s = math.sin(th)
    x = float(q0[0]) + c*comx - s*comy; y = float(q0[1]) + s*comx + c*comy    # centre of mass
    vx = vy = om = 0.0
    ax = [x + c*rx[i] - s*ry[i] for i in range(ns)]     # anchors of the table-friction springs
    ay = [y + s*rx[i] + c*ry[i] for i in range(ns)]
    xi = [0.0]*len(B); touching = [False]*len(B)        # tangential spring of each stick contact
    out = np.zeros((len(t), 3)); out[0] = q0
    tl = [float(a) for a in t]; path = [(float(a), float(b)) for a, b in tip]

    for k in range(1, len(tl)):
        span = tl[k] - tl[k-1]; n = max(1, math.ceil(span/DT - 1e-9)); h = span/n
        pvx = (path[k][0] - path[k-1][0])/span; pvy = (path[k][1] - path[k-1][1])/span
        for m in range(1, n+1):
            px = path[k-1][0] + pvx*h*m + offx; py = path[k-1][1] + pvy*h*m + offy     # stick centre
            c = math.cos(th); s = math.sin(th)
            Fx = Fy = Tz = 0.0

            # ---- stick contact ----
            nfx = nfy = 0.0
            ox = x - c*comx + s*comy; oy = y - s*comx - c*comy                          # body origin
            dx = px - ox; dy = py - oy; bx = c*dx + s*dy; by = -s*dx + c*dy             # stick, body frame
            for j, (x0, x1, y0, y1) in enumerate(B):                    # it can touch bar and stem at once
                qx = x0 if bx < x0 else (x1 if bx > x1 else bx)         # closest point of this part
                qy = y0 if by < y0 else (y1 if by > y1 else by)
                inside = qx == bx and qy == by
                if inside:
                    d_ = bx - x0; qx = x0
                    if x1 - bx < d_: d_ = x1 - bx; qx = x1
                    if by - y0 < d_: d_ = by - y0; qx = bx; qy = y0
                    if y1 - by < d_: d_ = y1 - by; qx = bx; qy = y1
                d = math.sqrt((bx-qx)**2 + (by-qy)**2); pen = rc + d if inside else rc - d
                if not (pen > 0 and d > 1e-9):
                    touching[j] = False
                    continue
                nx = (bx-qx)/d; ny = (by-qy)/d
                if inside: nx = -nx; ny = -ny
                wx = c*nx - s*ny; wy = s*nx + c*ny                      # normal, block -> stick
                lx = ox + c*qx - s*qy - x; ly = oy + s*qx + c*qy - y    # lever arm of the contact
                ux = vx - om*ly - pvx; uy = vy + om*lx - pvy            # block point relative to stick
                fn = max(0.0, kn*pen + cn*(ux*wx + uy*wy))
                tx = -wy; ty = wx
                if not touching[j]: xi[j] = 0.0
                xi[j] += -(ux*tx + uy*ty)*h
                ft = kt*xi[j]; lim = mu_c*fn
                if ft > lim: ft = lim; xi[j] = lim/kt                   # sliding
                if ft < -lim: ft = -lim; xi[j] = -lim/kt
                gx_ = -fn*wx + ft*tx; gy_ = -fn*wy + ft*ty
                nfx += gx_; nfy += gy_; Tz += lx*gy_ - ly*gx_
                touching[j] = True
            Fx += nfx; Fy += nfy

            # ---- table friction ----
            # a force applied above the table moves the centre of pressure by load * F / (m g)
            Dx = load*(c*nfx + s*nfy)/(MASS*G); Dy = load*(-s*nfx + c*nfy)/(MASS*G)
            Dm = math.sqrt(Dx*Dx + Dy*Dy)
            if Dm > 0.05: Dx *= 0.05/Dm; Dy *= 0.05/Dm
            gx = (Myy*Dx - Mxy*Dy)*idet; gy = (Mxx*Dy - Mxy*Dx)*idet
            wsum = Sx = Sy = St = 0.0
            for i in range(ns):
                lx = c*rx[i] - s*ry[i]; ly = s*rx[i] + c*ry[i]; qx = x + lx; qy = y + ly
                share = 1.0 + (gx*rx[i] + gy*ry[i])
                if share < 0: share = 0.0
                wsum += w[i]*share; lim = mu_t*MASS*G*w[i]*share        # friction limit of this point
                fx = -kb[i]*(qx-ax[i]) - cb*w[i]*(vx - om*ly); fy = -kb[i]*(qy-ay[i]) - cb*w[i]*(vy + om*lx)
                f2 = fx*fx + fy*fy
                if f2 > lim*lim:                                        # sliding: drag the anchor along
                    sc = lim/math.sqrt(f2); fx *= sc; fy *= sc; ax[i] = qx + fx/kb[i]; ay[i] = qy + fy/kb[i]
                Sx += fx; Sy += fy; St += lx*fy - ly*fx
            norm = 1.0/wsum if wsum > 1e-9 else 0.0                     # the shares always add up to m g
            Fx += Sx*norm; Fy += Sy*norm; Tz += St*norm

            vx += h*Fx/MASS; vy += h*Fy/MASS; om += h*Tz/I
            x += h*vx; y += h*vy; th += h*om
        c = math.cos(th); s = math.sin(th)
        out[k] = (x - c*comx + s*comy, y - s*comx - c*comy, th)
    return out
