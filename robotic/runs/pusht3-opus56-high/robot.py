"""UR5-like arm posed by closed-form inverse kinematics: the tool always points straight down at the
recorded stick position. Only for the pictures: the block feels nothing but the stick."""
import numpy as np

A2, A3, D4, D5, D6 = .425, .392, .10915, .09465, .0823
BLUE, GREY, DARK, SILVER, BLACK, STICK, CABLE, PILLAR = 'blue', 'grey', 'dark', 'silver', 'black', 'stick', 'cable', 'pillar'


def arm(xy, g):
    """List of capped cylinders (p0, p1, radius, material). g: heights (m above the table), see params.json."""
    x, y = xy
    rho2 = max(x * x + y * y - D4 * D4, 1e-6)
    Rt = np.sqrt(rho2)                                   # radial distance of the tool axis
    phi = np.arctan2(y, x) + np.arctan2(D4, Rt)          # direction of the arm plane
    r, a, up = np.array([np.cos(phi), np.sin(phi), 0]), np.array([np.sin(phi), -np.cos(phi), 0]), np.array([0, 0, 1.])
    tip = np.array([x, y, 0.])
    zs, zf = g['shoulder'], g['flange']
    w2 = tip + up * (zf + D6)
    w1 = w2 - r * D5
    R, h = Rt - D5, w1[2] - zs
    d = min(np.hypot(R, h), A2 + A3 - 1e-3)
    ca = np.clip((A2 ** 2 + d * d - A3 ** 2) / (2 * A2 * d), -1, 1)
    q = np.arctan2(h, R) + np.arccos(ca)                 # elbow up
    S = up * zs
    E = S + A2 * (np.cos(q) * r + np.sin(q) * up)
    W = w1 - a * D4                                      # end of the forearm in the arm's central plane
    f = (W - E) / np.linalg.norm(W - E)
    u = (E - S) / A2
    o1, o2 = .136, .016                                  # sideways offsets of upper arm and forearm
    P = []
    c = lambda p0, p1, rad, m: P.append((np.asarray(p0, float), np.asarray(p1, float), rad, m))
    dome = lambda p0, axis, rad: P.append((np.asarray(p0, float), np.asarray(p0 + axis, float), rad, 'dome'))
    # base and shoulder
    c(S - up * .75, S - up * .09, .053, PILLAR)
    c(S - up * .09, S - up * .055, .078, SILVER)
    c(S - up * .06, S + up * .055, .060, GREY)
    c(S + a * .0, S + a * .075, .058, GREY)
    c(S + a * .078, S + a * .19, .059, GREY)
    c(S + a * .19, S + a * .196, .0585, BLUE)
    dome(S + a * .196, a * .016, .0585)
    # upper arm
    c(S + a * o1 + u * .05, S + a * o1 + u * .085, .056, BLACK)
    c(S + a * o1 + u * .085, S + a * o1 + u * (A2 - .085), .0535, SILVER)
    c(S + a * o1 + u * (A2 - .085), S + a * o1 + u * (A2 - .05), .056, BLACK)
    # elbow
    c(E + a * .075, E + a * .185, .058, GREY)
    c(E + a * .185, E + a * .190, .0575, BLUE)
    dome(E + a * .190, a * .016, .0575)
    c(E + a * (o2 - .05), E + a * .073, .052, GREY)
    c(E + a * (o2 - .062), E + a * (o2 - .05), .050, BLUE)
    # forearm
    c(E + a * o2 + f * .045, E + a * o2 + f * .075, .048, BLACK)
    c(E + a * o2 + f * .075, W + a * o2 - f * .112, .0435, SILVER)
    c(W + a * o2 - f * .112, W + a * o2 - f * .086, .0450, BLACK)
    c(W + a * o2 - f * .086, W + a * o2 - f * .042, .0425, SILVER)
    # wrist 1: joint housing at the end of the forearm, then the next module beside it
    c(W + a * (o2 - .040), W + a * (o2 + .042), .0455, GREY)
    c(W + a * (o2 - .050), W + a * (o2 - .040), .0450, BLUE)
    dome(W + a * (o2 - .050), -a * .018, .0450)
    c(W + a * (o2 + .044), w1, .0450, GREY)
    c(w1 - r * .040, w1 + r * .046, .0450, GREY)
    c(w1 - r * .044, w1 - r * .040, .0445, BLUE)
    dome(w1 - r * .044, -r * .020, .0445)
    # wrist 2: vertical housing with a domed cap
    c(w2 - r * .047, w2, .0445, GREY)
    c(w2 + up * .030, w2 + up * .036, .0445, BLUE)
    dome(w2 + up * .036, up * .024, .0445)
    c(w2 + up * .034, w2 - up * (D6 - .030), .0450, GREY)
    # wrist 3, tool flange, clamp, stick
    F = tip + up * zf
    c(F + up * .030, F + up * .003, .0400, SILVER)
    c(F + up * .003, F - up * .012, .0425, BLACK)
    c(F - up * .012, F - up * .030, .034, BLACK)
    c(F + a * .040 + up * .040, F + a * .062 + up * .040, .008, SILVER)
    c(F + a * .056 + up * .040, F + a * .050 - up * .004, .004, SILVER)
    c(F - up * .030, tip + up * g['stick_r'], g['stick_r'], STICK)
    # cable from the tool flange back to the forearm
    k = np.array([F + up * .042 - a * .042, F + up * .045 - a * .095, F + up * .080 - a * .170 - r * .03,
                  F + up * .16 - a * .185 - r * .10, W - a * .095 - f * .05, W + a * (o2 - .045) - f * .13])
    B = lambda t: sum(w * p for w, p in zip(((1 - t) ** 3, 3 * t * (1 - t) ** 2, 3 * t * t * (1 - t), t ** 3), (k0, k1, k2, k3)))
    m1 = (k[2] + k[3]) / 2
    pts = []
    for k0, k1, k2, k3 in ((k[0], k[1], k[2], m1), (m1, k[3], k[4], k[5])):
        pts += [B(t) for t in np.linspace(0, 1, 9)][(1 if pts else 0):]
    for p0, p1 in zip(pts[:-1], pts[1:]):
        c(p0, p1, .0042, CABLE)
    return P, dict(S=S, E=E, W=W, w1=w1, w2=w2, a=a, r=r, F=F)
