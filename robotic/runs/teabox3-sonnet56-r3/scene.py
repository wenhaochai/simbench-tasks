"""Geometry of the scene: camera, arm kinematics, box/door/handle parts, rasterizer."""
import json, os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
_c = json.load(open(os.path.join(HERE, 'calib.json')))
Q, S = _c['cal'], _c['s']
Z = np.array([0., 0., 1.])

# ---------------------------------------------------------------- camera
def camera():
    pitch, roll = Q['pitch'], Q['roll']
    fw = np.array([0, np.cos(pitch), np.sin(pitch)]); r = np.array([1., 0, 0]); dn = np.cross(fw, r)
    R = np.stack([np.cos(roll)*r + np.sin(roll)*dn, -np.sin(roll)*r + np.cos(roll)*dn, fw])
    return R, np.array([0, 0, Q['Hc']]), Q['f']

def look_at(pos, target, f):
    pos = np.array(pos, float); fw = np.array(target, float) - pos; fw /= np.linalg.norm(fw)
    r = np.cross(fw, Z); r /= np.linalg.norm(r)
    return np.stack([r, np.cross(fw, r), fw]), pos, f

# ---------------------------------------------------------------- arm
def cross(a, b):
    return np.array([a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]])

def fk(j, g):
    """Part frames of the arm: name -> (position, 3x3 rotation with columns = local x,y,z)."""
    th = Q['yaw'] + S[0]*np.radians(j[0])
    u = np.array([np.cos(th), np.sin(th), 0]); n = np.array([-np.sin(th), np.cos(th), 0])
    base = np.array([Q['bx'], Q['by'], 0])
    Sh = base + Z*Q['h'] + Q['r0']*u
    a1 = Q['o1'] + S[1]*np.radians(j[1]); a2 = a1 + Q['o2'] + S[2]*np.radians(j[2]); a3 = a2 + Q['o3'] + S[3]*np.radians(j[3])
    dv = lambda a: np.cos(a)*u + np.sin(a)*Z
    E = Sh + Q['L1']*dv(a1); W = E + Q['L2']*dv(a2)
    frame = lambda x: np.array([x, cross(n, x), n]).T          # x along the link, z lateral
    e = dv(a3); m = -np.sin(a3)*u + np.cos(a3)*Z
    rho = Q['o4'] + S[4]*np.radians(j[4])
    d = np.cos(rho)*m + np.sin(rho)*n
    hand = np.array([e, d, cross(e, d)]).T                      # x along hand, y = finger separation
    al = Q['kg']*np.radians(g)                                          # jaw opening
    piv = np.array([Q['L3'] - 0.08, -0.016, 0])
    ca, sa = np.cos(al), np.sin(al)
    Rj = np.array([[ca, sa, 0], [-sa, ca, 0], [0, 0, 1.]])             # tip moves toward -y
    jaw = (W + hand @ piv, hand @ Rj)
    return {'pan': (base, np.array([u, n, Z]).T), 'upper': (Sh, frame(dv(a1))), 'fore': (E, frame(dv(a2))),
            'hand': (W, hand), 'jaw': jaw}

def robot_parts():
    """(body, type, a, b, colour BGR, collides). box: a=centre b=half sizes. cap: a,b=ends, size after."""
    black, orange = (28, 25, 24), (35, 70, 175)
    P = []
    box = lambda body, lo, hi, col, c=True: P.append(dict(body=body, kind='box', c=(np.array(lo)+hi)/2, h=np.maximum((np.array(hi)-lo)/2, .0005), col=col, collide=c))
    cap = lambda body, a, b, r, col, c=True: P.append(dict(body=body, kind='cap', a=np.array(a, float), b=np.array(b, float), r=r, col=col, collide=c))
    box('base', (-.045, -.035, 0), (.045, .035, .045), black, False)
    box('pan', (-.022, -.024, .042), (.040, .024, Q['h']-.012), black, False)
    box('pan', (Q['r0']-.022, -.026, Q['h']-.018), (Q['r0']+.018, .026, Q['h']+.016), black, False)
    for body, L in (('upper', Q['L1']), ('fore', Q['L2'])):
        box(body, (-.008, -.014, -.019), (L+.008, .014, .019), black)
        for x in (0, L):                                             # joint discs and screws (visual only)
            cap(body, (x, 0, -.022), (x, 0, .022), .011, (45, 42, 40), False)
            cap(body, (x, 0, -.025), (x, 0, .025), .004, (170, 170, 170), False)
    # hand: motor block, palm, two hooked fingers
    L = Q['L3']
    box('hand', (-.008, -.016, -.018), (.030, .016, .018), black)
    box('hand', (.022, -.028, -.022), (L-.068, .028, .022), orange)
    g = Q['g0']/2
    pts = [(L-.072, .022), (L-.038, .021), (L-.016, .012), (L-.002, g+.001)]
    rad = [.0095, .0075, .0055]
    for i in range(3):
        cap('hand', (*pts[i], 0), (*pts[i+1], 0), rad[i], orange)
    piv = np.array([L-.08, -.016])
    for i in range(3):
        a = np.array([pts[i][0], -pts[i][1]]) - piv; b = np.array([pts[i+1][0], -pts[i+1][1]]) - piv
        cap('jaw', (*a, 0), (*b, 0), rad[i], orange)
    return P

# ---------------------------------------------------------------- tea box (local x = out of the front, y = width, z = up)
def box_parts(F):
    W, Hb, my, z0, Hd = Q['W'], Q['Hb'], max(Q['my'], .005), Q['z0'], Q['Hd']
    dz0, dz1, Db = Q['dz0'], Q['dz1'], F['Db']
    wood, dark, teal, white, card = (100, 128, 150), (60, 80, 100), (170, 145, 75), (190, 190, 190), (45, 65, 98)
    P = []
    box = lambda body, lo, hi, col, c=True: P.append(dict(body=body, kind='box', c=(np.array(lo)+hi)/2, h=np.maximum((np.array(hi)-lo)/2, .0005), col=col, collide=c))
    cap = lambda body, a, b, r, col, c=True: P.append(dict(body=body, kind='cap', a=np.array(a, float), b=np.array(b, float), r=r, col=col, collide=c))
    box('box', (-Db, 0, 0), (0, my, Hb), wood)
    box('box', (-Db, W-my, 0), (0, W, Hb), wood)
    box('box', (-Db, my, z0+Hd+.001), (0, W-my, Hb), wood)
    box('box', (-Db, my, dz1), (-.0005, W-my, z0-.001), wood)
    box('box', (-Db, my, 0), (0, W-my, dz0), wood)
    box('box', (-Db, my, dz0), (-.002, W-my, dz1), teal)
    box('box', (-Db, my, z0), (-Db+.006, W-my, z0+Hd), dark, False)
    for s in (-1, 1):                                                  # drawer handle (static)
        cap('box', (0, W/2+s*.008, dz1-.008), (.027, W/2+s*.008, dz1-.008), .0028, white, False)
    cap('box', (.027, W/2-.008, dz1-.008), (.027, W/2+.008, dz1-.008), .0028, white, False)
    t = .007
    box('door', (-t, my+.0006, 0), (0, W-my-.0006, Hd), wood)
    R = Hd*.98; ang = np.linspace(0, np.pi/2, 9)
    for y in (my+.002, W-my-.004):                                     # cardboard side flaps (quarter discs)
        pts = [(-t, y, .006)] + [(-t-R*np.sin(a), y, .006+(R-.006)*np.cos(a)) for a in ang]
        P.append(dict(body='door', kind='fan', pts=np.array(pts), col=card, collide=False))
    hw, hl, dr, r = F['hw'], F['hl'], F['hdrop'], .003                  # handle: cord loop, body frame at its slot
    for s in (-1, 1):
        cap('handle', (0, s*hw*.6, 0), (hl, s*hw, -dr), r, white)
    cap('handle', (hl, -hw, -dr), (hl, hw, -dr), r, white)
    return P

# ---------------------------------------------------------------- meshes and rasterizer
_BOXV = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
_BOXF = [(0,1,3),(0,3,2),(4,6,7),(4,7,5),(0,4,5),(0,5,1),(2,3,7),(2,7,6),(0,2,6),(0,6,4),(1,5,7),(1,7,3)]
def mesh(p):
    """local triangles (n,3,3) of a part"""
    if p['kind'] == 'box':
        return (p['c'] + _BOXV*p['h'])[np.array(_BOXF)]
    if p['kind'] == 'fan':
        v = p['pts']; return np.array([[v[0], v[i], v[i+1]] for i in range(1, len(v)-1)])
    a, b, r = p['a'], p['b'], p['r']
    ax = b - a; ax /= np.linalg.norm(ax) + 1e-12
    s = np.cross(ax, [0, 0, 1.] if abs(ax[2]) < .9 else [1., 0, 0]); s /= np.linalg.norm(s); t = np.cross(ax, s)
    ring = [r*(np.cos(q)*s + np.sin(q)*t) for q in np.linspace(0, 2*np.pi, 7)[:-1]]
    a, b = a - ax*r*.7, b + ax*r*.7
    T = []
    for i in range(6):
        p0, p1 = ring[i], ring[(i+1) % 6]
        T += [[a+p0, a+p1, b+p1], [a+p0, b+p1, b+p0], [a, a+p1, a+p0], [b, b+p0, b+p1]]
    return np.array(T)

def raster(tris, ids, cam, shape=(480, 640)):
    """z-buffer. tris (n,3,3) world, ids (n,). Returns id image (-1 = none), triangle index image, inverse depth."""
    R, c, f = cam
    H, Wd = shape
    q = (tris - c) @ R.T
    ok = (q[..., 2] > .03).all(1)
    pr = f*q[..., :2]/np.maximum(q[..., 2:], 1e-9) + [Wd/2, H/2]
    iz = 1/np.maximum(q[..., 2], 1e-9)
    zb = np.zeros(shape); tid = np.full(shape, -1, np.int32)
    lo = np.ceil(pr.min(1)).astype(int); hi = np.floor(pr.max(1)).astype(int)
    lo = np.maximum(lo, 0); hi = np.minimum(hi, [Wd-1, H-1])
    ok &= (hi >= lo).all(1)
    for i in np.nonzero(ok)[0]:
        (ax, ay), (bx, by), (cx, cy) = pr[i]
        det = (by-cy)*(ax-cx) + (cx-bx)*(ay-cy)
        if abs(det) < 1e-9: continue
        x = np.arange(lo[i, 0], hi[i, 0]+1); y = np.arange(lo[i, 1], hi[i, 1]+1)[:, None]
        l0 = ((by-cy)*(x-cx) + (cx-bx)*(y-cy))/det
        l1 = ((cy-ay)*(x-cx) + (ax-cx)*(y-cy))/det
        l2 = 1 - l0 - l1
        z = l0*iz[i, 0] + l1*iz[i, 1] + l2*iz[i, 2]
        sl = (slice(lo[i, 1], hi[i, 1]+1), slice(lo[i, 0], hi[i, 0]+1))
        m = (l0 >= -1e-6) & (l1 >= -1e-6) & (l2 >= -1e-6) & (z > zb[sl])
        zb[sl][m] = z[m]; tid[sl][m] = i
    idimg = np.where(tid >= 0, np.asarray(ids)[tid], -1)
    return idimg, tid, zb
