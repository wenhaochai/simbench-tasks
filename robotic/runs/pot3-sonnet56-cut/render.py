"""Small numpy z-buffer renderer and the meshes of the scene (no GPU / GL needed)."""
import numpy as np, cv2, mujoco
from scene import static_boxes, rz

class Camera:
    """Pinhole camera with its own vertical focal length and principal point (the video is a resized crop)."""
    def __init__(s, f, R, C, size=224, scale=1, asp=1.0, pp=None):
        s.fx, s.fy = f*scale, f*asp*scale
        s.R, s.C = np.asarray(R, float), np.asarray(C, float)
        s.W = s.H = size*scale
        s.pp = np.array(pp if pp is not None else (size/2, size/2), float)*scale
    @classmethod
    def from_params(cls, cam, scale=1):
        return cls(cam['f'], cv2.Rodrigues(np.array(cam['rvec']))[0], cam['C'], 224, scale, cam['asp'], cam['pp'])
    def project(s, P):
        q = (P - s.C) @ s.R.T
        return q[..., :2]/q[..., 2:]*(s.fx, s.fy) + s.pp, q[..., 2]
    def rays(s, u, v):
        """World directions through pixels (u, v), with unit depth along the optical axis."""
        d = np.stack(np.broadcast_arrays((u-s.pp[0])/s.fx, (v-s.pp[1])/s.fy, 1.0), -1)
        return d @ s.R

# ---------- meshes: (triangles (n,3,3), colours (n,3) in RGB) ----------
def mesh(tris, col):
    t = np.asarray(tris, float).reshape(-1, 3, 3)
    return t, np.tile(np.asarray(col, float), (len(t), 1))

def join(*m):
    return np.concatenate([a for a, _ in m]), np.concatenate([b for _, b in m])

def quad(a, b, c, d, col):
    return mesh([[a, b, c], [a, c, d]], col)

def box(c, h, col, yaw=0., R=None):
    R = rz(yaw) if R is None else R
    v = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])*h @ R.T + c
    F = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    return join(*[quad(*v[list(i)], col) for i in F])

def revolve(profile, col, n=32, cap_top=False, center=(0, 0, 0)):
    """profile: [(r,z)] ; surface of revolution."""
    a = np.linspace(0, 2*np.pi, n+1)
    ring = lambda r, z: np.c_[r*np.cos(a), r*np.sin(a), np.full(n+1, z)] + center
    T = []
    for (r0, z0), (r1, z1) in zip(profile[:-1], profile[1:]):
        A, B = ring(r0, z0), ring(r1, z1)
        for i in range(n):
            T += [[A[i], A[i+1], B[i+1]], [A[i], B[i+1], B[i]]]
    return mesh(T, col)

def tube(p0, p1, r, col, n=14):
    p0, p1 = np.array(p0, float), np.array(p1, float)
    z = p1-p0; L = np.linalg.norm(z); z /= L
    x = np.cross(z, [0, 1, 0] if abs(z[1]) < 0.9 else [1, 0, 0]); x /= np.linalg.norm(x)
    T, c = revolve([(0, 0), (r, 0), (r, L), (0, L)], col, n)
    return T @ np.array([x, np.cross(z, x), z]) + p0, c

BODY, BODY_IN, BAND, WOOD = (128, 164, 170), (112, 146, 152), (198, 170, 138), (205, 172, 135)

def pot_mesh(p):
    R, H, t = p['R'], p['H'], p['wall']*0.8
    m = [revolve([(0, 0), (R*0.86, 0), (R*0.95, H*0.12), (R*0.98, H*0.66)], BODY),
         revolve([(R*0.98, H*0.66), (R*1.02, H*0.69), (R*1.02, H*0.90), (R*0.99, H*0.93)], BAND),
         revolve([(R*0.99, H*0.93), (R, H), (R-t, H)], BODY),
         revolve([(R-t, H), (R-t*1.2, 0.09), (0, 0.09)], BODY_IN)]
    for s in (1, -1):
        m.append(box((s*(R+p['hl']/2), 0, H*0.79), (p['hl']/2+0.02, p['hw'], H*0.11), WOOD))
    return join(*m)

def gripper_meshes(p):
    """Base (moves with the tip) and one finger (for side s, finger faces at x=0)."""
    L = p['finger_len']; w, d = p['finger_w'], p['finger_d']
    hx, hy, z0, h = p['housing']
    base = [box((0, 0, (L+z0)/2), (0.34, 0.2, max(z0-L, 0.04)/2+0.02), (45, 45, 50))]
    # rounded white housing
    z1 = z0+h
    out = np.array([(-hx, -hy+.1), (-hx+.1, -hy), (hx-.1, -hy), (hx, -hy+.1), (hx, hy-.1), (hx-.1, hy), (-hx+.1, hy), (-hx, hy-.1)])
    lv = [(z0, 0.82), (z0+0.12, 1.0), (z1-0.1, 1.0), (z1, 0.85)]
    rings = [np.c_[out*s, np.full(8, z)] for z, s in lv]
    T = []
    for A, B in zip(rings[:-1], rings[1:]):
        for i in range(8):
            j = (i+1) % 8
            T += [[A[i], A[j], B[j]], [A[i], B[j], B[i]]]
    for i in range(1, 7):
        T += [[rings[-1][0], rings[-1][i], rings[-1][i+1]], [rings[0][0], rings[0][i+1], rings[0][i]]]
    base.append(mesh(T, (222, 228, 236)))
    for sx in (-0.63*hx, 0.63*hx):
        for sz in (z0+0.18, z1-0.18):
            base.append(box((sx, -hy, sz), (0.025, 0.012, 0.025), (70, 70, 75)))
    base.append(tube((0, 0, z1), (0, 0, z1+0.4), 0.3, (150, 145, 140)))
    base.append(tube((0, 0, z1+0.4), (0, 0, z1+0.85), 0.31, (232, 236, 242)))
    finger = join(box((w/2, 0, L/2), (w/2, d/2, L/2), (32, 34, 38)),
                  box((w, 0, L*0.85), (w, d/2*0.8, L*0.15), (32, 34, 38)))
    return join(*base), finger

def robot_mesh(p, base, finger, tip, fing):
    """World mesh of the robot at one instant. The arm above the wrist is visual only."""
    Q = rz(p['yaw'])
    parts = [(base[0] @ Q.T + tip, base[1])]
    for s, q in zip((1, -1), fing):
        parts.append(((finger[0]*[s, 1, 1] + [s*q, 0, 0]) @ Q.T + tip, finger[1]))
    wrist = tip + [0, 0, p['housing'][2]+p['housing'][3]+0.8]
    elbow = wrist + [-1.0, 0.45, 0.45]
    shoulder = np.array([0.0, 2.9, 5.6])
    white = (236, 240, 246)
    parts += [tube(wrist-[0, 0, 0.1], wrist+[0, 0, 0.4], 0.32, white), tube(wrist+[0, 0, 0.2], elbow, 0.32, white),
              tube(elbow, shoulder, 0.34, white)]
    return join(*parts)

def pot_world(mesh_, pose, scale_unused=None):
    M = np.zeros(9); mujoco.mju_quat2Mat(M, pose[3:])
    return mesh_[0] @ M.reshape(3, 3).T + pose[:3], mesh_[1]

def static_mesh(p):
    zc = p['zc']; Q = rz(p['psi']); cx, cy, w, d = p['sink']
    cols = {'counter_l': (226, 196, 160), 'counter_r': (226, 196, 160), 'counter_f': (228, 198, 162),
            'counter_b': (222, 192, 156), 'sink_floor': (96, 100, 104), 'wall': (50, 61, 68), 'side': (150, 128, 104)}
    m = [box(c, h, cols[n], yaw) for n, c, h, yaw in static_boxes(p)]
    at = lambda x, y, z: Q @ [x, y, 0] + [cx, cy, z]
    D = p['depth']
    # steel lining and rim of the sink
    for s in (1, -1):
        m.append(box(at(s*(w/2-0.012), 0, zc-D/2), (0.012, d/2, D/2), (112, 116, 120), p['psi']))
        m.append(box(at(0, s*(d/2-0.012), zc-D/2), (w/2, 0.012, D/2), (104, 108, 112), p['psi']))
        m.append(box(at(s*(w/2+0.04), 0, zc), (0.07, d/2+0.11, 0.012), (140, 143, 147), p['psi']))
        m.append(box(at(0, s*(d/2+0.04), zc), (w/2+0.11, 0.07, 0.012), (140, 143, 147), p['psi']))
    # stove glass and burners
    m.append(quad(*[(x, y, zc+.008) for x, y in p['stove']], (32, 40, 46)))
    for (bx, by), rad in zip(p['burners'], (p["ring_r"], p["ring_r"]*0.75)):
        m.append(revolve([(rad, 0), (rad-0.025, 0)], (170, 172, 176), center=(bx, by, zc+.012)))
        m.append(revolve([(rad*0.45, 0), (0, 0)], (170, 40, 46), center=(bx, by, zc+.012)))
    # faucet
    fx, fy, fr, fh = p['faucet']
    grey = (112, 112, 116)
    m += [tube((fx, fy, zc), (fx, fy, zc+0.15), fr*1.35, grey), tube((fx, fy, zc), (fx, fy, zc+fh*0.82), fr, grey),
          tube((fx, fy, zc+fh*0.8), (fx-0.04, fy-0.2, zc+fh), fr*0.8, grey),
          tube((fx-0.04, fy-0.2, zc+fh), (fx-0.1, fy-0.55, zc+fh*0.82), fr*0.7, grey),
          tube((fx, fy, zc+0.55), (fx+0.38, fy-0.05, zc+0.65), 0.07, grey)]
    # cabinet front under the counter
    front = -1.52
    fq = lambda x0, x1, z0, z1, col, off: quad(at(x0, front-off, z0), at(x1, front-off, z0), at(x1, front-off, z1), at(x0, front-off, z1), col)
    top = zc-0.2
    m += [fq(-6.0, 1.85, zc-6, top, (240, 242, 240), 0.08), fq(-6.0, 1.85, top, zc, (214, 180, 140), 0.09),
          fq(-4.9, -3.05, zc-3.2, zc-1.15, (120, 104, 90), 0.09)]
    for z in (zc-2.0, zc-2.6):
        m.append(fq(-4.9, -3.05, z, z+0.12, (214, 196, 170), 0.1))
    for x0 in (-4.8, -2.2):
        m.append(tube(at(x0, front-0.22, zc-0.75), at(x0+1.3, front-0.22, zc-0.75), 0.09, (105, 110, 118)))
    for x0 in (-2.85, 1.6):
        m.append(fq(x0, x0+0.05, zc-6, top, (180, 182, 184), 0.1))
    m.append(quad((-8, -6, zc-6.2), (12, -6, zc-6.2), (12, 6, zc-6.2), (-8, 6, zc-6.2), (120, 112, 100)))
    return join(*m)

LIGHT = np.array([0.2, -0.55, 0.8]); LIGHT /= np.linalg.norm(LIGHT)

def shade(T, C):
    n = np.cross(T[:, 1]-T[:, 0], T[:, 2]-T[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True)+1e-12
    return C*(0.72 + 0.3*np.abs(n @ LIGHT))[:, None]

def raster(cam, T, depth, img=None, col=None, ids=None, ident=0):
    """z-buffer triangles into depth (inverse depth: larger is nearer)."""
    uv, z = cam.project(T)
    ok = (z > 0.3).all(1)
    lo = np.floor(uv.min(1)-0.5).astype(int); hi = np.ceil(uv.max(1)).astype(int)
    lo = np.clip(lo, 0, cam.W-1); hi = np.clip(hi, -1, cam.W-1)
    ok &= (hi[:, 0] >= lo[:, 0]) & (hi[:, 1] >= lo[:, 1]) & (uv.max(1) >= 0).all(1) & (uv.min(1) <= cam.W).all(1)
    e1, e2 = uv[:, 1]-uv[:, 0], uv[:, 2]-uv[:, 0]
    area = e1[:, 0]*e2[:, 1]-e1[:, 1]*e2[:, 0]
    ok &= np.abs(area) > 1e-7
    iz = 1/np.where(z > 0.3, z, 1)
    xs = np.arange(cam.W)+0.5
    for i in np.nonzero(ok)[0]:
        (x0, y0), (x1, y1) = lo[i], hi[i]
        gx = xs[x0:x1+1][None, :]-uv[i, 0, 0]; gy = xs[y0:y1+1][:, None]-uv[i, 0, 1]
        a = (gx*e2[i, 1]-gy*e2[i, 0])/area[i]; b = (gy*e1[i, 0]-gx*e1[i, 1])/area[i]
        ins = (a >= -1e-6) & (b >= -1e-6) & (a+b <= 1+1e-6)
        if not ins.any():
            continue
        w = iz[i, 0]+a*(iz[i, 1]-iz[i, 0])+b*(iz[i, 2]-iz[i, 0])
        sub = depth[y0:y1+1, x0:x1+1]
        m = ins & (w > sub)
        sub[m] = w[m]
        if img is not None:
            img[y0:y1+1, x0:x1+1][m] = col[i]
        if ids is not None:
            ids[y0:y1+1, x0:x1+1][m] = ident
    return depth

def down(mask, k):
    h = mask.shape[0]//k
    return mask.reshape(h, k, h, k).mean((1, 3))

class MaskRenderer:
    """Visible silhouette of the pot: nearer than the static scene and the robot."""
    def __init__(s, p, camp, scale=2):
        s.p, s.k = p, scale
        s.cam = Camera.from_params(camp, scale)
        s.static = np.zeros((s.cam.H, s.cam.W))
        raster(s.cam, static_mesh(p)[0], s.static)
        s.pot = pot_mesh(p); s.base, s.finger = gripper_meshes(p)
    def frame(s, pose, tip, fing):
        d = np.zeros_like(s.static)
        raster(s.cam, pot_world(s.pot, pose)[0], d)
        vis = d > s.static
        if not vis.any():
            return down(vis, s.k) > 0.5
        ys, xs = np.nonzero(vis)
        T = robot_mesh(s.p, s.base, s.finger, tip, fing)[0]
        uv = s.cam.project(T)[0]
        near = ((uv[..., 0].max(1) >= xs.min()) & (uv[..., 0].min(1) <= xs.max()+1) &
                (uv[..., 1].max(1) >= ys.min()) & (uv[..., 1].min(1) <= ys.max()+1))
        rob = np.zeros_like(d)
        raster(s.cam, T[near], rob)
        return down(vis & (d > rob), s.k) > 0.5
    def masks(s, pose, tip, fing):
        return np.array([s.frame(pose[i], tip[i], fing[i]) for i in range(len(pose))])
