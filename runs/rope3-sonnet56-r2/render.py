"""Software renderer: the scene as the recorded camera sees it, and from a second viewpoint."""
import subprocess, numpy as np, cv2, imageio_ffmpeg
import model as M

LIGHT = np.array([0.25, -0.35, 0.9]); LIGHT /= np.linalg.norm(LIGHT)

def sphere_dirs():
    lat = np.linspace(-np.pi / 2, np.pi / 2, 6); lon = np.linspace(0, 2 * np.pi, 9)
    v = np.array([[(np.cos(a) * np.cos(b), np.cos(a) * np.sin(b), np.sin(a)) for b in lon] for a in lat])
    tr = []
    for i in range(5):
        for j in range(8):
            tr += [v[[i, i, i+1], [j, j+1, j+1]], v[[i, i+1, i+1], [j, j+1, j]]]
    return np.array(tr)
SPH = sphere_dirs()

def rope_mesh(X, rad, isbead, colour):
    """thin tube through the particles, a ball at each knot (local maximum of the measured radius), a black bead"""
    T, C = [], []
    n = len(X); ang = np.linspace(0, 2 * np.pi, 9)
    thin = float(np.clip(np.percentile(rad, 30), 0.0031, 0.004))
    d = np.gradient(X, axis=0); d /= np.linalg.norm(d, axis=1)[:, None] + 1e-12
    rings = []; u = None
    for i in range(n):
        if u is None: u = np.cross(d[i], [0.3, 0.5, 0.8])
        u = u - d[i] * (u @ d[i]); u /= np.linalg.norm(u) + 1e-12
        w = np.cross(d[i], u)
        rings.append(X[i] + thin * (np.cos(ang)[:, None] * u + np.sin(ang)[:, None] * w))
    for i in range(n - 1):
        a, b = rings[i], rings[i+1]
        for j in range(8):
            T += [np.array([a[j], a[j+1], b[j+1]]), np.array([a[j], b[j+1], b[j]])]; C += [colour, colour]
    knots = []
    for i in np.argsort(-rad):
        if rad[i] < 1.2 * thin: break
        if not isbead[i] and all(abs(i - j) > 2 for j in knots) and not (isbead[max(i-1, 0):i+2]).any(): knots.append(i)
    for i in knots[:4]:
        r_ = min(max(rad[i], 0.0058), 0.0072)
        for o in (-1, 1):                      # two offset lumps read as a knot
            T += list(X[i] + d[i] * o * r_ * 0.35 + SPH * r_); C += [colour] * len(SPH)
    for i in (0, n - 1):
        T += list(X[i] + SPH * thin * 1.25); C += [colour] * len(SPH)
    b = np.flatnonzero(isbead)
    if len(b):
        i = b[len(b) // 2]; u = np.cross(d[i], [0.3, 0.5, 0.8]); u /= np.linalg.norm(u); w = np.cross(d[i], u)
        ang = np.linspace(0, 2 * np.pi, 7)
        ring = lambda o, rr: X[i] + d[i] * o + rr * (np.cos(ang)[:, None] * u + np.sin(ang)[:, None] * w)
        R0, H = 0.0085, 0.0045
        a, c = ring(-H, R0), ring(H, R0)
        for j in range(6):
            T += [np.array([a[j], a[j+1], c[j+1]]), np.array([a[j], c[j+1], c[j]]),
                  np.array([X[i] - d[i] * H, a[j], a[j+1]]), np.array([X[i] + d[i] * H, c[j], c[j+1]])]
            C += [(36, 40, 42)] * 4
    return np.array(T), np.array(C)

def shade(tri, col, eye):
    nn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    nn /= np.linalg.norm(nn, axis=1)[:, None] + 1e-15
    nn *= np.where((nn * (eye - tri[:, 0])).sum(1) < 0, -1, 1)[:, None]
    k = 0.55 + 0.45 * np.clip(nn @ LIGHT, 0, 1) + 0.08 * np.clip(nn[:, 2], -1, 1)
    return np.clip(col * k[:, None], 0, 255).astype(np.int32)

def draw(bg, tri, col, cam):
    """z-buffered triangles over bg, 2x supersampled"""
    Rr, tt, f = cam
    S = M.project(tri.reshape(-1, 3), cam).reshape(-1, 3, 3)
    ok = (S[:, :, 2] > 0.05).all(1) & (np.abs(S[:, :, :2]) < 3000).all((1, 2))
    S = S[ok].copy(); col = col[ok]; tri = tri[ok]
    eye = -Rr.T @ tt
    c = np.ascontiguousarray(shade(tri, col, eye))
    S[:, :, :2] *= 2
    S = np.ascontiguousarray(S.reshape(-1, 9))
    img = np.ascontiguousarray(cv2.resize(bg, (1280, 960), interpolation=cv2.INTER_LINEAR))
    z = np.full((960, 1280), 1e3, np.float32)
    M.lib.raster(len(S), S, c, 1280, 960, z.ctypes.data, img.ctypes.data, None)
    return cv2.resize(img, (640, 480), interpolation=cv2.INTER_AREA)

def shadows(bg, tris, cam):
    """soft contact shadows: triangles dropped on the table, fading with their height"""
    out = bg.astype(np.float32)
    h = tris[..., 2].mean(1)
    for lo, hi, blur, strength in ((-1, 0.03, 2.5, 0.28), (0.03, 0.09, 6, 0.14)):
        T = tris[(h >= lo) & (h < hi)].copy()
        if not len(T): continue
        T = T - T[..., 2:3] / LIGHT[2] * LIGHT * 0.4
        T[..., 2] = 0.0005
        S = M.project(T.reshape(-1, 3), cam).reshape(-1, 3, 3)
        ok = (S[:, :, 2] > 0.05).all(1) & (np.abs(S[:, :, :2]) < 3000).all((1, 2))
        m = np.zeros((480, 640), np.uint8)
        for s in (S[ok][:, :, :2] * 4).astype(np.int32): cv2.fillConvexPoly(m, s, 255, 8, 2)
        a = cv2.GaussianBlur(m, (0, 0), blur).astype(np.float32)[..., None] / 255
        out *= 1 - strength * a
    return out.astype(np.uint8)

def arm_silhouette(rob, p, grow):
    A = M.arm(rob['joints'][:1])
    tri, _ = M.robot_mesh(A, rob['gripper'][0], p, 0, column=False)
    S = M.project(tri.reshape(-1, 3)).reshape(-1, 3, 3)
    m = np.zeros((480, 640), np.uint8)
    for s in S[(S[:, :, 2] > 0.05).all(1)][:, :, :2].astype(np.int32): cv2.fillConvexPoly(m, s, 255)
    return cv2.dilate(m, np.ones((grow, grow), np.uint8))

def background(first, mask, rob, p):
    """the first frame with the rope and the arm's start pose painted out"""
    rope = cv2.dilate(mask.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (23, 23)))
    img = cv2.inpaint(first, rope, 6, cv2.INPAINT_TELEA)
    # paper is filled from paper only, granite by copying granite from just beside the rope
    paper = np.zeros((480, 640), np.uint8)
    quad = M.project(M.on_plane(np.array([[314., 163.], [549., 209.], [442., 431.], [61., 280.]]), 0.0))[:, :2]
    cv2.fillConvexPoly(paper, quad.astype(np.int32), 255)
    hole = rope > 0
    if (paper & ~rope).any():
        only = first.copy()
        only[paper == 0] = np.median(first[(paper > 0) & ~hole], 0)
        flat = cv2.inpaint(only, rope, 6, cv2.INPAINT_TELEA)
        img[hole & (paper > 0)] = flat[hole & (paper > 0)]
    todo = hole & (paper == 0)
    taken = hole | (paper > 0) | (arm_silhouette(rob, p, 13) > 0)
    for dy, dx in ((-34, 0), (34, 0), (0, 40), (0, -40), (-60, 0), (60, 0), (0, 70), (0, -70)):
        y, x = np.nonzero(todo)
        yy, xx = y + dy, x + dx
        ok = (yy >= 0) & (yy < 480) & (xx >= 0) & (xx < 640)
        y, x, yy, xx = y[ok], x[ok], yy[ok], xx[ok]
        ok = ~taken[yy, xx]
        img[y[ok], x[ok]] = first[yy[ok], xx[ok]]
        todo[y[ok], x[ok]] = False
    # finger tape left over just outside the model's outline would stay behind as a green smear
    h, s, _ = cv2.split(cv2.cvtColor(first, cv2.COLOR_BGR2HSV))
    tape = ((h > 22) & (h < 50) & (s > 90)).astype(np.uint8) * 255
    tape = cv2.dilate(tape & arm_silhouette(rob, p, 45), np.ones((9, 9), np.uint8))
    return cv2.inpaint(img, arm_silhouette(rob, p, 15) | tape, 5, cv2.INPAINT_TELEA)

def novel_camera():
    centre = M.on_plane(np.array([[310., 260.]]), 0.0)[0]
    d = M.CENTER - centre
    dist = np.linalg.norm(d) * 1.12
    az = np.arctan2(d[1], d[0]) + np.radians(48)
    el = np.radians(48)
    eye = centre + dist * np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    fwd = centre + np.array([0, 0, 0.03]) - eye; fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0, 0, 1.]); right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    Rr = np.stack([right, down, fwd])
    return Rr, -Rr @ eye, 560.0

def granite(tex, P):
    """seamless table texture with the spectrum and colours of a clean piece of the granite in the first frame"""
    corner = M.on_plane(np.array([[150., 435.]]), 0.0)[0]
    N, px = 128, 0.0006
    j, i = np.meshgrid(np.arange(N) - N / 2, np.arange(N) - N / 2)
    Q = corner + np.stack([j * px, i * px, 0 * j], -1)
    S = M.project(Q)
    patch = cv2.remap(tex, S[..., 0].astype(np.float32), S[..., 1].astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    rng = np.random.default_rng(0)
    phase = np.exp(1j * np.angle(np.fft.fft2(rng.standard_normal((N, N)))))
    gray = patch.mean(2)
    syn = np.real(np.fft.ifft2(np.abs(np.fft.fft2(gray - gray.mean())) * phase))
    colours = patch.reshape(-1, 3)[np.argsort(gray.ravel())]
    tile = np.zeros((N * N, 3), np.uint8)
    tile[np.argsort(syn.ravel())] = colours
    tile = tile.reshape(N, N, 3)
    u = np.mod(P[..., 0] / px, N - 1).astype(np.float32); v = np.mod(P[..., 1] / px, N - 1).astype(np.float32)
    return cv2.remap(tile, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)

def novel_background(tex, first, mask, rob, p, cam):
    """table and back wall as planes, textured from the first frame"""
    Rr, tt, f = cam
    eye = -Rr.T @ tt
    v, u = np.mgrid[0:480, 0:640]
    d = np.stack([(u - 320) / f, (v - 240) / f, np.ones_like(u, float)], -1) @ Rr
    # back wall: vertical plane through the foot of the splashback seen in the first frame
    a, b = M.on_plane(np.array([[330., 93.], [640., 131.]]), 0.0)
    nn = np.cross(b - a, [0, 0, 1.]); nn /= np.linalg.norm(nn)
    if (M.CENTER - a) @ nn < 0: nn = -nn
    dz = np.minimum(d[..., 2], -1e-3)
    X = eye + d * ((0 - eye[2]) / dz)[..., None]
    behind = ((X - a) @ nn < 0) | (d[..., 2] >= -1e-3)
    den = d @ nn
    s = ((a - eye) @ nn) / np.where(np.abs(den) < 1e-6, 1e-6, den)
    W = eye + d * s[..., None]
    wall = behind & (s > 0) & (W[..., 2] > 0)
    P = np.where(wall[..., None], W, X)
    S = M.project(P)
    mx, my = S[..., 0].astype(np.float32), S[..., 1].astype(np.float32)
    img = cv2.remap(tex, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    # what the first frame does not show of the table (outside it, or under the arm) is filled with its own granite
    arm_area = arm_silhouette(rob, p, 15)
    arm_area[:200, :215] = 255
    hidden = cv2.remap(arm_area, mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=255) > 0
    hidden |= S[..., 2] < 0.08
    g = granite(tex, P)
    img[hidden & ~wall] = g[hidden & ~wall]
    img[hidden & wall] = (175, 180, 184)
    high = wall & (W[..., 2] > 0.075)
    img[high | (behind & ~wall)] = (188, 193, 197)
    return img

class Video:
    def __init__(self, path):
        self.p = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24',
            '-s', '640x480', '-r', '10', '-i', '-', '-an', '-vcodec', 'libx264', '-threads', '1', '-pix_fmt', 'yuv420p', '-crf', '20', path], stdin=subprocess.PIPE)
    def add(self, img): self.p.stdin.write(np.ascontiguousarray(img).tobytes())
    def close(self):
        self.p.stdin.close()
        if self.p.wait(): raise RuntimeError('ffmpeg failed')

def render(out, first, mask, rob, p, X, rad, isbead):
    bg = background(first, mask, rob, p)
    pix = first[mask & (first.mean(2) > 90)]
    colour = np.clip(np.median(pix, 0) * 1.08, 0, 255) if len(pix) else np.array([150, 200, 215.])
    cam = (M.R, M.t, M.F)
    cam2 = novel_camera()
    bg2 = novel_background(bg, first, mask, rob, p, cam2)
    A = M.arm(rob['joints'])
    vis = rad / p['rscale']
    v1, v2 = Video(out + '/camera.mp4'), Video(out + '/novel.mp4')
    for k in range(len(rob['t'])):
        rt, rc = rope_mesh(X[k], vis, isbead, colour)
        for video, c, back, static in ((v1, cam, bg, False), (v2, cam2, bg2, True)):
            # in the recorded view the fixed base and shoulder column are already in the picture
            at, ac = M.robot_mesh(A, rob['gripper'][k], p, k, static=static, column=static)
            tri = np.concatenate([rt, at]); col = np.concatenate([rc, ac]).astype(float)
            video.add(draw(shadows(back, tri, c), tri, col, c))
    v1.close(); v2.close()
