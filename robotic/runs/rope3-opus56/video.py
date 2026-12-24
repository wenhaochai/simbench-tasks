"""camera.mp4 / novel.mp4: background plate from first.png only (rope and arm removed), table and walls as textured planes, bodies ray cast on top."""
import numpy as np, cv2, imageio_ffmpeg
from scene import *
from render import Cam, W, H
LIGHT = np.array([-.10, .22, .97])

WALLP = [(325, 92), (640, 131)]            # foot of the granite back splash in the image
def wall_foot(): return ground(np.array([325., 640.]), np.array([92., 131.]))
def left_foot(): return ground(np.array([205., 325.]), np.array([108., 92.]))

def plate(img, rope, ID0, pmask, base=False):
    """remove rope and arm from the first frame"""
    bg = img.copy(); k = np.ones((3, 3), np.uint8)
    rm = cv2.dilate((rope > 0).astype(np.uint8), k, iterations=5); bg = cv2.inpaint(bg, rm, 5, cv2.INPAINT_TELEA)
    paper = cv2.fillConvexPoly(np.zeros((H, W), np.uint8), pmask, 1); u, v = np.meshgrid(np.arange(W), np.arange(H))
    # granite under the rope: copy texture from a neighbouring patch on the same rows
    g = (rm > 0) & (paper == 0)
    for dx, dv in ((60, 4), (-60, -4), (90, 8), (-90, -8), (130, 0), (-130, 0), (40, -12), (-40, 12), (60, -20), (-150, -14), (-180, 10), (-220, 0), (-60, -70), (-90, 50), (-260, 20)):
        su = np.clip(u + dx, 0, W - 1); sv = np.clip(v + dv, 0, H - 1); ok = g & (u + dx < W) & (u + dx >= 0) & (v + dv < H) & (rm[sv, su] == 0) & (paper[sv, su] == 0) & (sv > 96 + np.maximum((su - 325)*.124, (325 - su)*.125)); bg[ok] = img[sv, su][ok]; g &= ~ok
    q = (rm > 0) & (paper > 0)         # paper under the rope: smooth shading fitted to the visible paper + fine structure of a neighbouring patch
    inner = cv2.erode(paper, k, iterations=5) > 0; use = inner & (rm == 0) & (ID0 == 0) & (img.min(2) > 105); x, y = u/320 - 1, v/240 - 1; B = np.stack([np.ones_like(x), x, y, x*x, x*y, y*y], -1)
    if q.any() and use.sum() > 500:
        cf = np.linalg.lstsq(B[use], img[use].astype(float), rcond=None)[0]; fit = B @ cf; res = np.where(use[..., None], img - fit, 0); bg[q] = np.clip(fit[q], 0, 255)
        for dx, dv in ((0, 45), (-40, 40), (-80, 30), (-20, 80), (-120, 20), (-60, 100)):
            su = np.clip(u + dx, 0, W - 1); sv = np.clip(v + dv, 0, H - 1); ok = q & use[sv, su]
            low = cv2.GaussianBlur(res, (0, 0), 6); bg[ok] = np.clip(fit[ok] + (res - low)[sv, su][ok], 0, 255); q &= ~ok
        e2 = cv2.morphologyEx((rm & paper), cv2.MORPH_GRADIENT, np.ones((9, 9), np.uint8)) > 0; sm = cv2.GaussianBlur(bg, (0, 0), 3); e2 &= inner; bg[e2] = sm[e2]
    a = cv2.dilate((ID0 == 3).astype(np.uint8), k, iterations=6) > 0
    if base: a[:204, :214] = True      # for the other viewpoint also the static base, it is drawn as a body
    horizon = 92 + (325 - u)*.125; wall = v < horizon; free = wall & ~a & (u > 215) & (u < 320) & (v < 85); free = free if free.sum() > 200 else (wall & ~a & (u > 215)); col = np.median(img[free], 0) if free.any() else np.array([205., 200., 198.])
    noise = cv2.GaussianBlur(np.random.default_rng(0).normal(0, 2.5, (H, W)).astype(np.float32), (3, 3), 0)
    w = a & wall; bg[w] = np.clip(col + noise[w][:, None], 0, 255)
    t = a & ~wall
    for dx in (240, 200, 280, 160, 330):
        su = np.clip(u + dx, 0, W - 1); sv = np.clip(v - 8, 0, H - 1); ok = t & ~a[sv, su] & (paper[sv, su] == 0) & (sv > 92 + np.maximum((su - 325)*.124, (325 - su)*.125) + 3) & (rm[sv, su] == 0); bg[ok] = img[sv, su][ok]; t &= ~ok
    bg[t] = cv2.inpaint(bg, t.astype(np.uint8), 4, cv2.INPAINT_TELEA)[t]
    e = cv2.dilate((a.astype(np.uint8)), k) - cv2.erode(a.astype(np.uint8), k); bl = cv2.GaussianBlur(bg, (3, 3), 0); bg[e > 0] = bl[e > 0]
    return bg

def novel_plate(cam, bg):
    """background for another camera: every pixel hits the table or a wall and takes its colour from the plate; unseen parts reuse mirrored texture"""
    D = cam.D.astype(float); O = cam.o; best = np.full((H, W), np.inf); X = np.zeros((H, W, 3)); kind = np.zeros((H, W), int)
    t = (ZT - O[2])/np.where(np.abs(D[..., 2]) < 1e-6, 1e-6, D[..., 2]); ok = (t > 0) & (t < 4); best[ok] = t[ok]; kind[ok] = 1
    for idx, (P, tall) in enumerate(((wall_foot(), .085), (left_foot(), 9.))):
        a, b = P; d = (b - a)/np.linalg.norm(b - a); n = np.array([-d[1], d[0], 0.]); t = ((a - O) @ n)/np.where(np.abs(D @ n) < 1e-9, 1e-9, D @ n); Q = O + t[..., None]*D
        ok = (t > .05) & (t < best + 1e-3) & (Q[..., 2] > ZT - .001)
        best[ok] = t[ok]; kind[ok] = 2 + idx; 
    X = O + np.where(np.isfinite(best), best, 0)[..., None]*D; uv, z = project(X); out = np.zeros((H, W, 3), np.uint8)
    see = (z > .02) & (uv[..., 0] > 2) & (uv[..., 0] < W - 3) & (uv[..., 1] > 2) & (uv[..., 1] < H - 3) & (kind > 0)
    tab = (kind == 1); c0 = ground(np.array([180.]), np.array([410.]))[0]; Y = X.copy(); m = tab & ~see   # unseen granite: tile a visible granite patch
    p = .055; Y[..., 0] = c0[0] + np.abs((X[..., 0] - c0[0] + 50*p) % (2*p) - p) - p/2; Y[..., 1] = c0[1] + np.abs((X[..., 1] - c0[1] + 50*p) % (2*p) - p) - p/2
    uv2, _ = project(Y); uv[m] = uv2[m]; uv = np.clip(uv, 0, [W - 1, H - 1]).astype(np.float32); out = cv2.remap(bg, uv[..., 0], uv[..., 1], cv2.INTER_LINEAR)
    col = np.median(bg[25:70, 235:312].reshape(-1, 3), 0); out[(kind == 0) | ((kind > 1) & ~see)] = col
    return out, tab

def shadow(cam, sc, pos, rot, ground_px):
    s = np.zeros((H, W), np.float32)
    for kind, b, geo, c, tag, idn in sc.prims:
        pb, Rb = pos[b], rot[b]
        if kind == 'hull': V = geo[0] @ Rb.T + pb
        else:
            a, e, r = geo; q = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]])*r; V = np.vstack([Rb @ a + pb + q, Rb @ e + pb + q])
        h = V[:, 2].min() - ZT
        if h > .06: continue
        G = V - LIGHT*((V[:, 2:] - ZT)/LIGHT[2]); uv, z = cam.proj(G)
        if z.min() < .03 or np.abs(uv).max() > 4000: continue
        m = np.zeros((H, W), np.uint8); cv2.fillConvexPoly(m, cv2.convexHull(np.round(uv).astype(np.int32)), 1); s = np.maximum(s, m*(1 - h/.06))
    return cv2.GaussianBlur(s, (0, 0), 3.5)*ground_px

class Writer:
    def __init__(s, path):
        s.w = imageio_ffmpeg.write_frames(path, (W, H), fps=10, codec='libx264', quality=None, macro_block_size=8, pix_fmt_in='bgr24', output_params=['-crf', '17', '-threads', '1']); s.w.send(None)
    def add(s, f): s.w.send(np.ascontiguousarray(f).tobytes())
    def close(s): s.w.close()

def frame(cam, sc, bg, gpx, pos, rot, noise=None):
    Z, ID, col = sc.cast(cam, pos, rot, shade=True); out = bg.astype(np.float32)*(1 - .27*shadow(cam, sc, pos, rot, gpx)[..., None]); w = ID > 0; f = out.copy(); f[w] = col[w]
    b = cv2.GaussianBlur(f, (3, 3), 0); e = cv2.dilate(w.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0; f[e] = b[e]
    return np.clip(f, 0, 255).astype(np.uint8)

def render_all(img, rope, sc, pos, rot, OUT):
    cam = Cam(); x, y, th = C['paper']; w, l = C['WL']; Q = np.array([[0, 0], [w, 0], [w, -l], [0, -l]]) @ np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]).T + [x, y]
    pm = np.round(project(np.c_[Q, ZT + np.array([-.0097, .0077, 0, 0])])[0])   # the far edge of the sheet is not flat
    pm = pm.astype(np.int32); ID0 = sc.cast(cam, pos[0], rot[0], skip_base=True)[1]
    bg = plate(img, rope, ID0, pm); D = cam.D; X = cam.o + D*((ZT - cam.o[2])/np.minimum(D[..., 2], -1e-4))[..., None]
    u, v = np.meshgrid(np.arange(W), np.arange(H)); gpx = (v > 92 + np.maximum((u - 325)*.124, (325 - u)*.125)).astype(np.float32)
    nov = Cam([-.13, -.70, .40], [.02, -.19, .02], 560.); nbg, ntab = novel_plate(nov, plate(img, rope, ID0, pm, True)); a = Writer(f'{OUT}/camera.mp4'); b = Writer(f'{OUT}/novel.mp4')
    for i in range(len(pos)):
        a.add(frame(cam, sc, bg, gpx, pos[i], rot[i])); b.add(frame(nov, sc, nbg, ntab.astype(np.float32), pos[i], rot[i]))
    a.close(); b.close()
