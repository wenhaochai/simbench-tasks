import numpy as np
import cv2
from mesh import Mesh, render, unit
from model import robot, rope
from scene import Camera, base


def novel():
    cam = Camera()
    cam.eye = np.array([725., 114., 544.])
    target = np.array([126., -52., 65.])
    z = unit(target-cam.eye)
    x = unit(np.cross(z, [0, 0, 1.]))
    cam.R = np.stack([x, np.cross(z, x), z])
    cam.center = np.array([320, 249])
    cam.k = 0
    cam.f = 725
    return cam

def mix(a, b, t):
    t = t[..., None]
    return np.clip(a*(1-t)+b*t, 0, 255).astype(np.uint8)

def granite(first):
    # Seamless reflected patch of the counter, from outside the work mat
    p = first[358:480, 0:194]
    p = cv2.resize(p, (200, 246))
    p = np.hstack([p, p[:, ::-1]])
    return np.vstack([p, p[::-1]])

def backdrop(cam, first, mask, arm, alt):
    yy, xx = np.indices((480, 640), np.float32)
    uv = np.stack([xx, yy], 2)
    clean = cv2.inpaint(first, cv2.dilate(mask.astype('uint8'), np.ones((15, 15), np.uint8)), 5, cv2.INPAINT_TELEA)
    tile = granite(clean)
    if not alt:
        # Estimate a clean plate from the original exposure. Reconstruct only
        # where the initial arm, string, or their shadows cover the table.
        table = cam.back(uv, 0)
        x, y = table[:, :, :2].transpose(2, 0, 1)
        inside = np.minimum.reduce([x, y+215.9, 279.4-x, -y])
        rem = cv2.dilate(mask.astype('uint8'), np.ones((35, 35), np.uint8))
        occ = (render(arm, cam)[:, :, 3] > 0).astype('uint8')
        occ = cv2.dilate(occ, np.ones((31, 31), np.uint8))
        occ[:198, :180] = 1
        occ[:165, :210] = 1
        bad = np.maximum(rem, occ)

        # Blend two samples of countertop texture at a perspective-dependent scale.
        Y = yy-144+xx*.154
        a = (1.92*x - 1.52*y).astype(np.float32)
        b = (-2.83*x - 2.13*y).astype(np.float32)
        counter = cv2.remap(tile, a, b, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
        mottling = cv2.remap(tile, a*.9+.19*b+51, b*.93-.12*a,
                             cv2.INTER_LINEAR, borderMode = cv2.BORDER_WRAP)
        far = np.clip((270-yy)*.009, 0, 1)
        counter = mix(counter, mottling, .26+.14*far)
        counter = mix(counter, np.full_like(first, [139, 148, 151]), .18*far)
        rng = np.random.default_rng(52)
        grain = rng.normal(0, 9, (480, 640, 1)) * (.28+far[..., None])
        counter = np.clip(counter.astype(float)+grain, 0, 255)
        wall = 192+xx*.011-yy*.086+rng.normal(0, 3, xx.shape)
        side = np.stack([wall+7, wall, wall-5], -1)
        plate = mix(side, counter, np.clip(.6+Y*.55, 0, 1))

        # Fit the illumination on unobstructed paper. Fine rules run across it.
        valid = (inside > 8) & (bad == 0) & (first[:, :, 1] > 120)
        if valid.sum() > 200:
            A = np.stack([np.ones_like(xx), xx/640, yy/480], axis=-1)
            coeff = np.linalg.lstsq(A[valid], first[valid], rcond=None)[0]
            sheet = np.clip(A@coeff, 147, 188)
        else:
            sheet = np.full_like(first, [174, 169, 169]).astype(float)
        rules = np.maximum(0., 1-abs((x-28+4.05)%8.1-4.05)/1.05)
        rules *= (x > 28)&(x < 260)
        sheet -= rules[..., None]*[4, 9, 9]
        sheet -= np.maximum(0, 1-abs(y+192)/1.2)[..., None]*[12, 13, 7]
        sheet += rng.normal(0, 1.85, xx.shape)[..., None]
        plate = mix(plate, sheet, np.clip(.5+inside*.75, 0, 1))
        for i, (u, v) in enumerate([(439, 389), (500, 278), (533, 215)]):
            cv2.ellipse(plate, (u, v), [(10, 6), (8, 4), (6, 3)][i], 13, 0, 360,
                        [92, 91, 90], -1, cv2.LINE_AA)
        blend = cv2.GaussianBlur(bad.astype('float32'), (25, 25), 4.1)
        return mix(first, plate, blend)
    P = cam.back(uv, 0)
    x, y = P[..., :2].astype('float32').transpose(2, 0, 1)
    # Slight coordinate perturbations break up repeats in the stone texture
    stone = cv2.remap(tile, 2*x+7*np.sin(y*.04)+12*np.sin(x*.016), y*1.7-6*np.sin(x*.038), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    sample2 = cv2.remap(tile, 1.74*x+.49*y+67, 1.45*y-.61*x, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    w = .3+.4*np.cos(x*.021)*np.sin(y*.034)
    stone = mix(stone, sample2, w)
    stone = cv2.GaussianBlur(stone, (3, 3), .59)
    stone = cv2.convertScaleAbs(stone, alpha=.85, beta=16)
    # faint perspective shading on the desk
    shade = np.clip(1.07-.0000007*((x-70)**2+(y+100)**2), .69, 1.05)
    bg = (stone*shade[..., None]).astype(np.uint8)
    paper = np.zeros_like(bg)
    paper[:] = [187, 181, 180]
    paper = np.clip(paper.astype(float)+np.random.default_rng(730).normal(0, 2, (480, 640, 1))+.048*(y[..., None]+100), 0, 255).astype(np.uint8)
    for u in np.arange(29., 265., 8.1):
        line = cam.project(np.array([[u, 0., 0], [u, -215.9, 0]]))
        cv2.line(paper, *np.rint(line).astype(int), (181, 169, 163), 1, cv2.LINE_AA)
    line = cam.project(np.array([[0., -192, 0], [279., -192, 0]]))
    cv2.line(paper, *np.rint(line).astype(int), (160, 158, 175), 1, cv2.LINE_AA)
    inside = np.minimum.reduce([x, y+215.9, 279.4-x, -y])
    holes = np.minimum.reduce([np.hypot(x-h, y+205) for h in (31.75, 139.7, 247.65)])
    inside = np.minimum(inside, holes-3.5)
    bg = mix(bg, paper, np.clip(.5+1.3*inside, 0, 1))
    bg[holes < 3.5]//=2
    for u, v in ((0, -215.9), (279.4, 0)):
        tape = (abs(x-u) < 8)&(abs(y-v) < 9)
        bg[tape] = [100, 55, 36]
    return bg

def shadow(cam, X, f):
    # Screen space integration of several penumbra widths from an area light.
    soft = np.zeros((240, 320), np.float32)
    tight = soft.copy()
    wide = soft.copy()
    radii = np.array([5, 5, 8, 4, 4, 4, 8]+[3.4]*13+[8, 4, 4, 4, 8, 5, 5, 11])
    body = np.vstack([X, f[:, 0], f[:, 0]-f[:, 1]*35, f[:, 0]-f[:, 1]*80, base+[0, -35, 0]])
    r = np.r_[radii, 10, 10, 15, 15, 21, 21, 55]
    xy = body.copy()
    xy[:, 2] = 0
    scale = cam.f*.5/((xy-cam.eye)@cam.R[2])
    uv = cam.project(xy)*.5
    for j, ((u, v), R, h, d) in enumerate(zip(uv, r, body[:, 2], scale)):
        if not(-100<u<420 and -100<v<340 and d>0):
            continue
        Z = max(0, h-R*.65)
        ra = R*d
        if Z < 22:
            cv2.ellipse(tight, (round(u), round(v)), (max(1, round(ra)), max(1, round(.54*ra))), 0, 0, 360, float(.35*np.exp(-Z*.13)), -1)
        if Z < 60:
            cv2.circle(soft, (round(u+1), round(v+1)), max(1, round(ra*1.3)), float(.24/(1+Z*.09)), -1)
        cv2.circle(wide, (round(u-2), round(v+1)), max(1, round(ra*1.8)), float((.17 if j >= 28 else .105)/(1+Z*.019)), -1)
    blur = lambda a, s:cv2.GaussianBlur(a, (0, 0), s)
    # Broad shadow from the links. Include an offset area light.
    mount = np.vstack([base+[x, y, 1.] for x, y in [(-42, -74), (-42, 28), (42, 28), (42, -74)]])
    pts = np.rint(cam.project(mount)*.5).astype(np.int32)
    cv2.fillConvexPoly(soft, pts, .56)
    arm = np.zeros_like(wide)
    if cam.k == 0:
        wrist = f[0, 0]-147*f[0, 1]
        for part, height in ((wrist, 18), (f[0, 0]-58*f[0, 1], 12)):
            strength = .19*np.exp(-max(0, part[2])*.003)
            uv = cam.project(np.array([part[0]+.12*part[2], part[1]-.16*part[2], 0.]))
            cv2.circle(arm, tuple(np.rint(uv*.5).astype(int)), height+11, float(strength), -1)
        cv2.line(arm, tuple(pts[0]), tuple(pts[2]), .23, 50)
    opacity = blur(tight, 1.28)+blur(soft, 3.5)+blur(wide, 10)+blur(arm, 11)
    return 1-(.74 if cam.k == 0 else .51)*cv2.resize(opacity, (640, 480))

def shot(samples, cam, bg, X, f, noise):
    # Integrate the camera shutter over poses sampled by the dynamics solver
    color = np.zeros((480, 640, 3), np.float32)
    alpha = np.zeros((480, 640), np.float32)
    for rgba in samples:
        color += cv2.resize(rgba[:, :, :3], (640, 480), interpolation=cv2.INTER_AREA)
        alpha += cv2.resize((rgba[:, :, 3] > 0).astype('float32'), (640, 480), interpolation=cv2.INTER_AREA)
    color /= len(samples)
    alpha /= len(samples)

    lit = bg*shadow(cam, X, f)[..., None]

    # Suppress sharp subpixel surface highlights to match the recorded optics
    merged = lit*(1-alpha[..., None])+color
    edge = cv2.GaussianBlur(alpha, (7, 7), 1.5)[..., None]
    final = merged*(1-edge)+cv2.GaussianBlur(merged, (5, 5), .88)*edge
    return np.clip(final+noise*(.4+edge), 0, 255).astype(np.uint8)

def build_mesh(q, f, params, X, s, full):
    m = Mesh()
    m.add(robot(q, f, params, full))
    m.add(rope(X, s, True))
    return m.finish()
