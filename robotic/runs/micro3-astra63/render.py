"""Two cameras on the same 3-D scene, triangle z-buffer + projective decals.

Only run-time photographic source is the supplied start image. The interior,
shadows, arm links, sensors, gripper mechanisms, and reverse of the door are
synthesized. The light switch is actuated by the simulated catch/plunger.
"""
import numpy as np
import cv2
import imageio_ffmpeg
from geometry import CAM, View, H, W, D
from appliance import cabinet, cap, cord, swinging_panel, TABLE_Z, WIDTH
from mesh import combine, unit

NOVEL = View([-664., -89., 398.], np.array([-52., 445., -352.]), 798.)
RES = (480, 640)
GRID_Y, GRID_X = np.indices(RES, dtype='f')


def shade(cam, mesh):
    """Window light, cool fill and specular softboxes; Gouraud shading."""
    n = mesh.n
    v = unit(cam.eye.astype('f')-mesh.p)
    mat = mesh.mat
    diffuse = np.full((len(n), 3), [.42, .43, .45], dtype='f')
    highlight = np.zeros_like(diffuse)
    for d, tone, power, glint in [((-.56, -.78, .91), (1.08, 1., .94), .40, .93),
                                  ((.29, -.82, .27), (.86, .91, 1.03), .18, .63),
                                  ((-.64, .45, .5), (1.08, 1.06, 1.), .24, 1.7),
                                  ((.83, .51, .32), (.87, .94, 1.), .12, .65)]:
        l = unit(np.float32(d))
        t = np.float32(tone)
        diffuse += np.maximum(0., n@l)[:, None]*(power*t)
        h = unit(v+l)
        spec = np.sum(n*h, axis=1).clip(0., 1.)**np.maximum(mat[:, 4], 1.)
        highlight += spec[:, None]*(glint*t)
    c = mat[:, :3]*diffuse + mat[:, 3:4]*highlight
    unlit = mat[:, 4] < 0
    c[unlit] = mat[unlit, :3]
    return np.ascontiguousarray(np.clip(c/255., 0., 1.), 'f')


def paint(mesh, cam, img, dep):
    cam.raster(mesh.p, mesh.f, dep, shade(cam, mesh), img)


def soften(a, sigma):
    return cv2.GaussianBlur(a, (0, 0), sigma)


def projected(cam, pts):
    return np.ascontiguousarray(cam.project(np.asarray(pts)), dtype='f')


def polygon(img, p, value=1.):
    cv2.fillConvexPoly(img, (np.asarray(p)*16).round().astype('i4'), value, shift=4)


def points(cam):
    # Unit-depth world rays, parameterized by pixel centres.
    x = (GRID_X-cam.center[0]).astype('f')/cam.f
    y = (GRID_Y-cam.center[1]).astype('f')/cam.f
    if cam.main:
        d = x*x+y*y
        f = 1.-d*(.016296-.011625*d)
        x, y = x*f, y*f
    return np.stack((x, -y, np.full_like(x, -1)), -1) @ cam.basis.astype('f')


def ground(cam, rays):
    z = (TABLE_Z-cam.eye[2])/np.minimum(-.02, rays[:, :, 2])
    p = cam.eye.astype('f')+rays*z[..., None]
    return z, p


def room(scene, cam, rays):
    depth, xyz = ground(cam, rays)
    x, y = xyz[:, :, 0], xyz[:, :, 1]
    # Soft translucent work surface in warm room light.
    pattern = np.float32(1.0) - .049*np.cos(.004*x+.3)*np.cos(.003*y-.6)
    base = pattern[:, :, None] * np.float32([150., 151., 149.])
    base += np.tanh(x[:, :, None]/260) * np.float32([-4., -6., 4.])
    if cam.main:
        # Use only static distant parts of the supplied observation. The
        # foreground is resurfaced so there are no frozen robot shadows.
        clear = np.clip((GRID_Y-196.)/90., 0., 1.)[:, :, None]
        base = scene.first*(1.-clear) + base*clear
        # Clear the door region before drawing the 3D body/cavity. Leave
        # the real backdrop and its cable as observed behind the cabinet.
        a = cv2.dilate(scene.mask.astype('u1'), np.ones((9, 9), 'u1'))
        base[a>0] = np.float32([135, 138, 135])
        # The top and control panel will be reprojected onto the cabinet.
    else:
        # Cloth backdrop at rear and left. The shading follows world-space
        # coordinates, not screen coordinates.
        dz = (977.-cam.eye[1])/np.maximum(.01, rays[:, :, 1])
        dx = (-775.-cam.eye[0])/np.minimum(-.01, rays[:, :, 0])
        wall = np.minimum(dz, dx)
        w = cam.eye + rays*wall[..., None]
        u = np.where(dz < dx, w[:, :, 0], -w[:, :, 1]) + w[:, :, 2]*.13
        wrinkles = 3.5*np.sin(.037*u) + 1.4*np.sin(.081*u) - 12.*np.exp(-.5*(np.cos(u*.014)*5.)**2)
        panel = wrinkles[..., None]+[160, 157, 157]
        panel -= 15.*np.exp(-abs(w[:, :, 2:3]-TABLE_Z)/100.)
        mask = wall < depth
        depth[mask] = wall[mask]
        base[mask] = panel[mask]
    ov = scene.oven
    # Baked occlusion around the appliance feet.
    p = (xyz-ov.base.astype('f')) @ ov.axes.astype('f')
    d = np.hypot(np.maximum(0, abs(p[:, :, 0]-WIDTH/2)-WIDTH/2),
                 np.maximum(0, abs(p[:, :, 1]-165.)-155.))
    level = 1. - .26*np.exp(-d/11.) - .079*np.exp(-d/73.)
    if cam.main:
        level = 1.-(1.-level)*np.clip((GRID_Y-226.)/41., 0., 1.)
    base *= level[:, :, None]
    grain = np.random.default_rng(37).normal(0., 1., (128, 160)).astype('f')
    grain = cv2.resize(grain, (640, 480), interpolation=cv2.INTER_CUBIC)
    base += (grain*.70 + 1.4*np.cos(.019*x+.02*y))[:, :, None]
    return (base/255.).astype('f'), depth.astype('f')


def decal(img, cam, scene, p, margin=1.):
    """Project pixels observed on a flat patch of the main-camera first frame."""
    wc = scene.oven.world(p)
    dst = projected(cam, wc)
    src = projected(CAM, wc)
    m = cv2.getPerspectiveTransform(src, dst)
    texture = cv2.warpPerspective(scene.first, m, (640, 480), flags=cv2.INTER_LINEAR,
                                  borderMode=cv2.BORDER_REPLICATE)
    a = np.zeros(RES, 'f')
    polygon(a, dst)
    alpha = soften(a, margin)[:, :, None]
    img += alpha * (texture*(1./255.) - img)


def decorate(img, cam, scene):
    # Controls and top sticker / enamel.
    decal(img, cam, scene, np.array([[W+1., 0., -2.], [WIDTH-3., 0., -2.],
                                     [WIDTH-3., 0., -192.], [W+1., 0., -192.]]), .7)
    decal(img, cam, scene, np.array([[3., D+1., .1], [WIDTH-3., D+1., .1],
                                     [WIDTH-3., 302., .1], [3., 302., .1]]))


def face_light(img, cam, scene, basis, p0, mask, lit, background):
    # Photographic albedo of enamel and smoked pane (from input image).
    # Use the exact 3-D homography between the two front facades.
    if (cam.eye-p0) @ basis[:, 1] >= 0.:
        return
    corners = np.array([[0, 0, 0], [W, 0., 0.], [W, 0., -H], [0., 0., -H]])
    src = projected(CAM, scene.oven.world(corners))
    dst = projected(cam, corners @ basis.T+p0)
    mat = cv2.getPerspectiveTransform(src, dst)
    bw = np.zeros(RES, 'f')
    polygon(bw, dst)
    ids = (bw > 0.) & mask
    if not ids.any():
        return
    tex = cv2.warpPerspective(scene.first, mat, (640, 480), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REPLICATE)
    albedo = tex[ids].astype('f')/255.
    col = albedo.copy()
    # Fresnel-like room reflection at oblique angles, transmission of
    # part of the cavity light through the dark perforated screen.
    eye = unit(cam.eye-(p0+basis @ [171., 0., -115.]))
    dot = -eye @ basis[:, 1]
    glass = np.clip((108.-tex[ids, 1].astype('f'))/72., 0., 1.)[:, None]
    grazing = max(0., 1.-dot/.82)
    reflected = np.float32([.29, .29, .28])*grazing**1.46
    col += glass * reflected
    if lit:
        # Smoked outer glass, filter mesh and internal scattering.
        col += glass*(background[ids] - np.float32([.22, .23, .17])) * np.float32([.16, .18, .23])
    color_temp = np.float32([1., 1., 1.]) + grazing*np.float32([.13, .035, -.025])
    img[ids] = (col*color_temp).astype('f')


def table_shadow(cam, scene, index, basis, p):
    """Area-light shadows on the counter. Project door and moving arm
    segments in a few directions, blurring more for distant parts."""
    dark = np.zeros((240, 320), 'f')
    loose = np.zeros_like(dark)
    tight = np.zeros_like(dark)

    def cast(buf, pts, slope, strength):
        flat = pts.copy()
        flat[:, :2] += (flat[:, 2:]-TABLE_Z)*slope
        flat[:, 2] = TABLE_Z
        polygon(buf, cv2.convexHull(projected(cam, flat)*.5), strength)

    def segment(buf, start, end, r0, r1, alpha, slope):
        q = np.vstack((start, end)).copy()
        q[:, :2] += (q[:, 2:]-TABLE_Z)*slope
        q[:, 2] = TABLE_Z
        uv = projected(cam, q)*.5
        # Apparent projected radii scaled by the depth of each point.
        z = (cam.eye-q)@cam.basis[2]
        radii = cam.f*.5*np.array([r0, r1])/np.maximum(100., z)
        a, b = np.rint(uv).astype(int)
        r0, r1 = np.maximum(1, np.rint(radii).astype(int))
        cv2.line(buf, a, b, alpha, int(r0+r1), cv2.LINE_8)
        cv2.circle(buf, a, int(r0), alpha, -1)
        cv2.circle(buf, b, int(r1), alpha, -1)

    shell = np.array([[0., 0., -H], [W, 0., -H], [W, D, 0.], [0., D, 0.]])@basis.T+p
    for slope in ([.52, .34], [-.19, .56]):
        cast(loose, shell, slope, .195)
    segment(tight, shell[0], shell[1], 17., 18., .195, [.0, .2])
    for arm in scene.arms:
        w, r = arm.forearm(index)
        f, t = arm.p[index], arm.r[index]
        tip = f+t[:, 2]*142.
        elbow = w-r[:, 2]*185.
        high = f + t[:, 1]*129.
        # Soft shadows from two large overhead lights.
        for direction, weight in [([.57*arm.s, .46], .20), ([-.18*arm.s, .43], .10)]:
            layer = np.zeros_like(dark)
            segment(layer, elbow, w, 42., 34., weight, direction)
            segment(layer, w, f, 33., 28., weight, direction)
            segment(layer, f, tip, 28., 24., weight*.79, direction)
            segment(layer, high, f, 18., 16., weight*.6, direction)
            dark += layer
        # Diffuse occlusion directly below the tool and forearm.
        segment(loose, elbow, w, 52., 40., .115, [0., .07])
        segment(loose, w, tip, 41., 32., .11, [0., .07])
    total = soften(dark, 6.9) + soften(loose, 11.) + soften(tight, 4.5)
    return cv2.resize(np.minimum(.46, total), (640, 480))


class Renderer:
    def __init__(self, scene, cam):
        self.scene, self.cam = scene, cam
        self.rays = points(cam)
        img, dep = room(scene, cam, self.rays)
        self.floor = dep.copy()
        self.cavity = []
        self.top = cap(scene.oven)
        self.panel = swinging_panel()
        # Cache the two lighting conditions for immobile background only.
        for light in (False, True):
            room_img, d = img.copy(), dep.copy()
            cab = cabinet(scene.oven, light)
            if not cam.main:
                cab = combine([cab, cord(scene.oven)])
            paint(cab, cam, room_img, d)
            decorate(room_img, cam, scene)
            if light:
                # Bloom in the lit cavity and reflections from its trim.
                size = .95 if cam.main else .73
                warm = np.clip((room_img[:, :, 2]-room_img[:, :, 0]-.09)*6., 0., 1.)
                glow = soften(warm, 6.)
                room_img += np.float32([.003, .009, .023])*glow[:, :, None]
                room_img += (soften(room_img, 1.9*size)-room_img) * (.63*glow[:, :, None])
            self.cavity.append((room_img, d))
        self.mask_floor = (self.cavity[0][1] > self.floor-.25)
        if cam.main:
            self.mask_floor &= GRID_Y > 188
        _, xyz = ground(cam, self.rays)
        local = (xyz-scene.oven.base) @ scene.oven.axes
        self.glow = (np.exp(-((local[:, :, 0]-182)/147.)**2 - ((local[:, :, 1]+36.)/127.)**2)
                     * self.mask_floor).astype('f')

    def frame(self, i, robot):
        sc, cam = self.scene, self.cam
        angle = sc.angle[i]
        lit = bool(not sc.locked[i] or sc.travel[i] > 8.5)
        bg, depth0 = self.cavity[int(lit)]
        img, depth = bg.copy(), depth0.copy()
        basis, p = sc.oven.door(angle)
        panel = self.panel.at(basis, p)
        shadow = table_shadow(cam, sc, i, basis, p)
        level = (shadow*self.mask_floor)[:, :, None]
        img *= 1.-level*np.float32([.76, .94, 1.09])
        if lit:
            img += min(1., abs(angle)*2.)*self.glow[:, :, None]*np.float32([-.036, .003, .112])
        stroke = sc.travel[i]
        button = self.top.at(b=sc.oven.axes[:, 1]*stroke)
        button.mat = button.mat.copy()
        button.mat[:, :3] *= 1.-.018*stroke
        paint(button, cam, img, depth)
        before = depth.copy()
        paint(panel, cam, img, depth)
        face_light(img, cam, sc, basis, p, depth < before-.45, lit, bg)
        # A narrow contact shadow on the enamel under each gripper.
        darken = np.zeros(RES, 'f')
        for arm in sc.arms:
            tip = arm.p[i]+arm.r[i]@[0., 3., 149.]
            uv = projected(cam, tip)
            if np.isfinite(uv).all() and -80. < uv[0] < 720. and -80. < uv[1] < 560.:
                dist = (tip-p)@basis if arm.s==1 else (tip-sc.oven.base)@sc.oven.axes
                near = np.exp(-max(0., -dist[1])/78.)
                cv2.circle(darken, tuple(np.rint(uv).astype(int)), 17, float(.45*near), -1)
        img *= (1. - soften(darken, 11.))[:, :, None]
        paint(robot, cam, img, depth)
        # Sensor integration, modest optical low-pass, and LED halation.
        hi = np.clip((img.max(axis=2)-.83)*4., 0., 1.)
        img += soften(img*hi[:, :, None], 3.3)*.26
        frame = np.clip(img*255. + .5, 0., 255.).astype('uint8')
        return soften(frame, .89 if cam.main else .69)


def writer(file):
    stream = imageio_ffmpeg.write_frames(str(file), (640, 480), fps=10, pix_fmt_in='bgr24',
                    codec='libx264', input_params=['-threads', '1', '-filter_threads', '1'],
                    output_params=['-threads', '1', '-preset', 'veryfast', '-crf', '16'],
                    quality=None, ffmpeg_log_level='error')
    stream.send(None)
    return stream


def render(scene, output):
    cams = [Renderer(scene, cam) for cam in (CAM, NOVEL)]
    videos = [writer(output / name) for name in ('camera.mp4', 'novel.mp4')]
    try:
        for i in range(len(scene.t)):
            robot = scene.robot.frame(i)
            for camera, stream in zip(cams, videos):
                stream.send(camera.frame(i, robot))
    finally:
        for stream in videos:
            stream.close()
