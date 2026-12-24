"""Two views of the same simulated state. No video input or external assets."""
from pathlib import Path

import cv2
import numpy as np

from geometry import P
from raster import Buffer, Camera, look_at
from scene import (block, kinematics, robot, RED, ROD, GRAY, BLUE, LINK, SILVER,
                   BLACK, WIRE, DARK, POST, HEX, RIM, BASE)

# Random-access materials in OpenCV BGR order, in the camera's color space.
TABLE, EDGE, LEG, WALL, FLOOR, SKIRT, BRACKET, SOCKET, HOLE, CORD = range(14, 24)
PALETTE = np.array([
    [58, 57, 53], [27, 32, 155], [45, 42, 41], [79, 77, 77], [164, 148, 121],
    [188, 187, 193], [115, 112, 115], [21, 19, 18], [19, 17, 18], [35, 32, 31],
    [14, 19, 19], [58, 53, 51], [169, 154, 131], [72, 72, 70],
    [187, 184, 186], [57, 53, 51], [32, 32, 29], [86, 91, 92], [64, 64, 61],
    [26, 29, 29], [22, 21, 20], [51, 52, 49], [9, 9, 8], [36, 35, 35],
], np.float32)


def room(buf):
    # Bench, frame, back wall and lab hardware. Table is slightly skewed in
    # the robot coordinate system. Markings are applied in the table plane.
    a = -.0185
    c, s = np.cos(a), np.sin(a)
    axes = np.array([[c, s, 0.], [-s, c, 0.], [0., 0., 1.]])
    buf.box([13., 30., -11.55], [1094., 586., 20.9], EDGE, axes)
    buf.box([13., 30., -.55], [1094., 586., 1.1], TABLE, axes)
    for x in (-475., 500.):
        for y in (-202., 256.):
            buf.box([x, y, -434], [48., 48., 826.], LEG, axes)
        buf.box([x, 30., -48.], [38., 515., 53.], LEG, axes)
    buf.box([13., 261., -43], [1010, 42, 42], LEG, axes)
    buf.box([-515., 6., 15.], [52., 44., 30.], BRACKET, axes)
    for x, y in [(-540., -252.), (557., -272.)]:
        buf.box([x, y, 14.], [48., 60., 28.], HOLE, axes)
    buf.box([0., -1380., 80.], [5400., 40., 1970.], WALL)
    buf.box([1700., 0., 80.], [30., 3000., 1970.], WALL)
    buf.box([-1710., 0., 80.], [30., 3000., 1970.], WALL)
    buf.box([0., 1510., 80.], [3410., 30., 1970.], WALL)
    buf.box([0., -1350., -803.], [5400., 30., 100.], SKIRT)
    buf.box([1681., 0., -803.], [14., 3000., 100.], SKIRT)
    buf.box([-1687., 0., -803.], [16., 3000., 100.], SKIRT)
    buf.box([0., 0., -876.], [5400., 5600., 40.], FLOOR)
    # Side wall switch plate and conduit, outside the main camera.
    buf.box([1680., 336., -438.], [12., 134., 80.], SOCKET)
    for y in (304., 368.):
        buf.tube(np.array([1672., y, -438.]), np.array([1665., y, -438.]), 21., HOLE)
    buf.box([1672., 978., -320.], [20., 25., 880.], SOCKET)
    for x in (322., 800.):
        buf.box([x, -1356., -441.], [132., 9., 80.], SOCKET)
        for dx in (-32., 32.):
            buf.tube(np.array([x+dx, -1350., -441.]), np.array([x+dx, -1344., -441.]), 20., HOLE)
    cable = [np.array(p, float) for p in [(288, -1350, -441), (284, -1302, -441),
             (273, -1234, -464), (241, -1160, -630), (80, -880, -690), (68, -525, -460)]]
    buf.wire(cable, 5., HOLE)
    cable = [np.array(p, float) for p in [(326, -1349, -432), (320, -1260, -423),
             (300, -1210, -530), (295, -1160, -776), (201, -920, -630)]]
    buf.wire(cable, 7., CORD)
    for x in (-562., -474., -335.):
        buf.tube(np.array([x, -446., -855.]), np.array([x, -446., 700.]), 8., HOLE)
    buf.wire([np.array(p, float) for p in [(-280, -455, 380), (-229, -455, 107),
              (-202, -473, 52), (-191, -480, -30), (-183, -480, -72),
              (-166, -480, -116), (-62, -490, -212), (80, -520, -260)]], 3., HOLE)
    buf.box([163., -440., -153.], [22., 21., 44.], SOCKET)
    buf.tube(np.array([80., -520., -856.]), np.array([80., -520., -420.]), 41., POST)
    buf.tube(np.array([80., -520., -856.]), np.array([80., -520., -817.]), 145., LEG)


def background(cam, first, main):
    buf = Buffer(cam)
    room(buf)
    material = buf.mat
    desk = material == TABLE
    light = PALETTE[material].copy()
    rays = cam.rays
    x, y, z = (rays*buf.depth).astype(np.float32) + cam.eye.astype(np.float32)[:, None, None]
    # Large, slightly cool overhead source and darkened edges of the room.
    yscreen, xscreen = np.mgrid[:cam.h, :cam.w].astype(np.float32)/cam.scale
    vignette = (.98-.14*(xscreen/165.-1.)**2-.14*(yscreen/125.-1.)**2)
    light *= vignette[..., None]
    wall = material == WALL
    light[wall] = np.array([89., 94., 95.]) * (1.+np.clip((z[wall]+440.)*.00033, -.28, .15))[:, None]
    # Soft illumination gradients and table shadow on the floor.
    floor = material == FLOOR
    light[floor] *= (.97 - .64*falloff(x[floor]-25., y[floor]-40., 630., 440.))[:, None]
    side_wall = wall & (x > 1600.)
    light[side_wall] *= (1.-.18*falloff(y[side_wall]+850., z[side_wall]+640., 675., 670.))[:, None]
    light[side_wall] *= np.array([.9, .94, .95])
    if main:
        fade = .06+.93/(1.+np.exp(-(xscreen-62.)*.056))
        light[~desk] *= fade[~desk, None]
        light[wall] *= np.array([.91, .98, .97])
    plane = np.array([x[desk], y[desk]]).T
    a, b = plane.T
    l = 186.7 - .000041*(a+35.)**2 - .000035*(b-104.)**2
    l -= 6.*np.exp(-((a-250.)/225)**2-((b+200.)/140)**2)
    l += 4.*np.exp(-((a+255.)/180)**2-((b+120.)/160)**2)
    # Estimate the exposure from unobstructed whites in this first image.
    whites = first[130:220, 40:278].reshape(-1, 3)
    exposure = np.clip(np.percentile(whites.mean(1), 80)-187., -6., 7.)
    l += exposure
    l += np.random.default_rng(371).normal(0., .86, len(l))
    rgb = np.column_stack((l+1., l-1.4, l+.4))
    rgb[:, 0] += .006*(b-80.)
    rgb[:, 2] -= .009*np.maximum(0., np.abs(a)-290.)
    light[desk] = rgb
    # Faint drawn T and circular home mark. These have no role in dynamics.
    target = np.array([[-133., 6.], [5., -80.], [26., -42.], [-24., -12.],
                       [34., 90.], [-5., 112.], [-64., 12.], [-111., 40.]])
    t = np.linspace(0., 2.*np.pi, 45)
    home = np.column_stack((291.+16*np.cos(t), -191.+16*np.sin(t)))
    marks = np.zeros_like(buf.mat)
    for path, intensity in [(target, 169), (home, 100)]:
        coords = cam.screen(np.column_stack((path, np.zeros(len(path)))))
        cv2.polylines(marks, [np.rint(coords*16).astype(np.int32)], True,
                      intensity, 1, cv2.LINE_AA, shift=4)
    light -= (marks.astype(np.float32)/255.)[..., None]*np.array([21., 54., 71.], np.float32)
    return light, buf.depth, desk


def photo_texture(view, first, mask, initial_tip):
    """Recover static detail where the first photo sees an unobstructed set.

    Project the robot at the start and dilate to discard occluders. Use only
    background texture, not pixels on the block, the arm or their shadows.
    Keep the procedural set in disoccluded areas and the other camera.
    """
    cam = view.cam
    buf = Buffer(cam)
    robot(buf, kinematics(initial_tip))
    fg = np.uint8((buf.mat != 0) & (buf.mat != POST))
    occluded = cv2.resize(fg, (320, 240), interpolation=cv2.INTER_AREA)
    occluded |= cv2.dilate(mask.astype('uint8'), np.ones((19, 19), np.uint8))
    # The wrist's cable flexes and isn't always exactly in its model position.
    occluded = cv2.dilate(occluded, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)))
    a = cv2.GaussianBlur((1.-occluded).astype(np.float32), (9, 9), 2.)
    yy, xx = np.mgrid[:240, :320]
    clear = np.hypot(view.x-initial_tip[0]-25., view.y-initial_tip[1]+92.) > 303.
    # Use only the far margins of the room, where a small disagreement in
    # the arm pose cannot introduce a second copy of the moving hardware.
    room_pixels = ((yy < 71.) & ((xx < 122) | (xx > 237))) | (yy > 228.7-.005*xx)
    room_pixels |= ((xx < 8) | (xx > 311)) & (yy < 140) & clear
    neutral = (first.min(axis=2) >= 166) & (first.max(axis=2) < 205)
    surface = clear & neutral & (view.shading > .99)
    # Avoid blue-green arm fragments and any red edges of the T even if a
    # different initial tip position was supplied for a counterfactual run.
    saturated = np.ptp(first, axis=2) > 24
    a *= ~cv2.dilate(saturated.astype('uint8'), np.ones((7, 7), np.uint8)).astype(bool)
    a *= np.where(room_pixels, 1., .70*surface)
    # Feather boundaries of table texture to avoid a shadow-shaped seam.
    a = cv2.GaussianBlur(a, (5, 5), 1.1)
    alpha = cv2.resize(a, (cam.w, cam.h))[..., None]
    texture = cv2.resize(first, (cam.w, cam.h), interpolation=cv2.INTER_CUBIC)
    view.back += alpha*(texture-view.back)


def falloff(x, y, ax, ay):
    return np.exp(-.5*((x/ax)**2 + (y/ay)**2))


def tool_shadow(dx, dy, tip):
    # Fitted soft footprints of wrist/forearm, flange and rod under the area light.
    tx, ty = map(float, tip)
    xp = 33.+.025*tx
    yp = -129.+.10*ty
    return ((.331+.00024*ty)*falloff(dx-xp, dy-yp, 81., 77.)
            + .143*falloff(dx-.047*tx, dy+31.-.10*ty, 42., 56.)
            + .105*falloff(dx, dy+5., 21., 22.)
            + .096*falloff(dx, dy+3., 13., 13.))


def shadows(x, y, q, tip):
    # Two rectangle distances give a short soft contact shadow and a second,
    # wider penumbra. World-space evaluation keeps shadows consistent in 3D.
    c, s = float(np.cos(q[2])), float(np.sin(q[2]))
    dx, dy = x-float(q[0]), y-float(q[1])
    u, v = c*dx+s*dy, c*dy-s*dx

    def rect_distance2(u, v, a, b):
        return np.maximum(abs(u)-a, 0.)**2 + np.maximum(abs(v)-b, 0.)**2

    d2 = np.minimum(rect_distance2(u, v+34., 80., 20.), rect_distance2(u, v-46., 20., 60.))
    ao = .226*np.exp(-d2/46.)+.058*np.exp(-d2/440.)+.017*np.exp(-d2/1800.)
    wrist = tool_shadow(x-float(tip[0]), y-float(tip[1]), tip)
    # Soft reddish bounce from the lacquer just outside the contact edge.
    return np.dstack([1.-.95*wrist-ao, 1.-1.04*wrist-ao, 1.-wrist-.73*ao]).clip(.22, 1.)


def shade(buf, tip, q, joints):
    # Only shade visible object pixels. Diffuse area source, three broad
    # reflected strip lights and some local ambient occlusion at the joints.
    cam = buf.cam
    hit = buf.mat > 0
    m = buf.mat[hit]
    normal = buf.normal[:, hit]
    nx, ny, nz = normal
    view = -cam.rays[:, hit]
    x, y, z = cam.eye.astype(np.float32)[:, None] - view*buf.depth[hit]
    view /= np.sqrt(np.sum(view*view, axis=0))
    facing = np.sum(normal*view, axis=0).clip(0., 1.)
    rx, ry, rz = 2.*facing*normal - view
    front = np.maximum(0., -.32*nx+.35*ny+.88*nz)
    diffuse = .51+.28*nz+.23*front+.07*nx
    spec = np.maximum(0., .28*rx+.25*ry+.925*rz)**8
    spec2 = np.maximum(0., -.76*rx+.3*ry+.57*rz)**8
    edge = (1.-facing)**3
    mat = PALETTE[m]
    value = mat*(diffuse+.12*edge)[:, None] + (spec*17.+spec2*9.)[:, None]
    # Wrist. Cool highlights on matte metal; contact darkening near neighboring links.
    gray = m == GRAY
    shade_g = .53+.52*nz[gray]+.12*front[gray]+.065*nx[gray]
    shade_g += .13*edge[gray]
    shade_g -= .18*np.clip((298.-z[gray])/34., 0., 1.)
    shade_g = np.maximum(shade_g, .23)
    value[gray] = mat[gray]*shade_g[:, None] + (spec[gray]*18.+spec2[gray]*15.)[:, None]
    value[gray] *= [.95, 1.01, 1.01]
    value[gray] *= np.clip(1.34+.0012*y[gray], .74, 1.)[:, None]
    cap = (m == BLUE) | (m == RIM)
    cd = .42+.51*np.maximum(0., nz[cap])**2.4+.13*front[cap]+.03*nx[cap]+.09*edge[cap]
    cd = np.maximum(.29, cd)
    cd *= np.clip(1.08+.0008*y[cap], .68, 1.)
    value[cap] = mat[cap]*cd[:, None]+(spec[cap]*7.+spec2[cap]*5.)[:, None]
    value[m == RIM] += 30.
    # Brushed metal: elongated reflection aligned with the tube.
    metal = (m == LINK) | (m == SILVER) | (m == BASE) | (m == BLACK)
    glint = (np.maximum(.0, .30*rx+.89*ry+.30*rz)**18
             + .65*np.maximum(.0, -.77*rx+.58*ry+.245*rz)**38)
    value[metal] = (mat[metal]*(.72+.29*nz[metal]+.16*front[metal]+.15*edge[metal])[:, None]
                    + (16.*spec[metal]+17.*spec2[metal]+42.*glint[metal])[:, None])
    # Each independent brushed link has its own anisotropic reflection axis.
    link = m == LINK
    # The upper arm is offset from the plane of the forearm along right.
    is_upper = ((x-joints[7][0])*joints[2][0] + (y-joints[7][1])*joints[2][1]) < -76.
    for part, direction in ((link & is_upper, joints[6]-joints[7]),
                            (link & ~is_upper, joints[6]-joints[5])):
        if not part.any():
            continue
        axis = direction.astype(np.float32)
        axis /= np.linalg.norm(axis)
        side = np.cross(axis, view[:, part].T).T
        side /= np.sqrt(np.sum(side*side, axis=0)).clip(1.e-5)
        cross = np.sum(side*normal[:, part], axis=0)
        sheen = (147.*np.exp(-((cross-.223)/.301)**2)+17.*np.exp(-((cross+.86)/.11)**2)
                 + 41.*np.exp(-((cross-.27)/.59)**2) - 14.*np.abs(cross))
        value[part] = mat[part]*(.41+.104*nz[part])[:, None]+sheen[:, None]
        value[part] *= np.clip(1.30+.00125*y[part], .62, 1.)[:, None]
    # Occlusion from the other links on the lower wrist, deep black band.
    distal = ((m == SILVER) | (m == GRAY) | (m == BLACK) | (m == DARK)) & (z < 295.)
    value[distal] *= np.clip(1.04 - y[distal]*.0016, .55, 1.)[:, None]
    value[m == BLACK] *= .83
    value[m == SILVER] *= [.90, .95, 1.0]
    wire = m == WIRE
    value[wire] = mat[wire]*(.80+.67*nz[wire]+.25*edge[wire])[:, None]
    dark = (m == DARK) | (m == HEX) | (m == POST)
    value[dark] = mat[dark]*(.65+.27*nz[dark]+.07*front[dark]+.15*edge[dark])[:, None]
    # Tool, then block. Table bounce makes the lower end slightly brighter.
    rod = m == ROD
    value[rod] = mat[rod]*(.73+.06*front[rod]+.10*nx[rod]+.08*edge[rod]
                          +.17*np.exp(-z[rod]/55.)-.21*(z[rod]/174.)**2)[:, None]
    red = m == RED
    bx, by, bz = x[red], y[red], z[red]
    shadow = tool_shadow(bx-tip[0], by-tip[1], tip)
    shade_t = .686+.306*nz[red]+.044*nx[red]+.05*ny[red]
    shade_t *= 1.-.87*shadow
    shade_t *= 1.-.08*np.exp(-bz/6.)
    # Mild variation in the overhead illumination from left to right.
    value[red] = mat[red]*shade_t[:, None]
    value[red] += np.clip(2.-.030*bx+.021*by,-10.,8.)[:, None]*[.83, .91, .70]
    value[red] += (4.*spec[red]+2.*edge[red])[:, None]
    # Edge roll-off and soft red bounce from the flange and the T.
    value[red, :2] -= (5.5*falloff(bx-float(tip[0]), by-float(tip[1]), 62., 62.))[:, None]
    value[rod, 2] += 6.*falloff(x[rod]-float(q[0]), y[rod]-float(q[1]), 68., 68.)*np.exp(-z[rod]/70.)
    # Narrow edge highlights on the painted, slightly rounded top of the T.
    c, s = np.cos(q[2]), np.sin(q[2])
    local_x = np.abs(c*(bx-q[0])+s*(by-q[1]))
    local_y = -s*(bx-q[0])+c*(by-q[1])
    dbar = np.maximum(local_x-80., np.abs(local_y+34.)-20.)
    dstem = np.maximum(local_x-20., np.abs(local_y-46.)-60.)
    edge_dist = np.minimum(dbar, dstem)
    edge_dist = np.where((local_x<19.) & (np.abs(local_y+14.)<3.), -5., edge_dist)
    highlight = np.exp(-np.square(edge_dist/1.4))*np.maximum(nz[red], 0.)
    value[red] += highlight[:, None]*np.array([8., 9., 12.])
    # Small illumination variation along each face to show depth.
    value[red] *= (1.-.05*np.clip(1.-bz/21., 0., 1.))[:, None]
    return hit, value


def ambient(buf):
    # Range-limited depth comparisons around each surface, on a fixed disk.
    # Work at pixel resolution; ignore nearby depths along smooth gradients.
    depth = buf.depth[::buf.cam.scale, ::buf.cam.scale]
    h, w = depth.shape
    pad = np.pad(depth, 8, mode='edge')
    value = np.zeros_like(depth)
    for dx, dy in ((3, 1), (1, 3), (-1, 3), (-3, 1), (7, 0), (0, 7), (5, 5), (-5, 5)):
        d1 = depth - pad[8+dy:8+dy+h, 8+dx:8+dx+w]
        d2 = depth - pad[8-dy:8-dy+h, 8-dx:8-dx+w]
        # Opposed samples cancel out linear depth gradients on a plane.
        curvature = np.clip((d1+d2)*.08-.08, 0., 1.)
        for d in (d1, d2):
            value += curvature*np.clip(d*.055-.20, 0., 1.)*np.maximum(0., 1.-d*.010)
    value *= .020
    value = cv2.GaussianBlur(value, (5, 5), .93)
    return cv2.resize(value, (buf.cam.w, buf.cam.h))


class View:
    def __init__(self, camera, first, main):
        self.cam, self.main = camera, main
        self.back, self.z, self.desk = background(camera, first, main)
        s = camera.scale
        # Cache the metric coordinates of each table pixel, at video resolution.
        rays = cv2.resize(camera.rays.transpose(1, 2, 0), (camera.w//s, camera.h//s),
                          interpolation=cv2.INTER_AREA)
        self.x, self.y = (camera.eye.astype(np.float32) - rays*float(camera.eye[2]) /
                          np.minimum(rays[..., 2:], -.001))[..., :2].transpose(2, 0, 1)
        self.shading = cv2.resize(self.desk.astype(np.float32), self.x.shape[::-1], interpolation=cv2.INTER_AREA)

    def draw(self, q, joints):
        buf = Buffer(self.cam)
        buf.depth[:] = self.z
        block(buf, q)
        robot(buf, joints)
        tip = joints[0][:2]
        hit, colors = shade(buf, tip, q, joints)
        shadow = shadows(self.x, self.y, q, tip)
        shadow = 1.+self.shading[:, :, None]*(shadow-1.)
        frame = self.back * cv2.resize(shadow, (self.cam.w, self.cam.h))
        frame[hit] = colors
        # Diffuse interreflection at joints and on the inward-facing side of
        # the tool. This is screen space ambient occlusion, with the same
        # occluders and falloff for either viewpoint.
        ao = ambient(buf)
        frame *= (1. - ao[..., None])
        # Approximate finite pixel aperture and camera focus.
        if self.main:
            frame = cv2.GaussianBlur(frame, (5, 5), .43*self.cam.scale)
        else:
            frame = cv2.GaussianBlur(frame, (3, 3), .26*self.cam.scale)
        frame = cv2.resize(frame, self.x.shape[::-1], interpolation=cv2.INTER_AREA)
        return np.uint8(np.clip(frame+.5, 0, 255))


def make_views(first):
    main = Camera(P, samples=2)
    side = Camera(look_at([-1140., 590., 735.], [-16., 15., 64.], 462., 320, 240), samples=2)
    return View(main, first, True), View(side, first, False)


def writer(path):
    import imageio_ffmpeg
    stream = imageio_ffmpeg.write_frames(str(path), (320, 240), fps=10, codec='libx264',
                                          pix_fmt_in='bgr24', pix_fmt_out='yuv420p',
                                          output_params=['-crf', '15', '-threads', '1', '-preset', 'fast'],
                                          quality=None, ffmpeg_log_level='error')
    stream.send(None)
    return stream


def render(first, mask, states, tip, output):
    views = make_views(first)
    photo_texture(views[0], first, mask, tip[0])
    streams = [writer(Path(output) / name) for name in ['camera.mp4', 'novel.mp4']]
    try:
        for q, p in zip(states, tip):
            joints = kinematics(p)
            for view, stream in zip(views, streams):
                stream.send(view.draw(q, joints))
    finally:
        for stream in streams:
            stream.close()
