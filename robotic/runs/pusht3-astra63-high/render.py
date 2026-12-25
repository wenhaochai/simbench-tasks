from pathlib import Path
import cv2
import numpy as np
import imageio_ffmpeg
from constants import CAM, DIMS
from geometry import rot, shape, project
from arm import arm, joints
from optics import View, camera

LAB = cv2.imread(str(Path(__file__).with_name('lab.png')))
NOVEL = camera(np.array([-.665, .391, .88]), np.array([-.046, -.021, .047]), 369.)


def plane(M):
    y, x = np.mgrid[:240, :320]
    uv = np.stack([x, y, np.ones_like(x)], axis=2)
    p = uv @ np.linalg.inv(M[:, [0, 1, 3]]).T
    return (p[:, :, :2]/p[:, :, 2:]).astype(np.float32)


def worktop(M):
    xy = plane(M)
    x, y = xy.transpose(2, 0, 1)
    inside = (abs(x+.07) < .543)&(abs(y) < .294)
    if M is CAM:
        return LAB.copy(), xy, inside
    # Extend the light laminate beyond the original camera's footprint
    src = project(CAM, np.dstack([xy, np.zeros_like(x)]))
    sample = src.astype(np.float32)
    sample[:, :, 0] = np.clip(sample[:, :, 0], 21, 301)
    sample[:, :, 1] = np.clip(sample[:, :, 1], 74, 225)
    table = cv2.remap(LAB, sample, None, cv2.INTER_LINEAR)
    table = cv2.add(table, (10, 10, 10, 0))
    # Dark studio floor and bench edge
    edge = np.maximum(abs(x+.07)-.543, abs(y)-.294)
    M_eye = -np.linalg.solve(M[:, :3], M[:, 3])
    floor_xy = (xy-M_eye[:2])*(1+.72/M_eye[2])+M_eye[:2]
    grout = (np.min(np.abs((floor_xy+.19)%.47-.235), axis=2) < .003)
    shade = 1.-.46*np.exp(-np.maximum(edge, 0)/.095)-.24*grout
    floor = shade[:, :, None]*np.array([61, 67, 70])
    floor += np.random.default_rng(8).normal(0, 1.8, x.shape)[:, :, None]
    bg = np.where(inside[:, :, None], table, floor).astype('uint8')
    return bg, xy, inside

class Scene:
    def __init__(self, M):
        self.novel = M is NOVEL
        self.bg, self.xy, self.table = worktop(M)
        self.view = View(M, self.bg)
        self.M = M
        # The opaque table occludes the lower part of the robot pedestal.
        d = -self.view.o[2]/self.view.rays[:, :, 2]
        self.table_depth = np.where(cv2.resize(self.table.astype('uint8'), d.shape[::-1]), d+.0001, np.inf)

    def draw(self, pose, tip):
        v = self.view
        v.reset()
        v.depth[:] = self.table_depth
        v.tip = tip
        c = pose[:2]
        a = pose[2]
        R = rot(a)
        # Ambient occlusion and area-light shadows on the work surface
        shadow = np.zeros((240, 320), np.float32)
        xyz = np.column_stack((shape(DIMS) @ R+c, np.zeros(8)))
        cv2.fillPoly(shadow, [np.rint(16*project(self.M, xyz)).astype(np.int32)], 1, shift=4)
        shade = .29*cv2.GaussianBlur(shadow, (13, 13), 2.1)+.13*cv2.GaussianBlur(shadow, (31, 31), 6.)
        end, mid = joints(tip)[:2]
        for pt, width, strength in [(tip, .015, .22), (tip, .043, .092),
                                    (end[:2]+[.017, -.027], .083, .159),
                                    (mid[:2]+[.021, -.019], .115, .102)]:
            dx = self.xy[:, :, 0]-float(pt[0])
            dy = self.xy[:, :, 1]-float(pt[1])
            shade += strength*np.exp((-0.5/width**2)*(dx*dx+dy*dy))
        shade = 1.-np.minimum(.7, shade)*self.table
        v.im = cv2.multiply(v.im, cv2.resize(np.repeat(shade[:, :, None], 3, axis=2), v.im.shape[1::-1]), dtype=cv2.CV_8U)
        if self.novel:
            for side in [-1, 1]:
                v.box(np.array([-.07, side*.293, -.018]), [1.087, .005, .036], 'edge')
                v.box(np.array([-.07+side*.542, 0, -.018]), [.005, .589, .036], 'edge')
            v.box(np.array([-.607, .005, .011]), [.021, .05, .022], 'black')
            v.box(np.array([.464, -.28, .011]), [.034, .033, .022], 'black')
            # Workbench rim and mounting hardware
            v.box(np.array([-.07, .284, -.042]), [1.085, .019, .018], 'body')
            for x in [-.588, .449]:
                v.box(np.array([x, .268, -.377]), [.047, .048, .68], 'stand')
            v.box(np.array([-.07, .296, -.013]), [1.088, .002, .004], 'bolt_edge')
        length, span, bar, stem, h = DIMS
        for y, w, d in [(bar/2, span, bar), ((length+bar)*.5, stem, length-bar)]:
            ctr = np.r_[np.array([0., y-.055]) @ R+c, h*.5]
            v.box(ctr, [w, d, h], 'red', a)
        arm(v, tip)
        return cv2.add(v.result(.45 if self.novel else .49), (2, 1, 2, 0))


def videos(out, poses, tips):
    for name, m in [('camera', CAM), ('novel', NOVEL)]:
        scene = Scene(m)
        writer = imageio_ffmpeg.write_frames(str(out/(name+'.mp4')), (320, 240), fps=10,
            pix_fmt_in='bgr24', codec='libx264', output_params=['-threads', '1', '-crf', '15'])
        writer.send(None)
        try:
            for p, tip in zip(poses, tips):
                writer.send(scene.draw(p, tip))
        finally:
            writer.close()
