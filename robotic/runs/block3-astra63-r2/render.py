"""Render the same rigid-body trajectory with two fixed pinhole cameras."""
import numpy as np
import cv2
import imageio_ffmpeg
from scene import CAM, Camera, view_axes
from arm import geometry, SOLE, WHITE, ALLOY, DARK, NICKEL, BOLT, EDGE, RUBBER, SHELL, SEAM, STEEL
from raycast import RayBuffer, unit
from setpiece import Set, gauss


def second_camera():
    basis = view_axes(-.680, .455)
    focus = np.array([3.76,-1.40,1.21])
    return Camera(focus-10.*basis[2],basis,np.full(2,785.),np.full(2,223.5),0,448)


# Approximate already-exposed sRGB colors of the various finishes.
PALETTE = np.array([[0,0,0], [247,58,39], [255,147,77], [170,35,20],
                    [251,252,246], [178,185,187], [28,31,34], [211,214,211],
                    [127,130,128], [189,193,195], [21,25,29], [237,240,238],
                    [19,22,24], [173,177,173], [253,251,240], [134,141,148]],float)


def shade(buf, f, studio, top_rgb):
    use = np.nonzero(buf.mat)[0]
    materials = buf.mat[use]
    rgb = PALETTE[materials]
    xyz = buf.cam.eye + buf.ray[use]*buf.depth[use,None]
    n = buf.normal[use]
    view = -unit(buf.ray[use])
    ndv = np.sum(n*view,axis=-1).clip(0.,1.)
    north = unit(np.array([-.38,-.56,1.0]))
    diff = np.clip(n@north,0.,1.)
    sky = (n[:,2]+1)*.5
    shine = np.maximum(0.,np.sum(n*unit(view+north),axis=1))**40
    rgb *= (.64 + .40*diff + .19*sky)[:,None]
    # The white arm clips rather severely in the recording. Give the second
    # camera a little more latitude to show the curved links and bevels.
    plastic = (materials==WHITE)|(materials==SHELL)
    if studio:
        lum = .66+.22*diff+.18*sky+.06*ndv+.13*shine
        rgb[plastic] = PALETTE[materials[plastic]] * lum[plastic,None]
        rgb[plastic] += np.array([-4.,0.,5.])*(1.-diff[plastic,None])
    else:
        lum = (.967+.102*diff+.05*sky+.02*ndv).clip(.8,1.)
        rgb[plastic] = PALETTE[materials[plastic]]*lum[plastic,None]
        rgb[plastic] *= (.83+.17*np.minimum(1.,ndv[plastic]*3.5))[:,None]
    # Anodized surfaces and screws
    black = (materials==DARK)|(materials==RUBBER)|(materials==SEAM)
    rgb[black] += (24.*shine+9.*(1.-ndv)**3)[black,None]
    u = (materials==EDGE)
    rgb[u] = np.array([190.,195.,201.])*(.49+.44*ndv[u,None] + .27*diff[u,None])
    u = (materials==BOLT)|(materials==NICKEL)|(materials==STEEL)
    rgb[u] += 51.*shine[u,None]
    # Stripes of environment illumination reflected in brushed aluminium.
    u = materials==ALLOY
    rx = (2.*ndv[u,None]*n[u]-view[u])
    a = np.arctan2(rx[:,0], -rx[:,1])
    h = xyz[u,2]
    band = 166. + 45*gauss((a-.24)/.53) + 29*gauss((a-1.22)/.32)
    band += 12*np.sin(5*a+.16*h)+27*gauss((a+1.92)/.53)-20*gauss((a-2.20)/.43)
    band += np.clip((h-2.2)*34.,0.,43.) + 2*np.sin(h*146)
    band += 30*gauss((a-.20)/.11)*gauss((h-2.2)/.16)
    band = band*(.78+.22*np.clip(ndv[u]*2.,0.,1.))
    rgb[u] = band[:,None]+gauss((a-.18)/.88)[:,None]*np.array([-5,13,23])+np.array([2.,3.,1.])
    # Red faceted block. Overhead light on the top is interrupted by the
    # gripper; the front and edges also receive a frontal fill light.
    block = materials<=SOLE
    if block.any():
        u = block
        local = (xyz[u]-f.wrist) @ f.basis
        ao = gauss(local[:,0]/.46)*gauss((local[:,1]-.005)/.268)
        ao *= np.clip((1.0+local[:,2])*1.6,0.,1.)
        penumbra = (.09+local[:,1]+.042*(f.wrist[0]-4.1))*5.25
        cast = np.clip(penumbra,0.,1.) * np.clip((.59-abs(local[:,0]))*4.,0.,1.)
        cast *= np.clip((.68-local[:,1])*5.,0.,1.)*np.clip((1.02+local[:,2])*1.35,0.,1.)
        fill = np.maximum(0.,n[u]@unit(np.array([-.12,-1.,.11])))
        top = np.clip(n[u,2],0.,1.)
        red = np.array([168.,31.,21.]) + np.array([99.,39.,25.])*fill[:,None]
        red += np.array([8.,3.,3.])*diff[u,None]
        red *= (1.-.058*ao[:,None])
        warm = np.tile(top_rgb,(len(red),1))
        warm[:,0] *= 1.-.52*cast
        warm[:,1:] *= 1.-.84*cast[:,None]
        red = red*(1.-top[:,None]) + warm*top[:,None]
        red += np.array([22.,10.,6.])*shine[u,None]
        red *= (1-.11*gauss(xyz[u,2]/.022))[:,None]
        rgb[u] = red
    return use,rgb.clip(0,255)


class Renderer:
    def __init__(self, cam, image, mask, studio=False):
        self.cam = cam
        self.studio = studio
        self.bg = Set(cam,image,studio)
        self.buf = RayBuffer(cam, 2 if studio else 3)
        # Fit top color to this illumination, including pixels in the holes of
        # the mask. Clip to the range of a directly lit orange top face.
        hull = cv2.convexHull(cv2.findNonZero(mask.astype('uint8')))
        region = cv2.fillConvexPoly(np.zeros_like(mask, np.uint8),hull,1)>0
        rgb = image[region][:,::-1]
        orange = (rgb[:,0]>215)&(rgb[:,1]>95)&(rgb[:,1]<189)
        green = float(np.median(rgb[orange,1])) if orange.sum()>8 else 141.
        self.top_rgb = np.array([255.,green+3.,green*.45+3])

    def frame(self, f):
        buf = self.buf
        geometry(buf, f)
        ids,rgb = shade(buf, f, self.studio, self.top_rgb)
        background = self.bg.render(f)
        n,ss = self.cam.size,buf.ss
        y,x = np.divmod(ids,buf.n)
        y,x = y//ss,x//ss
        delta = (rgb-background[y,x])/(ss*ss)
        np.add.at(background,(y,x),delta.astype('float32'))
        sigma = .47 if self.studio else .66
        # Slightly soft lens and mild halation. Saturated colors spread a
        # little more than the luminance in the recorded low-resolution image.
        image = cv2.GaussianBlur(background,(5,5),sigma)
        halo = cv2.GaussianBlur(np.maximum(image-180,0),(0,0),2.1)
        image += .038*halo
        if not self.studio:
            y = image @ np.array([.299,.587,.114],dtype=np.float32)
            chroma = image-y[...,None]
            expanded = cv2.GaussianBlur(chroma,(5,5),.94)
            image += .38*(expanded-chroma)
        return np.clip(image+.5,0,255).astype('uint8')


def movies(frames, image, mask, dest):
    for cam,name,studio in [(CAM,'camera.mp4',False),(second_camera(),'novel.mp4',True)]:
        engine = Renderer(cam,image,mask,studio)
        writer = imageio_ffmpeg.write_frames(str(dest/name), (cam.size,cam.size),
            fps=5, codec='libx264', pix_fmt_in='rgb24', pix_fmt_out='yuv420p',
            quality=None, output_params=['-threads','1','-crf','14','-preset','fast','-movflags','+faststart'])
        writer.send(None)
        try:
            for f in frames:
                writer.send(engine.frame(f))
        finally:
            writer.close()
