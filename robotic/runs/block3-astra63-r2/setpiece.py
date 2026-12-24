"""Tabletop, tape, cloth backdrop, soft shadows and rough planar reflections."""
import numpy as np
import cv2
from scene import CAM, BLOCK
from raycast import grid


# Surveyed on the flat surface in the calibration camera. The light blue
# center is a patch bordered on three sides with darker marking tape.
MARKS = [
    (([37,116],[55,108.8],[60.2,111.7],[58,113],[41.4,120.2]), (33,168,233)),
    (([5.8,183.4],[12,179.6],[16.3,178.7],[35.5,191.3],[33.5,194.2],[21.6,195.5]), (68,198,253)),
    (([176.8,197.8],[196.7,187.4],[200.5,188.3],[204.4,191.0],[200.2,192.3],
      [204,192.9],[205.4,195.2],[187.9,204.1],[182.3,202.8]), (54,192,254)),
    (([135,138],[170,137.8],[175.8,158.9],[139.4,160.5]), (168,255,255)),
    (([134.1,138.0],[170.4,137.1],[171.7,142.3],[135,143.6]), (38,178,248)),
    (([134.45,138.55],[144.5,138.45],[147.3,159.45],[136.6,161.2]), (25,186,250)),
    (([138,158],[164,157.7],[164.4,156.0],[180.6,157.3],[178.7,164.0],
      [144.5,164.65],[140.1,162.1],[140.5,160.9],[137.8,160.9]), (41,183,251)),
]


def gauss(x):
    return np.exp(-.5*x*x)


def cloth(image, u, v, x, z):
    # Use unobstructed cloth from the right of the *input* as the material.
    # Mirror at the left and top where it would contain the robot, or outside
    # the frustum, without copying any foreground into the new view.
    h = image[:104,74:223,::-1].astype('float32')
    h = cv2.GaussianBlur(h,(3,3),.55)
    uv = np.stack([u-74, np.minimum(v,102.)],-1).astype('float32')
    col = cv2.remap(h, uv, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    # Ambient occlusion toward the left return; soften the folds in the distance.
    gain = (1-.30*gauss((x-1.50)/.95))*(1-.12*gauss(z/.33))
    gain *= .998+.022*np.cos(x*8.9+z*.24)+.018*np.sin(x*19.4-z*.7)
    gain *= .70+.30*np.clip((x-1.04)*5., 0, 1)
    return col * gain[...,None]


def backdrop(cam, image, studio):
    n = cam.size
    uv = grid(n,1)
    ray = cam.rays(uv)
    eye = cam.eye
    # black table meets drape
    t = -eye[2]/np.minimum(ray[:,:,2],-1.e-6)
    xyz = eye + t[...,None]*ray
    x,y = xyz[:,:,0],xyz[:,:,1]
    tw = (.84-eye[1])/ray[:,:,1]
    wall = eye + tw[...,None]*ray
    wuv = CAM.project(wall)
    drape = cloth(image,wuv[:,:,0],wuv[:,:,1],wall[:,:,0],wall[:,:,2])
    blend = np.clip(.5-wall[:,:,2]/.055,0,1).astype('float32')
    # A very dark, mildly mottled laminate with a little grazing light at left.
    k = 39.-7.*gauss((y-.66)/1.28) + 16.*gauss((x-1.76)/.81)*gauss((y+4.1)/1.53)
    k += 1.62*np.cos(2.15*x+.46*y) + .90*np.cos(5.7*x-1.1*y)*np.cos(5.*y)
    k += .42*np.cos(x*.5 + y*30.21) + .32*np.cos(x*.12-y*50.3)
    k *= 1-.46*np.clip((1.29-x)*3,0,1)
    rgb = k[...,None]+np.array([-.6,0,-8.8])
    if studio:
        rgb += np.array([2.5,3.5,5.])
        drape *= .92
    # Rasterize taped outlines at 4x and low pass for the sensor footprint.
    tape = np.zeros((n*4,n*4,4), np.uint8)
    for corners, color in MARKS:
        points = CAM.at_height(corners,.002)
        pos = np.rint(4*(cam.project(points)+.5)-.5).astype('int32')
        cv2.fillPoly(tape,[pos],(*color,255))
    tape = cv2.resize(tape,(n,n),interpolation=cv2.INTER_AREA).astype('float32')
    opacity = tape[:,:,3:]/255
    rgb = rgb*(1-opacity)+tape[:,:,:3]
    rng = np.random.default_rng(204)
    grain = cv2.GaussianBlur(rng.normal(size=(n,n)).astype('float32'),(3,3),.7)
    rgb += grain[...,None]*1.65
    base = rgb*blend[...,None] + drape*(1.-blend[...,None])
    return base.astype('float32'), blend, xyz[...,:2].astype('float32'), opacity[:,:,0]


class Set:
    def __init__(self, cam, image, studio):
        self.cam = cam
        self.studio = studio
        self.base,self.floor,self.xy,self.tape = backdrop(cam,image,studio)
        self.n = cam.size

    def render(self, f):
        # Shadow penumbra increases with elevation, casting back from the key.
        base, floor = self.base,self.floor
        x, y = self.xy[:,:,0], self.xy[:,:,1]
        gx,gy,gz = f.wrist
        bx,by,bz = f.block
        z = gz+1.
        sx,sy = gx+.18*z,gy+.425*z
        shadow = .39*gauss((x-sx)/(.44+.08*z))*gauss((y-sy)/(.22+.104*z))
        occlusion = .25*gauss((x-gx)/.44)*gauss((y-gy-.12)/.27)*np.exp(-gz*.99)
        occlusion += .14*gauss((x-gx+.56)/.85)*gauss((y-gy-.88)/.61)
        for p in f.pads:
            px,py,pz = f.wrist + f.basis@p
            h = pz+.16
            occlusion += .35*gauss((x-px-.15*h)/(.082+.12*h))*gauss((y-py-.31*h)/(.144+.10*h))*np.exp(-pz*1.16)
        height = max(0., np.min((BLOCK@f.rotation.T + f.block)[:,2]))
        occlusion += .51*gauss((x-bx)/.185)*gauss((y-by)/.178)*np.exp(-8.*height)
        occlusion += .22*gauss((x-bx-.13*bz)/(.13+.13*bz))*gauss((y-by-.46*bz)/(.149+.135*bz))
        dark = np.clip(shadow+occlusion, 0., .68)*floor
        rgb = base*(1.-dark[...,None])
        # Strong light reflected by the blue tape clips even in penumbra.
        rgb += self.tape[...,None]*dark[...,None]*np.array([9.,36.,72.])
        # Project virtual images through the table and blur, modelling the
        # finite lobe of the laminate, not a sharp second copy of the object.
        mirror = np.array([1,1,-1])
        refl = np.zeros((self.n,self.n),np.float32)
        def reflect(points,blur):
            refl.fill(0.)
            pts = np.rint(self.cam.project(points*mirror)*16.).astype('int32')
            cv2.fillConvexPoly(refl,cv2.convexHull(pts),1.,shift=4)
            return cv2.GaussianBlur(refl,(0,0),blur, borderType=cv2.BORDER_CONSTANT)
        palm = np.array([[a,b,h] for a in (-.49,.49) for b in (-.20,.20) for h in (.70,1.80)])
        blur = (10.+4.*max(0.,gz))*self.n/224.
        white = reflect(palm@f.basis.T+f.wrist,blur)
        white *= 63*np.exp(-gz*.37)
        white += .33*reflect(palm@f.basis.T+f.wrist+[0.,0.,.62],blur*1.4)*63
        gloss = (1.-.9*self.tape)*floor*(1.-dark*.75)
        rgb += (white*gloss)[...,None] * (np.array([.81,.84,.86]) if not self.studio else np.array([.45,.5,.58]))
        red = reflect(BLOCK@f.rotation.T+f.block, (3.6+height*6.5)*self.n/224.)
        rgb += (red*gloss)[...,None]*np.array([56.,5.,2.])*np.exp(-1.05*height)
        return rgb
