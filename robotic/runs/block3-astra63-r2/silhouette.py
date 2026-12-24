"""Visible-object pass: same ray caster, geometry and camera as the RGB film."""
import cv2
import numpy as np
from scene import CAM, BLOCK, HEIGHT
from raycast import RayBuffer
from arm import geometry, RED, TOP, SOLE


def masks_for(frames, first_mask):
    """Supersample the actual simulation poses, depth-test the fingers.

    The provided binary observations are red-key masks: they can lose the
    brightest part of the orange top and include a little red reflected in
    the table. Estimate those two effects from the initial observation.
    """
    y = np.nonzero(first_mask)[0]
    top0 = CAM.project(frames[0].block+[0,0,HEIGHT/2])
    x0 = np.clip(round(top0[0])-4, 0, 215)
    y0 = np.clip(round(top0[1])-2, 0, 219)
    hole = 1.-first_mask[y0:y0+5,x0:x0+9].mean()
    uv0 = CAM.project(BLOCK@frames[0].rotation.T + frames[0].block)
    fringe = np.clip(y.max()+.45 - uv0[:,1].max(), 0, 8)
    ss = 3
    buf = RayBuffer(CAM, ss)
    masks = np.zeros((len(frames),CAM.size,CAM.size), bool)
    for j, f in enumerate(frames):
        verts = BLOCK @ f.rotation.T + f.block
        uv = CAM.project(verts)
        left, top = np.maximum(0, np.floor(uv.min(0)-3).astype(int))
        right, bot = np.minimum(CAM.size, np.ceil(uv.max(0)+[4,13]).astype(int))
        if left>=right or top>=bot:
            continue
        buf.crop(left, top, right, bot)
        geometry(buf, f)
        visible = (buf.mat==RED) | (buf.mat==TOP) | (buf.mat==SOLE)
        # Color spill in a downsampled camera is strongest against dark table.
        land = np.exp(-max(verts[:,2].min(), 0.)/.035)
        above = (f.block - f.wrist) @ f.basis
        shade = np.exp(-((above[0]/.57)**2+((above[1]-.03)/.36)**2))
        # Reflected red close to the foot of the prism. Model a small, tapered
        # patch (horizontal extent depends on height in the reflection).
        if land>.01:
            vs, us = np.mgrid[top*ss:bot*ss, left*ss:right*ss]
            coords = np.stack([us.ravel(),vs.ravel()],-1)/ss - (.5-.5/ss)
            foot = uv[uv[:,1] > uv[:,1].max()-2].mean(axis=0)
            c = CAM.project(f.block)
            u = .85*c[0] + .15*foot[0]
            h = land * fringe * (1-.30*shade)
            dy = (coords[:,1] - uv[:,1].max())/(h+.01)
            half_width = (1.04-dy*.52)*np.ptp(uv[:,0])*.337
            reflection = (dy<1.) & (dy>-.55) & (abs(coords[:,0]-u)<half_width)
            visible |= reflection & (buf.mat==0)
            if hole*(1-shade)>.12:
                # Specular center of the top where the red key loses saturation.
                xy = coords - CAM.project(f.block + HEIGHT*.5*f.rotation[:,2])
                bright = ((xy[:,0]/6.2)**2 + (xy[:,1]/3.3)**2 < hole*(1-shade)*land)
                visible &= ~(bright & (buf.mat==TOP))
        coverage = visible.reshape(buf.ids.shape).astype('float32')
        h, w = bot-top, right-left
        alpha = cv2.resize(coverage,(w,h),interpolation=cv2.INTER_AREA)
        soft = cv2.GaussianBlur(alpha, (5,5), .65)
        masks[j,top:bot,left:right] = soft > (.32 - .16*land)
    return masks
