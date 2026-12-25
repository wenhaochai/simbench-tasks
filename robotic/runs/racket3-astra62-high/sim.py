import os

for variable in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS',
                 'OMP_NUM_THREADS', 'LP_NUM_THREADS'):
    os.environ[variable] = '1'
os.environ.setdefault('MUJOCO_GL', 'egl')

import argparse
from pathlib import Path

import cv2
import mujoco as mj
import numpy as np

from appearance import make_art
from backdrop import prepare
from physics import build, simulate
from props import static_props
from scene import locate_ball, locate_racket, project, PP
from shadows import Shadows


HEIGHT, WIDTH = 480, 640
MAIN_GROUPS = [1, 1, 0, 0, 1, 0]
NOVEL_GROUPS = [1, 1, 1, 0, 0, 1]


def shifted(image):
    offset = int(PP[1] - HEIGHT / 2)
    return cv2.copyMakeBorder(image, offset, 0, 0, 0, cv2.BORDER_REPLICATE)[:HEIGHT]


def shaded_view(renderer, strength, softness, sphere=None):
    flag = mj.mjtRndFlag.mjRND_SHADOW
    renderer.scene.flags[flag] = 0
    direct = cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)
    renderer.scene.flags[flag] = 1
    shadow = cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2GRAY)
    gray = cv2.cvtColor(direct, cv2.COLOR_BGR2GRAY).astype('f')
    # The directional shadow pass supplies mutual occlusion between the palm,
    # fingers, ball and racket. Filter its visibility term for a finite light.
    attenuation = np.clip(1. - (shadow.astype('f')+3) / (gray+3), 0., .66)
    attenuation = cv2.GaussianBlur(attenuation, (0,0), softness)
    if sphere is not None:
        light, arguments = sphere
        light.paint(direct, *arguments)
    return direct * (1 - strength*attenuation[:,:,None])


def object_colors(model, ids, first, rendered, background):
    # Measure albedo from well-inside pixels in the supplied frame.
    gain = np.ones((model.ngeom+1,3), np.float32)
    for name in ('sphere', 'rim', 'rubber'):
        index = model.geom(name).id
        inside = cv2.erode((ids==index).astype('uint8'), np.ones((3,3),np.uint8)) > 0
        if inside.sum() < 20:
            continue
        target = np.median(first[inside], axis=0)
        source = np.median(rendered[inside], axis=0)
        gain[index+1] = np.clip((target+4)/(source+4), .55, 1.5)
        if name == 'rim':
            for arm in ('fork-1', 'fork1', 'rimSkirt'):
                gain[model.geom(arm).id+1] = gain[index+1]
    # Individual holes are only a few pixels wide. Average a region of the
    # sheet and subtract the background exposed through its apertures.
    bed = model.geom('stringbed').id
    cover = (ids==bed).astype('uint8')
    area = cv2.morphologyEx(cover,cv2.MORPH_CLOSE,np.ones((7,7),np.uint8))
    area = cv2.erode(area,np.ones((7,7),np.uint8)) > 0
    filled = area & (cover>0)
    holes = area & (cover==0)
    if filled.sum()>100:
        wanted = first[area].sum(0,dtype=float)-background[holes].sum(0,dtype=float)
        gain[bed+1] = np.clip(wanted/np.maximum(1.,rendered[filled].sum(0)), .64, 1.22)
    return gain


def photograph(colors, ids, background, groups, displacement):
    # Integrate foreground coverage over a short exposure. The groups preserve
    # the distinct image velocities of the ball, racket and each hand.
    layers = groups[ids+1]
    counts = np.bincount((ids+1).ravel(), minlength=len(groups))[1:]
    image = np.zeros((HEIGHT,WIDTH,4),np.float32)
    for group in range(1,5):
        membership = (layers==group).astype(np.uint8)
        x,y,w,h = cv2.boundingRect(membership)
        if not w:
            continue
        elements = (groups[1:]==group) & (counts>0)
        velocity = np.average(displacement[elements],axis=0,weights=counts[elements])
        length = min(np.linalg.norm(velocity), 16.)
        pad = int(np.ceil(length*.5))+2
        region = np.s_[max(0,y-pad):min(HEIGHT,y+h+pad),max(0,x-pad):min(WIDTH,x+w+pad)]
        a = membership[region].astype(np.float32)
        layer = np.dstack([colors[region]*a[:,:,None],a])
        if length > 1.4:
            # Draw at subpixel resolution to avoid stepping the kernel angle.
            direction = velocity*(length*.5/max(1.e-8,np.linalg.norm(velocity)))
            kernel = np.zeros((2*pad+1,2*pad+1),np.uint8)
            ends = ((pad+np.stack([-direction,direction]))*16).round().astype(int)
            cv2.line(kernel,tuple(ends[0]),tuple(ends[1]),255,1,cv2.LINE_AA,shift=4)
            layer = cv2.filter2D(layer,-1,kernel.astype('f')/max(1,kernel.sum()),borderType=cv2.BORDER_CONSTANT)
        image[region] += layer
    image = cv2.GaussianBlur(image,(5,5),.68)
    alpha = image[:,:,3:]
    rgb = background*(1-np.minimum(1.,alpha)) + image[:,:,:3]/np.maximum(1.,alpha)
    return np.clip(rgb,0,255).astype(np.uint8)


def write_outputs(root, output, render):
    im = cv2.imread(str(root/'first.png'))
    mask = cv2.imread(str(root/'mask_ball.png'), cv2.IMREAD_GRAYSCALE) > 0
    with np.load(root/'robot.npz') as recording:
        robot = dict(recording)
    ball, radius = locate_ball(mask,im)
    racket, yaw = locate_racket(im)
    items = static_props(im)
    dynamics, links = build(robot, ball, radius, racket, yaw, items=items)
    states = simulate(dynamics, links, robot['t'])
    plate, cloth = prepare(im,mask,racket,yaw) if render else (None,None)
    model, _ = build(robot, ball, radius, racket, yaw, make_art(plate,cloth,items), items, links=links)
    data = mj.MjData(model)
    opts = mj.MjvOption()
    ball_id = model.geom('sphere').id
    masks = np.empty((len(states),HEIGHT,WIDTH), dtype=bool)
    output.mkdir(parents=True,exist_ok=True)
    videos = []
    with mj.Renderer(model, HEIGHT, WIDTH, max_geom=5000) as renderer:
        if render:
            from lighting import SphereLight
            light = SphereLight(im,mask,ball,radius)
            light.fingers(model)
            model.light_dir[0] = -light.direction
            shadows = Shadows(model,cloth,plate,light.direction)
            cameras = [model.camera(n).id for n in ('main','novel')]
            focal = 240/np.tan(np.deg2rad(model.cam_fovy[cameras]*.5))
            groups = np.zeros(model.ngeom+1,dtype=np.int8)
            for j,body_id in enumerate(model.geom_bodyid):
                name = model.body(int(body_id)).name
                groups[j+1] = 1 if name=='ball' else 2 if name=='racket' else 3 if name.startswith('right') else 4 if name.startswith('left') else 0
            for name in ('camera','novel'):
                writer = cv2.VideoWriter(str(output/(name+'.mp4')),cv2.VideoWriter_fourcc(*'mp4v'),10.,(WIDTH,HEIGHT))
                if not writer.isOpened():
                    raise OSError(f'Cannot open {name} video encoder')
                videos.append(writer)
        try:
            for i,state in enumerate(states):
                data.qpos[:] = state
                mj.mj_forward(model,data)
                opts.geomgroup[:] = MAIN_GROUPS
                renderer.enable_segmentation_rendering()
                renderer.update_scene(data,camera='main',scene_option=opts)
                raw = renderer.render()[:,:,0]
                ids = shifted(raw)
                masks[i] = mask if i == 0 else ids == ball_id
                if not render:
                    continue
                background = shadows.update(data,renderer)
                renderer.disable_segmentation_rendering()
                renderer.update_scene(data,camera='main',scene_option=opts)
                locations = project(data.geom_xpos)
                sphere = (light,(raw,ball_id,data,cameras[0],data.qpos[:3],focal[0]))
                fg = shifted(shaded_view(renderer, .93, 4.2,sphere))
                if i == 0:
                    gain = object_colors(model,ids,im,fg,background)
                    model.geom_rgba[:,:3] = np.clip(model.geom_rgba[:,:3]*gain[1:,::-1], 0, 1)
                    frame = im
                else:
                    exposure = .025 / max(.025,robot['t'][i]-robot['t'][i-1])
                    movement = np.clip((locations-previous)*exposure,-25,25)
                    frame = photograph(fg,ids,background,groups,movement)
                previous = locations
                videos[0].write(frame)
                opts.geomgroup[:] = NOVEL_GROUPS
                renderer.enable_segmentation_rendering()
                renderer.update_scene(data,camera='novel',scene_option=opts)
                other_ids = renderer.render()[:,:,0]
                renderer.disable_segmentation_rendering()
                renderer.update_scene(data,camera='novel',scene_option=opts)
                sphere = (light,(other_ids,ball_id,data,cameras[1],data.qpos[:3],focal[1]))
                novel = shaded_view(renderer, .70, 2.4,sphere)
                videos[1].write(cv2.GaussianBlur(novel,(3,3),.5).astype('uint8'))
        finally:
            for writer in videos:
                writer.release()
    np.savez_compressed(output/'masks.npz', ball=masks)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('input', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--render', action='store_true')
    args = parser.parse_args()
    cv2.setNumThreads(1)
    write_outputs(args.input, args.output, args.render)


if __name__ == '__main__':
    main()
