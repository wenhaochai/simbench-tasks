"""Two views of a single simulated trajectory, drawn and encoded on the CPU."""
import cv2 as cv
import numpy as np
import imageio_ffmpeg
from camera import CAMERA, FLOOR, HEIGHT, W, H, look_at
from geometry import Model
from render import draw

NOVEL = look_at([1100.,561.,452.],[278.,32.,181.],730.)
# Inner and outer limits of the black tape, measured in the fixed camera.
OUTER = [[199,301],[327,300],[452,305],[456,400],[460,477],[323,478],[179,476],[189,391]]
INNER = [[216,318],[338,317],[436,322],[439,399],[439,458],[330,456],[201,456],[208,391]]


def smooth(x):
    x = np.clip(x,0,1)
    return x*x*(3-2*x)


def clean_plate(first,mask):
    """Remove the foreground from the input; replace it with adjacent fabric.

    No pictures from development clips are needed, including for the backdrop.
    """
    yy,xx = np.indices((H,W),dtype='f')
    coverage = cv.dilate(mask.astype('uint8'),cv.getStructuringElement(cv.MORPH_ELLIPSE,(23,23))).astype('f')
    coverage = cv.GaussianBlur(coverage,(21,21),4.)
    # Transplant an empty region of the mat with a gradual lighting correction.
    tile = first[45:290,33:248].astype('f')
    fabric = cv.remap(tile, xx-391., yy-77., cv.INTER_LINEAR,borderMode=cv.BORDER_REFLECT)
    # Match the low-frequency illumination to the fabric just around the hole.
    confidence = (coverage<.02)&(yy<298)&(xx<545)&(yy>35)
    low = cv.GaussianBlur(first.astype('f'),(0,0),8.)
    fabric -= cv.GaussianBlur(fabric,(0,0),7.)
    levels = np.median(low[confidence], axis=0)
    fabric += levels+np.array([3.8,2.9,4.4],np.float32)
    # A narrow shift in lighting toward the right-hand edge of the mat.
    fabric += 4.0*smooth((xx-425.)/145.)[:,:,None]
    tape = np.zeros((H,W), np.uint8)
    cv.fillPoly(tape,[np.asarray(OUTER,np.int32)],255)
    cv.fillPoly(tape,[np.asarray(INNER,np.int32)],0)
    # Preserve the observed tape whenever possible. Fill any portion hidden
    # by a rim with the local stripe color rather than the texture of the cup.
    exposed = (tape>0) & (cv.dilate(mask.astype('uint8'),np.ones((5,5),'uint8'))>0)
    fabric[exposed]=[39,35,30]
    coverage[(tape>0)&~exposed]=0
    # Avoid carrying a sharp edge from shadows of the initial cups.
    coverage = np.maximum(coverage,smooth((xx-328.)/74.)*smooth((555.-xx)/45.)*
                          smooth((yy-45.)/87.)*smooth((300.-yy)/23.))
    table = first*(1-coverage[:,:,None])+fabric*coverage[:,:,None]
    return np.clip(table,0,255).astype('uint8')


def room(first,cam):
    """Procedural extension of the work surface, black tape and tiled surround."""
    iy,ix = np.indices((H,W),dtype='f')
    rays = cam.rays(np.stack((ix,iy),axis=-1)).astype('f')
    t = (FLOOR-cam.eye[2])/np.minimum(-.001,rays[:,:,2])
    x = cam.eye[0]+t*rays[:,:,0]
    y = cam.eye[1]+t*rays[:,:,1]
    # Softly lit neutral back wall behind the bench, with shallow panel joints.
    tw = (-840-cam.eye[0])/rays[:,:,0]
    wz = cam.eye[2]+tw*rays[:,:,2]
    wy = cam.eye[1]+tw*rays[:,:,1]
    wall = 163.+15.*np.tanh((wz-100)/270)+7*np.cos(.0031*wy)
    wall -= 8*np.exp(-((np.remainder(wy+70,510)-255)/6)**2)
    wall -= 6*np.exp(-((wz-335)/4)**2)
    surface = wall[:,:,None]*np.array([1.01,1.,.978])
    # Grey-beige square tiles with narrow joints and mild gloss.
    tile = 152.+5*np.sin(.005*x)-3.*np.cos(.004*y)+1.8*np.sin((x+y)*.05)
    gap = np.minimum(abs((x+23)%126-63),abs((y+17)%126-63))
    # Projected coverage of joints narrows with distance.
    px = np.clip(1.15+1.25*(t/1000.)**2,1.1,8.)
    tile -= 68*(1-smooth((gap-.35)/px))*np.minimum(1.,3.8/px)
    tile -= 14.*np.exp(-abs(y-284)/9.)
    desk = tile[:,:,None]*np.array([.946,.983,1.025])
    inside = np.minimum.reduce([x+374.,753.-x,580.-abs(y)])
    surface[inside>-43] = [69,72,72]
    surface[inside>-35] = [102,105,103]
    surface[inside>-16] = [127,126,124]
    surface[inside>-10] = [86,86,85]
    surface[inside>=0] = desk[inside>=0]
    # Actual fabric sample and high frequency weave; remap in tabletop coordinates.
    # Blend towards the mean in the distance to avoid aliasing.
    tile = first[52:290,42:246].astype('f')
    tile -= cv.GaussianBlur(tile,(0,0),7.)
    weave = cv.remap(tile,y.astype('f'),x.astype('f'),cv.INTER_LINEAR,borderMode=cv.BORDER_REFLECT)
    stripe = 1.1*np.cos(3.0*y)+1.35*np.cos(2.5*x)
    glow = 134.+5*np.sin(.006*x+.002*y)-5*np.sin(.003*y)+stripe
    mat = glow[:,:,None]*np.array([1.012,1.,.992])+weave*1.1
    boundary = np.minimum.reduce([x+325.,711.-x,333.+y,284.-y])
    mat -= (16*(1-smooth(boundary/3)))[:,:,None]
    surface[boundary>=0] = mat[boundary>=0]
    tape = np.zeros((H*3,W*3),np.uint8)
    for border,val in [(OUTER,255),(INNER,0)]:
        p = cam.project(CAMERA.unproject(np.array(border),FLOOR))
        cv.fillPoly(tape,[np.round((p+.5)*3-.5).astype(np.int32)],val,lineType=cv.LINE_AA)
    alpha = cv.resize(tape,(W,H),interpolation=cv.INTER_AREA).astype('f')[:,:,None]/255
    reflection = (3*np.sin(x*.03)+4*np.sin(.13*y+.007*x))[:,:,None]
    surface = surface*(1-alpha)+alpha*(np.array([41,37,33])+reflection+weave*.7)
    # Contact shadow of the stationary mounting plate.
    ambient = 1-.41*np.exp(-np.hypot(np.maximum(0,abs(x+54)-95),np.maximum(0,abs(y)-125))/12.)
    surface *= ambient[:,:,None]
    surface *= (1-.08*((ix/W-.5)**2+(iy/H-.5)**2))[:,:,None]
    surface = np.clip(surface,0,255).astype('uint8')
    far = smooth((292-iy)/92.)[:,:,None]
    return np.uint8(far*cv.GaussianBlur(surface,(7,7),1.35)+(1-far)*surface)


AZ = np.arange(32)*(np.pi/16.)
CIRCLE = np.c_[np.cos(AZ),np.sin(AZ)]


def shadowed(bg,cam,state,hand,joints):
    # Accumulate contact, broad penumbra and arm shadows on the cloth. The
    # blurred shadow footprints have world-space centers and camera foreshortening.
    size = (H//2,W//2)
    diffuse = np.zeros(size,'f')
    contact = np.zeros(size,'f')
    dark = np.zeros(size,'f')

    def disk(surface,loc,r,opacity):
        p = np.empty((32,3))
        p[:,:2] = loc[:2]+CIRCLE*r
        p[:,2] = FLOOR
        q = cam.project(p)*.5
        cv.fillConvexPoly(surface,np.rint(q*16).astype('int32'),float(opacity),shift=4)

    for item in state:
        a = item[:3]
        b = a+item[3:6]*HEIGHT
        low = a if a[2]<b[2] else b
        distance = max(0,low[2]-FLOOR)
        disk(diffuse,(a+b)*.5+np.array([-12.,-13.,0.]),53+distance*.07,.15*np.exp(-distance/166))
        disk(contact,low,43.8,.275*np.exp(-distance/10.))
    wrist = hand[:3]
    elbow = wrist-142*hand[9:12]
    disk(dark,elbow,109.,.138)
    disk(dark,wrist+np.array([-90,-27,0]),96.,.144)
    disk(dark,wrist,84.,.175)
    direction = np.array([np.cos(joints[0]),np.sin(joints[0]),0.])
    rear = 285*np.sin(joints[1]-np.deg2rad(82.22))*direction
    path = rear+(elbow-rear)*np.linspace(0.,1.,6)[:,None]
    for center in path[:-1]:
        disk(dark,center+[-50.,-30.,0],87.,.16)
    if cam is not CAMERA:
        disk(dark,[5,13],110.,.24)
    scale = 1-cv.GaussianBlur(contact,(9,9),1.45)-cv.GaussianBlur(diffuse,(31,31),6.)
    scale -= cv.GaussianBlur(dark,(67,67),14.)
    scale = cv.resize(scale,(W,H),interpolation=cv.INTER_LINEAR)
    return cv.multiply(bg,cv.merge((scale,scale,scale)),dtype=cv.CV_8U)


def encode(path):
    writer = imageio_ffmpeg.write_frames(str(path),(W,H),pix_fmt_in='bgr24',pix_fmt_out='yuv420p',
                        fps=10,codec='libx264',quality=None,ffmpeg_log_level='error',
                        input_params=['-threads','1'],output_params=['-filter_threads','1','-threads','1',
                        '-preset','veryfast','-crf','16','-movflags','+faststart'])
    writer.send(None)
    return writer


def composite(mesh,cam,plate,state,hand,joints,velocity=None,ss=2):
    ids, pixels = draw(mesh,cam,ss,True)
    background = shadowed(plate,cam,state,hand,joints)
    # The fixed mounting plate already lies in the supplied photo.
    if cam is CAMERA:
        pixels[ids==8] = 0
        ids[ids==8] = 0
    coverage = (ids>0).astype(np.uint8)*255
    fg = cv.resize(pixels,(W,H),interpolation=cv.INTER_AREA)
    alpha = cv.resize(coverage,(W,H),interpolation=cv.INTER_AREA)
    if velocity is not None and cam is CAMERA:
        # Directional shutter blur on the moving foreground, not the masks.
        count = min(17,int(np.linalg.norm(velocity)*.255))
        if count>1:
            vec = velocity/np.linalg.norm(velocity)
            radius = (count+1)//2
            kernel = np.zeros((radius*2+1,radius*2+1),'f')
            for d in np.linspace(-.5*count,.5*count,3*count+1):
                x,y = np.rint(radius+vec*d).astype(int)
                kernel[y,x] += 1
            kernel /= kernel.sum()
            packed = cv.merge((*cv.split(fg),alpha))
            blurred = cv.filter2D(packed,-1,kernel)
            # Fixed cups retain their sharp edges. Moving robot parts and the
            # lifted vessel contribute to the shutter integration.
            motion = ((ids>=4)&(ids<8)).astype('uint8')
            for j in range(3):
                if np.linalg.norm(state[j,6:9])>22:
                    motion[ids==j+1] = 1
            motion = cv.dilate(cv.resize(motion,(W,H),interpolation=cv.INTER_NEAREST),
                               np.ones((count+4,count+4),'uint8'))
            packed = cv.copyTo(blurred,motion,packed)
            fg = packed[:,:,:3]
            alpha = packed[:,:,3]
    backweight = cv.bitwise_not(alpha)
    output = cv.add(fg,cv.multiply(background,cv.merge((backweight,)*3),scale=1/255.))
    if cam is CAMERA:
        # The photo already includes optical blur. Preserve the weave while
        # smoothing the rendered edges.
        blurred = cv.GaussianBlur(output,(5,5),.66)
        output = cv.copyTo(blurred,cv.dilate(alpha,np.ones((5,5),'uint8')),output)
        # Approximate the gain change as the large dark arm crosses the field.
        arm_fraction = np.count_nonzero((ids>=4)&(ids<=7))/ids.size
        gain = 1.+min(.058,.36*arm_fraction)
        return cv.convertScaleAbs(output,alpha=gain)
    return cv.GaussianBlur(output,(5,5),.57)


def videos(out,first,mask,hands,joints,cups):
    static = clean_plate(first,mask)
    bench = room(first,NOVEL)
    obj = Model(detailed=True)
    wrist = CAMERA.project(hands[:,:3]+hands[:,9:12]*95)
    vel = np.gradient(wrist,axis=0) if len(hands)>1 else np.zeros((1,2))
    original = encode(out/'camera.mp4')
    novel = encode(out/'novel.mp4')
    try:
        for hand,q,state,motion in zip(hands,joints,cups,vel):
            mesh = obj.frame(hand,q,state)
            original.send(composite(mesh,CAMERA,static,state,hand,q,motion))
            novel.send(composite(mesh,NOVEL,bench,state,hand,q))
    finally:
        original.close()
        novel.close()
