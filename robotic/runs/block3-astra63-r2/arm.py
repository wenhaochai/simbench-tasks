"""Visual arm model. Distances measured from the gripper linkage frame."""
import numpy as np
from scene import BLOCK, PAD_WIDTH, PAD_HEIGHT, PAD_DEPTH
from raycast import unit

# Outward face normals and plane offsets of the collision prism. First
# six faces are sides; final two are the top and bottom.
_sides = unit((BLOCK[:6] + np.roll(BLOCK[:6],1,axis=0)) * [1,1,0])
NORMALS = np.vstack((_sides, [0.,0.,1.], [0.,0.,-1.]))
DISTANCES = np.max(NORMALS @ BLOCK.T, axis=1)

RED, TOP, SOLE, WHITE, ALLOY, DARK, NICKEL, BOLT, EDGE, RUBBER, SHELL, SEAM, CUP, BRIGHT, STEEL = range(1,16)


def housing(buf):
    # Two-piece molded palm. Corner radii and draft represented by profiles.
    right = [( .35,.725),(.410,.737),(.461,.772),(.487,.825),(.509,1.015),
             (.509,1.287),(.478,1.520),(.436,1.681),(.401,1.712)]
    profile = right+[(-x,z) for x,z in right[::-1]]
    buf.panel(profile, .0, .432, SHELL, bevel=.054)
    buf.panel([(x*.998,z) for x,z in profile], -.215,.032, WHITE, bevel=.013)
    # Each cover has six small recessed screw heads.
    for s in [-1,1]:
        for x,z in [(.332,1.512),(.408,1.320),(.408,.970)]:
            buf.tube([s*x,-.231,z],[s*x,-.235,z],.0225,BOLT)
            buf.tube([s*x,-.235,z],[s*x,-.238,z],.011,DARK)
            buf.tube([s*x,.215,z],[s*x,.220,z],.020,BOLT)
    buf.tube([0,0,1.696],[0,0,1.756],.338,SEAM)
    buf.tube([0,0,1.748],[0,0,1.771],.347,STEEL)
    buf.tube([0,0,1.768],[0,0,2.390],.351,ALLOY)
    buf.tube([0,0,2.023],[0,0,2.039],.365,STEEL)
    buf.tube([0,0,2.04],[0,0,2.067],.365,BRIGHT)
    buf.tube([0,0,2.385],[0,0,2.406],.368,NICKEL)
    # Side connector, short insulated lead, ferrules and port.
    buf.tube([-.335,0,1.974],[-.540,0,1.974],.051,NICKEL)
    buf.tube([-.337,0,1.974],[-.401,0,1.974],.106,STEEL)
    buf.tube([-.491,0,1.974],[-.534,0,1.974],.086,BRIGHT)
    buf.tube([-.535,0,1.974],[-.664,0,1.974],.066,DARK,cap=True)
    buf.tube([-.672,0,1.973],[-.593,0,1.493],.031,SEAM,cap=True)
    buf.tube([-.60,0,1.488],[-.453,0,1.488],.030,BOLT)
    for a in (.18,2.24,4.30):
        v = np.array([np.sin(a),-np.cos(a),0.])
        buf.tube(v*.349+[0,0,2.093],v*.369+[0,0,2.093],.049,NICKEL)
        buf.tube(v*.368+[0,0,2.093],v*.37+[0,0,2.093],.023,STEEL)


def linkage(buf, pad, s):
    x,y,z = pad
    # Pad has a pale narrow strip on its gripping side in front of a black
    # metal backing. Model the two faces separately to show them in profile.
    inner = x-s*PAD_WIDTH/2
    buf.box([x,y,z+PAD_HEIGHT/2], [PAD_WIDTH,PAD_DEPTH,PAD_HEIGHT], RUBBER)
    buf.box([inner+s*.016,y,z+PAD_HEIGHT/2+.005], [.032,PAD_DEPTH+.004,PAD_HEIGHT-.012], EDGE)
    buf.box([x+.013*s,y,z+.226], [.062,.274,.34], DARK)
    buf.tube([x+s*.022,y-.139,z+.353],[x+s*.022,y+.139,z+.353],.018,STEEL)
    low = np.array([inner+s*.109,0.,z+.390])
    high = low + np.array([s*.164,0.,.151])
    base = np.array([s*.246,0.,.831])
    # Folding links (the precise internal pivots are not observed).
    buf.tube(low,high,.090,DARK,cap=True)
    buf.tube(low,base,.082,SEAM,cap=True)
    buf.tube(high,base+[0,0,.128],.091,SEAM,cap=True)
    for side in [-1,1]:
        dy = np.array([0.,side*.087,0.])
        buf.tube(low+dy,high+dy,.065,DARK,cap=True)
        buf.tube(base+dy+[0,0,.11],high+dy,.060,DARK,cap=True)
        buf.tube(low+dy,base+dy,.051,DARK,cap=True)
    buf.tube(high+[0,-.152,.050],base+[0,-.152,.165],.014,STEEL)
    for c in (high,low):
        buf.tube(c+[0,-.151,0],c+[0,.151,0],.068,DARK)
        buf.tube(c+[0,-.160,0],c+[0,.160,0],.036,NICKEL)
        buf.tube(c+[0,-.162,0],c+[0,.162,0],.013,STEEL)


def forearm(buf, f):
    # Last two wrist joints and the segment exiting to upper left. Infer
    # horizontal swivel approximately from the reach vector to the base.
    x,y,z = f.wrist
    a = np.arctan2(y,x)
    d = np.array([-np.cos(a), -np.sin(a), 0.])
    t = np.array([d[1], -d[0], 0.])
    up = np.array([0.,0.,1.])
    c = np.array([0.,0.,2.810])
    buf.tube([0,0,2.398],[0,0,2.993],.385,WHITE)
    buf.tube([0,0,2.991],[0,0,3.060],.373,WHITE)
    buf.ball(c, .389, WHITE)
    joint = c+.883*d-.320*t
    # Swept white elbow and joint seam.
    buf.tube(c+[0,0,.062], c+.73*d+[0,0,.062], .337, WHITE, cap=True)
    buf.tube(c+.78*d-.09*t,c+.78*d-.280*t,.385,WHITE)
    buf.tube(c+.78*d-.268*t,c+.78*d-.31*t,.390,CUP)
    buf.tube(c+.78*d-.30*t,c+.78*d-.435*t,.382,WHITE)
    buf.ball(joint, .407, WHITE)
    bend = np.clip(.39+.125*(x-2.5)+.045*abs(y)+.24*(z-.2), .28, .92)
    aim = unit(bend*d + up)
    p = joint + .43*aim
    buf.tube(joint,p,.382,WHITE,cap=True)
    buf.tube(p,p+2.45*aim,.375,WHITE,cap=True)
    buf.tube(p+1.85*aim,p+1.90*aim,.396,CUP)
    buf.tube(p+2.28*aim,p+2.40*aim,.401,ALLOY)


def geometry(buf, f):
    buf.clear()
    buf.frame(f.block, f.rotation)
    buf.convex(BLOCK, NORMALS, DISTANCES, RED, [RED]*6+[TOP,SOLE])
    # The screw pattern is slightly offset relative to the finger midpoint.
    buf.frame(f.wrist+f.basis@[.010,0.,.002], f.basis)
    housing(buf)
    forearm(buf, f)
    buf.frame(f.wrist, f.basis)
    for pad, s in zip(f.pads, (-1,1)):
        linkage(buf, pad, s)
