import numpy as np
from scene import camera


IDENTITY = np.eye(3)
YAW = .079
BENCH_AXES = np.array([[np.cos(YAW),-np.sin(YAW),0.],
                       [np.sin(YAW), np.cos(YAW),0.], [0.,0.,1.]])
BENCH_ORIGIN = camera.unproject([470,222],.28)*[1,1,0]


def stage(z):
    solids = []

    def solid(name, low, high, color, bench=False):
        axes = BENCH_AXES if bench else IDENTITY
        origin = BENCH_ORIGIN if bench else np.zeros(3)
        solids.append((name,np.array(low),np.array(high),np.array(color),axes,origin))

    solid('worktop',[-.074,-.366,z-.034],[1.16,.365,z],[226,226,226])
    solid('wood',[-.089,-1.26,z-.041],[1.09,-.382,z-.001],[140,174,199])
    for x in (-.018,1.01):
        for y in (-.325,.323,-.43,-1.18):
            solid('leg',[x-.019,y-.019,-.66],[x+.019,y+.019,z-.028],[86,85,84])
    solid('cabinet',[.035,.012,-.57],[1.16,.69,.15],[55,53,52],True)
    solid('deck',[.015,.009,.15],[1.19,.71,.171],[161,159,159],True)
    solid('mount rail',[.023,.048,.171],[1.17,.077,.19],[95,96,99],True)
    solid('rail',[-.003,-.018,.245],[1.22,.019,.28],[179,180,180],True)
    solid('upright',[-.010,-.017,.277],[.023,.019,1.10],[179,180,180],True)
    solid('back rail',[-.005,.015,.245],[.032,.66,.279],[173,175,178],True)
    # Front panel, three metal cable couplers and the emergency stop housing.
    solid('controller',[.017,.124,.174],[.325,.260,.278],[152,155,157],True)
    return solids
