"""Collision geometry and continuous playback of the arm and jaw encoders.
Lengths in millimetres, time in seconds. See physics.cpp for the force solver.
"""
import ctypes as ct
from pathlib import Path
import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.spatial.transform import Rotation


def yaw(a):
    c,s=np.cos(a),np.sin(a)
    return np.array([[c,-s,0.],[s,c,0.],[0.,0.,1.]])


class Settings:
    table=8.
    height=90.
    rt=40.4
    rb=38.4
    wall=2.6
    # X is the radial direction of the handle, Z is up
    handle=72.
    handle_top=42.
    handle_cross=-2.
    handle_width=17.
    band=4.0
    cm=(5.,0.,-1.5)
    moi=(1450.,1870.,1830.)
    # tree dimensions
    base=14.
    block=77.5
    post=13.
    post_z=394.
    peg_r=4.5
    peg_len=87.
    peg_z=220.
    peg_h=17.
    # gripper geometry
    tip=236.
    shoulder=154.
    width=25.
    thickness=34.
    toe=4.
    bulge=.4
    bevel=2.5
    tool_offset=(2.,.7,0.)
    tool_rot=(0.,0.,0.)
    # normal stiffness, normal damping, friction, tangential stiffness & damping
    pad=(1850.,7.,.9,900.,4.)
    wood=(11500.,36.,.14,4500.,20.)
    rubber=(2300.,9.,.51,1200.,5.)
    lag=.217
    jaw_lag=.175
    jaw_scale=1.
    dt=.0008
    nring=56
    nz=16

    def __init__(self, **kwargs):
        for k,v in kwargs.items():
            assert hasattr(self,k),k
            setattr(self,k,v)


def handle_lines(s):
    h=s.handle-s.band/2
    z=s.handle_top-s.band/2
    # The upper window of the handle, and the slanted strut below it.
    outline=[[38.,z],[h-4,z],[h-1,z-1],[h,z-4],[h,4],
             [h-1,-3],[h-5,-14],[h-12,-25],[h-22,-36],[38,-42]]
    cross=[[38.,s.handle_cross],[h-1,s.handle_cross]]
    return [np.array(a,dtype=float) for a in (outline,cross)]


def branches(s):
    pegs=[]
    # Alternating pairs of side pegs and a front-facing peg. There is no
    # visible rear-facing dowel behind the one crossed by the cup handle.
    for z,dirs,length,rise in [(s.peg_z-70,[(1,0),(-1,0)],94.,28.),
                               (s.peg_z,[(0,-1)],s.peg_len,s.peg_h),
                               (s.peg_z+88,[(1,0),(-1,0)],94.,28.)]:
        for x,y in dirs:
            pegs.append([x*s.post,y*s.post,z,x*length,y*length,z+rise,s.peg_r])
    return np.asarray(pegs,dtype='d')


def cup_samples(s):
    # Area quadrature for the hollow shell. Round contact elements smooth
    # the lip and keep contact with a dowel continuous across samples.
    ang=np.arange(s.nring)*2*np.pi/s.nring
    a,b=np.cos(ang),np.sin(ang)
    grids=[]
    def circle(r,z,t,w=1.):
        grids.append(np.array([r*a,r*b,a*0+z,a*0+t,a*0+w]).T)
    z0,z1=-s.height/2+s.wall, s.height/2-s.wall
    for z in np.linspace(z0,z1,s.nz):
        r=s.rb+(z-z0)/(z1-z0)*(s.rt-s.rb)-1.1
        circle(r,z,s.wall)
    for j in range(1,6):
        d=np.arange(10*j)*np.pi/(5*j)
        grids.append(np.array([j*6*np.cos(d),j*6*np.sin(d),d*0+z0+1.8,d*0+2.6,d*0+1.]).T)
    # Wide thin handle; separate pieces to leave the holes clear.
    for line in handle_lines(s):
        y0=s.handle_width*.5-s.band*.5
        for u,v in zip(line[:-1],line[1:]):
            num=int(np.ceil(np.linalg.norm(u-v)/4.))
            for x,z in np.linspace(u,v,num,endpoint=False):
                grids.append(np.array([[x,y,z,s.band*.5,.92] for y in np.linspace(-y0,y0,4)]))
    result=np.vstack(grids)
    result[:,:3]-=s.cm
    return np.ascontiguousarray(result)


def trajectory(data,s):
    t=np.asarray(data['t'],dtype=float)
    counts=np.maximum(1,np.ceil(np.diff(t)/s.dt-1e-8).astype(int))
    rec=np.r_[0,np.cumsum(counts)]
    u=np.repeat(np.arange(len(counts)), counts)
    dts=np.diff(t)[u]/counts[u]
    fine=np.r_[t[u]+(np.arange(len(u))-rec[u])*dts,t[-1]]
    record=np.full(len(fine),-1,dtype=np.int32);record[rec]=np.arange(len(t))
    def interpolate(values,ts,method=CubicSpline):
        if len(t)==1: return np.array(values,dtype=float)
        return method(t,values,axis=0)(np.clip(ts,t[0],t[-1]))
    # Camera lags the two encoder streams by slightly different times.
    qtime=fine-s.lag
    pos=interpolate(data['hand']*1000.,qtime)
    rot=interpolate(data['hand_rot'],qtime)
    rot=Rotation.from_matrix(rot).as_matrix()
    pos+=rot@np.array(s.tool_offset)
    rot=rot@Rotation.from_euler('xyz',s.tool_rot,degrees=True).as_matrix()
    gap=interpolate(data['gripper']*1000.,fine-s.jaw_lag,PchipInterpolator)*s.jaw_scale
    path=np.column_stack([pos,rot.transpose(0,2,1).reshape(-1,9),gap])
    joints=interpolate(data['joints'],t-s.lag)
    return np.ascontiguousarray(path),dts,record,rec,joints


def native(name):
    # The distributed .so is built from the adjacent source with the system
    # compiler. Also allow a clean build when only the sources are present.
    base=Path(__file__).resolve().parent
    try:
        return ct.CDLL(str(base/(name+'.so')))
    except OSError:
        import tempfile,subprocess
        with tempfile.TemporaryDirectory() as tmp:
            out=tmp+'/'+name+'.so'
            subprocess.run(['g++','-std=c++17','-O3','-fPIC','-shared',str(base/(name+'.cpp')),'-o',out],check=True)
            return ct.CDLL(out)


_lib=native('physics')
_solver=_lib.simulate
_solver.argtypes=[ct.c_int,ct.c_int]+[ct.c_void_p]*7+[ct.c_int]+[ct.c_void_p]*3
_solver.restype=None


def simulate(s, trajectory_data, mug, tree):
    path,dts,record,rec,joints=trajectory_data
    points=cup_samples(s)
    # The only input pose of the cup is its initial rest pose on the mat.
    R=yaw(mug[2]);c=np.array(s.cm)
    state=np.r_[mug[:2],s.table+s.height/2,R.T.ravel(),np.zeros(6),s.moi]
    state[:3]+=R@c
    stand=np.r_[tree[:2],s.table,yaw(tree[2]).T.ravel()]
    pegs=branches(s)
    params=np.r_[s.table,s.base,s.post,s.block,s.post_z,s.tip,s.shoulder,s.width,
                 s.thickness,s.toe,s.bulge,s.bevel,s.pad,s.wood,s.rubber]
    out=np.empty((len(rec),23))
    ptr=lambda a:a.ctypes.data
    _solver(len(dts),len(points),ptr(points),ptr(state),ptr(c),ptr(path),ptr(dts),
            ptr(record),ptr(stand),len(pegs),ptr(pegs),ptr(params),ptr(out))
    return out
