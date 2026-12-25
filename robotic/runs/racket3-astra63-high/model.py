import os, ctypes
import numpy as np, cv2
from scipy.spatial.transform import Rotation
from functools import lru_cache
from scipy.interpolate import CubicSpline

# World axes are right, away and up. Origin is on the table. Units mm.
CAM=np.array([-11.,310.,442.8])
W=np.array([[0.9986224008105824, -0.01671214152028244, -0.04973936997102472], [0.01349056056597258, -0.8342861001513969, 0.5511666788456909], [-0.050708040535246975, -0.5510784040587866, -0.8329113321387196]])
O=np.array([[-0.2786388306056693, 0.026139440765617805, -0.9600401719278032], [-0.7906970023629095, 0.5611478810432184, 0.24476786156481983], [0.5451226032123545, 0.827302716807558, -0.1356892119139148]])
BASE=np.array([[0.,-1,0],[1,0,0],[0,0,1]])
F=637.; C=np.array([320,245]);K=np.array([[F,0,320],[0,F,245],[0,0,1]])
D=np.array([.05,0,0,0,0])
TABLE=992.

def project(P):
    a=(P-CAM)@W
    uv=a[...,:2]/a[...,2:];return C+uv*F*(1+D[0]*np.sum(uv*uv,axis=-1,keepdims=True))

def unproject(uv,z):
    v=cv2.undistortPoints(np.asarray(uv,dtype=float).reshape(-1,1,2),K,D)[:,0]
    ray=np.c_[v,np.ones(len(v))]@W.T
    return CAM+ray*((z-CAM[2])/ray[:,2])[:,None]

def rot(ang):return Rotation.from_euler('xyz',ang,degrees=True).as_matrix()

@lru_cache(maxsize=8)
def inverse_filter(n,reg):
    # Undo some of the temporal averaging evident in the recorded poses.
    # Box filter estimated from the autocorrelation of the differences,
    # with an acceleration penalty to suppress high frequency noise.
    # If the averaging window covers the whole clip, a linear drift is
    # unobservable. Keep the given poses for these very short inputs.
    if n <= 3:
        return np.eye(n)
    ix=np.arange(n)
    a=np.clip(3.18-np.abs(ix[:,None]-ix),0,1)
    a/=a.sum(axis=1)[:,None]
    b=np.diff(np.eye(n),n=2,axis=0)
    return np.linalg.solve(a.T@a+reg*(b.T@b),a.T)

def sharp(a,g,reg):
    val=(inverse_filter(len(a),reg)@a.reshape(len(a),-1)).reshape(a.shape)
    return a+g*(val-a)

def hand(d,side,g,delay=0):
    p=d['hand_'+side]@BASE.T*1000-[0,0,TABLE]
    r=BASE@Rotation.from_euler('xyz',d['hand_rot_'+side]).as_matrix()
    q=d['fingers_'+side]*180/np.pi
    if delay and len(q)>1:
        t=d['t'];q=CubicSpline(t,q)(np.clip(t+delay,t[0],t[-1]))
    reg=.006 if side=='right' else .09
    return sharp(p,g,reg),Rotation.from_matrix(sharp(r,g,reg)).as_matrix(),q

phys = dict(ballRadius=24.4, ballMass=0.008, racketMass=0.097, com=-64.0, netK=637.625791,
          netD=0.432712, netMu=0.544738, netRoll=0.69572, rimK=1000.0, rimD=2.858696,
          rimMu=0.157447, rimRoll=0.016395, netZ=-2.758772, rimRadius=103.0, rimWidth=10.0,
          padK=561.727636, padD=1.28067, padMu=1.470476, padDrag=2.874141, padRoll=3.880656,
          gripK=2981.161781, gripD=5.0, gripMu=0.56, gripDrag=4.899936, tableMu=0.481037,
          tableK=3500.0, tableD=10.848881, handNet=12.079997, lobe=0.835632)
leftpar = dict(g=0.122323, delay=0.018086, x=-5.640548, y=-76.899759, z=-9.985452,
          roll=0.812903, pitch=-0.219673, yaw=0.17838, a0=0.223941, a1=1.606902, a2=-0.550602,
          a3=0.036049, a4=-0.383684, a5=-0.30041, spread=1.0, squeeze=3.384884, uncurl=2.289662,
          a6=0.327483, a7=0.179323, dy=36.002094, dx=2.038184, sopen=44.462977, a8=1.701289,
          a9=-0.142662, rollbend=-0.445633, little=-0.03445, pitchbend=0.273517,
          pitchspread=-0.018874, yawthumb=1.199326, reach=-2.089529, depth=0.095199,
          sides=-1.12453, swivel=0.074244)
rightpar = dict(g=1.232493, delay=0.082626, x=79.347752, y=-9.114492, z=-3.562447, op=0.298733,
          th=1.613012, spread=1.667613, close=1.16965, rx=-9.546131, ry=4.940416, rz=-1.090749,
          sweep=-0.043584, drop=0.408033, top=3.978611, thcurl=0.496728, span=8.437553,
          ab=1.255712, fl=1.040206, ex=0.872886)

def left(d, g, delay, x, y, z, roll, pitch, yaw, a0, a1, a2, a3, a4, a5,
         spread, squeeze, uncurl, a6, a7, dy, dx, sopen, a8, a9, rollbend,
         little, pitchbend, pitchspread, yawthumb, reach, depth, sides, swivel):
    """Approximate the curved inner surface of the left hand with rows of pads.

    The recorded digit coordinates are not anatomical joint rotations. Use a
    bounded, piecewise linear calibration. The a coefficients map differential
    flexion into tilt of the row of pads relative to the wrist. A common part
    of the flexion changes the radius of the arc that the fingers form.
    """
    p, r, q = hand(d, 'left', g, delay)
    bend = q[:, 4::2].mean(1)
    distal = q[:, 5::2].mean(1)
    index = np.clip((q[:, 4]-30)/10, 0, 1)
    f = np.clip((96-distal)/25, 0, 1)*index + np.clip((59-distal)/30, 0, 1)*(1-index)
    b = np.clip((64-bend)/36, 0, 1)

    # Flexion and opposition measured relative to a partially closed hand.
    u = np.clip(q[:, 0]-75, -22, 17)
    v = np.clip(q[:, 4]-52, -10, 16)
    w = np.clip(q[:, 6]-74, -8, 10)
    e = np.clip(q[:, 3]-9, -8, 1)
    dv = np.clip(48-q[:, 4], 0, 7)
    opposition = np.clip(q[:, 1]-60, -6, 2)
    ds = np.clip(q[:, 10]-q[:, 8], -9, 9)
    sy = np.clip(.1*u-.26*v-.15*w, -7, 3) + np.clip(sides*(q[:, 8]-86), -4, 4)

    rx = np.clip(a1*e+.08*u+a2*w-.54*np.clip(q[:, 8]-85, -7, 6)+.14*v, -8, 5)
    rx = np.clip(rx + uncurl*np.clip(67-q[:, 6], 0, 14)
                 + a8*np.clip(46-q[:, 4], 0, 5)*np.clip(q[:, 3]/7, 0, 1)
                 + a9*(q[:, 10]-q[:, 8]), -8, 11)
    rx += np.clip(rollbend*dv+little*ds, -4., 4.)
    ry = np.clip(a3*v+a4*w+a7*e, -3.9, 3.2)
    ry += np.clip(pitchbend*dv+pitchspread*(v-w), -3., 3.)
    ry -= swivel*np.clip(80-q[:, 8], 0, 20)*np.clip((q[:, 4]-43)/7, 0, 1)
    rz = np.clip(a0*u+a5*v+.12*w+a6*np.clip(q[:, 8]-86, -8, 6)-.19*e, -6., 7.5)
    rz += np.clip(yawthumb*opposition, -5., 3.)

    frame = r @ O
    offset = np.column_stack((
        x+f*22+np.clip(opposition*reach, -5., 5.)*(1-f)-.18*w*(1-f)+dx*b*(1-f),
        y+19*f+sy*(1-f)+dy*b*(1-f),
        z-8*f-(15*b+depth*dv)*(1-f)))
    org = p + np.einsum('nij,nj->ni', frame, offset)
    A = frame @ rot(np.c_[roll+rx*(1-f)+13*f, pitch+ry*(1-f)-26*f, yaw+rz*(1-f)-21*f])
    pads = []

    def sphere(xx, yy, zz, radius):
        pos = (org + A[:, :, 0]*xx
               + A[:, :, 1]*np.broadcast_to(yy, (len(p),))[:, None]
               + A[:, :, 2]*np.broadcast_to(zz, (len(p),))[:, None])
        pads.append(np.c_[pos, np.full(len(p), radius)])

    s = spread*np.clip((80-distal)/46+(51-bend)/42, 0, 1.15)
    s2 = np.clip((sopen-bend)/20, 0, 1)
    for xx in [30, 10, -10, -30]:
        # Proximal and distal phalanges, opposing pads and heel of palm
        sphere(xx, 26-squeeze+30*s+18*s2, -8*s, 10)
        sphere(xx, 13+36*s+24*s2, -22+squeeze-6*s, 9)
        sphere(xx, -13-36*s-24*s2, -22+squeeze-6*s, 9)
        sphere(xx, 0, 24-squeeze+14*f+18*s2, 10)
        sphere(xx, -26+squeeze-25*s-18*s2, -8*f, 10)
    return np.stack(pads, axis=1), (org, A, q)


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-10)


def right(d, g, delay, x, y, z, op, th, spread, close, rx, ry, rz, sweep,
          drop, top, thcurl, span, ab, fl, ex):
    """The right hand has a broad thumb pad facing four independent fingertips."""
    p, r, q = hand(d, 'right', g, delay)
    org = p + r @ [x, y, z]
    ny = unit(np.array([-.47, -.21, .866]))
    nz = unit(np.cross([.45, .72, .4], ny))
    nx = np.cross(ny, nz)
    A = r @ rot([rx, ry, rz]) @ np.stack([nx, ny, nz], axis=1)
    # Approximate common component of digit sweep
    org = (org - A[:, :, 0]*(sweep*np.clip(q[:, 9]-30, -30, 35))[:, None]
           + A[:, :, 2]*(drop*np.clip(q[:, 4]-45, -15, 10))[:, None])
    pads = []

    def sphere(xx, yy, zz, radius):
        loc = np.stack(np.broadcast_arrays(xx, yy, zz), axis=1)
        pos = org + np.einsum('nij,nj->ni', A, loc)
        pads.append(np.c_[pos, np.full(len(p), radius)])

    # Abduction and extension raise the thumb out of the pinch plane
    t = np.clip(close*(68-q[:, 0])+.18*(q[:, 1]-54), -5, 40)
    u = np.clip(q[:, 1]-55, 0, 25)
    v = np.clip(55-q[:, 0], 0, 30)
    tu = .06*t+.24*v+.76*np.clip(v-3, 0, 19)+.20*u
    tv = -29-th-t+ab*(.81*u+.52*v)+.41*np.clip(v-3, 0, 21)+.32*u
    tw = top+thcurl*t-fl*(.91*u+.43*v)+.28*v-.45*u
    for a in [-span, span]:
        sphere(tu+a, tv, tw, 11.)
    tips = [(18, 24, 4, 49), (0, 28, -5, 54), (-18, 24, 6, 53), (-33, 17, -1, 39)]
    for j, (xx, yy, zz, nom) in enumerate(tips):
        bend = q[:, 4+j*2]
        curl = q[:, 5+j*2]
        s = np.clip((nom-bend)*spread+.12*([8, 0, 42, 73][j]-curl), -5, 40)
        sphere(xx+.2*s, yy+op+s, zz-.1*s-ex*.92*np.clip(s-10, 0, 18), 10.)
    return np.stack(pads, axis=1), (org, A, q)


lib=ctypes.CDLL(os.path.join(os.path.dirname(__file__),'physics.so'))
ptr=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
lib.simulate.argtypes=[ctypes.c_int,ctypes.c_double,ctypes.c_int,ptr,ptr,ctypes.c_int,ptr,ptr]
lib.simulate.restype=None

def run(d, init, lp=leftpar, rp=rightpar, c=phys, nsub=200, full=False, samples=1):
    """Drive the kinematic finger pads. Only the initial state and pad
    geometry/velocity are supplied to the rigid body integrator. It has no
    access to arm, digit or frame information beyond the sampling interval.
    """
    l, ld = left(d, **lp)
    r, rd = right(d, **rp)
    pads = np.concatenate((l, r), axis=1)
    t = d['t']
    count = nsub * (len(t)-1)
    stride = nsub // samples
    steps = np.linspace(t[0], t[-1], count+1)
    data = CubicSpline(t, pads)(steps) if count else pads
    res = np.empty((count//stride + 1, 21))
    dt = (t[-1] - t[0]) / max(count, 1)
    # Field order in phys is that of Params in physics.cpp
    params = np.array([c[name] for name in phys], dtype=np.float64)
    lib.simulate(count, dt, stride, params, np.ascontiguousarray(init, float),
                 pads.shape[1], np.ascontiguousarray(data), res)
    if not full:
        return res
    if samples > 1 and count:
        # Also draw the hands at points within the camera exposure.
        def interpolate(hand):
            p, a, q = hand
            ts = steps[::stride]
            pos = CubicSpline(t, p)(ts)
            rot = Rotation.from_matrix(CubicSpline(t, a)(ts)).as_matrix()
            pos[::samples] = p
            rot[::samples] = a
            return pos, rot, CubicSpline(t, q)(ts)
        dense = data[::stride]
        dense[::samples] = pads
        return res, (dense[:, :l.shape[1]], interpolate(ld),
                     dense[:, l.shape[1]:], interpolate(rd))
    return res, (l, ld, r, rd)
