"""Geometry, camera and model constants of the scene, and the MuJoCo model built from them.
World frame = base frame of the arm (z up, metres)."""
import numpy as np

# ---------------------------------------------------------------- camera (bundle-adjusted on gripper features of the dev videos)
CAM = dict(f=374.88, cx=308.77, cy=178.73, rvec=[2.3923, -0.8552, 0.1550], t=[0.3565, -0.5444, 1.2075])
# The image of frame k shows the scene LAG[k % 4] seconds away from t[k] of the robot log (camera latency + 10 Hz resampling).
LAG = np.array([-0.247, -0.179, -0.227, -0.230])

# ---------------------------------------------------------------- fitted geometry
P = dict(
    zt=.003,                         # height of the mat
    # mug: outer radius top / bottom, height, bottom fillet, wall, handle reach, top bar below rim, crossbar below rim, lean, widths, low end
    rt=.0429, rb=.0410, h=.0946, rf=.0215, tw=.0025, hx=.0294, hzt=.0066, hzc=.0497, d1=.0076, wt=.0252, wm=.0300, hze=.0172, hth=.003,
    mass=.075,
    # tree: half plate a,b, plate thickness, pole offset, pole half width, branch radius, 4 x (height, azimuth, elevation, length)
    tree=[.0788, .0826, .0130, -.0011, .0007, .0121, .0124, .0047],
    branches=[(.1432, 3.188, .454, .1132), (.2209, -1.599, .260, .1037), (.1451, -.117, .440, .1005), (.3053, 3.148, .410, .1074)],
    # fingers (flange frame): closing plane offset and tilt, half width, face start / knuckles / tip
    xc=.00315, tiltf=.08275, yc=.0034, fw=.0125, zf=(.100, .122, .175, .227),
    k1=79, k2=19.8, dmp=.02627, squeeze=.00024,
    # contact
    mu_f=.39346, mu_g=.35745, mu_w=.52307, mu_t=.42888, tor=.004, dt=.001,
)

UR = dict(A=[0, -.425, -.39225, 0, 0, 0], D=[.089159, 0, 0, .10915, .09465, .0823], AL=[np.pi/2, 0, 0, np.pi/2, -np.pi/2, 0])


def dh(i, q):
    c, s, ca, sa = np.cos(q), np.sin(q), np.cos(UR['AL'][i]), np.sin(UR['AL'][i])
    return np.array([[c, -s*ca, s*sa, UR['A'][i]*c], [s, c*ca, -c*sa, UR['A'][i]*s], [0, sa, ca, UR['D'][i]], [0, 0, 0, 1.]])


def quat(R):
    """rotation matrix -> (w,x,y,z)"""
    q = np.empty(4)
    t = np.trace(R)
    if t > 0:
        s = np.sqrt(t+1)*2
        q[:] = .25*s, (R[2, 1]-R[1, 2])/s, (R[0, 2]-R[2, 0])/s, (R[1, 0]-R[0, 1])/s
    else:
        i = int(np.argmax(np.diag(R))); j, k = (i+1) % 3, (i+2) % 3
        s = np.sqrt(max(R[i, i]-R[j, j]-R[k, k]+1, 1e-12))*2
        q[0] = (R[k, j]-R[j, k])/s; q[1+i] = .25*s; q[1+j] = (R[j, i]+R[i, j])/s; q[1+k] = (R[k, i]+R[i, k])/s
    return q/np.linalg.norm(q)


def rotz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])


def roty(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def pose_rot(pose):
    """rotation of a pose (x, y, yaw[, tilt about x, tilt about y]) on the mat"""
    R = rotz(pose[2])
    if len(pose) > 3:
        c, s = np.cos(pose[3]), np.sin(pose[3]); R = roty(pose[4])@np.array([[1, 0, 0], [0, c, -s], [0, s, c]])@R
    return R


# ---------------------------------------------------------------- mug outline
def mug_radius(p, z):
    r = p['rb']+(p['rt']-p['rb'])*z/p['h']
    if z < p['rf']:
        r -= p['rf']-np.sqrt(max(p['rf']**2-(p['rf']-z)**2, 0))
    return r


def handle_path(p):
    """centre line of the strap in the mug's x-z plane with widths: list of ((x,z),(x,z),w0,w1)"""
    hth = p['hth']; xo = p['rt']+p['hx']-hth/2; zt = p['h']-p['hzt']-hth/2; zc = p['h']-p['hzc']; d1 = p['d1']; wt, wm, hze = p['wt'], p['wm'], p['hze']
    out = [((mug_radius(p, zt)-.0015, zt), (xo+hth/2, zt), wt, wt), ((xo, zt), (xo-d1, zc), wt, wm), ((mug_radius(p, zc)-.0015, zc), (xo-d1, zc), wm*.8, wm*.8)]
    b = np.array([xo-d1, zc]); e = np.array([mug_radius(p, max(hze, p['rf']))+.0005, hze])
    m = np.array([xo-d1-d1/max(p['hzc']-p['hzt'], .01)*(zc-hze)*.4, zc-(zc-hze)*.45])
    T = np.linspace(0, 1, 5); C = [(1-t)**2*b+2*t*(1-t)*m+t*t*e for t in T]; W = np.linspace(wm, wm*.6, 5)
    out += [(tuple(C[i]), tuple(C[i+1]), W[i], W[i+1]) for i in range(4)]
    return out


# ---------------------------------------------------------------- MuJoCo model (collision geometry only)
def f(x):
    return ' '.join('%.6g' % v for v in np.ravel(x))


def build_xml(p, tree_pose, mug_pose):
    zt = p['zt']; x = []
    a = x.append
    a(f'<mujoco model="mug_tree"><compiler angle="radian" autolimits="true"/>'
      f'<option timestep="{p["dt"]}" gravity="0 0 -9.81" cone="elliptic" impratio="10" integrator="implicitfast" iterations="60" tolerance="1e-10" noslip_iterations="4"/>'
      f'<size memory="64M"/>'
      f'<default><geom solref="0.004 1" solimp="0.92 0.98 0.0008" condim="4" contype="1" conaffinity="3"/><default class="robot"><geom contype="2" conaffinity="0"/></default></default>')
    # rounded bottom of the mug as one convex piece
    zb = .014; V = []
    for z in np.linspace(0, zb, 5):
        r = mug_radius(p, z)
        for t in np.linspace(0, 2*np.pi, 32, endpoint=False):
            V.append([r*np.cos(t), r*np.sin(t), z])
    a(f'<asset><mesh name="bottom" vertex="{f(V)}"/></asset>')
    a('<worldbody>')
    a(f'<geom name="mat" type="plane" size="3 3 .1" pos="0 0 {zt}" friction="{p["mu_t"]} {p["tor"]} .0001" priority="1" solref="0.008 1"/>')
    # --- tree (heavy, stands still)
    tx, ty = tree_pose[:2]; ha, hb, tb, ox, oy, pa, pb, rbr = p['tree']; fw = f'friction="{p["mu_w"]} .001 .0001" priority="2"'
    a(f'<body name="tree" pos="{tx} {ty} {zt}" quat="{f(quat(pose_rot(tree_pose)))}">')
    a(f'<geom name="plate" type="box" size="{ha} {hb} {tb/2}" pos="0 0 {tb/2}" {fw}/>')
    a(f'<geom name="pole" type="box" size="{pa} {pb} .2" pos="{ox} {oy} {.2+tb}" {fw}/>')
    for i, (h, az, el, L) in enumerate(p['branches']):
        d = np.array([np.cos(az)*np.cos(el), np.sin(az)*np.cos(el), np.sin(el)]); o = np.array([ox, oy, h])
        a(f'<geom name="branch{i}" type="capsule" size="{rbr}" fromto="{f(o)} {f(o+d*(L-rbr*.6))}" {fw}/>')
    a('</body>')
    # --- mug
    mx, my, myaw = mug_pose
    a(f'<body name="mug" pos="{mx} {my} {zt+.0002}" quat="{f(quat(rotz(myaw)))}"><freejoint name="mug"/>')
    n = 32; hw = .5*(p['h']-zb); area_wall = 2*np.pi*p['rt']*(p['h']-zb); area_bot = np.pi*p['rb']**2*1.35; hp = handle_path(p)
    area_h = sum(np.hypot(q[0]-s[0], q[1]-s[1])*(w0+w1)/2 for s, q, w0, w1 in hp)*p['hth']/p['tw']; rho = p['mass']/(area_wall+area_bot+area_h)
    for i in range(n):
        t = 2*np.pi*(i+.5)/n; r = .5*(p['rt']+mug_radius(p, zb+.004))-p['tw']/2
        a(f'<geom name="wall{i}" type="box" size="{p["tw"]/2} {np.tan(np.pi/n)*(r+p["tw"]/2)} {hw}" pos="{f([r*np.cos(t), r*np.sin(t), zb+hw])}" quat="{f(quat(rotz(t)))}" mass="{rho*area_wall/n}"/>')
    a(f'<geom name="bottom" type="mesh" mesh="bottom" mass="0"/>')
    a(f'<geom name="botmass" type="cylinder" size="{p["rb"]*.9} .0015" pos="0 0 .003" mass="{rho*area_bot}" contype="0" conaffinity="0"/>')
    for i, (s, q, w0, w1) in enumerate(hp):
        s, q = np.array(s), np.array(q); d = q-s; L = np.hypot(*d); c = (s+q)/2; ang = np.arctan2(d[0], d[1])   # strap runs along local z
        a(f'<geom name="handle{i}" type="box" size="{p["hth"]/2} {(w0+w1)/4} {L/2+.0005}" pos="{c[0]} 0 {c[1]}" quat="{f(quat(roty(ang)))}" mass="{rho*L*(w0+w1)/2*p["hth"]/p["tw"]}"/>')
    a('</body>')
    # --- arm (kinematic, driven by the recorded joints) and gripper
    nl = 0
    T = np.eye(4)
    big = '<inertial pos="0 0 0" mass="5" diaginertia=".1 .1 .1"/>'
    for i in range(6):
        # joint i turns about z of frame i; the child frame i+1 is a fixed DH offset behind it
        R = T[:3, :3]
        a(f'<body name="arm{i}" pos="{f(T[:3, 3])}" quat="{f(quat(R))}" gravcomp="1">{big}<joint name="q{i}" type="hinge" axis="0 0 1" armature="1e5"/>')
        T = dh(i, 0.); nl += 1
    a(f'<body name="flange" pos="{f(T[:3, 3])}" quat="{f(quat(T[:3, :3]))}">')
    z0, z1, z2, z3 = p['zf']; fric = f'friction="{p["mu_f"]} {p["tor"]} .0001" priority="3"'; fw = p['fw']
    a(f'<geom class="robot" name="palm" type="box" size=".073 .025 .036" pos=".004 0 .040"/>')
    a(f'<body name="fingers" pos="{p["xc"]} {p["yc"]} .2" quat="{f(quat(roty(p["tiltf"])))}"><body name="fingers0" pos="0 0 -.2">')
    for name, s in (('A', 1), ('B', -1)):
        fric = f'friction="{p["mu_f"] if s > 0 else p["mu_g"]} {p["tor"]} .0001" priority="3"'
        th = [.030, .022, .010, .005]                    # finger thickness at the four heights
        a(f'<body name="finger{name}" gravcomp="1">{big}<joint name="slide{name}" type="slide" axis="{s} 0 0" armature="1e5"/>')
        a(f'<geom class="robot" name="mount{name}" type="box" size=".016 .0145 .0165" pos="{s*.0165} 0 .1015"/>')
        a(f'<geom class="robot" name="pad{name}0" type="box" size="{th[0]/2} {fw} {(z1-z0)/2}" pos="{s*th[0]/2} 0 {(z0+z1)/2}" {fric}/>')
        # two flexible phalanges: hinge axes along y, spring-damper = bending of the soft finger
        a(f'<body name="ph{name}1" pos="{s*.004} 0 {z1}" gravcomp="1"><joint name="flex{name}1" type="hinge" axis="0 1 0" stiffness="{p["k1"]}" damping="{p["dmp"]}" armature="2e-5" range="-.6 .6"/>')
        a(f'<geom class="robot" name="pad{name}1" type="box" size="{th[1]/2} {fw} {(z2-z1)/2}" pos="{s*(th[1]/2-.004)} 0 {(z2-z1)/2}" mass=".02" {fric}/>')
        a(f'<body name="ph{name}2" pos="0 0 {z2-z1}" gravcomp="1"><joint name="flex{name}2" type="hinge" axis="0 1 0" stiffness="{p["k2"]}" damping="{p["dmp"]*.5}" armature="1e-5" range="-.8 .8"/>')
        a(f'<geom class="robot" name="pad{name}2" type="box" size="{th[2]/2} {fw} {(z3-z2)/2}" pos="{s*(th[2]/2-.004)} 0 {(z3-z2)/2}" mass=".01" {fric}/>')
        a('</body></body></body>')
    a('</body></body>')
    a('</body>'+'</body>'*nl)
    a('</worldbody></mujoco>')
    return '\n'.join(x)
