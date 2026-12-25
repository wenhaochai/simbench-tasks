"""Physics of the scene in MuJoCo.

Bodies: table (plane), the T block (free rigid body, two boxes), the stick (vertical cylinder).
The stick is a very heavy body on two horizontal slide joints; every sub-step its joint position
and velocity are set from the recorded tip path (so MuJoCo sees its true velocity for friction).
The block moves only through contact forces: stick<->block (normal + Coulomb friction) and
table<->block (Coulomb friction at a grid of support points, gravity gives the normal load).
"""
import numpy as np, mujoco

PARAMS = dict(
    r=0.01167,          # stick radius (m)
    bx=-0.00594, by=0.00152,   # robot-frame -> camera/world-frame offset of the tip (m)
    mu_t=0.2085,       # block-table friction (mean over support points)
    mu_c=0.3771,       # stick-block friction
    mass=0.15,          # block mass (kg)
    comx=0.0, comy=0.00268,  # centre-of-mass offset from the uniform-density centroid, along the T axis (m)
    # friction weight of support point i: w ~ exp(rim*rho_i/rho_max) (+ optional terms, unused), mean 1
    rim=1.1527, rimx=0.0, rimy=0.0, wxx=0.0, wyy=0.0, wxy=0.0,
    lag=0.0,            # time shift of the robot record (s)
    dt=0.002, grid=0.02, solref=0.004, solref_t=0.004, solimp='0.95 0.99 0.001',
    zb=0.004,           # height of the stick end above the table (m)
    impratio=1.0, noslip=0,
)


def support_points(shape, grid):
    L, W, S, W2, h = shape[:5]

    def pts(x0, x1, y0, y1):
        nx = max(2, int(round((x1 - x0) / grid)) + 1); ny = max(2, int(round((y1 - y0) / grid)) + 1)
        xs = np.linspace(x0 + 0.002, x1 - 0.002, nx); ys = np.linspace(y0 + 0.002, y1 - 0.002, ny)
        return [(x, y) for x in xs for y in ys]
    return np.array(pts(-L / 2, L / 2, 0, W) + pts(-W2 / 2, W2 / 2, W, W + S))


def support_weights(sp, P):
    cg = sp.mean(0); rho = np.linalg.norm(sp - cg, axis=1); u = (sp - cg) / rho.max()
    w = np.exp(P['rim'] * rho / rho.max() + P['rimx'] * u[:, 0] + P['rimy'] * u[:, 1]
               + P['wxx'] * u[:, 0] ** 2 + P['wyy'] * u[:, 1] ** 2 + P['wxy'] * u[:, 0] * u[:, 1])
    return w / w.mean()


def build_xml(shape, P):
    L, W, S, W2, h = shape[:5]
    mt, mc = P['mu_t'], P['mu_c']
    sp = support_points(shape, P['grid']); wi = support_weights(sp, P)
    a1 = L * W; a2 = W2 * S; m = P['mass']; m1 = m * a1 / (a1 + a2); m2 = m - m1
    c1 = np.array([0, W / 2]); c2 = np.array([0, W + S / 2]); com = (m1 * c1 + m2 * c2) / m
    I = m1 * (L ** 2 + W ** 2) / 12 + m1 * np.sum((c1 - com) ** 2) + m2 * (W2 ** 2 + S ** 2) / 12 + m2 * np.sum((c2 - com) ** 2)
    com = com + np.array([P['comx'], P['comy']])
    Ixx = Iyy = I / 2 + m * h * h / 12
    sup = ''.join(f'<geom name="s{i}" type="sphere" size="0.001" pos="{x} {y} 0.001" contype="1" conaffinity="0" density="0" rgba="0 0 0 0"/>'
                  for i, (x, y) in enumerate(sp))
    cp = f'solref="{P["solref"]} 1" solimp="{P["solimp"]}"'
    tp = f'solref="{P["solref_t"]} 1" solimp="{P["solimp"]}"'
    pairs = ''.join(f'<pair geom1="table" geom2="s{i}" friction="{mt * wi[i]} {mt * wi[i]} 0.0001 0.0001 0.0001" {tp}/>' for i in range(len(sp)))
    return f'''<mujoco>
<option timestep="{P['dt']}" cone="elliptic" integrator="implicitfast" gravity="0 0 -9.81" impratio="{P['impratio']}" noslip_iterations="{P['noslip']}"/>
<worldbody>
<geom name="table" type="plane" size="2 2 0.01" contype="1" conaffinity="1"/>
<body name="T"><freejoint name="Tj"/>
<inertial pos="{com[0]} {com[1]} {h / 2}" mass="{m}" diaginertia="{Ixx} {Iyy} {I}"/>
<geom name="bar" type="box" pos="0 {W / 2} {h / 2}" size="{L / 2} {W / 2} {h / 2}" contype="2" conaffinity="2" density="0"/>
<geom name="stem" type="box" pos="0 {W + S / 2} {h / 2}" size="{W2 / 2} {S / 2} {h / 2}" contype="2" conaffinity="2" density="0"/>
{sup}</body>
<body name="stick" pos="0 0 {P['zb']}"><joint name="sx" type="slide" axis="1 0 0"/><joint name="sy" type="slide" axis="0 1 0"/>
<inertial pos="0 0 0" mass="1000" diaginertia="1 1 1"/>
<geom name="stickg" type="cylinder" size="{P['r']} 0.06" pos="0 0 0.06" contype="2" conaffinity="2" density="0"/></body>
</worldbody>
<contact>
<pair geom1="stickg" geom2="bar" friction="{mc} {mc} 0.001 0.0001 0.0001" {cp}/>
<pair geom1="stickg" geom2="stem" friction="{mc} {mc} 0.001 0.0001 0.0001" {cp}/>
{pairs}
</contact>
</mujoco>'''


def tip_path(t, tip, P):
    tip = np.asarray(tip, float) + np.array([P['bx'], P['by']])
    t = np.asarray(t, float) - P['lag']
    return lambda s: np.array([np.interp(s, t, tip[:, 0]), np.interp(s, t, tip[:, 1])])


class Sim:
    def __init__(self, shape, params=None):
        P = dict(PARAMS); P.update(params or {}); self.P = P
        self.m = mujoco.MjModel.from_xml_string(build_xml(shape, P)); self.d = mujoco.MjData(self.m)

    def pose(self):
        d = self.d; q = d.qpos[3:7]
        yaw = np.arctan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))
        return np.array([d.qpos[0], d.qpos[1], yaw])

    def run(self, pose0, t, tip, k0=0, n=None, full=False):
        """simulate from pose0 at frame k0 for n frames; returns poses (n+1,3) [and full 3D states]."""
        P = self.P; m, d = self.m, self.d
        mujoco.mj_resetData(m, d)
        th = pose0[2]
        d.qpos[:3] = [pose0[0], pose0[1], 0.0]; d.qpos[3:7] = [np.cos(th / 2), 0, 0, np.sin(th / 2)]
        path = tip_path(t, tip, P)
        if n is None: n = len(t) - 1 - k0
        d.qpos[7:9] = path(t[k0]); d.qvel[:] = 0
        mujoco.mj_forward(m, d)
        out = [np.array(pose0, float)]; states = [(d.qpos[:7].copy(), d.qpos[7:9].copy())]
        for k in range(k0 + 1, k0 + n + 1):
            nsub = max(1, int(round((t[k] - t[k - 1]) / P['dt'])))
            dtk = (t[k] - t[k - 1]) / nsub
            for j in range(nsub):
                ta = t[k - 1] + j * dtk
                pa = path(ta); pb = path(ta + dtk)
                d.qpos[7:9] = pa; d.qvel[6:8] = (pb - pa) / dtk   # prescribed robot motion
                mujoco.mj_step(m, d)
            out.append(self.pose()); states.append((d.qpos[:7].copy(), d.qpos[7:9].copy()))
        out = np.array(out); out[:, 2] = pose0[2] + np.unwrap(out[:, 2] - pose0[2])
        return (out, states) if full else out
