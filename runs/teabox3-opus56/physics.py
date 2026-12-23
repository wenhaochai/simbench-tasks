"""MuJoCo model of table, tea box (free body), hinged door, strap handle and the arm.
Only the arm joints are driven (from robot.npz). Everything else moves by contact,
friction, gravity and the inner forces of box and strap."""
import numpy as np, mujoco
from scipy.spatial.transform import Rotation as Rot
from scene import *
NSEG = 4
def mjcf(p, pose):
    W, H, D, dB, dT = p['W'], p['H'], p['D'], p['dB'], p['dT']; M = p['M']
    q = Rot.from_euler('z', pose[2]).as_quat(); quat = f'{q[3]} 0 0 {q[2]}'
    def bx(a, b, extra=''):
        a, b = np.array(a), np.array(b); c, s = (a+b)/2, (b-a)/2
        return f'<geom type="box" pos="{c[0]} {c[1]} {c[2]}" size="{s[0]} {s[1]} {s[2]}" {extra}/>'
    I = np.array([H*H+D*D, W*W+H*H, W*W+D*D])/12*M*1.2
    dh, dd, md = dT-dB, .07, p['md']
    Id = np.array([dh**2+dd**2, W*W+dh**2, W*W+dd**2])/12*md
    c = 'contype="2" conaffinity="4"'                      # box and door: touched by the jaws
    ls = p['hl']/NSEG; r = p['hr']; strap = ''; end = ''
    for i in range(NSEG):
        pos = f'{W/2+p["hx"]} {p["rec"]} {p["hz"]}' if i == 0 else f'0 {-ls} 0'
        kk = p['hk']; ref = p['hdroop'] if i == 0 else p['hcurl']
        strap += (f'<body name="s{i}" pos="{pos}"><joint name="sx{i}" axis="1 0 0" stiffness="{kk}" springref="{ref}" damping="{p["hd"]}" armature="2e-6" range="-1.7 1.7" limited="true"/>'
                  f'<joint name="sz{i}" axis="0 0 1" stiffness="{kk}" damping="{p["hd"]}" armature="2e-6" range="-1.2 1.2" limited="true"/>'
                  f'<geom type="capsule" fromto="0 0 0 0 {-ls} 0" size="{r}" mass="0.0015" contype="8" conaffinity="4" friction="{p["mug"]} 0.004 0.0001" condim="4" priority="2" solref="0.004 1"/>')
        end += '</body>'
    # jaws: pads along the last part of each finger
    ht, wp, lp = p['ht'], p['wp'], p['lp']
    jaw = f'contype="4" conaffinity="10" friction="{p["muj"]} 0.004 0.0001" condim="4" solref="0.004 1"'
    ang = p['k0']*DEG-p['tilt']                             # M pad is parallel to F pad when closed
    ca, sa = np.cos(ang), np.sin(ang)
    mt = np.array([p['yM']-ht*0, p['zM'], p['LM']]); md_ = np.array([-sa, 0, ca])
    mc = mt-md_*lp/2; ftip = np.array([p['yF']+p['gap'], p['zF'], p['LF']])
    fc = ftip-np.array([0,0,lp/2])
    arm = 'armature="1000" damping="0"'
    return f'''<mujoco><option timestep="{p['dt']}" integrator="implicitfast" cone="elliptic" impratio="10" noslip_iterations="3" gravity="0 0 -9.81"/>
<compiler angle="radian" autolimits="false"/><size memory="20M"/>
<default><geom solref="0.006 1" solimp="0.9 0.98 0.001"/></default>
<worldbody>
<geom name="table" type="plane" pos="0 0 {p['zt']}" size="3 3 .1" contype="1" conaffinity="1" friction="{p['mub']} 0.003 0.0001"/>
<body name="b0" gravcomp="1"><joint name="a0" axis="0 0 1" {arm}/><inertial pos="0 0 0" mass="1" diaginertia=".01 .01 .01"/>
<body name="b1" pos="{p['r0']} 0 0" gravcomp="1"><joint name="a1" axis="0 1 0" {arm}/><inertial pos="0 0 0" mass="1" diaginertia=".01 .01 .01"/>
<body name="b2" pos="0 0 {L1}" gravcomp="1"><joint name="a2" axis="0 1 0" {arm}/><inertial pos="0 0 0" mass="1" diaginertia=".01 .01 .01"/>
<body name="b3" pos="0 0 {p['L2']}" gravcomp="1"><joint name="a3" axis="0 1 0" {arm}/><inertial pos="0 0 0" mass="1" diaginertia=".01 .01 .01"/>
<body name="hand" pos="{p['xr']} {p['yr']} 0" gravcomp="1"><joint name="a4" axis="0 0 1" {arm}/><inertial pos="0 0 0" mass="1" diaginertia=".01 .01 .01"/>
<geom type="box" pos="{fc[0]+ht} {fc[1]} {fc[2]}" size="{ht} {wp} {lp/2}" {jaw}/>
<geom type="capsule" fromto="{ftip[0]+ht} {ftip[1]} {ftip[2]} {p['yF']-.01} {p['zF']} {p['LF']-.07}" size="{ht}" {jaw}/>
<body name="servo" pos="{p['yh']} 0 {p['Lh']}" gravcomp="1"><joint name="a5" axis="0 1 0" {arm}/><inertial pos="0 0 0" mass="1" diaginertia=".01 .01 .01"/>
<body name="jaw" gravcomp="1"><joint name="flex" axis="0 1 0" stiffness="{p['kf']}" damping="{p['df']}" armature="0.0004"/><inertial pos="0 0 .04" mass=".03" diaginertia="3e-5 3e-5 3e-5"/>
<geom type="box" pos="{mc[0]-ht*ca} {mc[1]} {mc[2]-ht*sa}" euler="0 {-ang} 0" size="{ht} {wp} {lp/2}" {jaw}/>
<geom type="capsule" fromto="{mt[0]-ht*ca} {mt[1]} {mt[2]-ht*sa} {mt[0]*.5-ht} {mt[1]} {mt[2]-.06}" size="{ht}" {jaw}/>
</body></body></body></body></body></body></body>
<body name="box" pos="{pose[0]} {pose[1]} {p['zt']}" quat="{quat}"><freejoint/>
<inertial pos="{W/2+p['cx']} {p['cy']} {p['cz']}" mass="{M}" diaginertia="{I[0]} {I[1]} {I[2]}"/>
{''.join(f'<geom type="sphere" size=".002" pos="{x} {y} .002" contype="1" conaffinity="1" friction="{p["mub"]} 0.003 0.0001"/>' for x in (p['cor'], W-p['cor']) for y in (p['cor'], D-.003))}
{bx((0,0,0),(W,D,dB),c)}{bx((0,0,dT+.001),(W,D,H),c)}{bx((0,D*.6,dB),(W,D,dT),c)}
<body name="door" pos="0 {p['HY']} {p['HZ']}"><joint name="door" axis="1 0 0" range="0 {p['amax']}" limited="true" damping="{p['ddamp']}" frictionloss="{p['dfric']}" solreflimit="0.02 1"/>
<inertial pos="{W/2} {p['dcy']} {p['dcz']}" mass="{md}" diaginertia="{Id[0]} {Id[1]} {Id[2]}"/>
<geom type="box" pos="{W/2} {p['rec']+p['T']/2-p['HY']} {(dB+dT)/2-p['HZ']}" size="{W/2-p['m']} {p['T']/2} {(dT-dB)/2}" {c} friction="0.3 .003 .0001"/>
<body pos="0 {-p['HY']} {-p['HZ']}">{strap}{end}</body></body></body>
</worldbody></mujoco>'''
BODIES = ['b0','b1','b2','b3','hand','servo','jaw','box','door']+[f's{i}' for i in range(NSEG)]
def simulate(p, pose, t, J, log=None):
    """returns pos (n,b,3), mat (n,b,3,3) of BODIES at the frame times, and the door angle"""
    m = mujoco.MjModel.from_xml_string(mjcf(p, pose)); d = mujoco.MjData(m)
    Q = joint_angles(p, J); t = np.asarray(t, float)-t[0]; lag = p['lag']*.1       # the camera lags the recorded joints
    ja = [m.joint(f'a{i}') for i in range(6)]; qa = np.array([j.qposadr[0] for j in ja]); va = np.array([j.dofadr[0] for j in ja])
    dq, dv = m.joint('door').qposadr[0], m.joint('door').dofadr[0]; ids = [m.body(b).id for b in BODIES]
    ts = np.arange(int(round(t[-1]/p['dt']))+2)*p['dt']; grid = np.array([np.interp(ts+lag, t, Q[:,k]) for k in range(6)]).T
    vel = np.gradient(grid, p['dt'], axis=0); w = max(1, int(.03/p['dt'])); ker = np.ones(w)/w
    vel = np.array([np.convolve(np.pad(vel[:,k], w, mode='edge'), ker, 'same')[w:-w] for k in range(6)]).T
    for i in range(NSEG): d.qpos[m.joint(f'sx{i}').qposadr[0]] = p['hdroop'] if i == 0 else p['hcurl']      # strap at rest
    d.qpos[qa] = grid[0]; mujoco.mj_forward(m, d)
    frame = np.round(t/p['dt']).astype(int); P = np.zeros((len(t), len(ids), 3)); R = np.zeros((len(t), len(ids), 3, 3)); A = np.zeros(len(t)); k = 0
    for i in range(len(ts)):
        d.qpos[qa] = grid[i]; d.qvel[va] = vel[i]
        while k < len(t) and frame[k] <= i:
            mujoco.mj_kinematics(m, d); P[k] = d.xpos[ids]; R[k] = d.xmat[ids].reshape(-1,3,3); A[k] = d.qpos[dq]
            if log is not None: log.append((k, A[k], *P[k,7], d.ncon, abs(d.qpos[m.joint('flex').qposadr[0]])*p['kf']/.08))
            k += 1
        # latch: the closed door sticks in its frame; a force between door and box only
        d.qfrc_applied[dv] = -p['latch']*np.exp(-(max(d.qpos[dq], 0)/p['lw'])**2)*(d.qpos[dq] > 0)
        mujoco.mj_step(m, d)
        if k >= len(t): break
    return P, R, A
