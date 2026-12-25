"""MuJoCo model in robot position units (approximately decimetres)."""
import numpy as np
import mujoco as mj
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation, RotationSpline

TOP = 0.39
HOB = 0.455
HEIGHT = 0.555
SINK = (4.19, 6.36, 1.68, 3.85)
FLOOR = -0.29


def nums(v):
    return ' '.join(f'{a:.8g}' for a in v)


def quat(r):
    return nums(np.roll(r.as_quat(), 1))


def finger_rot(yaw=-.07, tilt=.36):
    return Rotation.from_euler('zx', [yaw, tilt])


def xml(pos, angle, dt=.001, mu=1.4, roll=.1, thick=.05, imp=100, stiff=.004,
        table=.35, width=.1, depth=.185, length=.35, tmu=.16, rad=.053,
        yaw=-.07, tilt=.36, parts=32, floor=FLOOR, sink_mu=.35, rotating=False, **kw):
    def box(center, dims, rot=Rotation.identity(), extra=''):
        return (f'<geom type="box" pos="{nums(center)}" size="{nums(np.array(dims)*.5)}" '
                f'quat="{quat(rot)}" {extra}/>')

    def slab(x1, x2, y1, y2, z, extra=''):
        return box([(x2+x1)*.5, (y1+y2)*.5, z-1], [x2-x1, y2-y1, 2], extra=extra)

    l, r, b, t = SINK
    kitchen = ''.join([
        slab(.30,l,1.07,4.86,TOP), slab(r,6.88,1.07,4.86,TOP),
        slab(l,r,1.07,b,TOP), slab(l,r,t,4.86,TOP),
        slab(l,r,b,t,floor, f'priority="1" friction="{sink_mu} .003 .001"'),
        slab(.77,2.85,1.50,4.46,HOB), box([.32,3.775,1.85],[.169,2.18,3.12]),
        box([3.56,4.97,.6],[16,.18,12]), slab(-20,24,-15,15,-3.65)
    ])

    # Local origin of the rigid pot at the bottom centre. Leave the inside
    # accessible to a finger by using a ring of individual thin sloped staves.
    pot = '<geom type="cylinder" size="0.532 0.032" pos="0 0 .032"/>'
    for a in np.arange(parts)*np.pi*2/parts:
        rot = Rotation.from_euler('z', a)
        pot += box(rot.apply([.575-thick/2,0,.292]), [thick,1.17*np.tan(np.pi/parts),.522],
                   rot * Rotation.from_euler('y',.073))
    for a in [0,np.pi]:
        pot += box([.654*np.cos(a),0,.47], [.165,.31,.125])
    pot = pot.replace('<geom ', '<geom contype="2" conaffinity="1" ')

    # Each driven fingertip has a flat high-friction inner pad, harder back
    # and rounded toe. The collision bits permit pot/robot and pot/set only.
    hand = ''
    R = finger_rot(yaw,tilt)
    joints = ('<freejoint/>' if rotating else
              '<joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 1 0"/>'
              '<joint type="slide" axis="0 0 1"/>')
    for f in [-1,1]:
        shape = box(R.apply([-f*.032,0,rad*.62]), [width-.064,depth,length-rad*1.24],
                    R,'class="finger"')
        shape += box(R.apply([f*.015,0,rad*.75]), [width-.03,depth,length-rad*1.5],
                     R,'class="outer"')
        for offset in [-1,0,1]:
            toe = R.apply([0,offset*(depth*.5-rad),-.5*length+rad])
            shape += f'<geom type="sphere" class="outer" pos="{nums(toe)}" size="{rad}"/>'
        hand += f'''<body gravcomp="1">{joints}
            <inertial pos="0 0 0" mass=".055" diaginertia="1 1 1"/>{shape}</body>'''

    return f'''<mujoco>
      <option timestep="{dt}" gravity="0 0 -98.1" cone="elliptic" impratio="{imp}"
              iterations="40" tolerance="1e-10"/>
      <default>
        <geom solref="0.004 1" solimp=".9 .95 .001" friction="{table} .002 .001" contype="1" conaffinity="2"/>
        <default class="outer"><geom priority="1" friction="{tmu} .001 .001"/></default>
        <default class="finger"><geom solref="{stiff} 1" solimp=".85 .94 .004"
               friction="{mu} .12 {roll}" priority="2" condim="6"/></default>
      </default>
      <worldbody>{kitchen}
        <body name="vessel" pos="{nums(pos)}" quat="{quat(Rotation.from_euler('z',angle))}">
          <freejoint/>
          <inertial pos="0 0 .235" mass=".1" diaginertia=".016 .016 .026"/>
          {pot}
        </body>
        {hand}
      </worldbody></mujoco>'''


def commands(t,state):
    # Timing/smoothing kernel fitted against the observed motion of the palm.
    x = state[:,[0,1,2,6]].astype(float)
    x[1:-1,:3] = .26*x[:-2,:3] + .59*x[1:-1,:3] + .15*x[2:,:3]
    # Angles look like RPY in hundreds of degrees, with pi wrap and jitter.
    # Work relative to the nominal pose used in extrinsic calibration.
    angles = np.round(state[:,3:6].astype(float)*100,1)
    nominal = Rotation.from_euler('xyz',[180,-20,90],degrees=True)
    delta = Rotation.from_euler('xyz',angles,degrees=True)*nominal.inv()
    if np.max(delta.magnitude()) > 1.e-4:
        x = np.column_stack((x,delta.as_rotvec()))
    return x


def fingers(x,fx=.027,fy=.35,fz=-.432,yaw=-.07,tilt=.36,width=.1,gap=.11,**kw):
    mid = x[:,:3]+[fx,fy,fz]
    direction = finger_rot(yaw,tilt).apply([1,0,0])
    if x.shape[1]>4:
        direction = Rotation.from_rotvec(x[:,4:]).apply(direction)
    half = (width+gap*x[:,3:4].clip(0))*.5*direction
    return np.concatenate([mid-half,mid+half],axis=-1)


def run(t,state,pos,angle,dt=.001,**cfg):
    """Integrate once. Only the two robot bodies have external drives."""
    t = np.rint((t-t[0])*1.e6).astype(int)*.000001
    x = commands(t,state)
    rotating = x.shape[1] > 4
    model = mj.MjModel.from_xml_string(xml(pos,angle,dt,rotating=rotating,**cfg))
    data = mj.MjData(model)
    steps = np.round(t/dt).astype(int)
    f = fingers(x,**cfg)
    if len(t) == 1:
        return np.concatenate([data.qpos[:7],f[0]])[None,:]
    curve = CubicSpline(t,f)
    time = np.arange(steps[-1]+1)*dt
    q = curve(time)
    v = curve(time,1)

    # PD servo, allowing the pads to deflect in response to reaction forces.
    kp = np.tile([cfg.get('kp',8000), cfg.get('ky',4500), cfg.get('kz',2500)],2)
    kd = np.sqrt(.055*kp)*1.55
    target = kp*q+kd*v
    # Saturation bounds stored elastic energy when a tip hits the top of the rim.
    zlimit = 110.
    limit = np.tile([780.,320.,zlimit],2)
    if rotating:
        orientation = RotationSpline(t,Rotation.from_rotvec(x[:,4:]))
        rot = np.roll(orientation(time).as_quat(),1,axis=1)
        omega = orientation(time,1)
        loc = np.r_[7:10,14:17]
        vel = np.r_[6:9,12:15]
    else:
        # For the fixed orientation recordings the joints are simply XYZ slides.
        loc = slice(7,None)
        vel = slice(6,None)
    data.qpos[loc] = q[0]
    data.qvel[vel] = v[0]
    result = []
    index = 0
    for end in steps:
        while index < end:
            if rotating:
                data.qpos[10:14] = data.qpos[17:21] = rot[index]
                data.qvel[9:12] = data.qvel[15:18] = omega[index]
            force = target[index] - kp*data.qpos[loc] - kd*data.qvel[vel]
            data.qfrc_applied[vel] = np.maximum(-limit,np.minimum(limit,force))
            mj.mj_step(model,data)
            index += 1
        result.append(np.concatenate([data.qpos[:7],data.qpos[loc]]))
    return np.array(result)
