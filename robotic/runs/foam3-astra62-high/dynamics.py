"""Free-body dynamics of a foam insert between two prescribed-motion arms."""
from ctypes import CDLL, c_int, c_void_p

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from scene import ROOT


native = CDLL(str(ROOT / 'dyn.so'))
native.rigid.argtypes = [c_void_p, c_void_p, c_int, c_void_p, c_void_p,
                         c_void_p, c_int, c_void_p, c_void_p]
native.rigid.restype = None


def numbers(vector):
    return ' '.join('%.8g' % value for value in np.asarray(vector).ravel())


def support_hull(dimensions, inset, rise):
    """The support function of the molded outside, including its rounded heel."""
    width, length, height = dimensions
    radius = .0035
    points = []
    for side in (-1, 1):
        for end in (-1, 1):
            y = end * (length / 2 - radius)
            for angle in np.linspace(0, np.pi / 2, 9):
                x = width / 2 - inset + inset * np.sin(angle)
                z = rise * (1 - np.cos(angle))
                points.append([side * x, y, z])
            points.extend([[side * (width / 2 - radius), y, height],
                           [side * width / 2, y, height - radius]])
    return points


def make_model(boxes, dimensions, c):
    """Intersect the concave tray sections with hands, and its hull with the desk."""
    driver = c['driver']
    assets = [f'<mesh name="support" vertex="{numbers(support_hull(dimensions, c["inset"], c["rise"]))}"/>']
    xml = [f'''<mujoco>
      <compiler inertiafromgeom="auto"/>
      <option timestep="{c['step']}" impratio="{c['rough']}" solver="Newton"
              iterations="24" tolerance="1e-8" cone="elliptic" integrator="implicitfast">
        <flag multiccd="enable"/>
      </option>
      <default><geom solimp=".92 .995 .002" solref=".012 1" margin="0" condim="3"/></default>
      <worldbody>
        <geom name="wood" type="plane" size="3 3 .1" pos="0 0 {c['floor']}"
              friction="{c['ground']} {c['spin']} .0001" priority="1" condim="4"
              contype="4" conaffinity="8"/>
        <body name="foam"><freejoint/>''']
    for position, half_size in boxes:
        xml.append(f'<geom type="box" pos="{numbers(position)}" size="{numbers(half_size)}" density="18" contype="1" conaffinity="2"/>')
    xml.append('<geom name="outer" type="mesh" mesh="support" mass="0" contype="8" conaffinity="4"/></body>')

    def inertia(mass):
        moment = driver * .01
        return f'<inertial pos="0 0 0" mass="{mass * driver / 80}" diaginertia="{moment} {moment} {moment}"/>'

    def contact(kind, shape):
        return (f'<geom type="{kind}" {shape} contype="2" conaffinity="1" priority="1" condim="6" '
                f'friction="{c["grip"]} {c["twist"]} {c["rolling"]}" '
                f'solref="{c["soft"]} 1" solimp=".87 .98 .005"/>')

    for arm in range(2):
        xml.extend(['<body gravcomp="1"><freejoint/>', inertia(80)])
        xml.append(f'<geom type="capsule" fromto="-.178 0 0 -.127 0 0" size=".032" contype="2" conaffinity="1" priority="1" condim="4" friction="{c["grip"]} .009 .002" solref="{c["soft"]} 1"/>')
        z = c['zoff']
        xml.append(contact('box', f'pos="-.084 0 {z+.004}" size=".027 .056 .023"'))
        xml.append(contact('capsule', f'fromto="-.086 -.073 {z} -.086 .073 {z}" size=".016"'))
        for side in (-1, 1):
            xml.extend(['<body gravcomp="1"><joint type="slide" axis="0 1 0"/>', inertia(8)])
            name = f'finger{arm}_{side+1}'
            sections = [(-.067, .028, .003, .012, .019), (-.042, .018, .001, .010, .015),
                        (c['tip']-.006, .006, 0., .006, c['rad']),
                        (c['tip'], .004, 0., .003, c['rad']*.60)]
            verts = [[x, side*y+dy*hy, z+dz0+dz*hz] for x,y,dz0,hy,hz in sections
                     for dy in (-1,1) for dz in (-1,1)]
            assets.append(f'<mesh name="{name}" vertex="{numbers(verts)}"/>')
            xml.extend([contact('mesh', f'mesh="{name}"'), '</body>'])
        xml.append('</body>')
        for end, radius in [([.252,0,.0101],.022), ([-.09566,0,.24606],.024), ([.066,0,-.040],.031)]:
            xml.extend(['<body gravcomp="1"><freejoint/>', inertia(60),
                        contact('capsule', f'fromto="0 0 0 {numbers(end)}" size="{radius}"'), '</body>'])
    xml.extend(['</worldbody><asset>', *assets, '</asset></mujoco>'])
    model = mujoco.MjModel.from_xml_string(''.join(xml))
    data = mujoco.MjData(model)
    model.body_ipos[1,0] += c['comx']
    model.body_ipos[1,1] += c.get('comy', 0.)
    model.body_ipos[1,2] += c['comz']
    mujoco.mj_setConst(model, data)
    return model, data


def simulate(boxes, dimensions, start, drive, c):
    model, data = make_model(boxes, dimensions, c)
    indices, positions, velocities = drive
    indices = np.ascontiguousarray(indices, np.int32)
    data.qpos[:3] = [*start[:2], c['floor']+.00004]
    data.qpos[3:7] = Rotation.from_euler('z',start[2]).as_quat()[[3,0,1,2]]
    data.qpos[7:] = positions[0]
    result = np.empty((len(indices), 7))
    friction = np.array([c['ground'], c['static'], .025])
    native.rigid(model._address, data._address, int(indices[-1]),
                 positions.ctypes.data, velocities.ctypes.data, indices.ctypes.data,
                 len(indices), friction.ctypes.data, result.ctypes.data)
    return result
