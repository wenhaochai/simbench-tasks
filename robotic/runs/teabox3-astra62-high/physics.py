"""Contact dynamics of the cabinet, upper tray, fabric pull and driven arm."""
from typing import NamedTuple

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from scene import DEPTH, DOOR, FLOOR, H, HIGH, LAGS, LOW, P, PIVOT, RIM, THICK, W, robot, table_back_edges


DEFAULT = dict(
    arm_scale=1., claw_slope=.34, toe=.002, axial=1.,
    arm_stiff=1200., squeeze=800., padmass=.023, pad=.0052, padw=.0045,
    cloth_k=70., stretch_slack=.0016, bend_y=32., bend=3., cloth_radius=.006,
    loop_length=.021, loop_height=.017, loop_y=.001, root_drop=0.,
    detent=.095, detent_range=.19, door_drag=.002, hinge_loss=.001, rub=0.,
    foot_y=.080, foot_f=.003, foot_b=.004, front_span=1., bow=.0007,
    mu_slide=.24, friction=.40, wood_mu=.40, grasp_mu=1.4, skin=.96,
    door_mass=.095, cabinet_mass=.32, com_x=-.030, com_z=.036, base_com=-.045,
    mass_y=0., contact=.010, floor_time=.009, stop=1.0215, base_depth=DEPTH,
)


class State(NamedTuple):
    # Rigid frames are in world coordinates, ordered cabinet then tray.
    positions: np.ndarray
    rotations: np.ndarray
    robot_command: np.ndarray
    hinge_angle: np.ndarray
    loop_nodes: np.ndarray
    pad_positions: np.ndarray


def vec(a):
    return ' '.join(f'{x:.8g}' for x in a)


def loop_origin(c):
    return np.array([-.001, c['loop_y'], HIGH - c['root_drop']])


def loop_geometry(c):
    x, z = c['loop_length'], c['loop_height']
    return np.array([
        [0., 0., 0.], [.62*x, 0., -.35*z], [x, 0., -.78*z], [.95*x, 0., -z],
        [.65*x, 0., -.91*z], [.14*x, 0., -.28*z], [0., 0., -.001],
    ])


def box(center, half, name=None):
    label = f' name="{name}"' if name else ''
    return f'<geom{label} type="box" pos="{vec(center)}" size="{vec(half)}"/>'


def rect(x0, x1, y0, y1, z0, z1):
    center = np.array([x0+x1, y0+y1, z0+z1]) / 2
    half = np.array([x1-x0, y1-y0, z1-z0]) / 2
    return box(center, half)


def fabric_xml(c):
    rest = loop_geometry(c)
    root = loop_origin(c)
    bodies, tendons, sites = [], [], ['root']
    for j, point in enumerate(rest[1:-1]):
        name = f'fiber{j}'
        sites.append(name)
        joints = ''.join(
            f'<joint type="slide" axis="{vec(axis)}" stiffness="{k}" damping=".065" armature=".0015"/>'
            for axis, k in zip(np.eye(3), [c['bend'], c['bend_y'], c['bend']])
        )
        bodies.append(f'''
          <body name="{name}" pos="{vec(root + point - PIVOT)}">
            {joints}<site name="{name}" size=".0005"/>
            <geom name="{name}_contact" priority="0" type="ellipsoid" size=".0038 {c['cloth_radius']} .0030"
                  mass=".00055" friction="{c['grasp_mu']} .001 .0001"/>
          </body>''')
    sites.append('end')
    lengths = np.linalg.norm(np.diff(rest, axis=0), axis=1)
    for a, b, length in zip(sites[:-1], sites[1:], lengths):
        tendons.append(f'''
          <spatial stiffness="{c['cloth_k']}" damping=".13" solreflimit=".005 1"
                   solimplimit=".96 .99 .001" springlength="{length}" limited="true" range="0 {length+c['stretch_slack']}">
            <site site="{a}"/><site site="{b}"/>
          </spatial>''')
    return ''.join(bodies), ''.join(tendons)


def pad_meshes(c):
    assets = []
    # Distance from the toe, half-height, half-width, and center of each section.
    sections = np.array([
        [-.0022, .0009, .0011, 0.], [.003, .0034, .0043, .0002],
        [.014, .0049, .0066, .0013], [.034, .0054, .0083, .0013],
        [.056, .0061, .0091, .0004], [.069, .0085, .0101, 0.],
    ])
    angle = np.arange(10) * np.pi / 5
    for name in ['moving', 'fixed']:
        if name == 'fixed':
            sections[:, 3] = [0., -.0002, -.0035, -.0124, -.021, -.022]
        # Express the curved castings in the pad frames.
        slope = .36 if name == 'fixed' else 0.
        rings = []
        for x, high, wide, z0 in sections:
            y = wide*(c['padw']/.009)*np.sign(np.cos(angle))*np.abs(np.cos(angle))**.70
            z = z0 + high*(c['pad']/.006)*np.sign(np.sin(angle))*np.abs(np.sin(angle))**.70
            rings.append(np.c_[x*np.cos(slope)-z*np.sin(slope), y, -x*np.sin(slope)-z*np.cos(slope)])
        for i, (a, b) in enumerate(zip(rings[:-1], rings[1:])):
            points = np.concatenate([a, b])
            assets.append(f'<mesh name="{name}{i}" vertex="{vec(points.ravel())}"/>')
    return ''.join(assets)


def robot_xml(c):
    bodies = []
    boxes = {'palm': '.017 .012 .017', 'arm1': '.057 .010 .010', 'arm2': '.054 .010 .010'}
    for name in ('moving', 'fixed', 'palm', 'arm1', 'arm2'):
        if name in boxes:
            body = f'<geom type="box" size="{boxes[name]}"/>'
        else:
            # X runs from toe to palm. The molded pad and the drive have finite compliance.
            springs = ''.join(
                f'<joint type="slide" axis="{vec(axis)}" stiffness="{k}" damping="{1.8*np.sqrt(k*c["padmass"])}"/>'
                for axis, k in zip(np.eye(3), [c['arm_stiff']*c['axial'], c['arm_stiff'], c['squeeze']])
            )
            body = f'''
              <body name="{name}_pad" gravcomp="1">
                {springs}<inertial pos="0 0 0" mass="{c['padmass']}" diaginertia=".00002 .00002 .00002"/>
                {''.join(f'<geom type="mesh" mesh="{name}{i}"/>' for i in range(5))}
              </body>'''
        bodies.append(f'''
          <body name="{name}" gravcomp="1" pos="0 0 2">
            <freejoint/><inertial pos="0 0 0" mass="3" diaginertia=".015 .015 .015"/>{body}
          </body>''')
    return ''.join(bodies)


def model(origin, axes, c, dt):
    w, depth = W/2, c['base_depth']
    cabinet = [
        rect(-depth, 0, -w, w, c['bow'], LOW-.001),
        rect(-depth, 0, -w, -w+RIM, LOW-.001, H),
        rect(-depth, 0, w-RIM, w, LOW-.001, H),
        rect(-depth, -.005, -w, w, H-.005, H),
        rect(-depth, -depth+.004, -w, w, LOW, H),
    ]
    for x, span in [(-depth+c['foot_b'], c['foot_y']), (-c['foot_f'], c['foot_y']*c['front_span'])]:
        for y in [-span, span]:
            cabinet.append(f'<geom type="sphere" pos="{vec([x,y,.003])}" size=".003"/>')

    # The lower pull belongs to the stationary lower front of the cabinet.
    a = np.linspace(-np.pi, np.pi, 11)
    lower = np.c_[.013+.013*np.cos(a), .0013*np.sin(a), LOW-.007+.0039*np.sin(a)]
    for y in [-.0024, .0024]:
        strand = lower + [0., y, 0.]
        for start, end in zip(strand[:-1], strand[1:]):
            cabinet.append(f'<geom type="capsule" fromto="{vec(start)} {vec(end)}" size=".00135"/>')

    # A convex plywood sector on either side of the tray and one center divider.
    arc = np.linspace(0, 1.24, 13)
    radius = HIGH - PIVOT[2] - .003
    outline = np.vstack([[0., LOW-PIVOT[2]], np.c_[.002-radius*np.sin(arc), radius*np.cos(arc)],
                         [-radius*np.sin(arc[-1])+.002, LOW-PIVOT[2]]])
    vertices = np.vstack([np.c_[outline[:, 0], np.full(len(outline), y), outline[:, 1]] for y in [-.0011, .0011]])
    tray = [f'<geom type="mesh" mesh="cheek" pos="0 {y} 0"/>' for y in [-w+RIM+.003, 0., w-RIM-.003]]
    tray.append(box(np.array([-.043, 0, LOW+.001])-PIVOT, [.037, w-RIM, .001]))
    tray.append(box(DOOR.mean(axis=0)-PIVOT-[THICK/2, 0, 0], [THICK/2, w-RIM, (HIGH-LOW)/2], 'panel'))
    cloth, tendons = fabric_xml(c)
    root = loop_origin(c)
    end = root + loop_geometry(c)[-1]
    cabinet_inertia = c['cabinet_mass'] * np.array([.0064, .0043, .0036])
    tray_inertia = c['door_mass'] * np.array([.0034, .0016, .0032])

    surface_contacts = ''.join(f'<pair geom1="panel" geom2="fiber{i}_contact" condim="3" solref=".008 1" friction=".34 .34 .001 .0001 .0001"/>' for i in range(5))
    # The two back edges meet at the visible corner of the tabletop.
    edges = table_back_edges()[:, :2]
    left, right = edges[[0, 2]] - edges[1]
    left *= 1.20 / np.linalg.norm(left)
    right *= 1.45 / np.linalg.norm(right)
    footprint = edges[1] + np.stack([left*0., left, left+right, right])
    table_mesh = np.vstack([np.c_[footprint, np.full(4, h)] for h in [-.025, 0.]])
    xml = f'''<mujoco>
      <asset><mesh name="table_surface" vertex="{vec(table_mesh.ravel())}"/><mesh name="cheek" vertex="{vec(vertices.ravel())}"/>{pad_meshes(c)}</asset>
      <compiler angle="radian"/>
      <option timestep="{dt}" cone="elliptic" impratio="20" noslip_iterations="4"
              integrator="implicitfast" iterations="35" tolerance="1e-9"/>
      <default>
        <geom contype="1" conaffinity="2" solref="{c['contact']} 1" solimp="{c['skin']} .998 .001"
              condim="4" friction="{c['grasp_mu']} .002 .0001"/>
        <default class="wood"><geom contype="2" conaffinity="5" priority="1" friction="{c['wood_mu']} .002 .0001"/></default>
      </default>
      <worldbody>
        <geom name="table" type="mesh" mesh="table_surface" pos="0 0 {FLOOR}" contype="4" conaffinity="2" priority="2"
              solref="{c['floor_time']} 1" friction="{c['friction']} .001 .0001"/>
        <geom name="floor" type="plane" pos="0 0 {FLOOR-.74}" size="2 2 .02" contype="4" conaffinity="2" friction=".46 .003 .0002"/>
        <geom name="pedestal" type="box" pos="{P[4]*c['arm_scale']} {P[5]*c['arm_scale']} {FLOOR+.020}"
              euler="0 0 -.885" size=".052 .024 .020"/>
        <body name="cabinet" childclass="wood" pos="{vec(origin)}" quat="{vec(Rotation.from_matrix(axes).as_quat(scalar_first=True))}">
          <freejoint/><inertial pos="{c['base_com']} {c['mass_y']} .09" mass="{c['cabinet_mass']}" diaginertia="{vec(cabinet_inertia)}"/>
          {''.join(cabinet)}
          <body name="door" pos="{vec(PIVOT)}">
            <joint name="hinge" type="hinge" axis="0 1 0" range="0 {c['stop']}" solreflimit=".006 1"
                   damping="{c['door_drag']}" frictionloss="{c['hinge_loss']}"/>
            <inertial pos="{c['com_x']} 0 {c['com_z']}" mass="{c['door_mass']}" diaginertia="{vec(tray_inertia)}"/>
            {''.join(tray)}
            <site name="axle" pos="0 0 0"/><site name="root" pos="{vec(root-PIVOT)}" size=".0005"/>
            <site name="end" pos="{vec(end-PIVOT)}" size=".0005"/>{cloth}
          </body>
        </body>
        {robot_xml(c)}
      </worldbody>
      <contact>{surface_contacts}</contact>
      <tendon>{tendons}</tendon>
      <sensor><force name="bearing" site="axle"/></sensor>
    </mujoco>'''
    return mujoco.MjModel.from_xml_string(xml)


def orientations(x, y):
    x = x / np.linalg.norm(x, axis=-1, keepdims=True)
    y = y - (x*y).sum(-1, keepdims=True)*x
    y = y / np.linalg.norm(y, axis=-1, keepdims=True)
    return np.stack([x, y, np.cross(x, y)], -1)


def simulate(q, t, origin, axes, config=None, dt=.0025, initial_angle=0.):
    c = DEFAULT | (config or {})
    m = model(origin, axes, c, dt)
    d = mujoco.MjData(m)
    hinge_q = m.joint('hinge').qposadr.item()
    hinge_v = m.joint('hinge').dofadr.item()
    d.qpos[hinge_q] = initial_angle
    times = np.arange(round((t[-1]-t[0])/dt)+1)*dt + t[0]
    qt = np.stack([np.interp(times+lag*.1, t, col) for col, lag in zip(q.T, LAGS)], -1)
    a, e, w, A, B, D, N, S, T, _, pivot, u, u0, v0 = robot(qt, c['arm_scale'])
    fixed_axis = u0*np.cos(c['claw_slope']) + v0*np.sin(c['claw_slope'])
    palm = pivot - .014*N - .003*D
    xyz = np.stack([A+c['toe']*u, B+c['toe']*fixed_axis, palm, (a+e)/2-.009*T, (w+e)/2-.009*T], axis=1)
    matrices = np.stack([orientations(-u, S), orientations(-fixed_axis, S), orientations(D, S),
                         orientations(e-a, T), orientations(w-e, T)], axis=1)
    quat = Rotation.from_matrix(matrices.reshape(-1, 3, 3)).as_quat(scalar_first=True).reshape(len(qt), 5, 4)
    drive_q = np.concatenate([xyz, quat], -1).reshape(len(qt), -1)
    drive_v = np.zeros((len(times), 30))
    if len(times) > 1:
        relative = matrices[:-1].transpose(0, 1, 3, 2) @ matrices[1:]
        omega = Rotation.from_matrix(relative.reshape(-1, 3, 3)).as_rotvec().reshape(-1, 5, 3)/dt
        drive_v[:-1] = np.concatenate([np.diff(xyz, axis=0)/dt, omega], -1).reshape(len(omega), 30)
        drive_v[-1] = drive_v[-2]

    names = ['moving', 'fixed', 'palm', 'arm1', 'arm2']
    joints = np.array([m.body(name).jntadr.item() for name in names])
    robot_q = (m.jnt_qposadr[joints, None] + np.arange(7)).ravel()
    robot_v = (m.jnt_dofadr[joints, None] + np.arange(6)).ravel()
    bodies = [m.body('cabinet').id, m.body('door').id]
    pads = [m.body('moving_pad').id, m.body('fixed_pad').id]
    fibers = [m.body(f'fiber{i}').id for i in range(5)]
    table = m.geom('table').id
    frame_steps = np.rint((t-t[0])/dt).astype(int)
    states = []
    frame = 0
    for j in range(len(times)):
        # Only robot drives are prescribed. Their pads, the cabinet, hinge and fabric are dynamic.
        d.qpos[robot_q] = drive_q[j]
        d.qvel[robot_v] = drive_v[j]
        speed = np.sqrt(d.qvel[0]**2 + d.qvel[1]**2 + (.045*d.qvel[5])**2)
        m.geom_friction[table, 0] = c['mu_slide'] + (c['friction']-c['mu_slide'])*np.exp(-speed/.012)
        # Axial bearing load can press a tray cheek against the frame, increasing dry hinge friction.
        m.dof_frictionloss[hinge_v] = c['hinge_loss'] + c['rub']*abs(d.sensordata[1])
        mujoco.mj_step1(m, d)
        while frame < len(t) and frame_steps[frame] == j:
            states.append(State(d.xpos[bodies].copy(), d.xmat[bodies].reshape(2, 3, 3).copy(), qt[j].copy(),
                                d.qpos[hinge_q:hinge_q+1].copy(), d.xpos[fibers].copy(), d.xpos[pads].copy()))
            frame += 1
        # Elastic force of the close-fitting tray near its closed stop.
        d.qfrc_applied[hinge_v] = -c['detent']*np.exp(-max(0., d.qpos[hinge_q])/c['detent_range'])
        mujoco.mj_step2(m, d)
    return states
