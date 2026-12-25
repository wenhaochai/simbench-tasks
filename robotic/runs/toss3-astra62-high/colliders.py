"""Collision envelopes for robot parts outside the pressure-bearing fingertips."""
import json
from pathlib import Path
import numpy as np


FILTER = 'contype="2" conaffinity="1" priority="2" friction=".8 .00015 .00005"'


def arm_colliders():
    assets = []
    groups = [[], [], [], []]
    selected = {'forearm spar', 'wrist gearbox', 'pitch horn', 'roll housing', 'roll motor back',
                'palm', 'gripper motor'}
    sections = json.loads(Path(__file__).with_name('housings.json').read_text())
    for index, section in enumerate(sections):
        if section['name'] not in selected:
            continue
        name = f'part{index}'
        polygon = section['outline']
        vertices = np.array([[x, y, z] for z in (section['far'], section['near']) for x, y in polygon]) * .001
        coordinates = ' '.join(f'{v:.9g}' for v in vertices.ravel())
        assets.append(f'<mesh name="{name}" vertex="{coordinates}"/>')
        groups[section['link']].append(f'<geom type="mesh" mesh="{name}" {FILTER}/>')
    groups[0].append(f'<geom type="capsule" fromto="0 0 0 .113 -.028 0" size=".017" {FILTER}/>')
    groups[0].append(f'<geom type="box" pos=".005 0 0" size=".020 .019 .017" {FILTER}/>')
    carriage = [f'<geom type="box" pos="0 -.021 .094" size=".020 .019 .021" {FILTER}/>',
                f'<geom type="cylinder" pos="0 0 .061" size=".023 .008" {FILTER}/>']
    for side in (-.021, .021):
        carriage.append(f'<geom type="capsule" fromto="{side} 0 .065 {side} -.0306 .119" size=".006" {FILTER}/>')
    base = [f'<geom type="box" pos="0 -.045 .006" size=".044 .049 .006" {FILTER}/>',
            f'<geom type="box" pos="0 -.045 .028" size=".027 .031 .021" {FILTER}/>']
    limbs = []
    for i, geoms in enumerate([*groups[:3], carriage]):
        limbs.append(f'<body name="link{i}" gravcomp="1"><freejoint/>'
                     f'<inertial pos="0 0 0" mass="30" diaginertia=".2 .2 .2"/>'
                     f'{"".join(geoms)}</body>')
    return assets, ''.join(groups[3]), ''.join(limbs), ''.join(base)


def carriage_pose(shoulder):
    lateral = -shoulder[:, :, 2]
    vertical = np.broadcast_to([0., 0., 1.], lateral.shape)
    basis = np.stack((lateral, np.cross(vertical, lateral), vertical), axis=2)
    return np.broadcast_to([0., -45.2, 0.], lateral.shape), basis
