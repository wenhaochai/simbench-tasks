import numpy as np
import mujoco as mj
from scipy.spatial.transform import Rotation
from geometry import CAM
from pot import COUNTER, HOB, handle
DT = 0.0015
GAP = 0.048
WALL = 0.037
CLOSE = 0.039
TWIST = 0.003
EAR_ROUND = 0.02
EAR_MU = 0.065
JAW_YAW = 0.015
TIP_Z = 0.146
TIP_FRIC = 0.046
DECK_FRIC = 0.046
ARM_MASS = 2.61
ARM_I = 0.38
STIFF = 4875.0
JAW_WIDTH = 0.121
PAD_LEAN = -0.31

def fmt(v):
    return ' '.join((f'{a:.7f}' for a in v))

def blocksink():
    # Rounded rectangle in the local sink frame, running counterclockwise.
    outlines = []
    for width, depth, rad, z in [(2.39, 2.14, 0.29, 0), (2.26, 2.03, 0.24, -0.095), (1.88, 1.6, 0.23, -0.6), (1.61, 1.37, 0.22, -0.722)]:
        pts = []
        for quadrant in range(4):
            a = quadrant * np.pi / 2 + np.linspace(0, np.pi / 2, 7)
            cx = [1, -1, -1, 1][quadrant] * (width / 2 - rad)
            cy = [1, 1, -1, -1][quadrant] * (depth / 2 - rad)
            pts.extend(np.stack([cx + rad * np.cos(a), cy + rad * np.sin(a), np.full(len(a), z)], 1))
        pts = np.array(pts)
        pts[:, :2] = pts[:, :2] @ np.array([[0.9998, -0.02], [0.02, 0.9998]]) + [5.27, 2.35]
        pts[:, 2] += COUNTER
        outlines.append(pts)
    return np.array(outlines)

class World:
    # Free pot, free robot wrist, and two actuated jaw slides. In snapshots
    # each free joint occupies seven coordinates (translation followed by wxyz).

    def __init__(self, pot, first_state):
        start, r, h, yaw = pot
        assets = []
        geoms = []
        potgeom = []

        def mesh(dest, pts, name, options=''):
            pts = np.asarray(pts).reshape(-1, 3)
            assets.append(f'<mesh name="{name}" vertex="{fmt(pts.ravel())}"/>')
            dest.append(f'<geom type="mesh" mesh="{name}" {options}/>')

        def box(x, y, top, width, depth, thick, name):
            geoms.append(f'<geom name="{name}" type="box" pos="{fmt([x,y,top-thick/2])}" size="{fmt([width/2,depth/2,thick/2])}"/>')
        # A solid worktop around the recessed sink. The basin walls extend to its rectangular cut-out.
        sink = blocksink()
        xmin, ymin = sink[0, :, :2].min(0)
        xmax, ymax = sink[0, :, :2].max(0)
        left, right = (0.29, 6.99)
        front, back = (0.528, 4.27)
        box((xmin + left) / 2, (front + back) / 2, COUNTER, xmin - left, back - front, 0.2, 'left')
        box((right + xmax) / 2, (front + back) / 2, COUNTER, right - xmax, back - front, 0.2, 'right')
        box((xmin + xmax) / 2, (ymin + front) / 2, COUNTER, xmax - xmin, ymin - front, 0.2, 'front')
        box((xmin + xmax) / 2, (ymax + back) / 2, COUNTER, xmax - xmin, back - ymax, 0.2, 'back')
        hob = CAM.hit([[16, 93], [78, 100], [110, 73], [57, 67]], COUNTER + HOB)
        c = hob.mean(0)
        box(c[0], c[1], COUNTER + HOB, np.ptp(hob[:, 0]), np.ptp(hob[:, 1]), HOB, 'stove')
        box(5.27, 2.35, sink[-1, 0, 2], 2.45, 2.18, 0.2, 'bottom')
        box(3, 2, -3, 22, 22, 0.2, 'floor')
        box(left, 3.41, 5.9, 0.065, 1.73, 5.9 - COUNTER, 'upright')
        spout = CAM.hit([180, 86], COUNTER)
        geoms.append(f'<geom type="capsule" fromto="{fmt(spout)} {fmt(spout+[0,0,1.45])}" size=".135"/>')
        for j in range(len(sink[0])):
            ids = [j, (j + 1) % len(sink[0])]
            walls = sink[:, ids]
            if j % 7 != 6:
                # The solid countertop also fills the four rounded corners of the aperture.
                quad = j // 7
                corner = np.array([xmax if quad in (0, 3) else xmin, ymax if quad in (0, 1) else ymin, COUNTER])
                top = np.vstack([walls[0], corner])
                mesh(geoms, np.vstack([top, top - [0, 0, 0.07]]), f'corner{j}')
            # Back the sheet with a thin shell, yielding convex wall segments at the corners.
            for k in range(len(sink) - 1):
                p = walls[k:k + 2].reshape(-1, 3)
                mesh(geoms, np.vstack([p, p - [0, 0, 0.06]]), f'sink{k}_{j}')
        # A thin-walled tapered open vessel. Separate convex sectors leave space for the inner pad.
        sectors = 28
        angles = yaw + np.arange(sectors + 1) * 2 * np.pi / sectors
        for j in range(sectors):
            dirs = np.stack([np.cos(angles[j:j + 2]), np.sin(angles[j:j + 2])], 1)
            vertices = []
            for z, outer, inner in [(h * 0.04, 0.914, 0.914 - WALL), (h, 0.998, 0.998 - WALL)]:
                for radius in (outer, inner):
                    vertices.extend(np.column_stack([r * radius * dirs, np.full(2, z)]))
            mesh(potgeom, vertices, f'wall{j}', 'class="potgeom"')
        potgeom.append(f'<geom class="potgeom" type="cylinder" size="{r*.90} {h*.042}" pos="0 0 {h*.042}"/>')
        for j in range(2):
            ear = handle(r, h, yaw + np.pi * j)
            mid = ear.mean(0)
            ct = mid.mean(0)
            top = ear[1].copy()
            top[:, :2] = ct[:2] + (top[:, :2] - ct[:2]) * (1 - EAR_ROUND)
            base = ear[0].copy()
            base[:, :2] = ct[:2] + (base[:, :2] - ct[:2]) * (1 - EAR_ROUND * 0.5)
            mesh(potgeom, [base, mid, top], f'ear{j}', f'class="potgeom" friction="{EAR_MU} {TWIST} .001"')
        fingers = []
        actuators = []
        for side in [-1, 1]:
            name = 'leftjaw' if side < 0 else 'rightjaw'
            # Rounded profile: the narrower end breaks contact gradually on a downward grazing pass.
            outline = np.array([
                [-0.049, 0.34],
                [-0.049, TIP_Z + 0.008],
                [-0.047, TIP_Z],
                [0.054, TIP_Z],
                [0.069, 0.14],
                [0.077, 0.25],
                [0.054, 0.34],
            ])
            tip = []
            for y in [-JAW_WIDTH, JAW_WIDTH]:
                tip.extend([[side * x, y + PAD_LEAN * z, z] for x, z in outline])
            desc = []
            mesh(desc, tip, name, 'class="toe"')
            rubber = []
            for z in [TIP_Z + 0.007, 0.322]:
                for x in [-0.052, -0.037]:
                    for y in [-JAW_WIDTH * 0.94, JAW_WIDTH * 0.94]:
                        rubber.append([side * x, y + PAD_LEAN * z, z])
            mesh(desc, rubber, name + 'pad', 'class="rubber"')
            desc.append(f'<geom class="toe" type="ellipsoid" pos="{side*.012} {PAD_LEAN*TIP_Z} {TIP_Z}" size=".065 {JAW_WIDTH*1.08} {TIP_Z}"/>')
            desc.append(f'<geom class="toe" type="capsule" fromto="0 -.094 .305 0 -.19 .65" size=".047"/>')
            fingers.append(f'<body name="{name}"><joint name="{name}" type="slide" limited="true" range=".050 .28" axis="{side} 0 0" damping="4" armature=".012"/>' + ''.join(desc) + '</body>')
            actuators.append(f'<position joint="{name}" kp="3400" forcerange="-110 110"/>')
        xml = f'''<mujoco><compiler angle="radian"/><option timestep="{DT}" gravity="0 0 -98.1" integrator="implicitfast" iterations="80" impratio="50" noslip_iterations="3" cone="elliptic"/><default>
        <geom contype="2" conaffinity="5" friction="{DECK_FRIC} {TWIST} .001" condim="4" solref=".006 1" solimp=".94 .99 .003"/>
        <default class="potgeom"><geom contype="1" conaffinity="6" friction="{DECK_FRIC} {TWIST} .001"/></default>
        <default class="toe"><geom contype="4" conaffinity="3" friction="{TIP_FRIC} .01 .002" density="1.1"/></default>
        <default class="rubber"><geom contype="4" conaffinity="3" friction="1.15 .074 .046" condim="6" density="1.1" solref=".006 1"/></default></default>
        <asset>{''.join(assets)}</asset><worldbody>{''.join(geoms)}
        <body name="pot" pos="{fmt(start+[0,0,.001])}"><freejoint/><inertial pos="0 0 {h*.44}" mass=".081" diaginertia=".014 .014 .020"/>{''.join(potgeom)}</body>
        <body name="tool" gravcomp="1"><freejoint/><inertial pos="0 0 .65" mass="{ARM_MASS}" diaginertia="{ARM_I} {ARM_I} {ARM_I}"/><geom contype="4" conaffinity="3" type="box" size=".49 .23 .38" pos="0 -.35 1.07" euler=".32 0 -.10"/>{''.join(fingers)}</body></worldbody><equality><joint joint1="leftjaw" joint2="rightjaw" solref=".008 1" solimp=".80 .97 .002"/></equality><actuator>{''.join(actuators)}</actuator></mujoco>'''
        self.model = mj.MjModel.from_xml_string(xml)
        self.data = mj.MjData(self.model)
        self.data.qpos[14:] = self.separation(first_state[6])
        self.data.qpos[7:10] = first_state[:3]
        self.data.qpos[10:14] = self.rot(first_state).as_quat(scalar_first=True)
        self.data.ctrl[:] = self.separation(first_state[6])
        mj.mj_forward(self.model, self.data)

    @staticmethod
    def separation(opening):
        return CLOSE + GAP * np.clip(opening, 0, 4.1)

    @staticmethod
    def rot(state):
        # Relative RPY in the robot frame, followed by the fixed hand-to-tracker alignment.
        scale = np.pi / 1.8
        base = Rotation.from_euler('xyz', np.array([1.8, -0.2, 0.9]) * scale)
        return Rotation.from_euler('xyz', state[..., 3:6] * scale) * base.inv() * Rotation.from_euler('z', JAW_YAW)

    def run(self, t, states):
        # A small timestamp offset accounts for the measured tracker/camera synchronization.
        states = states.astype(float).copy()
        states[:, 3:6] = np.unwrap(states[:, 3:6], axis=0, period=3.6)
        t = np.asarray(t) - t[0]
        sync = 0.026
        times = np.arange(0, max(t[-1], 0) + DT * 1.51, DT)
        vals = np.stack([np.interp(times - sync, t, s) for s in states.T], 1)
        rotations = self.rot(vals)
        q = rotations.as_quat(scalar_first=True)
        omega = (rotations[:-1].inv() * rotations[1:]).as_rotvec() / DT
        v = np.diff(vals[:, :3], axis=0) / DT
        gap = self.separation(vals[:, 6])
        frames = np.rint(t / DT).astype(int)
        out = []
        d = self.data
        dr = np.zeros(3)
        damping = 1.8 * np.sqrt(ARM_MASS * STIFF)
        for i in range(frames[-1] + 1):
            # Drive the wrist through Cartesian servo forces. The arm yields under load.
            d.qfrc_applied[6:9] = STIFF * (vals[i, :3] - d.qpos[7:10]) + damping * (v[i] - d.qvel[6:9])
            mj.mju_subQuat(dr, q[i], d.qpos[10:14])
            d.qfrc_applied[9:12] = 2000 * dr + 50 * (omega[i] - d.qvel[9:12])
            d.ctrl[:] = gap[i]
            while len(out) < len(frames) and frames[len(out)] == i:
                out.append(d.qpos.copy())
            mj.mj_step(self.model, d)
        return np.array(out)
