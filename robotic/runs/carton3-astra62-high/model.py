import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from scene import camera
from fixtures import stage


def numbers(values):
    return ' '.join('%.10g' % x for x in values)


def direction(azimuth, elevation):
    return np.array([np.cos(elevation)*np.cos(azimuth), np.cos(elevation)*np.sin(azimuth), np.sin(elevation)])


def axis_frame(axis):
    y = np.cross([0., 0., 1.], axis)
    y /= np.linalg.norm(y)
    return np.stack([axis, y, np.cross(axis, y)], axis=1)


def arm_collision(world):
    # Successive capsule centers in each rigid link's local frame, in metres.
    # The offsets accommodate the lateral motor housings at alternate joints.
    paths = [
        [[0, 0, -.263], [0, 0, -.060], [0, 0, -.015], [0, .033, 0]],
        [[0, 0, .034], [0, 0, .072], [0, -.072, .072], [0, -.122, .008], [0, -.154, 0]],
        [[0, 0, -.136], [.014, 0, -.060], [.048, 0, -.008], [.0525, -.035, 0]],
        [[0, 0, .035], [.014, -.012, .069], [.045, -.072, .061], [.070, -.103, .008], [.0775, -.145, 0]],
        [[0, 0, -.193], [0, 0, -.148], [0, .060, -.085], [0, .09, -.035], [0, .078, 0], [0, .038, 0]],
        [[0, 0, -.039], [.013, .002, -.012], [.050, .02, 0], [.076, .060, 0]],
    ]
    for i, path in enumerate(paths):
        link = ET.SubElement(world,'body',name=f'arm{i}',gravcomp='1')
        ET.SubElement(link,'freejoint')
        ET.SubElement(link,'inertial',pos='0 0 0',mass='40',diaginertia='.5 .5 .5')
        for j, (a, b) in enumerate(zip(path, path[1:])):
            radius = .023 if i == 4 and j in (1, 2) else (.029 if i == 5 else .034)
            ET.SubElement(link, 'geom', type='capsule',fromto=numbers(a+b),size=str(radius),contype='8',conaffinity='1')


def tabletop(world, config):
    z = config['table']
    surface = dict(friction=numbers([config['table_mu'], .0005, config['roll_mu']]),
                   solref=numbers([.007, config['rebound']]))
    # The gap between the white laminate worktop and the adjacent wooden bench.
    ET.SubElement(world, 'geom', name='table', type='box', pos=numbers([.545, -.002, z-.02]),
                  size='.62 .364 .02', **surface)
    ET.SubElement(world, 'geom', type='box', pos=numbers([.50, -.83, z-.022]),
                  size='.59 .447 .021', **surface)
    ET.SubElement(world, 'geom', type='plane', size='3 3 .1', pos='0 0 -.65', **surface)
    # Thin strips around the placement mark share the normal compliance of the table.
    for p, q in [((294, 372), (357, 374)), ((294, 375), (284, 429)),
                 ((366, 375), (371, 437)), ((282, 431), (376, 438)), ((183, 336), (125, 431))]:
        a, b = camera.unproject(p, z), camera.unproject(q, z)
        delta = b-a
        angle = np.arctan2(delta[1], delta[0])
        pos = (a+b)/2
        pos[2] += .0001
        ET.SubElement(world, 'geom', type='box', pos=numbers(pos), euler=numbers([0, 0, angle]),
                      size=numbers([np.linalg.norm(delta)/2, .0082, .00013]),
                      friction=numbers([config['tape_mu'], .0007, .0001]))


def create_model(half, robot, cfg):
    root = ET.Element('mujoco')
    ET.SubElement(root, 'compiler', angle='radian')
    ET.SubElement(root, 'option', timestep='.0025', integrator='implicitfast',
                  cone='elliptic', iterations='40', impratio='5')
    default = ET.SubElement(root, 'default')
    ET.SubElement(default, 'geom', contype='2', conaffinity='1', priority='1', condim='4',
                  friction=numbers([cfg['plastic_mu'], .0015, .0001]),
                  solref='.007 1', solimp='.88 .97 .001', density=str(cfg['link_density']))
    ET.SubElement(default, 'joint', damping=str(cfg['damping']), armature='.00008', frictionloss=str(cfg['joint_drag']))
    world = ET.SubElement(root, 'worldbody')
    tabletop(world, cfg)
    for support in world.findall('geom'):
        support.set('condim','6')
        support.set('contype','4')
        support.set('conaffinity','3')
    for name,low,high,_,axes,origin in stage(cfg['table']):
        if name in ('worktop','wood'):
            continue
        midpoint = origin + axes @ ((low+high)/2)
        quat = Rotation.from_matrix(axes).as_quat(scalar_first=True)
        ET.SubElement(world,'geom',type='box',pos=numbers(midpoint),quat=numbers(quat),
                      size=numbers((high-low)/2),contype='4',conaffinity='3')
    ET.SubElement(world,'geom',name='mount',type='box',size='.082 .079 .003',
                  pos=numbers([0,0,.123]),contype='8',conaffinity='1')

    # For uniform areal density, a coordinate's second moment is a² on the two
    # perpendicular panels and a²/3 on the other four panels.
    mass = cfg['mass']
    areas = np.prod(half)/half
    moments = half**2 * (1/3 + cfg['shell_fraction']*2*areas/(3*areas.sum()))
    inertia = mass * (moments.sum()-moments)
    carton = ET.SubElement(world, 'body', name='carton')
    ET.SubElement(carton, 'freejoint')
    ET.SubElement(carton, 'inertial', pos=numbers([cfg['com_long'],cfg['com_short'],cfg['com_z']]), mass=str(mass), diaginertia=numbers(inertia))
    ET.SubElement(carton,'geom',name='cardboard',type='box', size=numbers(half), priority='0', contype='1', conaffinity='2')

    wrist = ET.SubElement(world, 'body', name='flange', gravcomp='1')
    ET.SubElement(wrist, 'freejoint')
    ET.SubElement(wrist, 'inertial', pos='0 0 0', mass='250', diaginertia='1 1 1')
    ET.SubElement(wrist, 'geom', type='cylinder', size='.035 .030', pos='0 0 -.032')
    actuator = ET.SubElement(root, 'actuator')
    targets = []
    visual = []

    def geom(parent, name, kind, pos, size, material, orientation=None):
        pose = {}
        if orientation is not None:
            pose['quat'] = numbers(Rotation.from_matrix(orientation).as_quat(scalar_first=True))
        if material == 'pad':
            extra = {}
            extra['friction'] = numbers([cfg['friction'], .0034, .0001])
            extra['solref'] = numbers([cfg['pad_time'],1])
            extra['solimp'] = '.68 .94 .004'
            # A capsule has the constant-width middle and rounded end of a molded rubber fingertip.
            # The local positive x axis points from the fingertip motor to its cap.
            axis = np.array([1.,0.,0.]) if orientation is None else orientation[:,0]
            a = np.array(pos)-(size[0]-size[1])*axis
            b = np.array(pos)+(size[0]-size[1])*axis
            ET.SubElement(parent,'geom',name=name,type='capsule',fromto=numbers([*a,*b]),size=str(size[1]),**extra)
            # Pose samples used by the renderer remain in the x-longitudinal frame.
            ET.SubElement(parent,'geom',name=name+'_visual',type=kind,pos=numbers(pos),size=numbers(size),
                          contype='0',conaffinity='0',density='0',**pose)
            name = name+'_visual'
        else:
            ET.SubElement(parent, 'geom', name=name, type=kind, pos=numbers(pos), size=numbers(size), **pose)
        visual.append((name, kind, np.asarray(size), material))

    def joint(parent, name, axis, angle, strength):
        ET.SubElement(parent, 'joint', name=name, type='hinge', axis=numbers(axis))
        limit = cfg['force']*strength
        ET.SubElement(actuator, 'position', joint=name, kp=str(cfg['kp']*strength),
                      forcerange=numbers([-limit, limit]))
        targets.append(angle)

    def body(parent, name, point):
        return ET.SubElement(parent, 'body', name=name, pos=numbers(point), gravcomp='0')

    def segment(parent, name, length, width, height):
        geom(parent, name, 'box', [length/2, 0, 0], [length*0.46, width, height], 'servo')
        ET.SubElement(parent,'geom',type='capsule',fromto=numbers([0,-width*.62,0,0,width*.62,0]),size=str(height*.78))

    geom(wrist, 'palm', 'box', [.009, .005, .013], [.040, .059, .016], 'palm')
    angles = robot['fingers']
    # The knuckle shaft row is pitched and rolled relative to the flange.
    # Axes and pad offsets were reconstructed from centers and distal directions.
    mount = Rotation.from_euler('yx', [-.05536,-.16683]).as_matrix()
    for j in range(3):
        q = angles[:,4*(2-j):4*(2-j)+4]
        offset = [abs(j-1)*-.00117,(1-j)*.04448,(1-j)*.00176]
        rootpos = np.array([.046015+cfg['reach'],-.007069+cfg['finger_y'],.004363+cfg['finger_z']])+mount@offset
        prox = body(wrist, f'mcp{j}',rootpos)
        prox.set('quat',numbers(Rotation.from_matrix(mount).as_quat(scalar_first=True)))
        spread = .00107+cfg['splay']*q[:,0].clip(-cfg['splay_max'],cfg['splay_max'])-.26931*q[:,1]+[.07546,0,.02107][j]
        curl = q[:,3].clip(-.4,cfg['bend_max'])
        joint(prox, f'yaw{j}',[0,0,1],spread,1.3)
        joint(prox, f'bend{j}',[0,-1,0],.10845+[.18784,.0805,0][j]+cfg['flex']*q[:,1].clip(-.5,cfg['mcp_max']),1.)
        segment(prox,f'knuckle{j}',.051206,.016,.014)
        mid=body(prox, f'pip{j}',[.051206,0,0])
        joint(mid,f'pip{j}',[0,-1,0],-.02382+cfg['pip']*q[:,2].clip(cfg['pip_low'],1.5)+cfg['coupling']*curl,.8)
        segment(mid,f'middle{j}',.040894,.015,.012)
        dist=body(mid,f'dip{j}',[.040894,0,0])
        joint(dist,f'dip{j}',[0,-1,0],-.14931+cfg['distal']*curl,cfg['dip_strength'])
        segment(dist,f'end{j}',.0338,.014,.011)
        geom(dist,f'pad{j}','ellipsoid',[.049688,0,0],[.019,.012,.012],'pad')

    # The thumb turns out of the palm plane. Its two link directions and hinge
    # axes were measured from the pad/cuff across the different wrist rotations.
    thumb_root = np.array([0.02070627336, -0.04363794092000001, 0.06061198142])
    prox = body(wrist,'thumbbase',thumb_root)
    u = direction(-2.20476051344,-0.08805891236)
    v = direction(-0.65740288146,0.87352019082)
    l1 = 0.048251491060000005
    l2 = 0.059130142440000005
    strength = cfg['thumb_strength']
    joint(prox,'thumbturn',[0,0,1],angles[:,13]-.61,1.2*strength)
    axis = direction(3.10940591546,-0.31370825022000004)
    joint(prox,'oppose',axis,cfg['thumb_bias']+1.0314105768800002*angles[:,12],1.1*strength)
    geom(prox,'thumbprox','box',u*l1/2,[l1/2,.014,.013],'servo',axis_frame(u))
    mid = body(prox,'thumbip',u*l1)
    flex_axis = direction(2.3861727684400003,-0.5906302891599999)
    joint(mid,'thumbip',flex_axis,cfg['tip_bias']+cfg['thumb_bend']*(angles[:,14]-1.12),.95*strength)
    geom(mid,'thumbmiddle','box',v*(l2*.23),[l2*.23,.014,.012],'servo',axis_frame(v))
    dist = body(mid,'thumbtip',v*(l2*.46))
    joint(dist,'thumbtip',flex_axis,angles[:,15],.8*strength)
    geom(dist,'thumbend','box',v*(l2*.17),[l2*.17,.014,.011],'servo',axis_frame(v))
    geom(dist,'thumbpad','ellipsoid',v*(l2*.54),[.019,.012,.012],'pad',axis_frame(v))
    pairs = ET.SubElement(root,'contact')
    for index,support in enumerate(world.findall('geom')[:8]):
        name = support.get('name','support'+str(index))
        support.set('name',name)
        friction = support.get('friction',numbers([cfg['plastic_mu'],.0015,.0001])).split()
        slide,spin,roll = friction
        ET.SubElement(pairs,'pair',geom1='cardboard',geom2=name,condim='6',
                      friction=' '.join([slide,slide,spin,roll,roll]),solimp='.88 .97 .001',
                      solref=support.get('solref','.007 1'))
    arm_collision(world)
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))
    return model, np.stack(targets, axis=1), visual
