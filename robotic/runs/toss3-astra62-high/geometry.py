"""Optically calibrated joint frames, with a small gravity-load deflection."""
import numpy as np
from numpy import sin, cos
from scipy.spatial.transform import Rotation


def flexarm(q, calibration):
    zero = np.array([0,115,120,70,0,0])
    gain = np.array([1.06908,1.01414,.9933,1.02419,.96397,1.])
    yaw, shoulder, elbow, wrist, roll, opening = np.deg2rad((q-zero)*gain+zero).T
    shoulder += np.deg2rad(2.8927)
    forearm = shoulder-elbow-np.deg2rad(7.23408)
    pitch = forearm-wrist+np.deg2rad(1.25382)
    roll = -roll+np.deg2rad(2.97336)
    opening = opening*1.24883
    load = np.column_stack((.75*cos(shoulder)+.36*cos(forearm)+.17*cos(pitch),
                            .64*cos(forearm)+.34*cos(pitch), cos(pitch)))
    delta = np.deg2rad(load*calibration[:3]+calibration[3:6])
    shoulder = shoulder+delta[:,0]
    forearm = forearm+delta[:,:2].sum(1)
    pitch = pitch+delta.sum(1)
    forward = np.c_[-sin(yaw),-cos(yaw),yaw*0]
    lateral = np.c_[cos(yaw),-sin(yaw),yaw*0]
    vertical = np.broadcast_to([0.,0.,1.],forward.shape)

    def sagittal_vector(radial, height):
        return forward*radial[:,None]+vertical*height[:,None]

    def link_basis(angle):
        return np.stack((sagittal_vector(cos(angle),sin(angle)),
                         sagittal_vector(-sin(angle),cos(angle)), -lateral),axis=2)

    shoulder_center = np.array([0.,-45.2,119])+30.6*forward
    elbow_center = shoulder_center+sagittal_vector(112.57*cos(shoulder)+27.999*sin(shoulder),
                                                   112.57*sin(shoulder)-27.999*cos(shoulder))
    wrist_center = elbow_center+sagittal_vector(134.9*cos(forearm)-5.2*sin(forearm),
                                                134.9*sin(forearm)+5.2*cos(forearm))
    palm = link_basis(pitch)
    # The roll shaft and the mounted gripper have separate alignment errors.
    mount = Rotation.from_euler('yz',calibration[6:8],degrees=True).as_matrix()
    tool = Rotation.from_euler('yz',calibration[8:10],degrees=True).as_matrix()
    shaft = palm@mount
    fixed = shaft@Rotation.from_euler('x',-roll[:,None]).as_matrix()@tool
    along, normal, _ = fixed.transpose(2,0,1)
    tip = (wrist_center+(shaft@np.array([82.,0.,0.]))+
           (fixed@(np.array([162.961-82.,-5.73168,-3.58448])+calibration[10:13])))
    pivot = tip+(-3.06337-77.801)*along+(6.80083+22.22694)*normal
    jaw = fixed@Rotation.from_euler('z',opening[:,None]).as_matrix()
    return [(shoulder_center,link_basis(shoulder)),(elbow_center,link_basis(forearm)),
            (wrist_center,palm),(tip,fixed),(pivot,jaw)]


# Load coefficients, joint offsets and shaft alignments are in degrees.
GEOMETRY = np.array([
    0.6619210764891428, -0.5337555700252081, 1.0423586323700584,  # relative gravity loads
    -0.6312548769983637, 0.6154314865330325, 0.06321116683800329,  # joint zero offsets
    0.9336703412028313, 0.22641772694355997,  # roll shaft alignment
    -0.44135318120483824, 0.06538252698842455,  # gripper mounting alignment
    -0.5111366977091858, -0.7007680571131607, 4.519428968573864,  # tool centre offset in mm
])
