"""Every fitted number of the simulator. Units: metres, radians, seconds; robot frame (z up).
All of it was fitted once on the three dev videos; nothing here depends on the video being simulated."""
import numpy as np

# ---- camera (bundle adjustment: racket rim + rim screws + cloth grid + ball + recorded wrist poses) ----
IMG_W, IMG_H = 640, 480
CAM_F = 647.225                                   # focal length [px], principal point = image centre
CAM_RVEC = [2.04684, -1.59314, 0.396626]          # world -> camera rotation (OpenCV axes)
CAM_TVEC = [0.0279477, 1.05953, 0.954639]

# ---- cloth ----
TABLE_Z = 0.892
# plaid period grid on the table (origin x, y, yaw, period along x, period along y); used to inpaint
CLOTH_GRID = [0.5749, 0.05006, 0.29549, 0.11384, 0.09202]

# ---- ball ----
BALL_R = 0.0283
BALL_MASS = 0.023985

# ---- racket (frame: origin at the centre of the string bed, +x from the handle towards the tip, +z up) ----
RIM_AX, RIM_AY = 0.1135, 0.1115                   # rim tube centre line (ellipse)
RIM_R = 0.0105                                    # rim tube radius
NET_AX, NET_AY = 0.1048, 0.1022                   # inner edge of the rim
NET_HALF = 0.0015                                 # half thickness of the string bed
HANDLE_X0, HANDLE_X1 = -0.190, -0.272             # grip (blue) from throat to cap
HANDLE_R = 0.023263
CAP_X = -0.280
THROAT = [(-0.187, 0.006), (-0.146, 0.014), (-0.110, 0.042)]   # one arm, mirrored in y
THROAT_R = 0.0085
RACKET_MASS = 0.10765
# rim screws (on top of the rim), used only to find the racket in the first frame
SCREWS = [[-0.087, 0.0711], [-0.1115, 0.0], [-0.0837, -0.0714], [-0.0159, -0.1093], [0.0591, -0.0953],
          [0.1062, -0.037], [0.1043, 0.0388], [0.0542, 0.0965], [-0.0213, 0.1096]]
SCREW_Z = 0.0095
RACKET_Z_PRIOR = 0.905                            # height of the string bed when lying on the cloth
RACKET_POSE_PRIOR = [0.657, 0.228, -1.26]         # x, y, yaw: typical lay-down spot, start of the search

# ---- hands. Keypoint model fitted to images; frame = recorded wrist pose ----
# 29 numbers: finger base (3), spacing (3), finger frame rotvec (3), L1, L2, joint offsets (2),
# thumb pivot (3), first thumb axis (2), pivot->knuckle (3), thumb frame rotvec (3), l1, l2, offsets (3)
HAND_R = [0.0426819, 0.0240891, 0.0613923, -0.0222104, 0.00204568, -0.007368, 3.196, 0.409071, 2.75205, 0.0711261, 0.053033, -0.357105, 0.0171354, 0.0760888, -0.0208625, 0.0117881, 4.70961, -1.8143, -0.00653289, -0.0105294, -0.0296177, 0.978499, 0.536497, 0.165941, 0.0664524, 0.0501095, 0.127193, 0.00916534, -0.0540318]
HAND_L = [0.0889739, 0.0232046, 0.025883, -0.0134249, -0.00107403, 0.00193059, -2.98624, -1.16709, 2.2163, 0.068896, 0.0637786, -0.409328, -0.110728, 0.0619217, -0.0266265, 0.039288, -0.925583, 0.177986, 0.0409095, 0.0189289, 0.0235287, 0.936868, -0.758786, 3.18815, 0.0696836, 0.0531273, 0.0947173, -0.0103051, -0.128152]

# ---- right arm registration ----
# The recorded right-wrist poses and the camera (calibrated on the left arm, which carries the racket) disagree by a
# fixed rigid transform; fitted on keypoints of the right hand: x' = R (x - ARM_R_CENTRE) + ARM_R_CENTRE + t
ARM_R_ROTVEC = [0.177476, -0.0105807, 0.252074]
ARM_R_TVEC = [0.0682521, 0.0307265, -0.0302784]
ARM_R_CENTRE = [0.65, -0.12, 1.13]

# ---- arm kinematics (6 joint chain fitted to the recorded wrist poses, 1.5 mm rms); used for rendering only ----
# 7 rotation vectors then 8 translations
ARM_L = [0.97438, 1.73043, 1.92801, -0.351631, 1.89382, 1.73851, 0.0266054, -0.0200506, 1.76518, 7.50939, 2.25888, 0.54807, -2.06436, -0.0509358, -2.04026, 1.98606, 0.170567, 1.95967, 0.00924101, 0.00697821, 3.47333, 0.0360074, 0.0661301, 0.655246, 0.180378, 0.6269, 0.0746626, -0.0346083, 0.0665267, 0.000648561, 0.00454827, 0.278164, 0.000135582, 0.00745929, 0.00205545, 0.142919, 0.141269, -0.0213436, 0.000917097, 3.59014e-05, -0.00229409, 0.119391, -0.00238951, -0.00032643, 0.119629]
ARM_R = [-0.583975, 1.76908, -1.67291, -0.246365, 1.93946, 1.90505, -2.61552, 3.45883, -4.5261, 1.56883, 1.24338, 1.9054, -2.08359, 1.09151, -2.3398, -0.11369, 1.61568, -0.689598, -0.0112351, -0.0302467, 0.509651, 0.156985, -0.117642, 0.834936, -0.0100525, -0.475067, 0.0210516, -0.00630722, 0.0209833, -0.000543629, -0.263109, -0.00516376, 0.000790848, 0.000455268, 0.00376236, 0.142391, 0.132323, -0.0528841, -0.000488895, -0.00268059, 0.00457513, 0.118801, -0.00722706, -0.00212029, 0.118988]

# the table top: the cloth rectangle in coordinates (u, v) rotated by the yaw of the plaid (CLOTH_GRID[2])
CLOTH_U = [0.25, 0.97]          # near edge (not visible), far edge
CLOTH_V = [-0.333, 0.186]       # right edge, left edge
BALL_R_DRAW = 0.02707           # radius that reproduces the size of the ball in the masks (the video's soft edge)
ARM_L_TVEC = [0.00480307, 0.00140172, -0.0109272]
FINGER_SCALE_R = 0.88023              # thickness of the right fingers relative to the nominal radii
ARM_L_ROTVEC = [-0.0200912, 0.0113848, 0.0145869]
