# Racket simulator

## Calibration and starting pose

World units are millimetres, with the tabletop at zero. I fitted a pinhole camera with radial distortion using the rim and its nine screw holes. I estimated scale and robot alignment from wrist motion, hand landmarks and rim motion. At run time, start.py fits the racket to the first image by finding a consensus among candidate screw locations. The ball starts at rest one radius above the table on the ray through its mask centroid.

## Robot and contacts

I use the recorded wrist positions, extrinsic XYZ rotations and finger angles. A regularized inverse filter compensates for temporal averaging of the wrist poses. The moving collision surfaces are sets of soft spherical pads, with a curling left hand and a right thumb opposing four fingers. Their wrist-relative positions depend on digit flexion. I fitted the offsets, flexion mappings, timing and contact parameters across the three development clips using errors in projected rim landmarks, tilt and ball position. I tested sensitivity to changes in starting conditions and robot motion. One fixed calibration serves all inputs.

The C++ solver advances a free racket and a spinning ball at 200 steps per video interval. It integrates linear and angular momentum under gravity and contact forces. Contacts use damped normal springs, load-limited friction and rolling resistance. Finger contacts on the ball include elastic shear. The racket has a slightly flared handle, a branched neck, a toroidal rim and a compliant disc of strings. Forces between objects are equal and opposite. All grasps depend on contact.

## Images and limitations

A triangle depth buffer gives visible masks. Both views use the same simulation. The camera view uses a cleaned first frame and reconstructed plaid, with short exposures sampled during integration. The second view has modeled scenery. Toys are static with no collision response. The robot ignores reaction forces. Its simplified forearms, hands and pads can intersect surfaces. Racket support uses a flat plane even at the table edge. Small tilt and timing errors can substantially change the ball's path around the rim.

Rebuild each included library from its matching source with g++ -std=c++17 -O3 -ffast-math -fPIC -shared -o NAME.so NAME.cpp.
