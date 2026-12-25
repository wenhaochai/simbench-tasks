# Mug tree simulator

## Calibration and initialization

I tracked the screw pattern on the gripper and fitted the camera pose, focal length, principal point, a radial distortion term, tool dimensions and sensor timing against the recorded flange poses. The images lag the arm data by about 0.21 s. I used the development silhouettes and images to estimate the mug profile, handle, stand, jaw shape, contact parameters and appearance. Mass and inertia are approximate. All inputs use one set of parameters.

At startup, the program fits an upright mug on the mat by projecting the cup and handle and minimizing contour and extent errors against the first mask. It locates the wood by color and fits the projected square foot of the stand. Both fits use only the first frame inputs.

## Dynamics

The C++ solver advances one free rigid mug at 2 kHz. It integrates linear and angular momentum equations with gravity and distributed contact forces. The recorded poses drive kinematic fingers, with mild smoothing of pose sampling jitter, cubic interpolation, and separate interpolation of jaw separation. The finger pads have rounded edges and compress elastically. Each contact has a unilateral damped normal spring and tangential shear displacement limited by Coulomb friction. The two jaws can squeeze opposite sides of the thin wall when one enters the cup. Grip, slip and release emerge from those forces. The mat, post and base are fixed. Rounded samples along the pegs collide with the tapered shell, bottom and individual handle bars.

## Images and limitations

A CPU triangle rasterizer depth-tests the mug, tree and articulated UR5. The masks use the visible mug pixels. The fixed view uses a cleaned first-frame background including the wood finish. The lower side view uses a procedural workbench. Both movies use the same simulated poses, with supersampling, shadow maps and approximate soft table shadows.

The largest uncertainties are timing jitter, initial yaw, pad compliance and the few millimetres of peg clearance. The simulated mug can hit a bar, swing differently, or miss the peg. The model ignores stand motion, shell flex, table edges and collisions with robot links above the fingers. The cables, lighting, unseen room and filled-in background are approximations. The masks preserve openings in the handle that are sometimes filled in the annotations.

The supplied Linux library is built from the included C++ sources with the Makefile.
