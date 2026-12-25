# Tea box simulator

## Calibration and initialization

I marked joint centers, fingertip positions and cabinet landmarks in the three development clips. I fitted a perspective camera with radial distortion, a five-axis arm with a pivoting finger, encoder calibration, and a camera delay. I chose a 140 mm upper arm to set the scale. At startup, a robust reprojection fit to the given door mask and the blue lower drawer estimates cabinet position and yaw. The upper bin starts closed and the assembly starts at rest.

I estimated cabinet translations, rotations and bin angles from the development images. I used numerical search to fit one shared set of masses, centers of mass, support locations, hinge resistance, contact and tab properties, and tool offsets. I included small pose perturbations to check sensitivity.

## Motion

The record drives the two finger pads through forward kinematics and spline interpolation. The solver in `dynamics.cpp` integrates a free cabinet and a hinged bin together at 1 ms steps. It solves their coupled mass matrix, including gravity, angular inertia, compliant stops and hinge friction. Near closure, the sides rub with a load that depends on lateral force. The cabinet can rock, twist and slide on frictional table contacts.

Two masses with bending, stretch and damping forces represent the folded pull tab. Their reactions act on the bin. The pads collide with the tab and wood. Normal forces require overlap, and tangential forces are limited by Coulomb friction. The same contact equations handle capture, slip and release.

## Images and limitations

A CPU depth buffer draws the visible panel and its occluders. Both videos use the same states and procedural meshes, with shadows and a blurred table reflection. The camera view retains stationary background regions from the input. The elevated view uses an approximate room. Run `make` to rebuild the included shared libraries.

Single-view scale and mass estimates are ambiguous. Contact geometry omits the rest of the arm and details inside the bin. The tab lacks individual folds and the rubbing model approximates a tight wooden fit. Millimeter changes can determine whether the pull slips, tips the cabinet or opens the door.
