# SO-100 throw simulator

Run `python sim.py IN OUT` and add `--render` for both videos. The two C++17 libraries are built for the supplied environment. `make -B` rebuilds them from the included source.

## Calibration and initial state

I regressed the link lengths and joint conventions against the provided forward kinematics. I fitted a pinhole camera with radial distortion, joint offsets, finger dimensions and encoder timing using wrist, pivot, fingertip and block landmarks in the development videos. The same calibration and contact parameters apply to all inputs. Lengths are in mm, time in seconds and masses relative to the red cube. X points forward along the table, Y away from the camera and Z up.

The red cube is 30 mm across. I fit its initial table position and yaw by minimizing distances from the input mask boundary to the projected cube hull. A dark connected component on the table provides a similar fit for the optional smaller block, including its size. Both start at rest. Filtered, interpolated joint angles drive the arm and a hinged moving jaw.

## Motion and images

The solver integrates free rigid bodies at 5,400 Hz with gravity, contact forces and torques. Each finger has an array of compliant contact elements. Compression and damping produce normal pressure. Local shear displacement and tangential velocity produce friction limited by that pressure. Each element loses its shear history on separation. Rounded corners interact with the table through normal springs, damping and sliding friction. Block collisions use separating axes and the intersection of clipped edges. I tuned the pad response, timing and table friction and damping against the lifts, releases, bounces and stopping positions, also checking sensitivity to small calibration errors.

A software rasterizer draws the articulated meshes and blocks with depth-tested IDs for visible masks. Both videos use poses from the same integration, with subframe exposures, soft shadows and procedural table markings. The novel camera looks down from the base end of the table.

## Limitations

Release velocity is sensitive to the timing of the 30 Hz readings. Small changes in spin can change a bounce or a near miss. In development case 2 the block stops too far from the camera. Pad compliance, mass of the black block (estimated by surface area), cables, lighting and unseen arm details are approximate. Only the fingers have robot collision geometry. The table is an unbounded plane.
