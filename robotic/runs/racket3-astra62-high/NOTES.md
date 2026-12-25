# Simulator notes

The input ball outline places a sphere on the table in calibrated robot coordinates. A truncated outline uses its visible circular arc and the known ball size. Nine dark rim fasteners locate the racket, and its blue fork resolves the orientation. The camera, metric scale, hand geometry and contact parameters were fitted across all three development recordings.

The racket and ball each have six free degrees of freedom in MuJoCo. The wrist and finger channels drive the robot links. Their common spectral notch and the motion of visible screws guided a regularized inverse of the sensor averaging filter. Cubic Hermite interpolation supplies link poses and velocities at approximately 0.8 ms intervals.

The contact integrator samples the rounded foam grip against pressure surfaces on the thumb and four fingers. Compliant normal forces and tangential springs limited by Coulomb friction hold or release the grip. The ball contacts curved fingertip pads, a recessed perforated bed and the molded rim. Finite patches resist rolling and twisting. Ball–racket contact applies equal and opposite forces at the contact point. MuJoCo resolves the racket and ball against the table and nearby toys.

Object IDs give the visible ball mask. The camera view reconstructs hidden cloth from unoccluded plaid repeats in the first image. Shading uses the light direction measured on the initial ball, moving shadows and finger occlusion. The novel camera renders the same states from across the tray.

The largest errors occur during the final roll. Small differences in racket tilt, release velocity and table impact change where the ball travels around the rim. The hand pressure surfaces, sheet compliance and robot housings are approximations. The first view only exposes part of the cloth and toys.
