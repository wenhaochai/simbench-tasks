# Towel simulator

## Geometry and calibration

I fitted the arm link dimensions and joint conventions to the recorded hand coordinates. Projecting robot landmarks into the development images gave a pinhole camera 514 mm above the table, bases 568 mm apart and a common delay of 0.29 frames. I estimated the shapes of the links, wrist cameras, pads and cable loops from the videos.

I back-project each input mask to a plane 6 mm above the table, find four corners and interpolate a grid between the smoothed edges. The sheet starts flat and at rest with roughly 10.5 mm spacing. Its initial edge and diagonal lengths set the spring rest lengths.

## Dynamics and rendering

The C++ solver integrates one trajectory at 320 Hz with nine iterations per step. Equal-mass particles experience gravity, viscous drag, XPBD stretch and shear forces, and bending forces from discrete curvature. A spatial hash finds nearby particles for self-contact.

The recorded motion drives the arm links and four rounded pads. Jaw opening sets the pad separation. A table stop approximates mount deflection. Normal contact forces are repulsive. Coulomb friction opposes relative motion, with more friction on the inner pad faces. Contact multipliers reset each substep. A pinch holds only through these forces. I tuned the shared material and contact parameters against development silhouettes and fold timing and tested sensitivity to changes in hand motion.

A software depth buffer handles robot occlusion. Both views use the same subdivided cloth shell and articulated meshes. The first image supplies cloth texture and an estimate of the unobstructed tabletop. The renderer adds shadows, ambient occlusion and highlights.

## Limitations

Only the finger pads and table collide with the cloth. Coarse self-contact can miss intersections. A pad can briefly snag a hem even as an open hand withdraws. Small pose changes affect slip and the final crease. Fine wrinkles, cable flex and lighting are approximate. The underside reuses the front texture.

Rebuild the supplied Linux libraries with `make -B` in the submission directory.
