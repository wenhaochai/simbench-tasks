# Microwave simulator

`sim.py IN OUT [--render]` runs one simulation and uses its states for all outputs. The two shared libraries are built from the adjacent C++ sources with `make -B`.

## Calibration

I fitted a perspective camera with radial distortion, a beveled door, hinge location and arm-to-camera transforms to the three development sequences. I used door outlines during the swing, window and cabinet edges, gripper and wrist landmarks, and approximate contact constraints. The length scale assumes a door 360 mm wide. The hand rotation triples agreed with the joint motions when interpreted as rotation vectors. I used the joint data to estimate shoulder and elbow geometry as well.

At startup the mask locates the microwave. Fits to the window edges and bottom lip in the image give the cabinet yaw and translation using a local approximation of the inverse camera projection. The cabinet stays fixed. The robot drives kinematic hands with a finger linkage and sphere collision shapes.

## Mechanics

The solver in dynamics.cpp integrates the button, release lever and door with substeps of at most 0.25 ms. Contact depresses the spring-return plunger, which moves a damped latch through a compliant tab. Once the bolt clears, a compressed ejector spring can turn the door about its vertical hinge. Viscous and dry friction slow the swing. The grippers push through unilateral spring-damper contacts with sliding friction. The latch cam pulls the hooks home over the last part of closure, and the bolt can engage at the closed stop. I fitted effective spring, friction, release and contact parameters using the observed swing, button presses and closing contacts.

## Images and limitations

The renderer in draw.cpp rasterizes the articulated arms and microwave with a depth buffer. At the closed stop the supplied silhouette gives the outline, with current robot occlusion. Elsewhere the door shell is projected in 3D. As in the labels, the small protruding latch hooks are separate from the silhouette. The first image supplies textures for the cabinet, controls, door and background. The cavity, turntable, lights, shadows, arms and unseen surfaces are approximate.

A few millimetres of depth error can shift or prevent latch release. The narrow open silhouette is sensitive to yaw. The model omits cabinet motion, structural flex, detailed switch and interlock geometry, and collisions outside the hands, button and door. The robot follows prescribed kinematics even under load. Reflections baked into the textures do not change correctly with viewpoint.
