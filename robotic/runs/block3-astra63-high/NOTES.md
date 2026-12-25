# Tabletop grasp simulator

## Calibration and initialization

I tracked the bright gripper housing in the development clips and fitted a fixed pinhole camera to its position and apparent size. I used the visible hinge pins, tips, block faces and the push in the first clip to estimate the tool offsets, pad geometry, block size, timing and friction. The scale is 0.1 m per robot position unit. I assume a level table and an initially upright regular hexagonal prism, 41.5 mm tall with a 21.4 mm circumradius.

For each new input, the supplied mask locates a crop. A robust fit of the projected silhouette and top face to the red and green channels estimates the block’s initial position and yaw. This accounts for the bright orange top and the red reflection below the base.

## Dynamics

MuJoCo integrates a free 21 g prism at 4 kHz with gravity, a support plane and compliant frictional contacts. I smooth and time-align the sampled robot poses, interpolate them, and prescribe the pose and velocity of the finger carrier. Its vertical offset approximates the finger linkage arc. The opening sensor drives the rest lengths of damped springs on two synchronized sliding jaws. The slides can yield under load. The only joint coupling is between the jaws. A lift depends on friction from the normal forces on the prism.

## Images and limitations

The masks use the projected prism, depth tests against the hand, and an approximate color key that models shadows, edge blur, highlights and the small reflected region in the supplied labels. The initial key is reused when the projection and illumination are unchanged. Both videos ray-cast the same simulated poses. The table markings are reconstructed on a plane, and the curtain uses a texture from the input photograph. The second camera looks across the table from the right at a lower angle.

The recordings lack arm joint angles, so the visible link above the wrist is approximate. The lighting and reflections are simplified. The material parameters and fingertip shape are uncertain, especially for corner pushes and marginal pinches. All three development grasps lifted the block, so I checked misses and releases using altered robot motions.
