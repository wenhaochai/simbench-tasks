# Dried peas, robot arm with scoop

## How it works
- **Grains** (`dem.cpp`, own discrete-element code): about 12,700 oblate grains (radius 3.4 mm, height 0.8 of width,
  short axis fixed vertical, no rotation). Linear spring-dashpot contacts, tangential spring with Coulomb friction,
  gravity; thick-triangle walls for box and tray, a table with edges. Time step 0.4 ms.
- **Robot**: forward kinematics of the recorded `joints` (fitted to reproduce `hand` exactly) moves the scoop and box
  shapes for bracket, gripper and wrist. They reach the grains only through contact. The gripper signal is not read.
- **Start**: grains are dropped into the box, settled and cut flat at a level estimated from the shadow of the scoop
  on the pea bed in `first.png`.
- **Outputs**: masks rasterise the grains through the calibrated camera (occluded by walls, scoop, gripper; 3 px gaps
  closed). `grams` is the mass of grains over the tray and not in the scoop. Videos come from `raster.cpp` /
  `render.py`: a 3-D model textured from `first.png`, lit by the fitted lamp; pea colour is matched to the first frame.

## What was fitted on the dev videos
Camera (pose, focal length, distortion), scoop vertices, gripper boxes, video-to-robot time offset (-22 ms), lamp,
box / tray / table geometry; friction (grain 0.55, scoop 0.30, box 0.45, tray 0.26), damping, grain size, density
(1900 kg/m³, an effective value, above that of real peas), bed level correction (+8 mm), drawn grain radius, and the
brightness of peas in the tray. Table height is only weakly determined.

## Numerical shortcuts (not physics)
Grains slower than 12 mm/s that rest on something are not integrated until hit, approached by the robot, left without
support, or the 2 s global wake-up. Contact forces are capped, speeds are capped at 3 m/s, and grains sliding on the
bare table are damped.

## Result on dev
Skill 0.987 (mean error below 1 px); tray mass mean error about 4-8 g; another random seed changes skill by about
0.001. One core here: about 50-70 s per video, 105-130 s with `--render`. Fitted and scored on the same three videos,
so expect worse on new ones.

## What is wrong with it
- Grains are bigger and rounder than split peas and cannot roll. The tray pile is narrower than the real one, and the
  scoop empties somewhat sooner.
- The starting bed is flat; real craters and slopes are ignored.
- Box, tray and camera are fixed constants: if they were moved, the simulator would not notice. Only the bed level
  and colours are read from the input.
- A few grains pinched between scoop and wall are flicked much farther than real peas would be.
- Arm links above the wrist do not collide. Their shapes, the scoop's look, and surfaces the recorded camera never
  saw (visible in `novel.mp4`) are crude.
- Run time grows with the number of moving grains; a motion that stirred the whole box for long could approach the
  180 s limit.
