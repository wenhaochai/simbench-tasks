# Microwave scene simulator

**Run:** `sim.py` places the oven from the first frame, runs one MuJoCo simulation, projects the door to masks and (with `--render`) draws both videos.

## How it works
- **Robot** (`scene.py`): two 7-joint arms. The joint axes and offsets were fitted to the recorded joints and hand poses (error < 0.5 mm). Note: `hand_rot` is a rotation vector, not Euler angles. Joints and finger opening follow `robot.npz`; nothing else reads that file. The robot is kinematic: contact does not push it back.
- **Oven:** fixed on the table. The door is a rigid box on a hinge (mass, dry friction, damping, stop); the button is a sprung slider. Robot and oven interact only through MuJoCo contacts (friction, soft finger pads).
- **Inner forces of the oven** (`Latch`): an opener spring pushes the door over its first 5.5 deg. A sprung hook holds the shut door. Pressing the button deeper than 11 mm lifts the hook; it catches again when the door is pushed to within 1.2 deg of shut. The hook is a force law with a caught/free state, driven only by the simulated button depth and door angle; it is not modelled as colliding parts.
- **Start state** (`locate.py`): oven position and yaw are fitted to the door mask, then refined by matching stored 3-D edge points of the oven front to image edges. Only coordinates are stored, no pixels.
- **Masks:** outline of the simulated door minus the robot parts in front of it. No correction after the simulation.
- **Pictures** (`render.py`, `raster.py`): own software rasteriser, no OpenGL. Table, wall, oven and door front take their colours from the given first frame (robot painted out); robot, cavity, door sides, lamp and shadows are procedural.

## What was fitted (on the three dev videos)
Camera (one, shared), arm kinematics, shape of hands and camera housings, size of the oven and door, table tilt, spring, friction, damping and stop of the door, button depth at release, fingertip length and pad softness. The same values are used for every video.

## Check on dev (these videos were also used for fitting, so expect less on new ones)
- Skill 0.930; mean error 3.4 / 2.3 / 2.4 px (35.1 / 38.9 / 40.6 px if nothing moves).
- The door opens at frame 91 / 96 / 82; in the videos at 91 / 96 / 82-83.
- Changed motions: right arm still -> door stays shut; left arm still -> door stays open; left arm stops half-way -> door stays half open. Moving the oven by 2 mm shifts the opening by up to 2 frames and it still shuts.
- Time: 3.4 s without `--render`, about 150 s with it.

## What is wrong with it
- The real camera shakes by 1-4 px (up to 9) when the arms move; the simulated camera is still.
- The real door stops at slightly different angles (about 1 deg apart); here always at 66.6 deg. This is the largest error in video 1.
- Release depends on millimetres: a press more than about 2-3 mm shallower than in dev would not open the door. The release depth is set about 1 mm on the easy side, so the door can open a frame early.
- The oven cannot slide; in the videos it moves by a few mm at most when pushed.
- Hands are simple convex parts; finger linkages, cables and screws are simplified, and the forearm shape is a guess where the camera does not see it.
- In `novel.mp4` surfaces that the first frame does not show (oven side, far table and wall) have invented colours.
