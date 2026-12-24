# Red-cube throw simulator

**How it works.** `sim.py` runs one MuJoCo simulation from the first frame to the last (1 ms steps).
- *Robot*: SO-100 chain (public link offsets, which reproduce `hand` to 1e-7 m). The five arm joints follow the recorded angles (monotone cubic interpolation). The jaw is a dynamic body, driven by a force-limited spring-damper toward the recorded jaw angle plus one constant offset. The recorded opening is used only as this drive target.
- *Cubes*: the red cube (30 mm) and the black cube (19.5 mm) are free rigid boxes. The robot reaches the cube only through contact and friction of the finger boxes; there is no weld, no attachment, no scripted release and no path correction.
- *Start state*: x, y and yaw of the red cube are fitted to the outline of `mask_cube.png`; the black cube is found as a dark blob in `first.png` (left out if there is none, or if it is cut off so far that it is not detected) and fitted the same way.
- *Masks*: cube, black cube and robot are drawn with a z-buffer through the fitted camera, so occlusion is included.
- *Render* (`draw.py`, `geom.py`): own CPU rasteriser. The robot is hand-made prisms. The table and wall texture is `first.png` with robot and cubes removed by interpolation; hidden table rings are redrawn from stored positions. Shadows, reflection and motion blur are approximations. `novel.mp4` reprojects the same texture onto table and wall planes for a second camera.

**What was fitted on the three dev videos.** Camera (focal length and pose), small joint-zero offsets, jaw angle map, finger outlines, table height, cube sizes; a time offset between the recording and the video; finger friction, stiffness and pad thickness; table friction, contact softness and damping. Contact parameters were fitted by CMA-ES on the silhouette motion, averaged over small random shifts of the start pose, so that the result does not depend on one lucky run. One parameter set is used for all videos.

**What is wrong with it.**
- Dev skill is 0.69 (mean error 8.6 / 18.1 / 4.3 px for videos 1 / 2 / 3), but everything was fitted on these same videos and the final parameters were picked partly by this score, so expect less on new videos. Shifting the start pose by about 1 mm changes the outcome noticeably, above all in video 2.
- In dev video 1 the simulated red cube bumps the black cube and moves it; in the real video the black cube stays still.
- The fitted table friction is low and stands in for the real tumbling: the real cube rolls and bounces over edges after landing, the simulated one mostly lands and slides. Final distance is about right; final yaw and the sideways direction are not (clearest in dev video 2).
- The grasp in dev video 2 has about 1 mm of clearance; start-pose errors of that size sometimes make the simulated finger hit the cube and lose it.
- Robot geometry is approximate (1-4 px outline error), the far side of the robot in the novel view is guessed, and the finger flex is lumped into the jaw spring.
