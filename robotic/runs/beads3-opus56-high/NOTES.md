# Bead sweeping simulator

**Run.** `python sim.py IN OUT [--render]`. `params.json` holds every constant. `dem.c` (physics) and `rast.c` (pixels) are compiled to `dem.so`; if that file does not load, `core.py` compiles it again with gcc.

**How it works**
1. *Scene.* One pinhole camera (640x480 picture squeezed to a square), the table plane, two AgileX Piper arms. The hand poses in `robot.npz` are used in the frame of each arm's own base; the picture is about 0.1 s behind them.
2. *Start.* `mask_beads.png` is projected on the table and filled with about 2,000-2,500 beads: one close-packed layer plus a few on top (red reflections on the brush are left out). They settle under gravity for 0.4 s before the first frame.
3. *Physics (`dem.c`).* Discrete elements, 0.3 ms steps. Beads are spheres with gravity, spring-dashpot contact, Coulomb friction (with memory) and rolling resistance, against each other, the table, the bristles and the metal bands. Each brush is a mat of flexible chains of point masses (stretch, bending, weak side coupling, table friction). Only the clamped roots and the metal band follow the recorded hand; the bristles bend because the table and the beads push on them. No bead is ever attached, steered or corrected. Resting beads sleep until a contact force on them changes.
4. *Pictures.* A z-buffer renderer draws beads, bristles and arm. A mask is the visible bead area at the colour resolution of the video (2x2 px), slightly blurred. As in the real masks, a clump of about four beads shows and a lone bead does not. `camera.mp4` uses the given first frame, with beads and robot painted out, as the empty table. `novel.mp4` shows the same run from the far left side.

**What was fitted, on the three dev videos**
- Camera, arm bases, time lag and brush shape: about 200 hand-marked brush points in 36 frames (about 1 px rms).
- Arm and gripper outline (simple blocks): dark, yellow and white pixels of 42 frames.
- Friction, bristle stiffness, length and width, bead size, packing, table height, and small corrections of the brush mounting: an evolution search on the score of the three videos. The physics is the same for all runs; nothing depends on the video or on the letter.

**What is wrong with it**
- Real beads are short tubes that interlock. Ours are spheres, with friction and rolling resistance doing that job, so single stray beads end up in other places than in reality.
- Beads that slip around the end of the brush leave thin lines that are longer than the real ones, and swept piles spread a little too wide.
- The thickness of the layer cannot be seen in one picture. We assume the same thickness everywhere.
- Score on the dev videos: 0.935, but these were fitted. A fit on videos 1 and 2 alone gave 0.91 on video 3, so expect about that on new videos.
- Some fitted values also make up for model errors: table friction (0.14) is lower, and the stiff part of the bristles (about 3 cm) shorter than in reality. The pictures and the occlusion draw 1.2 cm of soft hair ends that the physics does not have.
- The arm is a block model without small parts; its hiding outline is a few pixels off in places. The upper arm, the room and the table outside the recorded picture are guesses.
