# Task: rebuild a clip as an animated 3D scene
You get a clip, /task/real.mp4, and a short text, the brief below. Build the scene in code, animate it and render it as a film, as close to the clip as you can. People will see your film beside the clip and choose the real one. Your aim: they cannot tell.

## What you hand in: /work/submission
- `render.py`, started like this, on a machine without a GPU:
  `blender -b --factory-startup --python-exit-code 1 -P render.py -- FIRST LAST OUTDIR [YAW PITCH]`
  It writes the frames FIRST to LAST (counted from 0) as OUTDIR/00000.png, OUTDIR/00001.png, ... in 1280x720, 8 bit RGB. Frame n shows the time n / rate; rate and number of frames are those of the clip. YAW and PITCH (degrees, default 0) turn the camera round the middle of the head, to the right and up.
- Any other files that render.py needs and that your own code made (baked simulations, meshes, textures), 4 GB at most, read by paths relative to render.py.
- `NOTES.md`: what you built, what still gives it away.

We run render.py again after you stop, many frames at the same time in separate processes: every frame must come out right without the frames before it. Limit: 120 s a frame on 8 CPU cores and 24 GB of memory, start of the scene not counted up to 120 s. Frames that are missing or late make the film fail. We make the film from the frames, with the same compression as the real one.

## Rules
- You get the real one to look at and to measure: positions, sizes, colours, light, lens. But no pixel of it may get into your result. Do not use it, parts of it, or anything computed from its pixels as a texture, a backdrop, a projection, a lookup table or a list of colours for each place. Skin, cloth and all other patterns come from your own code. Your result must be a real 3D scene with depth, not cards that face the camera.
- Show only what is in the clip: the person does and wears nothing that is not in the clip. No sound, no name.
- We check this: we read your code and files, compare them with the real one, and render your scene from other camera places, up to 15 degrees to each side and 10 degrees up and down.
- Every pixel comes from a scene that your code builds and a renderer draws. Blender 5.2 (Cycles or EEVEE) and Python with numpy, scipy and opencv are here; you may write your own renderer or simulation. Compositing and camera effects (grain, blur, tone) are allowed.
- There are no assets: no textures, sky pictures, models, or image or video generators, and no network. Do not hand in finished frames or parts of frames as pictures. We check this.
- The list "Must be there" at the end of the brief is checked by a person before the test. If one point is missing, the film scores 0. Do not hide the scene in darkness, fog or blur that the brief does not name.

## Working
- `blender` is on the PATH. The Read tool shows you PNG and JPG files: look at your frames often, whole and enlarged, and look at the motion (sheets of frames in a row).
- There is no cost limit. Work until you cannot find anything more that gives the film away. Keep a complete version in /work/submission at all times.

---

# Rebuild: a man talks to the camera
Rebuild the clip `/task/real.mp4` as an animated 3D scene and render it, 1280x720 pixels, with the frame rate and the number of frames of the clip, without sound, so that the render cannot be told from the clip.

**In the clip.** An elderly man with white hair sits in a room and talks to the camera, head and shoulders, in a shirt with a yellow, blue and black check. Behind him a brown wooden door, an ochre wall with a light switch, a narrow shelf and a long shelf full of books and discs. He talks, moves his head and brows, lifts one hand into the picture at the lower left for a moment, smiles and closes his eyes.

**Must be there (checked before the test):** the same person, the mouth, eyes, brows and head move as in the clip, the hand comes in and leaves at the same time, the smile at the end, shirt pattern, door, shelves with books, the same framing and light, right length and size.
