# Task: render a film that people take for real
You get a text, the brief at the end of this page. Build the scene in code and render it as a film. People will see your film beside a real recording of the same content and choose the real one. Your aim: they cannot tell. The real recording exists, you do not get it.

## What you hand in: /work/submission
- `render.py`, started like this, on a machine without a GPU:
  `blender -b --factory-startup --python-exit-code 1 -P render.py -- FIRST LAST OUTDIR`
  It writes the frames FIRST to LAST (counted from 0) as OUTDIR/00000.png, OUTDIR/00001.png, ... in 1280x720, 8 bit RGB. Frame n shows the time n / rate; rate and number of frames are in the brief.
- Any other files that render.py needs and that your own code made (baked simulations, meshes, textures), 4 GB at most, read by paths relative to render.py.
- `NOTES.md`: what you built, what still gives it away.

We run render.py again after you stop, many frames at the same time in separate processes: every frame must come out right without the frames before it. Limit: 120 s a frame on 8 CPU cores and 24 GB of memory, start of the scene not counted up to 120 s. Frames that are missing or late make the film fail. We make the film from the frames, with the same compression as the real one.

## Rules
- Every pixel comes from a scene that your code builds and a renderer draws. Blender 5.2 (Cycles or EEVEE) and Python with numpy, scipy and opencv are here; you may write your own renderer or simulation. Compositing and camera effects (grain, blur, tone) are allowed.
- There are no assets: no textures, sky pictures, models, or image or video generators, and no network. Do not hand in finished frames or parts of frames as pictures. We check this.
- The list "Must be there" at the end of the brief is checked by a person before the test. If one point is missing, the film scores 0. Do not hide the scene in darkness, fog or blur that the brief does not name.

## Working
- `blender` is on the PATH. The Read tool shows you PNG and JPG files: look at your frames often, whole and enlarged, and look at the motion (sheets of frames in a row).
- There is no cost limit. Work until you cannot find anything more that gives the film away. Keep a complete version in /work/submission at all times.

---

# Film brief: waves run out on a beach
Make a film of 5.0 s, 1280x720, 25 frames a second, 125 frames in all, no sound. It must look like a real recording by a person with an ordinary camera.

**Place and light.** A wide, empty sand beach, early morning or evening, no direct sun. Soft light from a pale sky, low contrast, cool grey-green sea, grey-brown sand.
**Camera.** A phone held by a standing person, 1.6 m above the sand, looking out to sea and a little down. The horizon lies about a fifth of the height below the top edge and tilts about half a degree (right side lower). Wide lens, everything sharp. The picture sways by 1 to 2 per cent. No cut, no zoom.
**In the picture.**
- Top fifth: pale sky, cream to light pink near the horizon, a few flat grey-violet clouds.
- Next third: the sea. Two or three rows of low waves (up to about 0.7 m) come towards us; one breaks from the left to the right with a white crest and a smooth green face beside it. Between the rows the water is covered with thin old foam.
- A small last wave, about 20 cm high, along the whole width, brown with sand at its foot, with a broken white edge.
- Lower half: a very thin sheet of water on flat sand. It mirrors the sky dimly and carries small white threads and flakes of foam.
**What happens.**
- 0.0 to 2.5 s: the thin sheet of water runs back to the sea; its foam threads slide away from us and break up; fine ripples cross it.
- 2.5 to 5.0 s: the sand comes out nearly bare, wet and smooth, with only a few flakes; the last small wave comes nearer and grows a brown front. The rows behind go on breaking.

**Must be there (checked before the test):** horizon and sky, at least two rows of breaking waves, thin water that runs back, foam threads, wet sand, no people, no cut, right length and size.
