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

# Film brief: rain on a flooded park path
Make a film of 5.0 s, 1280x720, 23.976 frames a second, 120 frames in all, no sound. It must look like a real recording by a person with an ordinary camera.

**Place and light.** A small park in winter, light rain, overcast white sky, no shadows. Dull colours: brown water, grey-brown bare trees, fresh green grass.
**Camera.** Eye height, looking slightly down along the path, normal lens, everything sharp. Held by hand and almost still: the picture drifts by about 1 per cent. No cut, no zoom.
**In the picture.**
- Lower two thirds: a large shallow puddle of muddy brown water that fills the path, about 5 m wide and 12 m long, with ragged muddy banks. It mirrors the bare trees as dark upright stripes and the sky as a bright white patch at the lower middle.
- Left: a tree trunk with moss and ivy that leans to the right, some red-brown dead leaves behind it, more thin trunks behind it, a strip of wet grass.
- Middle, far: a blue lamp post with a white glass head, wire fence panels, a grey metal frame like a goal.
- Right, far: a long, low bench, a thin dark slab on four square blocks of weathered grey concrete; at each end of it a wire litter bin with a round metal hoop, the left hoop bright silver, the right one dark, with some white rubbish in the right bin; ivy on the ground.
- Behind: a dense tangle of bare bushes and trees, a few with ivy; white sky between the twigs.
**What happens.** Rain falls all the time, not heavy: every second some tens of drops hit the water, each at another place and time. A drop makes a small splash and one to three thin rings that grow to 10 to 40 cm and fade within about a second; near rings look large and flat, far ones are only bright dashes. The mirrored trees shiver and break up where rings pass. Trees and objects do not move. Falling drops themselves are hardly visible.

**Must be there (checked before the test):** puddle with mirrored trees and sky, drop rings that appear and fade, bench, lamp post, leaning trunk, bare trees, no people, no cut, right length and size.
