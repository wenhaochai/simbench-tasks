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

# Film brief: two pigeons on a branch
Make a film of 5.0 s, 1280x720, 25 frames a second, 124 frames in all, no sound. It must look like a real recording by a person with an ordinary camera.

**Place and light.** A thicket beside a park, strong midday sun from above, hard shadows; the lit wood is nearly white, the shade nearly black.
**Camera.** A long lens held by hand, about 8 m away, at the height of the birds. The birds and their branch are sharp, the leaves behind a little soft. The picture shakes gently all the time, by up to 2 per cent, and slips once by about 5 per cent. No cut, no zoom.
**In the picture.**
- Middle: two grey city pigeons side by side, pressed together, each about 32 cm long. The left one faces us: dark slate body, green and violet shine on the neck, small white patch over the beak, orange eye. The right one stands in profile, head at the left: grey, wings with darker feathers with pale edges and small white flecks, pale lower back, red feet.
- They sit on a dark branch, about 12 cm thick, that rises from the lower left to the right and ends in a broken, splintered, orange-brown end. On its underside at the left grow small yellow-brown shelf fungi.
- Behind it a second, bleached branch, parallel and lower, with sharp shadows on it. At the left a thick dead trunk, bleached white-grey with peeling bark, leans across the corner.
- Background: a tangle of thin bare twigs, hanging dry stems and large bright green leaves, black shade between.
**What happens.**
- 0.0 to 0.8 s: the left pigeon stands upright at first, its head half hidden by the head of the right one; the right pigeon rubs its beak in the neck feathers of the left one; the left one lowers its body, settles and turns its face to us.
- 0.8 to 5.0 s: they stay close. The right one preens the head of the left one with small quick pecks and stops; the left one blinks and turns its head by a few degrees in short jerks, as birds do. Their bodies breathe. Leaves behind move a little.

**Must be there (checked before the test):** two pigeons that touch, preening, quick small head movements, branch with broken end, leaning pale trunk, green leaves behind, no cut, right length and size.
