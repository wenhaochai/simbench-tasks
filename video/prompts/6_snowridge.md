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

# Film brief: on a snow ridge, seen by the climber
Make a film of 5.0 s, 1280x720, 29.97 frames a second, 150 frames in all, no sound. It must look like a real recording by a person with an ordinary camera.

**Place and light.** A narrow snow ridge just below a high Alpine summit in winter, clear morning. Low, hard sun from the left; the left side of the ridge is white and nearly burnt out, the right side lies in clear blue-green shade with streaks of sun. Dark blue-green sky, slightly raised contrast, as in a graded action film.
**Camera.** An action camera on the climber's head, very wide lens (about 120 degrees), so that the horizon bends; everything sharp. It moves with the head: it nods, turns and tilts by up to 20 degrees in calm swings, bobs with each step and goes forward about 1.5 m in all. No cut, no zoom.
**In the picture.**
- Middle: the crest of the ridge, going up away from us: a trodden path about 40 cm wide of broken, lumpy snow with boot holes, crumbs and small shadows; on its left smooth, dazzling snow that falls off steeply, on its right the shaded slope with fine wind ribs and long narrow shadows.
- A green rope, as thick as a finger, runs along the left side of the path from the lower edge up to a second climber. Farther left a thin steel cable on a bent iron peg, which stands slantwise in the snow, and a flat brown rock ledge.
- At the start and at the end, at the upper edge: the red trousers and the orange-yellow boots with crampons of the climber in front, seen from behind, 5 m away; only up to the hip.
- Right: grey and rust-brown rock with snow on it, a dark crack line down the slope; behind it deep below a wide valley with snowfields and a big mountain side, half in dark shade. Left, far below: snow-covered hills to the horizon.
- The climber's own right arm: sleeve of a dark green quilted down jacket, thick black glove, in it the head of an ice axe, dark grey, its pick pointing forward and left. Now and then a dark boot with steel crampon points at the lower edge.
**What happens.**
- 0.0 to 0.3 s: we look ahead along the ridge to the summit rock and the climber in front.
- 0.3 to 1.3 s: the head goes down to the path; the right hand with the axe swings in from the right through the middle right of the picture and pushes the axe into the snow at the right edge of the path; a boot steps forward.
- 1.3 to 2.5 s: the view turns to the right and tilts; the valley and the shaded mountain come into the picture; the hand rests on the axe.
- 2.5 to 3.3 s: the view turns back; the hand lifts the axe, swings it forward, near to the camera, and sets it again.
- 3.3 to 4.3 s: one more step, a boot with crampons shows at the lower edge; the shadow of the climber moves over the snow at the axe.
- 4.3 to 5.0 s: the head comes up again; the arm leaves the picture, the sky, the far hills and the boots of the climber in front show at the upper edge.

**Must be there (checked before the test):** ridge with trodden path, sunny left and shaded right side, green rope, green sleeve with black glove and ice axe that is set into the snow twice, climber in front at the start and at the end, valley and mountains, blue sky at the start and at the end, moving head camera, no face, no cut, right length and size.
