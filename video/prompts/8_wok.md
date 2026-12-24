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

# Film brief: a wok on fire in a restaurant kitchen
Make a film of 5.0 s, 1280x720, 29.97 frames a second, 150 frames in all, no sound. It must look like a real recording by a person with an ordinary camera.

**Place and light.** A small restaurant kitchen, white ceiling light, stainless steel everywhere. The flames are far brighter than the room: white in the middle, orange at the edges; they colour the steel near them orange.
**Camera.** A phone held by a guest at the counter, 1.4 m high, about 1.5 m from the wok, looking slightly down. Everything sharp. The picture sways by 2 to 3 per cent. The exposure falls when the flames are large (the room gets darker) and comes back within half a second. No cut, no zoom.
**In the picture.**
- Lower 30 per cent: a counter of brushed steel, scratched, with long soft reflections of the lamps and a few crumbs.
- Middle: a black gas burner in a steel hob, a wok of about 40 cm over it, a fixed chrome water tap that rises in front of the wok and arches to the right, its spout beside the pot, a dark lever at its foot.
- Left: a white square plate with a salad of black, red, green and white strips; at the edge a small pale bowl, nearly empty, with the last grains of rice and black sesame. Behind, a large steel refrigerator door with a dark handle.
- Right: a large, used steel pot with two handles, half full of clear broth, on a second burner.
- Behind the wok: a cook from hip to chest, no head in the picture; black jacket with the small yellow words SUN SEP on the chest, a black glove on the hand that holds the long steel handle of the wok, which points up to the cook's chest, a bare hand with a steel ladle. Behind: a steel shelf with a tray of pink raw meat, a plastic bag, a blue and white box and white plates, a small sink with knives and a second wok, white tiles.
**What happens.**
- 0.0 to 0.6 s: the wok is lifted and tilted; a large flame, about 60 cm wide, fills its mouth and reaches out of the picture. The cook is hardly visible behind it.
- 0.6 to 2.0 s: the wok comes down on the burner; the flame leaps up to about 70 cm, tears off in tongues and gets smaller.
- 2.0 to 5.0 s: the cook tosses the wok three or four times, with a short jerk of the handle; at each toss the flame flares up at the left side of the wok and falls back to 20 to 30 cm; food jumps in the wok; the ladle stays at the left. The orange light on steel and pot follows the flames.

**Must be there (checked before the test):** large flames that light up the room, wok that moves with the hand, cook without head, ladle, chrome tap in front, pot, plate of salad, steel counter, no cut, right length and size.
