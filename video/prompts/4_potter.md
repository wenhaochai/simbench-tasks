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

# Film brief: hands on a potter's wheel
Make a film of 5.0 s, 1280x720, 25 frames a second, 125 frames in all, no sound. It must look like a real recording by a person with an ordinary camera.

**Place and light.** A pottery workshop, indoors. Lamps from the front; the back of the room is darker. The colours are strong: orange-red clay against a blue wall.
**Camera.** At table height, about 1.5 m from the wheel, looking slightly down, normal lens. Held almost still; the picture drifts by a few per cent of its width. Wheel, hands and bowl are sharp. No cut, no zoom.
**In the picture.**
- Middle: a wide pot of wet red clay, about 25 cm across at the foot, 15 cm high, narrower to the top, with a thick round rim and a wide flat ledge of clay at its foot. It turns fast on the wheel. The wet clay shines: small bright lamp spots stay in place while fine rings run round the pot.
- Round it: a shallow cream-coloured basin, about 50 cm across, its wall splashed with dry and wet clay, brown slip in the bottom.
- Left: the potter from chest to knee, no head in the picture. A dark grey knitted vest over a red and black checked shirt, which shows only at the shoulders and the sleeves, rolled up over the elbows; black apron with old smears of clay, bare forearms, hands covered with wet clay.
- Right, near: a clay bowl with a white glazed rim, full of cloudy water, and a thin wire that lies in front of it. Behind it a second basin with a wooden disc.
- Front: a worn wooden board, stained pale salmon with clay, across the whole width. Back: a rough blue wall with small white scratches, a brown wooden post and, right of it, a brown wooden frame.
**What happens.**
- 0.0 to 1.5 s: both hands work at the rim, which becomes wider and rounder; the pot becomes a little lower.
- 1.5 to 2.3 s: the hands leave the pot and rub off wet clay in the air, above and to the left.
- 2.3 to 5.0 s: the potter leans in; one hand goes into the pot, the other lies on the rim; the opening grows slowly. The pot turns all the time.

**Must be there (checked before the test):** turning pot, two hands that touch the clay, hands leave and come back, water bowl, blue wall, no head, no cut, right length and size.
