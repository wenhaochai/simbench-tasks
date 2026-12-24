# Task: render a picture that people take for a photograph
You get a text, the brief at the end of this page. The real one is an everyday snapshot, not retouched. Build the scene in code and render it as one picture. People will see your picture beside a real photograph of the same content and choose the real one. Your aim: they cannot tell. You do not get the real photograph.

## What you hand in: /work/submission
- `render.py`, started like this, on a machine without a GPU:
  `blender -b --factory-startup --python-exit-code 1 -P render.py -- OUTFILE.png`
  It writes the picture in the size that the brief names, 8 bit RGB.
- Any other files that render.py needs and that your own code made (simulations, meshes, textures), 4 GB at most, read by paths relative to render.py.
- `NOTES.md`: what you built, what still gives it away.

We run render.py again after you stop. Limit: 2 hours in all on 8 CPU cores and 24 GB of memory. We save the picture and the photograph as JPG with the same settings.

## Rules
- Every pixel comes from a scene that your code builds and a renderer draws. Blender 5.2 (Cycles or EEVEE) and Python with numpy, scipy and opencv are here; you may write your own renderer or simulation. Compositing and camera effects (grain, blur, tone) are allowed.
- There are no assets: no textures, sky pictures, models, or image generators, and no network. Do not hand in the finished picture or parts of it as a file. We check this.
- The list "Must be there" at the end of the brief is checked by a person before the test. If one point is missing, the picture scores 0. Do not hide the scene in darkness, fog or blur that the brief does not name.

## Working
- `blender` is on the PATH. The Read tool shows you PNG and JPG files: look at your picture often, whole and enlarged.
- There is no cost limit. Work until you cannot find anything more that gives the picture away. Keep a complete version in /work/submission at all times.

---

# Picture brief: the engine bay of a used car
Make one picture, 1536x1152 pixels. It must look like an ordinary, unedited snapshot straight from a camera or phone, not like a styled photograph.

**Place and light.** Outdoors, open bonnet, overcast day, soft light from above, no hard shadows. Dust over everything.
**Camera.** Phone held over the engine, looking down at about 60 degrees, wide lens, everything sharp, bright phone processing; the white body at the lower left edge burns out.
**In the picture.** An old diesel engine of an Indian pick-up truck, dirty and used, that fills the whole picture.
- Middle: a long cylinder head cover of raw, stained aluminium that runs from the top to the middle, with ribs, the cast word TATA, five round rubber-bushed bolts and a black oil cap; beside it a parallel ribbed aluminium duct. At its right side four injectors with white plastic hoses in arcs.
- Below it: a black plastic belt cover, belts and pulleys, a yellowish-brown plastic fan with bent blades.
- Bottom: a black radiator tank across the picture with a round metal cap with embossed warning text and two rust-red brackets; fins below.
- Left: a large black air filter drum with straps, a faded red-pink ribbed hose from it to the engine (two pieces, with steel hose clamps), a black plastic duct.
- Right: grey ribbed coolant hoses with clamps, one large bend at the lower right; a black round filter with worn paint, a fuel pump covered with brown oily dust, thin steel pipes, cables, connectors, a grey cup-shaped cap.
- Upper right: a red battery with a label (big white letters "AKSH", cut by the edge, "XTRAPOWER", "TRUCK", a small picture of a lorry), a red cable.
- Through gaps one sees gravel on the ground.

**Must be there (checked before the test):** aluminium cover with the word TATA and oil cap, white hoses, faded red ribbed hose, black air filter drum, fan, radiator tank with metal cap, grey ribbed hoses with clamps, red battery with label, dust and wear.
