# Task: render a picture that people take for a photograph
You get a text, /task/brief.md. The real one is an everyday snapshot, not retouched. Build the scene in code and render it as one picture. People will see your picture beside a real photograph of the same content and choose the real one. Your aim: they cannot tell. You do not get the real photograph.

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
