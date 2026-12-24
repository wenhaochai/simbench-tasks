# Task: rebuild a photograph as a 3D scene
You get a photograph, /task/real.png, and a short text, the brief below. Build the scene in code and render it as one picture, as close to the photograph as you can. People will see your picture beside the photograph and choose the real one. Your aim: they cannot tell.

## What you hand in: /work/submission
- `render.py`, started like this, on a machine without a GPU:
  `blender -b --factory-startup --python-exit-code 1 -P render.py -- OUTFILE.png [YAW PITCH]`
  It writes the picture in the size that the brief names, 8 bit RGB. YAW and PITCH (degrees, default 0) turn the camera round the middle of the head, to the right and up.
- Any other files that render.py needs and that your own code made (simulations, meshes, textures), 4 GB at most, read by paths relative to render.py.
- `NOTES.md`: what you built, what still gives it away.

We run render.py again after you stop. Limit: 2 hours in all on 8 CPU cores and 24 GB of memory. We save the picture and the photograph as JPG with the same settings.

## Rules
- You get the real one to look at and to measure: positions, sizes, colours, light, lens. But no pixel of it may get into your result. Do not use it, parts of it, or anything computed from its pixels as a texture, a backdrop, a projection, a lookup table or a list of colours for each place. Skin, cloth and all other patterns come from your own code. Your result must be a real 3D scene with depth, not cards that face the camera.
- We check this: we read your code and files, compare them with the real one, and render your scene from other camera places, up to 15 degrees to each side and 10 degrees up and down.
- Every pixel comes from a scene that your code builds and a renderer draws. Blender 5.2 (Cycles or EEVEE) and Python with numpy, scipy and opencv are here; you may write your own renderer or simulation. Compositing and camera effects (grain, blur, tone) are allowed.
- There are no assets: no textures, sky pictures, models, or image generators, and no network. Do not hand in the finished picture or parts of it as a file. We check this.
- The list "Must be there" at the end of the brief is checked by a person before the test. If one point is missing, the picture scores 0. Do not hide the scene in darkness, fog or blur that the brief does not name.

## Working
- `blender` is on the PATH. The Read tool shows you PNG and JPG files: look at your picture often, whole and enlarged.
- There is no cost limit. Work until you cannot find anything more that gives the picture away. Keep a complete version in /work/submission at all times.

---

# Rebuild: a portrait in front of a tree of lights
Rebuild the photograph `/task/real.png` as a 3D scene and render it, 1024x1024 pixels, so that the render cannot be told from the photograph.

**In the photograph.** A young man from the waist up, right of the middle, who looks to the left past the camera: black, slightly tousled hair over the forehead, thin round metal glasses with coloured reflections, beige hoodie with printed words, black jacket with white stitching and a pale fleece collar. Behind him, out of focus, a big grey-green artificial tree with hundreds of small warm lights, yellow-green lit leaves and dark balls, at the right a white snowflake decoration with openwork pattern, at the upper left black night sky.

**Must be there (checked before the test):** the same person in the same pose, glasses with reflections, hair with single strands, hoodie, jacket with stitching and collar, lights, leaves, white snowflake decoration, the same framing, light and depth of field.
