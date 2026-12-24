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

# Picture brief: a sleeping cat on a sofa
Make one picture, 1536x1152 pixels. It must look like an ordinary, unedited snapshot straight from a camera or phone, not like a styled photograph.

**Place and light.** A teal blue sofa of suede-like cloth, in a living room. Light is the small flash beside the lens: flat, bright in front, quick fall to dark at the upper corners, a narrow hard shadow behind the cat.
**Camera.** Digital compact camera of about 2005, one metre away, a little above the cat. Everything sharp; visible noise, slightly oversharpened edges, whites near burnt out.
**In the picture.**
- The cat fills the width: a small tortoiseshell tabby, lying curled on its side, body at the left, head at the right, resting on its front legs. Eyes closed (two thin slanting lines), pink-brown nose, white muzzle and chin, orange stripe on the forehead, black patches on the head, ears up with pale inside hair.
- Coat: grey-brown with black stripes, large orange patches on flank and legs, white patch at the neck, white front paws stretched to the right with pink pads visible; the ringed tail lies along the front to the middle. Single hairs show at the outline, long white whiskers.
- Sofa: seat and back in the same teal cloth with patches of different nap, a few white hairs and crumbs; a dark cord or seam with a button dent runs down the back at the left of the middle.

**Must be there (checked before the test):** sleeping cat with closed eyes, black, orange, grey and white coat with stripes, white paws, tail along the body, whiskers, teal cloth, flat flash light.
