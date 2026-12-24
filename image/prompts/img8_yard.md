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

# Picture brief: a yard with a poultry pen
Make one picture, 1536x1152 pixels. It must look like an ordinary, unedited snapshot straight from a camera or phone, not like a styled photograph.

**Place and light.** The yard of a country house on a volcanic island, hazy daylight, weak soft shadows, slightly pale colours; the sky at the upper left is burnt out.
**Camera.** Compact camera of about 2008, standing on higher ground, looking down at about 25 degrees, normal lens, everything sharp, slight noise and compression.
**In the picture.**
- Lower half: a dug patch of brown soil with a shallow hollow in the middle, full of clods, brown stones from 2 to 15 cm, dry roots and plant fibres; no flat place.
- Upper half: a pen built of grey hollow concrete blocks with rough mortar joints. Its front has pale metal frames with square wire mesh (about 2 cm), a narrow mesh door with a bolt in the middle; a big green leaf stalk leans inside at the door. Inside: a black plastic basin, a round concrete post, a small shelter with a slanting roof, one black and white Muscovy duck with a red face and part of a second one.
- Above the pen: a fringe of dry, grey palm leaves hangs from the roof; red clay tiles at the right corner; at the right the bare block wall goes on.
- Tools: a rake, a fork and sticks lean at the wall; one stick stands at the right; a pile of thin concrete slabs at the left.
- Plants: prickly pear cactus with flat oval pads at the left and, large and near, at the right edge and lower right corner, with small dots; a grey-green bush, fresh green weeds and grass tufts, a leafy bush at the left; a heap of cut dry stalks at the lower left. Behind at the left a wall of dark lava stones, a yellowish vine and, in the upper left corner, a white satellite dish beside a round concrete post.

**Must be there (checked before the test):** dug soil with stones and roots, block wall, wire mesh pen with door, dry palm fringe, duck, cactus left and right, tools, green weeds, no people.
