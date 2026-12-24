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

# Picture brief: looking down into an old open wooden ship
Make one picture, 1536x1024 pixels. It must look like an ordinary, unedited snapshot straight from a camera or phone, not like a styled photograph.

**Place and light.** An open wooden ship in the old northern way of building, moored at a quay on a sunny morning. Sun from the upper right behind the camera; ropes and rigging outside the picture throw soft-edged shadows over deck and sail. Bright, a little pale; light cloth is close to burnt out.
**Camera.** Compact camera of a person on the quay, looking down into the ship at about 35 degrees, normal to wide lens, everything sharp. The ship lies slantwise: its near side runs from the left edge (middle height) to the lower right corner.
**In the picture.**
- Across the upper part, from the upper left corner down to the right edge: a sail rolled round its yard under a long cloth cover, about 50 cm thick, faded salmon-orange canvas, sun-bleached on top, darker below, with a stitched seam along it, wrinkles, stains and scratches; short thin cords hang from its lower edge.
- Middle: a thick upright weathered wooden pin, taller than a person's arm, with a dark tarred rope as thick as an arm going up out of the picture from it, frayed rope end, loops of lighter rope tied round it.
- Deck: wide pine boards, bleached grey-beige, worn, with stains, gaps and nails, and some darker cross beams. Dark ropes in loose bends and coils lie on it.
- On the deck, in a row: five or six low wooden chests that serve as seats, honey-coloured, sloping ends, iron nails and small iron clasps, one with a brass plate.
- Oars: about nine long round pine poles, yellow-brown, polished by use; most cross the deck slantwise from upper right to lower left, one lies nearly upright along the right edge. One goes out through a hole in the near side; its broad flat blade lies over the black water in the lower left corner.
- Near side: a thick double rail of old dark wood, paint and tar worn off to grey, scratches; inside it a big rounded dark log. On the deck near it a crumpled grey-white cloth bag with a red patch.
- Far side, top: brown planks with flaking paint, iron rivets, oar holes with light metal lids, ropes on pins; along the top edge at the right a strip of water, burnt out to nearly white, with two oar blades in front of it.
- Lower left corner: a narrow gap of nearly black water between ship and quay, a pale rope along the hull, two grey-blue long plastic fenders, the grey edge beam of the quay.

**Must be there (checked before the test):** long tied orange sail cover, upright pin with thick rope, worn deck boards, at least three wooden chests, several oars, one through the side with its blade outside, worn rail, loose ropes, black water with fenders at the lower left, no people.
