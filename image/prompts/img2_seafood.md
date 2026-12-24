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

# Picture brief: a seafood restaurant at dusk
Make one picture, 1536x1024 pixels. It must look like an ordinary, unedited snapshot straight from a camera or phone, not like a styled photograph.

**Place and light.** A street corner in a Korean town just after sunset, after rain. The sky at the upper left is dark blue-grey with torn clouds. Nearly all light comes from the shop: glowing signs, round lamps, light chains, lit fish tanks. Round lamps and the brightest letters burn out to white; the street stays dark.
**Camera.** Compact camera of a person across the lane, 1.5 m high, looking slightly up at the corner of the building, wide lens (about 26 mm), everything sharp, some noise in the dark parts, upright lines lean in a little.
**In the picture.**
- Upper middle and right: a lit sign band that goes round the building corner, light blue with a dark blue wave pattern and white rings along its lower edge. On both faces large Korean letters 군산회집: 군, 산 and 집 dark blue, 회 red, white outlines; on the left face the first letter is half hidden behind the porch roof. On the right face also a red Chinese character 信 over a small white cloud, and the number 936-5050 in white. The sign lights the brick wall round it.
- Behind and above: a dark grey-brown brick building with tall dark windows.
- Right of the middle, under the sign: a giant model of an orange-brown king crab, about 2.5 m wide, hung on the dark wood wall, glossy, with spikes, bent legs and claws, lit from above. LED chains frame the dark wall round it in tall rectangles and run along the lower edge of the sign.
- Left half: a low open porch with a yellow and brown beam and thin steel posts; chains of small violet-white LED lights along beam, roof and wall edges; four or five glowing white globes under it.
- Under the porch: about six fish tanks in beige and yellow casings, one with a curved front in the middle of the picture; clear, blue to green lit water, air bubbles, twenty or more grey-brown and black fish of 20 to 40 cm that swim or lie at the bottom, some with black and white stripes in a blue-lit tank at the left; reflections on the glass. Behind them a glass door, notices with Korean text, cables, pipes, meters.
- Above the porch roof, left of the middle: the striped white neon sign of a second shop, with yellow and red Korean letters. Far left, under the porch: a white wall sign with Chinese characters.
- Below the crab: three old air-conditioner units on concrete blocks, coils of thick dark blue and grey hose, a tyre.
- Right edge: the front of a black car, cut, with light chains mirrored in the paint, and a Korean number plate.
- Ground: dark asphalt at the left, a rough kerb of broken stone and concrete under the tanks, wet concrete at the right with puddles that mirror the violet lights.

**Must be there (checked before the test):** lit blue sign with the letters 군산회집 on two sides, giant crab, at least four fish tanks with fish in water, white globe lamps, light chains, brick building, puddles with reflections, front of a black car, dusk sky with clouds, no people.
