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

# Film brief: through the windscreen at a junction in an old town
Make a film of 5.0 s, 1280x720, 30 frames a second, 150 frames in all, no sound. It must look like a real recording by a person with an ordinary camera.

**Place and light.** A junction with a give-way line in an old Central European city, a winter afternoon. Even, white-grey overcast sky, soft light, no hard shadows. Dry grey asphalt.
**Camera.** A small action camera fixed at the front of a red car, about 1.3 m above the road, wide lens, looking straight ahead. At first the shiny red bonnet fills a flat arc along the lower edge, with reflections of lights and sky; it sinks out of the picture by about 2 s as the car sets off and the camera levels. The car rolls forward at walking speed or a little more, smoothly, with small shakes, and turns a few degrees to the left near the end. Strong colours and hard sharpening, as such cameras give, little noise. No cut, no zoom.
**In the picture.**
- Road: right in front of the car a zebra crossing of worn white bars; behind it a short dashed white middle line, then a row of white give-way triangles across the lane; the asphalt is patched, with cracks and small stones. The street that crosses ours runs from left to right behind it, with another zebra crossing at the right.
- Right front: a rounded kerb of dark stone blocks, pavement of small grey setts and light slabs, a round grey concrete bin, a grey pole with a blue square pedestrian-crossing sign.
- Middle to right, behind the crossing street: a large white baroque church, seen from the side: a tower at its left that goes out of the picture at the top, with green copper parts, a steep red tiled roof, small side chapels with dark grey domes and lanterns, arched windows, small red flags on the wall. In front of it a white wall with pillars and black iron fence, a poster board with a dark red and gold picture and the words CAŁODZIENNA ADORACJA, a big bare tree with fine twigs in the middle and more bare trees at the right.
- Left, farther away: a row of three- and four-storey houses from about 1900, the first of red brick with pale stone bands, a red tiled roof, dormers and a small corner turret with a dark spire; in front a low round bed of red-brown bushes, a round no-U-turn sign and a round blue arrow sign.
- Cars in the crossing street: at the left a white SUV with a black roof box, seen from its front right side, headlights on; in the middle a dark blue estate taxi with yellow strips of small lettering on the doors and a yellow roof sign, facing right; right of it a white SUV from behind with red brake lights; then two or three red cars. A few small cars far away at the left.
**What happens.**
- 0 to 2.7 s: a woman with a red knitted hat, a long black coat with a fur-edged hood, a big red shoulder bag and dark boots walks fast from the right kerb to the left across the road in front of us, in long steps, about two a second. She becomes larger, because we move towards her, and leaves the picture at the left edge at about 2.7 s. We see her from the side.
- 0 to 1.5 s: at the right a second person in a long dark grey coat and dark fur hat, with a black handbag, walks away from us on the pavement and leaves the picture at the right edge.
- From about 2.5 s a third person in a black jacket with a backpack and pale trousers comes from the right and crosses the far zebra crossing to the left; at the end this person is in front of the white SUV with the brake lights.
- The cars in the crossing street hardly move. Bin, kerb and blue sign slide out at the right by about 4 s; church, taxi and white SUV grow slowly.

**Must be there (checked before the test):** camera that moves forward from a car, red bonnet at the start, woman with red hat and red bag who crosses in front from right to left, person in dark coat at the right, person who crosses at the far right, blue taxi, two white SUVs, white church with red roof, red-brick houses with corner turret, bare trees, zebra crossing and give-way triangles, overcast sky, no cut, right length and size.
