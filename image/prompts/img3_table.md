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

# Picture brief: a table in a small curry restaurant
Make one picture, 1536x1152 pixels. It must look like an ordinary, unedited snapshot straight from a camera or phone, not like a styled photograph.

**Place and light.** A small table beside a window with a blind, daytime. Cool daylight from the back and right, warm ceiling lamps from above; both show in the reflections.
**Camera.** Compact camera of a seated guest, looking down at about 30 degrees, normal lens, nearly everything sharp, the far background a little soft.
**In the picture.**
- Table: glossy laminate with red-brown wood print, grain from left to right, rounded corners, a thin metal strip round the edge. It fills the lower two thirds and mirrors the lamps softly.
- Left, front: a clear plastic or glass tumbler, narrower in its lower third, about half full of water; one sees the table and the bent grain through it.
- Left, behind it: a large jug of frosted, milky transparent plastic, upside-down bucket shape with a lid and an angular handle at the left, two thirds full of water; wide clear foot ring.
- Middle, back: a tall yellow plastic cup full of steel spoons, handles up (about 15).
- Right, back: a holder with a thick stack of cream paper napkins; before it a small white bowl with red chilli flakes and a tiny metal spoon; a glass shaker with a perforated steel lid, about three quarters full of ground dark brown pepper.
- Right, front: a wrapped wet towel in a white plastic sleeve with toothed ends, about 20 cm long, printed in ochre: "EAT IN & TAKE OUT", large "CURRY UP" in fat round letters, a small drawing of a head with a striped turban between the words, "Time to Eat!", "OSHIBORI", "COTTON 100%".
- Back: vertical fabric blinds, white-grey, lit from behind, at the right; a pale blue-grey wall and a dark door frame with a strip of frosted glass in the middle; dark brown wood at the left edge.

**Must be there (checked before the test):** wood-print table with metal edge, tumbler with water, frosted jug with water, yellow cup with spoons, napkins, bowl with chilli flakes, spice shaker, wrapped towel with the words CURRY UP, vertical blinds.
