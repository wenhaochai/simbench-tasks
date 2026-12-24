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

# Picture brief: a living room with a desk, about 2007
Make one picture, 1536x1152 pixels. It must look like an ordinary, unedited snapshot straight from a camera or phone, not like a styled photograph.

**Place and light.** A large, plain living room, late afternoon, no lamp on; daylight from windows at the right and behind the camera. White balance is wrong: the whole picture is blue. The small window burns out to white.
**Camera.** Compact camera, sitting height (1.2 m), wide lens, tilted about one degree, everything fairly sharp, soft detail and noise in the shadows.
**In the picture.**
- Floor: light carpet with stains and wear, seen as blue-grey. Walls white, seen as light blue; a thin pipe or rail along the ceiling edge.
- Left, front: the arm and back of a dark red leather sofa on a metal foot. Beside it a rack on wheels with black posts and wooden shelves: on top a big black tube television, screen off and mirroring stools and a window, with a stack of CD cases on it; below five or six silver and black hi-fi and video machines, papers, cables.
- Middle, back: a long red-brown desk with a drawer unit; on it a small flat monitor with a black screen, keyboard, telephone, small radio, paint tin, papers, a black jointed lamp. In front a black office chair with a mesh back. A piece of cardboard leans at the drawers.
- Wall: a large framed poster with the title "Alphabets méditerranéens" and a table of small signs, a window mirrored in its glass; a smaller framed drawing; at the left edge a framed painting of stylised white houses and round bushes; a low wide window.
- Right, back: a wicker bin, a black loudspeaker, a dark blue guitar case that stands at the wall, wine and water bottles and a green box, a long pale curtain.
- Left, back: cane chairs at a table.
- Front, right: the corner of a wooden coffee table with magazines, a grey remote control, a box, a metal toy of steel balls and rods.

**Must be there (checked before the test):** red sofa, tube television on a rack with machines, desk with monitor and lamp, mesh chair, framed poster with title, guitar case, bottles, coffee table with magazines and remote, carpet, blue cast.
