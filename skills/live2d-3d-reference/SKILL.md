---
name: live2d-3d-reference
description: The 3D reference method for making the parts of a 2D Live2D / psd2live / VTube Studio model look right when the head turns. Build a 3D proxy of the character fitted to the front-view art (headless Blender), render it at the rig's real measured head angles, measure where each part must be (against the face contour and the pupils), how much it foreshortens and whether it is hidden, then fit keyforms in a closed loop and add hidden material where 3D reveals surfaces the art never drew. Use this whenever adjusting how anything on a 2D model looks across head angles - glasses, lenses, temples, nose, ears, hair, neck, choker, accessories - and whenever the owner says a part "looks flat / like a sticker / floats / sticks out / appears from nowhere / is on the wrong side / looks detached" (メガネが立体的じゃない, 耳が顔から離れて見える, 宙から出てくる, 見え方を整えたい), even if they don't mention 3D. Use it for this model and every future Live2D model, before guessing depths or offsets by hand.
---

# 3D reference method for 2D rigs

Auto-riggers (psd2live and similar) move most parts like decals on the face warp. A 2D rig can't know where a part sits in depth. Guessing that by hand fails in two ways:

- the part lags or leads a turn;
- the fix for one symptom creates another (glue the ear to the cheek, and it stops looking like a head).

A 3D head **whose front view is exactly the art** turns that guesswork into measurement. Rotate the proxy to each angle the rig actually reaches, read off what a real head would show, and drive the rig there.

It worked for two parts on the first model (S3, 2026-11), and taught a limit on the third:

- **Glasses:** lens error went from 191 px to 10 px.
- **Nose:** moves to the correct side.
- **Ears:** the far ear hides at the right angle (kept). But the near ear placed where 3D says (60-100 px off the cheek, skin between) passed an AI judge and **failed with the owner**: "耳変だね ... 3dの真似じゃなくて、live2dでしかできない、嘘みたいなものが必要". See *3D is a reference, not the target* below.

The owner asked for it to become the default way to adjust looks.

## Workflow

### 1. Measure the rig's real head angles — never assume parameter = degrees
- **Yaw** per X key: `cos(yaw) = pupil spacing at the key / rest spacing`. On the first model X±45 was about 50° and X±22.5 about 29°.
- **Pitch** per Y key: `asin(pupil rise / EYE_DEPTH)`. EYE_DEPTH (≈ 300 px there) came from yaw fits of pupil motion. This is the weakest number, so use the same value for every part, and they stay consistent with each other.
- **Ranges:** VTube Studio maps face ±30° to ParamAngleX ±45. Check the full parameter range, not only ±30.

### 2. Extract the rest pose at 1:1 canvas pixels
- Render each needed layer alone at rest over a fixed canvas box: face skin, the part, the pupils, and a face-only texture without hair or clothes. Also record per-row face edges.
- Drop the face-line layer from the wrap texture. A 1 px outline smears into a thick band on a turned head.
- Trap: psd2live `render_poses` puts a label bar above the image. When you crop by height, the first row is junk, so clear it. Rows touching the box border are junk too.

### 3. Build the proxy (`scripts/head3d.py` is a working example)
- **Head:** one ring per canvas row.
  - Half-widths come from the face's front-view edge on that row.
  - Depths come from standard head proportions, scaled by the pupil spacing (IPD 63 mm). See `references/anthropometry.md`.
  - The face art is front-projected **onto the front cap only**, from silhouette to silhouette. Everything else is plain skin colour sampled from the face.
- **Parts:** rigid bodies, or boards hinged where they meet the head.
  - Derive a board's angle from the art: `flare = asin(projected protrusion / true width)`, where true width comes from an anatomical aspect ratio (ear W/H ≈ 0.58).
  - Ears came out at 39–41°, which is a real cephalo-auricular angle. That agreement is a good sanity check.
  - Clip art that is drawn "under" another part (inside the head) at the hinge line.
- **Front view = art:** every vertex sits at its canvas (x, y). Rendering the proxy at rest must reproduce the art. Check this first.
- **Render setup:** Blender headless with `-b --factory-startup --python-exit-code 1 -P script -- args`, an orthographic camera at 1 Blender unit = 100 px, and Cycles with emission-only shaders. Use the "Standard" view transform with a transparent film; Filmic/AgX would shift ID colours.
- Recalculate normals with `bmesh.ops.recalc_face_normals`. On the first try the camera saw the back of the head.
- **Rotation pivot:** parent everything to an empty at the neck. Call `view_layer.update()` before setting `matrix_parent_inverse`; otherwise the children shift by the pivot's location.

### 4. Render each rig key three ways
- `ref`: the art wrapped on the head. This is what you show the owner.
- `id`: flat ID colours (face art region, each part, pupils) with the head drawn. Use it to measure visibility and the face-art edge.
- `ears` / part-only: the same with the head hidden. Use it to measure the **whole** part (position, size) and the pupils.
  - Pupil markers sit inside the face surface, so read them here, not in `id`.
  - Moving markers forward to make them visible biased the vertical numbers by about 45 px.

### 5. Measure targets in terms the rig has (`scripts/measure3d.py`)
The rig's contour is psd2live's and does not move like the proxy's. So express every target **relative to something the rig also has**:
- **Sideways:** the part's inner edge vs the face-art edge, as a change from rest, as a median over rows. On the rig, apply it row by row against the rig's own contour.
  - Never align at a single row: that left a gap of 14–71 px.
- **Height:** offset below the pupils' midpoint, as a change from rest. Hang it from the rig's pupils.
- **Size:** bbox width/height ratio of the whole (unoccluded) part, which captures foreshortening (near ear ≈ 1.2× wide at a turn).
- **Hidden:** if visible area is under 5% of rest, the head hides the part. On the rig, tuck it a few px behind the cheek.
  - Do not place it where the unoccluded 3D says. The rig has no head side to hide it behind.
- **What the rig's layers hide:** leave that to them. Place the whole part, and let face and hair layers cover what they cover.

### 6. Fit keys in a closed loop
- On the X×Y grid (5×5 here), for every key: measure the part, compute the move, and write a rig_deform translate/scale. Repeat 3–6 passes.
- Keep a per-key, per-mesh gain: px actually moved / px asked. rig_deform units are the parent's normalised space, so a gain measured on one mesh is wrong for another.
- Parts that move together form one unit (meshes + a proxy layer to measure). A part's helper material rides in the same unit.
- **Movement units: measure them, don't read them.** Move each mesh by a small known step at one key, read the bbox change, and move it back.
  - psd2live's `mesh_get_topology` bounds were 2–17× off for the ear meshes. Two neighbours even looked swapped.
  - One mesh flew 850 px on its first pass. Another crawled, about 1/17 of each requested step, and never converged.
  - Do the same probe for any new kind of part before trusting the loop.
- Log the ops (jsonl) and make the fit a rebuild step. Post-bake edits are lost on every rebuild, so re-solve; never replay stored numbers.

### 7. Add the material that 3D reveals
When the proxy shows a surface the art never drew, first ask whether 2D convention hides it instead. **The side of the head between cheek and near ear is NOT filled in Live2D. The ear stays on the contour (see Judgement calls), and the strip below was rejected by the owner.** Hidden material is still right for temple arms behind the hinges and the back of the hair. The rules below came from the ear strip and hold for any hidden material.
- Generate or commission it so that it is **invisible at rest**: only under opaque art, never under soft edges. Verify by compositing the rest pose with and without it: changed pixels must be 0.
- Make it ride with its part (same unit), with a vertical taper, in a colour sampled from the neighbouring art.
- **Check the new material alone on magenta for holes before rebuilding.** Holes are what read as dark lines on turns.
  - The face's own matte edge was speckled on one side. The strip skipped those pixels and got a dotted band of holes.
  - Fill under every soft pixel in a narrow zone around the junction, measure the rest change (32 px > 10 there), and compare at 4×.
- **Where it meets the part, it must also go under the part's soft (partly clear) edge.**
  - A matte edge stopping at the opaque pixels leaves a jagged dark fringe once the part moves.
  - Allow those few rest pixels, and measure how many change.
- **Where the art was cut at a junction (the ear at the face line), the cut shows on turns as a pasted-on seam.**
  - Start the new material at the part's own outermost opaque colour and blend to skin over ~16 px. Smooth that colour over rows and clamp it near skin, or outline rows smear sideways as streaks.
  - No contact shade there. The art pales toward its cut, and a darker strip beside it turned that pale rim into a light line.
  - Judge it offline first: composite the layers with the unit shifted ~100 px off the cheek over the back-hair colour, before a 25-minute rebuild.
- **Clean the part's own soft edge where the new material will sit behind it.** Matted art carries the old background's dark in its edge pixels: give those pixels the colour of the nearest opaque pixel (alpha kept), only where the rest pose hides them.
- **Shape the material's ends like anatomy, not rows.**
  - A flat bottom read as a pale block, and a long fade over dark hair read as a gray smudge.
  - Bottom that worked: a lower edge rising from the earlobe toward the cheek like the jaw angle (8 px fade).
  - Top, where it meets hair (judged at the extreme pose X45+Y30, where it shows most):
    - A 40-row row fade read as a straight line: "the hair looks cut off".
    - Thin pointed strand tips read as a regular white sawtooth. Convex clumps with sharp notches between them read as a torn cut-out.
    - What worked: the soft bottom of a hair mass, i.e. a shallow sag (~10 px) plus 3 broad rounded bumps (a sum of gaussians, so it can't form notches), with a 3 px edge and a 20 px smooth ramp up from the part.
    - Prototype edge shapes at the runtime scale (0.65×) over the hair colour before a rebuild; each wrong guess costs a 25-minute rebuild.
- **Keep its draw order with its part.** Sliding it under a neighbour can expose that neighbour's hidden outline.
- **Re-aim anything that meets the part.** When the near ear stood off the cheek, the glasses temple (aimed inside the ear's back edge) lay across the ear. In 3D a temple meets the ear at its root and runs on behind it, so its tip goes to the ear's front edge on the temple's own row (`temple_fit.EAR_ROOT_INSET`).
- First model: `p2l_export.ear_skin`, a 130 px skin strip under each ear, hidden at rest.

### 8. Verify where the owner will look, and show the 3D next to it
- psd2live's preview is not the runtime. Check the **exported moc3** with the Cubism Core (`cubism_eval.py`: drawable vertices at any parameters), then capture in VTube Studio at the same poses.
  - With the iPhone connected, hold FacePosition at 0, or the model moves between captures.
- Give the owner side-by-side sheets: 3D reference, previous, now. Include zooms of the part. Say plainly what the 3D says and where the 2D had to compromise.
- **Aligning the sheets:** crop the same canvas region from each image.
  - Proxy renders: render px = canvas − render-box origin.
  - VTS captures: find screen = s·canvas + t by template-matching the opaque rest face into the front capture. Redo this after any restart or framing change.
- **Zoom in at full resolution** before calling it done. Fringes and hard material edges don't show at sheet scale.

## Judgement calls

- **3D is a reference, not the target, for anything that meets the face contour.** A 2D face is a mask with a drawn contour line; it cannot show the side of the head the way a 3D head does. Copying 3D there (ear far back near the neck line, a band of skin between) reads as a face mask stuck on a head.
  - What Live2D riggers do instead (owner-confirmed direction, sources in `references/worked-example.md`):
    - the near ear stays on the cheek contour, its root tucked under the face;
    - the contour line beside it is erased as the head turns, so the jaw line ends at the earlobe;
    - the turn is sold by the inner face (cheek widening, features moving), not by the contour;
    - widening is "a little" (~1.05-1.1x).
    - up/down: only a little parallax (a quarter of the 3D slide), or the ear slides off the contour's slant and sinks into the face. Check the visible width at every key, not only the yaw keys.
  - Use 3D for what 2D conventions agree with: angles, which part hides (far ear), how much things inside the face move (glasses, nose). Before acting on a 3D number for a contour-attached part, check how riggers handle that part.
  - An AI judge passing the result is not the owner passing it. The judge scored it against the 3D reference I gave it.

- **Owner complaint vs 3D truth:**
  - "Ear looks detached" (dark hair between cheek and ear) was first read as "3D says skin goes there", so skin was added in the gap. The owner rejected the result.
  - The 2D answer was the glued ear plus erasing the contour line beside it. Gluing had been right; erasing the line was the missing half.
- **Single-number vs per-row:** contours curve, so use medians or percentiles over rows, never one row or the bbox.
- **Depths are assumptions:** state the mm values you used and keep them in one table, so every part shares one head.
- **When the art can't follow:** say what new material 3D asks for (shape, size, layer order) and build or commission it. Don't stretch existing art past about 1.5×.

## References

- `references/anthropometry.md`: depth table (mm behind the pupils by row) and px/mm conversion.
- `references/worked-example.md`: the first model's files, numbers, history and the traps hit, in order. Read it before adapting the scripts.
- `scripts/head3d.py`: Blender proxy builder and renderer (ears version). Adapt the part section for other parts.
- `scripts/measure3d.py`: ID/whole-part measurement into per-key targets.
- `scripts/extract_rest.py`: rest-pose layers and measurements from the psd2live MCP.
- `scripts/match_vts.py`: canvas → VTS screen mapping by template-matching the rest face.
- `scripts/compare_sheet.py`: 3D reference | previous | now sheet on one canvas region.
