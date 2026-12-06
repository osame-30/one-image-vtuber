# Worked example: the first model (S3, 2026-11)

Project root: this repository (paths below are relative to it).

- Rig: psd2live (MCP server on port 23999).
- Export: Cubism 5.0 moc3 for VTube Studio.
- Tracking: iPhone.

Every fit runs after the bake, inside `harness/tools/s3_rebuild.py`, so a full rebuild re-solves it.

## Files

| File | What it does |
|---|---|
| `harness/tools/glasses_fit.py` | Closed-loop key fitter. `units()` defines the rigid groups: glasses (per side, 5 parts), nose, and ears with their skin strip. `ear_targets()` reads the 3D targets. `edges()` gives per-row layer edges. |
| `work/s3/ear3d/extract_rest.py` | Rest-pose layer renders and `rest.json` (pupils, ear bboxes, per-row face edges). Needs the project loaded on the MCP server. |
| `work/s3/ear3d/head3d.py` | The Blender proxy (copy in `scripts/`). |
| `work/s3/ear3d/measure3d.py` | Measures the renders and writes `targets.json` (copy in `scripts/`). |
| `harness/tools/p2l_export.py` | `ear_skin()` makes the hidden side-of-head skin strips. `fade_top()` and `choker_end()` are other hidden-material fixes. |
| `harness/tools/temple_fit.py` | Temple arms: shown only on the near side, growing from the hinge, ending 18 px inside the ear's back edge. Collapsed to 10 px at the front view. |
| `harness/tools/neck_fit.py` | Neck Z-bend keyed explicitly. psd2live's blend-shape bend is not exported to Cubism 5.0. |
| `harness/tools/cubism_eval.py` | Evaluates an exported moc3 with VTube Studio's own Live2DCubismCore.dll via ctypes. Needs 64-byte moc alignment and 16-byte model alignment. |
| `harness/tools/vts_pose.py` | VTube Studio API: deploy, hold a pose, capture. |

## Rebuild order

```
merge -> p2l_export -> p2l_build -> p2l_neckfix (bake) -> open
  -> glasses -> nose -> extract_rest -> Blender head3d -> measure3d -> ears
  -> neck_fit -> temple_fit --save -> p2l_vts_fix --export
```

Then deploy to VTube Studio with the system python.

## History: what the owner saw, and what fixed it

1. **11-19, glasses "not 3D".**
   - The lenses lagged the pupils by up to 191 px, and the near lens widened (a decal on a bulging cheek).
   - Fix: rigid frame, lens plane 60 px in front of the pupils. Error dropped to 10 px or less.
2. **11-20, nose and ears** with the same method (depth model in glasses_fit). Also the temples: material drawn by the artist, near side only.
3. **11-22, ears reversed** (the far ear stayed out).
   - The depth model put the ears where a rigid head would, but the 2D contour moves its own way.
   - Fix: place the ears against the contour.
4. **11-22, neck "cut line".**
   - Root cause: psd2live's neck bend is a blend shape, and the moc3 export drops it.
   - Every preview-only check had passed while VTS showed something else. **Always verify the exported moc3.**
5. **11-23 morning, "耳が顔から離れて見える".**
   - Dark back hair showed between the cheek and the near ear.
   - Interim fix: glue the ear to the contour row by row.
6. **11-23, owner: "そのやり方で耳も調整してほしい".**
   - The Blender proxy showed the gap is real (62/101 px) and is skin.
   - Fix: 3D targets, plus the `ear skin` strip under each ear (invisible at rest; 0 px changed, verified), plus near-ear foreshortening and far-ear hiding from 3D.
   - Asked to turn the method into this skill.
7. **11-24, GPT-6.2-Astra judged rebuild11 a fail** (VTS 8 poses, read-only):
   - The strip's top showed as a straight line under the hair at X±45 (strongest at X45+Y30).
   - The ear's root read as a pasted-on seam: concha shading cut on a diagonal, then a flat pale plane. The cause was the strip's 10% contact shade next to the art's pale rim.
   - The temple tip lay across the near ear (it was aimed 18 px inside the back edge).
   - The owner report mixed rig X values with head degrees ("22°" meant X22.5 ≈ 29°).
   - Fixes: strip colour blends from the ear's outermost colour; no shade; temple tip at the ear's front edge; hairline top (below).
8. **Rounds 2-3 (rebuild12-14).**
   - The seam and temple fixes held in VTS.
   - The hairline took three tries: strand tips (sawtooth), then convex clumps (torn cut-out; Astra round 2 still failed it on this alone), then a gaussian-bump sag (soft hair-mass edge).
   - Astra's code findings fixed: the edge colour now comes from opaque pixels only, and `probe_units` undoes its probe in `finally` and stops when a mesh doesn't move, instead of returning 1 px/unit.
   - The Codex desktop app auto-updated mid-session and its CLI path changed. Resolve it from `Get-AppxPackage OpenAI.Codex` every time.

## Traps hit, in order

- psd2live `render_poses` puts a label bar above the image. The cropped first row is junk, and rows touching the box border are junk.
- Blender `-P` scripts: pass absolute paths. Relative paths resolved elsewhere.
- Without `--python-exit-code 1`, Blender returns 0 when the script raised.
- Head normals came out inward, so the camera saw the back of the head. Fix with `recalc_face_normals`, and choose the face-art polygons by their ring segment (front cap), not by normal: a normal threshold gave jagged edges.
- Pupil markers on the pupil plane sit inside the head surface. Measure them in the head-hidden pass.
- A skin strip under the ear's soft edge (alpha 222–247) changed 50 px at rest. Restrict it to under opaque art (alpha ≥ 254).
- A strip limited to "tucked" rows had a hole where the drawing leaves a few px between ear and cheek. Cover every ear row; the drawing's gap then simply moves with the ear.
- VTube Studio briefly stops responding while loading a 4096-texture model, and deploy timed out. Retrying works.
- Blender parenting: setting `matrix_parent_inverse = pivot.matrix_world.inverted()` right after setting the pivot's location used a stale identity matrix.
  - Effect: every child shifted by the pivot's location (265 px down), and the head turned about the eyes instead of the neck.
  - Fix: call `bpy.context.view_layer.update()` first.
  - The relative measurements were unaffected, since an orthographic view plus a rigid move doesn't change them. Only the reference image's placement was wrong.
- VTS: the first capture after `MoveModelRequest` was taken before the move took effect. Wait about 2 s.
  - To align captures with the canvas or the proxy, template-match the rest face (eyes to mouth, opaque) into the front capture: canvas → screen = s·canvas + t, NCC over scales. Captures taken after a restart had a different scale (0.60 → 0.66).
- First VTS result of the 3D ears (rebuild8) had three problems:
  1. **A jagged dark fringe along the ear's inner edge.** The ear's inner edge is soft and speckled (see-through matte), and the strip stopped at the opaque part.
     - Fix: within 8 px of the inner edge, go under the soft pixels too, and overlap the ear by 40 px. That costs 31 rest pixels with a difference above 10, where the soft lobe meets the soft jaw.
  2. **A hard-edged pale block over the neck below the jaw.**
     - Moving the strip under the neck (draw order 45) made the neck's outline run up through the side of the head, so that was reverted.
     - Fix: keep it with the ear (150/170) and fade its bottom over 40 rows.
  3. **The strip's top showed as a straight line under the hair.** Fix: a 40-row top fade.
- **Movement units of a helper mesh:** the right ear's skin strip shares the ear's warp, but `mesh_get_topology` reported its bounds in another space.
  - It read 309 px/unit versus the ear's 2923, so the first rig_deform flew it about 850 px out of the measuring box, and bbox() crashed on an empty render.
  - First fix, wrong: give the strip the ear's px/unit. A probe showed the reported numbers themselves were wrong:
    - ear_r read 2923 px/unit and really moves at 173;
    - its strip read 309 and moves at 2952;
    - ear_l read 362 and moves at 168.
  - The ear then crawled at about 1/17 per pass and ended 30–60 px off at every key.
  - Real fix: `glasses_fit.probe_units`. Move 0.02 units in x and in y at the X45 key, read the bbox, and move back. It is used for every ears-unit mesh.
- `--from open` after a finished run re-opens the already **fitted** baked file, since temple_fit --save overwrote it. Resume with `--from p2l_neckfix` instead: it re-bakes from the fresh `model.psd2live`.
- `s3_rebuild.py --from open` resumes after the bake (the baked file is saved at the neckfix step), instead of a full 30-minute rebuild.

## 11-24 night: the owner rejected the 3D ears

- Verbatim: 「耳変だね！多分やり方が間違ってるんだと思う」「左右向くと、見えない耳が発生するのは良いと思う。問題なのは見えてる方の耳がおかしい事。確かに首のラインに耳があるのはその通りなんだけど、ここは3dの真似じゃなくて、live2dでしかできない、嘘みたいなものが必要なのかも。」
- This came after GPT-6.2-Astra had passed the same version in round 3. The judge was told to compare against the 3D proxy.
- Web research (cubism-knowhow agent). No source fills the cheek-ear gap; all keep the near ear on the contour:
  - 925 note https://note.com/925__niconico/n/n5977ff68b787: "耳を無理に変形させるのではなく、輪郭の方を調整"; scaling "ほんの少し".
  - 乾物ひもの② https://note.com/himono_vtuber/n/n19828b07b8a3: at large turns the near ear comes in front of the contour; erase the contour line with an inverted mask; don't switch draw order (flicker).
  - kawase https://x.com/kawase1234567/status/1795685278616883359: 線消しマスク for the ear/contour line; slide the jaw-line part to show the jaw-to-cheek contour.
  - cgbox https://cgbox.jp/2019/07/25/live2d-kao-xy/: don't deform the contour much, move the inner parts.
  - 朝野ねごと https://note.com/asanonegoto/n/na305015e84ac: per-ear warps; near ear "気持ち大きく", follows closely.
  - Live2D tutorial https://docs.live2d.com/en/cubism-editor-tutorials/xy/: per-ear deformers, far ear narrower, near ear wider.
- Change (rebuild15):
  - strip removed (old code kept in work/s3/ear3d/p2l_export_strip_2026-11-24.py);
  - `ear_targets` puts the near ear on the rig contour (10th-percentile row, EAR_TUCK 8 px further under, EAR_WIDEN 0.35 → ~1.07/1.10x);
  - `p2l_export.ear_junction` splits the face line beside each ear into "face line ear_{s}";
  - `temple_fit.fade_ear_lines` fades it on the near side (0.5 at X22.5, 0 at X45).
- Trap: resuming the rebuild after the bake (`--from ear_keys`) fails in neck_fit (`KEY_INCOMPLETE`): it isn't re-runnable on a fitted project. Resume from `p2l_neckfix` (about 16 min).
- First try buried the near ear: the no-gap rule used the most-moved contour row plus an 8 px tuck and ignored the rest overlap per row, so about 20 of 80 px were under the face at X45 and the near ear looked smaller than at rest. Fix: the 10th percentile of (rest overlap + contour move) minus a 3 px tuck.
- Nods: the 3D proxy's vertical slide (ears drop ~130 px looking up, rise ~190 looking down, vs the pupils) slid the contour-glued ear along contour rows of another slant and sank it into the face (0.41x visible at X45 Y-30). Simulated on the fitted edges, then kept a quarter (EAR_NOD 0.25): 0.82-1.18x of the rest width at every key (rebuild17, deployed 11-24 night). Measure the near ear's visible width (outer edge to face edge, median over rows) at every key.

## 11-29: the mouth on head turns

- Owner: 「横向いた時の口の見え方が不自然で気持ち悪かった」. psd2live's "Mouth Deformer" moved the mouth like a decal: it shrank evenly, stayed symmetric, and sat up to 54 px from the 3D position. Looking up, it squashed お to 70% tall.
- Fix: `harness/tools/mouth_turn.py`. It is analytic and needs no Blender. Each point sits on an arch (midline 10 mm in front of the pupils, corners 6 mm further back). It is rotated by the rig's yaw then pitch, about the rig's pupil midpoint.
- **Where to write it:** `rig_create_warp` only inserts a warp directly above the meshes, which is inside the vowel warps. A turn applied there distorts every vowel. Instead, the parent deformer's own head-angle keys were rewritten: resampled to 8x8, then every X x Y key with all of its BodyLean keys. The vowels inside then turn as finished shapes.
- **Measure on the moc3 export with the Cubism Core** (`cubism_eval.Moc`): it gives exact vertices at any parameters. psd2live has no operation that reads deformer points.
  - rig_deform units are the target's normalized input bounds. Start from the rest affine, then regress each key's 2x2 response (px moved vs px asked) from the previous pass.
  - Converged in 4 passes (mean 18 → 0.2 px).
- **Trap:** measure in the head's upright frame. Here ParamAngleZ's default 6 is upright; Z 0 tilts the head 6°, which rotated the deformer's frame in the first dry run.
- The work was done on a copy (`model_baked_mouth3d`, a separate VTS model) because the owner asked to keep the live model untouched.
- **Result: the owner rejected it, the same day.** First verdict: 「ちょっと気持ち悪そう」. The owner was then shown milder versions, previewed by warping only the mouth layers over a mouth-less face render (`harness/review/mouth_research/mouth3d_variants.png`):
  - corner depth 3 mm;
  - 3 mm with half the shape change;
  - only the 3D position, shape kept.
  - All three were kept 20 px inside the cheek line. The owner still chose "元の方がいい": psd2live's own symmetric, decal-like mouth turn stays.
- Lessons for mouths:
  - **Foreshortening a mouth's far half reads as a lopsided sneer, not as depth.** A 2D mouth is a drawn symbol, like the contour. Use 3D for the mouth only if the owner asks for it after seeing a preview.
  - At X±45 the 3D-placed mouth's far end came within 15-25 px of the rig's cheek line, and the tall お touched it. The rig's cheek does not move like the proxy's, so any mouth target needs a keep-inside-the-contour rule.
  - **Preview before fitting.** A full fit plus export is about 15 min. A preview warp of the fitted render by the analytic target-to-target map takes about 2 min and shows every option side by side. Show options before building, not after.

