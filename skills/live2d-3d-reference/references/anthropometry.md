# Head depths for the proxy

## Scale

Scale everything by the pupil spacing:

```
px_per_mm = (pupil_l.cx - pupil_r.cx) / 63
```

63 mm is the adult interpupillary distance. On the first model, 354.6 px / 63 = 5.63 px/mm. Its face width of 758 px came out at 135 mm, a normal bizygomatic width, which supports this scale.

## Depth table

Depths below are in mm **behind the pupil plane**; negative values are in front of it. Rows are canvas rows. Interpolate linearly between the control points.

| What | Value (first model's canvas rows) | Notes |
|---|---|---|
| Front-view silhouette (cheek/jaw) | 293:45, 785:45, 900:48, 1000:58, 1100:40, 1180:20, chin 1235:8 | Zygomatic arch at eye height, ramus at the jaw angle, then forward along the jaw to the chin. |
| Face centre line | 293:-8, 600:-14, 785:-12, 1000:-8, 1235:-6 | The forehead and the nose bridge sit slightly in front of the pupils. The nose tip is not modelled. |
| Ear attach (tragus / helix root) | 70 | Anatomical value is about 75–80 mm behind the cornea. 70 mm suits an anime head. |
| End of the flat side of the head | ear attach + 25 | The side is roughly flat from the cheek back to past the ear. |
| Back of head | 185 above the jaw; 110 at the jaw; 90 at the chin (neck) | Glabella to back of the skull is about 190 mm. |
| Glasses lens plane | about 11 mm in front (60 px) | Fitted on the first model. A lens WRAP of 6° gives the near lens a little more width. |
| Nose tip | about 18 mm in front (100 px) | |
| Lip midline (mouth) | about 10 mm in front | Between the face centre line (~8 mm) and the nose tip. Used for the mouth's sideways slide. |
| Mouth corners | 6 mm behind the lip midline (u^2 arch, u = -1..1 corner to corner) | Real 12-18 mm on the dental arch; anime heads are flatter (the proxy's superellipse front gives only 2). 6 mm gives far/near half-widths of about 0.4/0.9 of rest at 50 deg yaw (whole width about cos 50 deg). `harness/tools/mouth_turn.py`. |

## Part shapes

- **Ear:** height from the art. True width = 0.58 × height. Flare angle = `asin(protrusion beyond the face edge / true width)`.
  - The first model came out at 39–41°. Real ears are 20–35° from the head plus their own curl, so this is plausible.
  - If the formula gives about 90°, the ear rows were mis-read (junk border pixels).
- **Glasses:** a rigid frame. Each lens follows its own pupil and stands DEPTH in front of it. Width goes as `cos(yaw ∓ WRAP) / cos(WRAP)` and height as `cos(pitch)`.

## What the numbers imply on the first model

These values are a useful sanity check for the next model.

| Effect | Value |
|---|---|
| Near ear's inner edge vs the cheek's front-view edge | 62 px off at 29° yaw, 101 px off at 50° (that gap is the side of the head, skin) |
| Near ear width | about 1.2× |
| Near ear visible area | about 1.5× |
| Far ear | fully hidden from 29° yaw on |
| Ears vs the pupils at 18° up | about 129 px lower |
| Ears vs the pupils at 24° down | about 187 px higher |
