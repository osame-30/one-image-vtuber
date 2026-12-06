"""Open-mouth parts traced from the PixAI mouth itself (owner 2026-11-27: "あのままの口を模写して、かわいい曲線のまま使いたい").

The parts in use (4x_30, M-3) had been redrawn into another design: straight top line, deep bowl, dark maroon inside. This
cuts the PixAI open mouth (pixai_mouth_01, x2 + colour corrected, already on the 2048 x 3072 canvas) into the layers
psd2live rigs, in the same names and placement scheme as parts_body, and writes them beside the old ones (nothing is
replaced here):
  mouth_open_line_upper / _lower  the dark outline, split at the corners (upper = above the middle of the mouth per column,
                                  so the right-hand hook stays with the top line); colour = nearest solid outline pixel
  mouth_inner                     the inside up to the middle of the outline (clip source)
  mouth_inner_base                the dusky inside colour, grown 40 px outward so a stretched mouth never shows a gap
  teeth_upper                     the light band under the top line, grown up under the line
  tongue                          the light salmon inside
usage (from the repo root): python examples/s1_material/4x_33_mouth_from_pixai.py   -> work/s1/parts_body/mouth_pixai/
"""
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "work/s1/parts_body/_work/pixai_mouth_01_cc.png"
OUT = ROOT / "work/s1/parts_body/mouth_pixai"
X0, Y0, X1, Y1 = 960, 985, 1215, 1120   # canvas window around the mouth (994..1177 x 1012..1083)


def smooth(a, lo, hi):
    t = np.clip((a - lo) / (hi - lo), 0, 1)
    return t * t * (3 - 2 * t)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    c = np.asarray(Image.open(SRC).convert("RGB"), float)[Y0:Y1, X0:X1]
    ring = np.concatenate([c[:3].reshape(-1, 3), c[-3:].reshape(-1, 3), c[:, :3].reshape(-1, 3), c[:, -3:].reshape(-1, 3)])
    skin = np.median(ring, 0)
    lum = c.mean(-1)
    # the mouth: everything that is not skin, holes filled, biggest blob
    m = ndi.binary_fill_holes(ndi.binary_closing(np.sqrt(((c - skin) ** 2).sum(-1)) > 45, iterations=2))
    lab, n = ndi.label(m)
    m = lab == 1 + int(np.argmax(ndi.sum(m, lab, range(1, n + 1))))
    ys, xs = np.nonzero(m)
    cols = np.arange(xs.min(), xs.max() + 1)
    top = np.array([ys[xs == x].min() for x in cols], float)
    bot = np.array([ys[xs == x].max() for x in cols], float)
    mid = np.full(c.shape[1], np.nan)
    mid[cols] = (top + bot) / 2
    yy, xx = np.mgrid[:c.shape[0], :c.shape[1]]

    # outline: dark (lum 46-77 in the drawing; the inside rim is 104+), soft edge
    near = ndi.binary_dilation(m, iterations=2)
    line_a = smooth(110 - lum, 0, 45) * near
    line_a[line_a < 0.04] = 0
    line_a *= smooth(150 - lum, 0, 20)   # nothing lighter than the inside rim (a pale patch rode on the right hook)
    solid = line_a > 0.9
    _, (iy, ix) = ndi.distance_transform_edt(~solid, return_indices=True)
    line_rgb = c[iy, ix]   # nearest solid outline pixel
    upper = (yy < np.nan_to_num(mid, nan=0)[None, :]) | (np.isnan(mid)[None, :] & (yy < c.shape[0] / 2))

    # inside: the mouth minus the outer half of the outline
    inner = ndi.binary_erosion(m, iterations=3)
    inner = ndi.binary_fill_holes(inner | (m & (line_a < 0.5)))
    inner &= m
    # teeth: light, low-saturation pixels inside, the blob along the top
    sat = c.max(-1) - c.min(-1)
    teeth = inner & (lum > 175) & (sat < 45)
    lab, n = ndi.label(teeth)
    if n:
        teeth = lab == 1 + int(np.argmax(ndi.sum(teeth, lab, range(1, n + 1))))
    teeth = ndi.binary_closing(teeth, iterations=2)
    teeth_a = ndi.gaussian_filter(teeth.astype(float), 0.8)
    # grow the teeth up under the top line so a moved line never opens a gap above them
    up_fill = np.zeros_like(teeth)
    for x in np.nonzero(teeth.any(0))[0]:
        t0 = np.nonzero(teeth[:, x])[0].min()
        up_fill[max(0, t0 - 8):t0, x] = True
    teeth_a = np.maximum(teeth_a, up_fill * 1.0)
    teeth_rgb = np.where(teeth[..., None], c, np.median(c[teeth], 0))
    # tongue: the light salmon body inside
    tongue = inner & (c[..., 0] > 200) & (c[..., 1] > 115) & (c[..., 1] < 165) & ~teeth
    lab, n = ndi.label(tongue)
    tongue = lab == 1 + int(np.argmax(ndi.sum(tongue, lab, range(1, n + 1))))
    tongue = ndi.binary_fill_holes(ndi.binary_closing(tongue, iterations=3))
    tongue_a = ndi.gaussian_filter(tongue.astype(float), 1.0)
    # inside colour: what is neither teeth nor tongue, extended outward by nearest colour
    base_src = inner & ~teeth & ~ndi.binary_erosion(tongue, iterations=2) & (line_a < 0.6) & (lum < 170)   # no teeth white
    _, (iy, ix) = ndi.distance_transform_edt(~base_src, return_indices=True)
    base_rgb = ndi.gaussian_filter(c[iy, ix], (2, 2, 0))
    base_a = ndi.binary_dilation(m, iterations=40).astype(float)

    layers = {
        "mouth_inner_base": (base_rgb, base_a),
        "mouth_inner": (np.broadcast_to(np.median(c[inner], 0), c.shape), ndi.gaussian_filter(inner.astype(float), 0.6)),
        "tongue": (c, tongue_a),
        "teeth_upper": (teeth_rgb, teeth_a),
        "mouth_open_line_lower": (line_rgb, line_a * ~upper),
        "mouth_open_line_upper": (line_rgb, line_a * upper),
    }
    meta = []
    for name, (rgb, a) in layers.items():
        rgba = np.dstack([np.clip(rgb, 0, 255), np.clip(a, 0, 1) * 255]).astype(np.uint8)
        im = Image.fromarray(rgba, "RGBA")
        bb = im.getbbox()
        im.crop(bb).save(OUT / f"{name}.png")
        meta.append({"name": name, "file": f"{name}.png", "left": X0 + bb[0], "top": Y0 + bb[1], "size": [bb[2] - bb[0], bb[3] - bb[1]]})
    (OUT / "layers_mouth.json").write_text(json.dumps({"source": str(SRC.relative_to(ROOT)), "layers": meta}, indent=1), encoding="utf-8")

    # review: the drawing, the parts put back together (inside clipped to mouth_inner), and each part on its own
    def canvas(name):
        e = next(x for x in meta if x["name"] == name)
        out = Image.new("RGBA", (X1 - X0, Y1 - Y0))
        out.paste(Image.open(OUT / e["file"]), (e["left"] - X0, e["top"] - Y0))
        return out
    bg = Image.new("RGBA", (X1 - X0, Y1 - Y0), tuple(int(v) for v in skin) + (255,))
    clip = canvas("mouth_inner").split()[3]
    comp = bg
    for nme in ("mouth_inner_base", "tongue", "teeth_upper"):
        im = canvas(nme)
        im.putalpha(Image.fromarray((np.asarray(im.split()[3], float) * np.asarray(clip, float) / 255).astype(np.uint8)))
        comp = Image.alpha_composite(comp, im)
    for nme in ("mouth_open_line_lower", "mouth_open_line_upper"):
        comp = Image.alpha_composite(comp, canvas(nme))
    S = 3
    tiles = [("PixAI の口", Image.fromarray(np.uint8(c))), ("パーツを重ねたもの", comp.convert("RGB"))]
    for nme, lab_ in (("mouth_open_line_upper", "上の線"), ("mouth_open_line_lower", "下の線"), ("teeth_upper", "歯"),
                      ("tongue", "舌"), ("mouth_inner_base", "口の中の色"), ("mouth_inner", "口の中の形")):
        t = Image.new("RGBA", (X1 - X0, Y1 - Y0), (255, 255, 255, 255))
        tiles.append((lab_, Image.alpha_composite(t, canvas(nme)).convert("RGB")))
    f = ImageFont.truetype("C:/Windows/Fonts/meiryo.ttc", 22)
    W, H = (X1 - X0) * S // 2, (Y1 - Y0) * S // 2
    sheet = Image.new("RGB", (W * 4, (H + 34) * 2), "white")
    d = ImageDraw.Draw(sheet)
    for i, (lab_, im) in enumerate(tiles):
        x, y = (i % 4) * W, (i // 4) * (H + 34)
        sheet.paste(im.resize((W, H), Image.LANCZOS), (x, y + 34))
        d.text((x + 8, y + 4), lab_, font=f, fill="black")
    sheet.save(OUT / "review_parts.png")
    print("wrote", [x["name"] for x in meta], "->", OUT)


if __name__ == "__main__":
    main()
