"""S1 model -> psd2live input PSD (layer names psd2live's classifier reads; see psd2live core/LayerClassifier.kt, PartRoles.kt).

usage (from the repo root): python harness/tools/p2l_export.py [--out work/s2/p2l_input]
  reads work/s1/model/layers.json, writes <out>/layers.json + model_p2l.psd

- Our _L/_R are SCREEN sides; psd2live's left/right are the CHARACTER's, so _L -> "_r" and _R -> "_l".
- Every layer is written visible (psd2live switches closed eye / open mouth by their tags); empty layers are dropped.
- Groups are dropped: names carry part and side.
"""
import argparse, json, os, re, subprocess
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]

# our base name (side stripped) -> psd2live name. Role words (shadow, highlight, lower, lid, sleeve, side, ahoge) are read by PartRoles.
NAMES = {
    "back hair": "back hair", "back hair_nape": "back hair nape",
    "collar_back": "shirt collar back", "neck": "neck", "chin_shadow": "neck shadow", "choker": "neckwear choker",
    "neck_lower": "neckwear neck base",   # made by split_neck: neck below the choker, rides with the choker
    "neck_line": "neck line",             # outline over the shadow (body round, 11-17); its part below the cut joins neck_lower

    "shirt_front": "shirt front", "sweater_body": "topwear sweater", "chick": "topwear chick", "sweater_rib": "topwear rib",
    "collar": "shirt collar", "ear": "ear",   # sleeves: merged into sweater_body by RENAME below
    "face_fill": "face", "face_outline": "face line",
    "face_outline_ear": "face line ear",   # made by ear_junction: the contour beside each ear, faded on the near side (S3 11-24)
    "cheek": "blush", "cheek_highlight": "blush highlight",
    "nose_shadow": "nose shadow", "nose_highlight": "nose highlight", "nose_line": "nose line",
    "mouth_inner": "口腔", "tongue": "舌", "teeth_upper": "上牙",
    # psd2live moves 下牙 with the lower lip, so it showed as a white rim along the bottom of every open shape (a, o,
    # laugh), not only in い/え as drawn (2026-11-25 renders). Left out; the material stays in parts_body.
    "teeth_lower": None,
    "mouth_inner_base": "口腔底",   # cavity colour drawn larger, clipped to 口腔 (psd2live spec 嘴巴与口腔; S2 QA M-3)
    # both open-mouth lines become ONE "mouth" drawing: the default preset's tongue-out module (MouthTongueAlgorithm) refuses
    # lip-line roles ("Mouth tongue v2 requires a single fitted mouth drawing"). Layers sharing a name are merged.
    "mouth_open_line_upper": "mouth", "mouth_open_line_lower": "mouth",
    # mouth_close is left out: psd2live 3.8.0 refuses a closed-drawing swap next to the split mouth ("Use mouth vowel v1
    # for closed-drawing swaps"); its generator closes 上唇线/下唇线 itself. Upstream issue #72 tracks lines from the closed mouth.
    "mouth_close": None,
    "eyelid_shade_lower": "eyelash lower shadow", "eyelid_shade_upper": "eyelash shadow", "eyewhite": "eyewhite",
    "iris": "iris", "highlight": "iris highlight", "lash_lower": "eyelash lower lash", "lash_upper": "eyelash",
    "eyelid_line": "eyelash lid line", "eye_closed": "eye close", "eyebrow": "eyebrow",
    "hair base": "front hair base", "side hair": "front hair side hair",
    "glasses_lens": "glasses lens", "glasses_pad": "glasses pad", "glasses_hinge": "glasses hinge",
    "glasses_bridge": "glasses bridge", "glasses_frame": "glasses frame",
    "glasses_temple": "glasses temple",   # arms behind the hinges (S3 11-20); hidden at rest by temple_fit, shown on the near side
    "glasses_frame_over": "glasses frame 2",   # faint frame drawn above the bangs, moves with the glasses (owner choice A, 11-16)
    "ahoge": "front hair ahoge", "stray hair": "front hair stray",
}
SIDE = {"L": "r", "R": "l"}   # screen side -> character side
# Layers handed over under another of our names (then merged with it). Sleeves as "arm sleeve" or "topwear sleeve" got their
# own turn warp and came off the shoulders at BodyAngleX±10 (S2 QA M-4); they overlap neither chick, rib nor shirt front.
RENAME = {"sleeve_L": "sweater_body", "sleeve_R": "sweater_body"}
# --mouth split: separate lip lines (needs mouth.tongue off; p2l_build --off mouth.tongue). split-close also hands over the
# drawn closed mouth (needs mouth vowel v1). Trying these for S2 QA M-3 (spiky closed mouth made from the merged open line).
MOUTH = {"merged": {},
         "split": {"mouth_open_line_upper": "上唇线", "mouth_open_line_lower": "下唇线"},
         "split-close": {"mouth_open_line_upper": "上唇线", "mouth_open_line_lower": "下唇线", "mouth_close": "mouth close"},
         "closed": {"mouth_open_line_upper": None, "mouth_open_line_lower": None, "mouth_close": "mouth"}}   # drawn closed line as the fitted drawing


def p2l_name(name):
    m = re.fullmatch(r"(.+?)_([LR])", name)
    base, side = (m.group(1), SIDE[m.group(2)]) if m else (name, None)
    num = re.fullmatch(r"front hair_(\d+)", base)
    out = f"front hair {num.group(1)}" if num else NAMES[base]   # KeyError = new layer, add it to NAMES
    return f"{out}_{side}" if side else out


def split_bridge(layers, base, out):
    """psd2live keys "glasses bridge" on the face warp with its own AngleX/Y forms while the frames ride a shared Pair warp,
    so the bridge wandered off the frames when turning (owner, 2026-11-16). Cut it at its centre and hand each half to
    the frame on that side; same-name layers are merged below, so the bridge then moves with the frames."""
    for L in layers:
        if L["name"] != "glasses_bridge":
            yield L
            continue
        im = Image.open((base / L["file"]).resolve()).convert("RGBA")
        xs = np.nonzero(np.asarray(im)[..., 3].any(0))[0]
        mid = (xs[0] + xs[-1] + 1) // 2
        for side, box in (("L", (0, 0, mid, im.height)), ("R", (mid, 0, im.width, im.height))):
            f = out / f"bridge_{side}.png"
            piece = Image.new("RGBA", im.size)
            piece.paste(im.crop(box), box[:2])
            piece.save(f)
            yield {**L, "name": f"glasses_frame_{side}", "file": str(f)}   # screen-left half joins the screen-left frame


def canvas(L, base, size):
    im = Image.new("RGBA", size)
    im.alpha_composite(Image.open((base / L["file"]).resolve()).convert("RGBA"), (L.get("left", 0), L.get("top", 0)))
    return np.asarray(im).astype(np.float32)


FADE_TOP = (862, 905)           # canvas rows: the upper neck is clear above the first, solid below the second
JUNCTION = {"l": 1094, "r": 1061}   # rows where the jaw meets the neck's left / right edge at rest (owner's outline ends)
EDGE_SOFT = 24                  # px the side edges soften over above those rows


def fade_top(neck):
    """The artist's extension (rows 858-1094, hidden behind the jaw at rest) showed as a pale panel with a straight top edge
    over the back hair when the head turned and tilted (owner, S3 iPhone test 11-22: "首の輪郭が頭と繋がってない、ぶった切りの
    線"; mostly the export's leaning neck top, see p2l_build face.neck). The top rows fade out and above the jaw junctions
    the side edges soften, so wherever the upper neck shows it runs into the hair instead of ending on a cut. Kept short:
    under the ear on a turn the upper neck is skin that must stay opaque. The neck below the jaw is unchanged."""
    a = neck[..., 3] / 255
    rows = np.arange(a.shape[0])[:, None]
    a *= np.clip((rows - FADE_TOP[0]) / (FADE_TOP[1] - FADE_TOP[0]), 0, 1)
    cols = np.arange(a.shape[1])[None, :]
    solid = neck[..., 3] > 128
    xl = np.where(solid, cols, a.shape[1]).min(1)[:, None]; xr = np.where(solid, cols, -1).max(1)[:, None]
    for d, (y_j, ramp) in {"l": (JUNCTION["l"], cols - xl), "r": (JUNCTION["r"], xr - cols)}.items():
        w = np.clip((y_j - rows) / 40, 0, 1)   # 0 at the junction, full softening 40 rows above it
        a *= 1 - w * (1 - np.clip(ramp / EDGE_SOFT, 0, 1))
    neck[..., 3] = a * 255
    return neck


ORIGINAL = ROOT / "work/s1/base/base_2x.png"   # the original art at the model's canvas size


def _smooth(v, k):
    g = np.exp(-np.arange(-k, k + 1) ** 2 / (2 * (k / 2) ** 2))
    return np.convolve(np.pad(v, k, mode="edge"), g / g.sum(), "valid")


def clean_neck_line(line, neck, choker):
    """The neck outlines as clean anti-aliased strokes (owner 11-24: "首の部分の線がガビガビで、筋が通ってない"). The material's
    lines were hard-edged (15-19 % soft pixels vs 47 % on the face line) and blotchy: dark at the top, a pale stretch with
    specks below, a step at the choker - and the neck fill's left edge had notches, so bits of background showed between
    line and skin. Each side is redrawn on the material line's own centre (smoothed over rows), with its width (smoothed,
    2-4.5 px) and the original art's line colour at that centre (where the original shows the line; smoothed over rows),
    from the jaw down to where the choker begins; below it the material's line stays (there the original's neck line runs
    beside the collar's lines, and a tracked stroke jumped onto them).
    Under the stroke the neck fill is extended by 3 px (the colour of the nearest skin), so no gap can open beside it."""
    orig = np.asarray(Image.open(ORIGINAL).convert("RGB")).astype(np.float32)
    H, W = line.shape[:2]
    cols = np.arange(W)
    mid = np.median(np.nonzero((neck[..., 3] > 128).any(0))[0])
    out = np.zeros_like(line)
    for left in (True, False):
        a = line[..., 3] * ((cols < mid) if left else (cols >= mid))[None, :]
        rows = np.nonzero((a > 128).any(1))[0]
        if not len(rows):
            continue
        # follow ONE stroke row by row from its middle (the material splits into several near the collar): within 4 px of
        # the previous row's centre, the original's own line pixels where it shows the line, else the material's
        lineness = lambda px: np.clip((px[:, 0] - px[:, 1] - 40) / 60, 0, 1) * np.clip((450 - px.sum(1)) / 150, 0, 1)
        def step(y, c):
            win = np.arange(max(0, int(round(c)) - 4), min(W, int(round(c)) + 5))
            wo = lineness(orig[y, win])
            if wo.sum() > 0.5:
                return float(np.average(win, weights=wo)), True
            wm = a[y, win]
            return (float(np.average(win, weights=wm)), True) if wm.sum() > 0 else (c, False)
        y_mid = rows[len(rows) // 2]
        c_mid = float(np.average(cols, weights=a[y_mid]))
        track = {y_mid: c_mid}
        for direction in (-1, 1):
            c, miss, y = c_mid, 0, y_mid + direction
            while rows.min() <= y <= rows.max() and miss <= 4:
                c, found = step(y, c)
                miss = 0 if found else miss + 1
                if found:
                    track[y] = c
                y += direction
        ys = np.array(sorted(track))
        under = [y for y in ys if choker[:y + 1, max(0, int(track[y]) - 6):int(track[y]) + 7].any()]
        stop = under[0] if under else ys[-1] + 1   # the stroke ends where the choker starts over it
        side = (cols < mid) if left else (cols >= mid)
        out[stop:, side] = line[stop:, side]
        ys = ys[ys < stop]
        cx = _smooth(np.array([track[y] for y in ys]), 3)
        wd = np.array([max(1, (a[y, max(0, int(c) - 4):int(c) + 5] > 128).sum()) for y, c in zip(ys, cx)], np.float32)
        wd = np.clip(_smooth(wd, 10), 2.0, 4.5)
        core = np.array([orig[y, int(c) - 2:int(c) + 3][np.argmin(orig[y, int(c) - 2:int(c) + 3].sum(1))] for y, c in zip(ys, cx)])
        ok = (core[:, 0] - core[:, 1] > 40) & (core.sum(1) < 450)   # dark red: the line itself shows there
        i = np.arange(len(ys))
        col = np.stack([_smooth(np.interp(i, i[ok], core[ok, ch]), 8) for ch in range(3)], -1) if ok.any() else np.tile(core.mean(0), (len(ys), 1))
        for k, y in enumerate(ys):
            ar = np.clip(wd[k] / 2 + 0.5 - np.abs(cols - cx[k]), 0, 1) * min(1.0, (k + 1) / 6)   # tapered top only
            on = ar > 0
            out[y, on, :3] = col[k]
            out[y, on, 3] = np.maximum(out[y, on, 3], 255 * ar[on])
            # fill under the stroke: from the stroke's outer edge inward (never outside it), skin up to the neck fill
            d = (cols - cx[k]) if left else (cx[k] - cols)   # + toward the neck's middle
            inner = cols[(d >= -wd[k] / 2) & (d <= wd[k] / 2 + 3) & (neck[y, :, 3] < 250)]
            solid = np.nonzero(neck[y, :, 3] >= 250)[0]
            if len(inner) and len(solid):
                src = solid[np.argmin(np.abs(solid[:, None] - inner[None, :]), 0)]
                neck[y, inner, :3] = neck[y, src, :3]
                neck[y, inner, 3] = 255
    return out, neck


def split_neck(layers, base, out, size):
    """psd2live bends the neck by a weight that runs from the neck layer's bottom (y~1619, under the collar) to its top, so
    at the choker the neck still turned about half as far as the head and slid under the choker (owner, 2026-11-16). Cut
    neck and chin_shadow along the middle of the choker band: the upper neck keeps the bend and ends (weight 0) under the
    choker; the lower neck, with the shadow that fell on it baked in, is tagged like the choker and stays on the body.
    The choker goes through as drawn: cutting the dark block at its right end (choker_end, 11-22) left a hole beside the
    neck line at rest; that end had looked lifted because neck_fit.choker_hug squeezed the band (fixed there, 11-24)."""
    by = {L["name"]: L for L in layers}
    ch = canvas(by["choker"], base, size)[..., 3] > 128
    cols = np.nonzero(ch.any(0))[0]
    rows = np.arange(size[1])[:, None]
    top = np.where(ch, rows, size[1]).min(0)[cols]
    bot = np.where(ch, rows, -1).max(0)[cols]
    cut = np.interp(np.arange(size[0]), cols, (top + bot) / 2)                 # nearest band row outside the choker
    cut = np.convolve(np.pad(cut, 8, mode="edge"), np.ones(17) / 17, "valid")   # smooth the line
    lower = (rows >= cut[None, :])[..., None]
    neck, shadow = canvas(by["neck"], base, size), canvas(by["chin_shadow"], base, size)
    # The shadow is painted into the neck and handed over empty (then dropped). As its own layer psd2live squashed it toward
    # the jaw when looking up and its bottom became an angular band on the neck (S2 QA r3 M-1, gone with --hide "neck
    # shadow"); a 60 px blur only softened the band, and keeping a 120 px ramp under the jaw moving changed the rest pose.
    a0 = shadow[..., 3:] / 255
    neck[..., :3] = neck[..., :3] * (1 - a0) + shadow[..., :3] * a0
    shadow[..., 3] = 0
    line = canvas(by["neck_line"], base, size) if "neck_line" in by else np.zeros_like(neck)
    line, neck = clean_neck_line(line, neck, canvas(by["choker"], base, size)[..., 3] > 128)
    sl = shadow * lower                                     # shadow below the cut, clipped to the neck as in the rig
    sl[..., 3] *= neck[..., 3] / 255
    rgb, a = neck[..., :3], neck[..., 3:] * lower / 255     # lower neck, then its shadow, then its outline on top
    for over in (sl, line * lower):
        a_o = over[..., 3:] / 255
        a_new = a_o + a * (1 - a_o)
        rgb = (over[..., :3] * a_o + rgb * a * (1 - a_o)) / np.maximum(a_new, 1e-6)
        a = a_new
    # chin_shadow (empty now, see above) would be dropped as empty; the upper neck ends at the cut.
    pieces = {"neck": fade_top(neck * ~lower), "neck_lower": np.concatenate([rgb, a * 255], -1), "chin_shadow": shadow,
              "neck_line": line * ~lower, "choker": canvas(by["choker"], base, size)}
    for L in layers:
        if L["name"] == "choker":
            f = out / "trim_choker.png"
            Image.fromarray(pieces["choker"].round().clip(0, 255).astype(np.uint8)).save(f)
            yield {**L, "file": str(f), "left": 0, "top": 0}
            continue
        if L["name"] not in ("neck", "chin_shadow", "neck_line"):
            yield L
            continue
        for name in {"neck": ["neck", "neck_lower"]}.get(L["name"], [L["name"]]):
            f = out / f"split_{name}.png"
            Image.fromarray(pieces[name].round().clip(0, 255).astype(np.uint8)).save(f)
            yield {**L, "name": name, "file": str(f), "left": 0, "top": 0}


EAR_EDGE_CLEAN = 6         # px of the ear's inner edge whose soft pixels get the ear's own colour (matte carried dark hair)


def ear_junction(layers, base, out, size):
    """Ears on head turns, the Live2D way (owner, S3 11-24: "耳変だね ... 3dの真似じゃなくて、live2dでしかできない、嘘みたいな
    ものが必要なのかも"). Real-head placement from the 3D proxy (11-23: near ear 60-100 px off the cheek, a side-of-head
    skin strip between; kept in work/s3/ear3d/p2l_export_strip_2026-11-24.py) read as a face mask stuck on a head. Riggers
    keep the near ear on the cheek contour (glasses_fit.ear_targets) and erase the contour line beside it as the head
    turns, so the jaw line ends at the earlobe (note.com/himono_vtuber, x.com/kawase1234567, note.com/925__niconico).
    Here the face line beside each ear (the ear's rows, that side of the face) becomes its own layer "face line ear",
    which temple_fit fades on the near side. A hard row cut, so the rest pose is unchanged."""
    by = {L["name"]: L for L in layers}
    face = canvas(by["face_fill"], base, size)
    fa = face[..., 3] >= 254
    mid = np.median(np.nonzero(fa.any(0))[0])   # face centre column: which side a contour pixel belongs to
    spans = {}
    for L in layers:
        if L["name"] == "face_outline":
            line = canvas(L, base, size)
            rest = line.copy()
            for side, (y0, y1) in spans.items():
                seg = np.zeros_like(line)
                xs = slice(0, int(mid)) if side == "L" else slice(int(mid), size[0])
                seg[y0:y1 + 1, xs] = line[y0:y1 + 1, xs]
                rest[y0:y1 + 1, xs] = 0
                f = out / f"face_line_ear_{side}.png"
                Image.fromarray(seg.astype(np.uint8)).save(f)
                yield {**L, "name": f"face_outline_ear_{side}", "file": str(f), "left": 0, "top": 0}
            f = out / "face_line_rest.png"
            Image.fromarray(rest.astype(np.uint8)).save(f)
            yield {**L, "file": str(f), "left": 0, "top": 0}
            continue
        side = L["name"][-1] if L["name"] in ("ear_L", "ear_R") else None
        if side is None:
            yield L
            continue
        ear = canvas(L, base, size); ea = ear[..., 3] > 128
        inw = 1 if side == "L" else -1   # inward on screen: the screen-left ear's face is to its right
        rows = [y for y in np.nonzero(ea.any(1))[0] if fa[y].any()]
        inner_rows = [(y, (lambda xs: xs.max() if side == "L" else xs.min())(np.nonzero(ea[y])[0])) for y in rows]
        spans[side] = (inner_rows[0][0], inner_rows[-1][0])
        # the ear's soft inner edge carries the dark of the original background (see-through matte); where the opaque face
        # hides it at rest those soft pixels take the colour of the nearest opaque ear pixel outward (alpha kept), so a
        # row the turned face doesn't quite cover shows ear colour, not a dark speck. The rest pose is unchanged.
        for y, inner in inner_rows:
            for x in range(inner - inw * EAR_EDGE_CLEAN, inner + inw, inw):
                if 0 <= x < size[0] and 0 < ear[y, x, 3] < 254 and fa[y, x]:
                    xo = x
                    while 0 < xo < size[0] - 1 and ear[y, xo, 3] < 254 and abs(xo - x) < 30:
                        xo -= inw
                    if ear[y, xo, 3] >= 254:
                        ear[y, x, :3] = ear[y, xo, :3]
        f = out / f"ear_clean_{side}.png"
        Image.fromarray(ear.round().clip(0, 255).astype(np.uint8)).save(f)
        yield {**L, "file": str(f), "left": 0, "top": 0}


def match_bounds(layers, out, size):
    """psd2live fits each Pair warp to its meshes' bounds, so the bangs overlay ("glasses frame 2", only where hair covers
    the frame) got a smaller warp and drifted ~8 px off the real frame at X±30 (S2 QA m-2). Give it the frame's bounds with
    an alpha-1 pixel at each corner of the frame's box (invisible, 0.4%)."""
    def image(P):
        if "_im" not in P:
            P["_im"] = Image.new("RGBA", size)
            P["_im"].alpha_composite(Image.open(out / P["file"]).convert("RGBA"), (P["left"], P["top"]))
        return P["_im"]
    for side in "lr":
        frame = next((P for P in layers if P["name"] == f"glasses frame_{side}"), None)
        over = next((P for P in layers if P["name"] == f"glasses frame 2_{side}"), None)
        if not (frame and over):
            continue
        x0, y0, x1, y1 = image(frame).getbbox()
        im = image(over)
        for x, y in ((x0, y0), (x1 - 1, y0), (x0, y1 - 1), (x1 - 1, y1 - 1)):
            if im.getpixel((x, y))[3] == 0:
                im.putpixel((x, y), (*image(frame).getpixel((x, y))[:3], 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="work/s2/p2l_input")
    ap.add_argument("--src", default="work/s1/model/layers.json", help="layers.json in work/s1/model's format")
    ap.add_argument("--mouth", choices=MOUTH, default="split-close")   # psd2live 3.8.4 takes split lips + the drawn closed line with the tongue module (2026-11-25)
    ap.add_argument("--fang", action="store_true", default=bool(os.environ.get("P2L_FANG")), help="teeth_upper_fang.png in place of teeth_upper.png (owner trial 2026-11-25)")
    a = ap.parse_args()
    NAMES.update(MOUTH[a.mouth])
    out = (ROOT / a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    src = (ROOT / a.src).resolve()
    spec = json.loads(src.read_text(encoding="utf-8"))
    layers = []
    size = (spec["width"], spec["height"])
    for L in ear_junction(list(split_neck(list(split_bridge(spec["layers"], src.parent, out)), src.parent, out, size)), src.parent, out, size):
        f = (src.parent / L["file"]).resolve()
        if a.fang and L["name"] == "teeth_upper":
            f = f.with_name("teeth_upper_fang.png")   # drawn on the same canvas offset as teeth_upper
        if NAMES.get(L["name"], "") is None:
            continue
        if not (np.asarray(Image.open(f).convert("RGBA"))[..., 3] > 0).any():
            print("drop empty:", L["name"])
            continue
        name = p2l_name(RENAME.get(L["name"], L["name"]))
        prev = next((P for P in layers if P["name"] == name), None)
        if prev:   # merge into one canvas-size layer, drawn in stacking order
            if "_im" not in prev:
                prev["_im"] = Image.new("RGBA", (spec["width"], spec["height"]))
                prev["_im"].alpha_composite(Image.open(out / prev["file"]).convert("RGBA"), (prev["left"], prev["top"]))
            prev["_im"].alpha_composite(Image.open(f).convert("RGBA"), (L.get("left", 0), L.get("top", 0)))
            continue
        layers.append({"name": name, "file": Path(*[".."] * len(out.relative_to(ROOT).parts), f.relative_to(ROOT)).as_posix(),
                       "left": L.get("left", 0), "top": L.get("top", 0)})
    match_bounds(layers, out, size)
    for i, P in enumerate(layers):
        if "_im" in P:
            P.update(file=f"merged_{i}.png", left=0, top=0)
            P.pop("_im").save(out / P["file"])
    names = [L["name"] for L in layers]
    # Clip the cavity colour (drawn larger), tongue and teeth to 口腔, as psd2live's spec asks. A PSD clipping run clips
    # every layer in it to the first non-clipping layer below, so they must sit right above 口腔.
    if "口腔" in names:
        i = names.index("口腔")
        for j in range(i + 1, len(names)):
            if names[j] not in ("口腔底", "舌", "上牙", "下牙"):
                break
            layers[j]["clipping"] = True
    (out / "layers.json").write_text(json.dumps({"width": spec["width"], "height": spec["height"], "layers": layers},
                                                ensure_ascii=False, indent=1), encoding="utf-8")
    subprocess.run(["node", str(ROOT / "harness/tools/psd_writer/build_psd.mjs"), str(out / "layers.json"), str(out / "model_p2l.psd")], check=True)
    (out / "names.txt").write_text("\n".join(names), encoding="utf-8")   # console is cp932; 线 etc. won't print


if __name__ == "__main__":
    main()
