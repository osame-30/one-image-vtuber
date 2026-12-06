"""The inside of the PixAI mouth repainted as one surface (S3, 2026-11-29).

The clipped inside parts (口腔底 colour, 舌 tongue, teeth) sit under their own Turn warps and do not follow the voice
vowel warps, so a tall お showed the colour layer's smeared inpaint and the tongue's edge as a band. The owner's wish
(harness/review/mouth_research/inside_wish.png): a plain dark rose inside, a lighter tongue below, no teeth. The mask 口腔
follows every warp (mouth_trace maps it by its place between the lines), so the whole inside is painted on it by that
place, s = 0 under the upper line .. 1 on the lower: dark at the top, the tongue's dome below. The clipped parts are
emptied (same size, transparent) so their meshes and keys stay. layer_replace_image keeps meshes, keyforms and bindings.
usage (from the repo root, python): python harness/tools/mouth_inside.py <src.psd2live> <dst.psd2live> [--nohooks] [--sheet out.png]
  --nohooks: also the lip lines without their inner corner strokes (strip_hooks)
"""
import sys, uuid
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parents[1])]
import mouth_seam_fit as msf

ROOT = Path(__file__).resolve().parents[2]
PARTS = ROOT / "work/s1/parts_body"
OUT = PARTS / "mouth_inside"
MASK = "口腔"
MASK_FILE = "mouth_inner"
LINES = {"上唇线": "mouth_open_line_upper", "下唇线": "mouth_open_line_lower"}   # psd2live name -> part
EMPTY = {"口腔底": "mouth_inner_base.png", "舌": "tongue.png"}   # + the teeth layer, found by role
# colours sampled from the owner's wish
THROAT = ((112, 52, 60), (150, 78, 80))   # s 0 -> .45: shadow under the upper lip into the dark inside
TONGUE = ((198, 108, 106), (218, 136, 132))   # its top edge -> s .88
BOTTOM = (186, 122, 120)   # the lower lip's inside edge
BOX = (900, 940, 380, 230)   # canvas px around the mouth for the sheet
OPENS = (0.3, 0.6, 1.0)
VOWELS = (None, "ParamVowelI", "ParamVowelU", "ParamVowelE", "ParamVowelO")


def smooth(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


def paint(src):
    """The mask's own alpha, coloured by s (place between its top and bottom edge per column) and u (-1..1 across)."""
    im = np.asarray(Image.open(src).convert("RGBA")).astype(float)
    lab, n = ndi.label(im[..., 3] > 127)
    m = lab == 1 + np.argmax(ndi.sum(np.ones_like(lab), lab, range(1, n + 1)))   # the body, not the thin ring around it
    H, W = m.shape
    cols = np.nonzero(m.any(0))[0]
    top = np.array([np.nonzero(m[:, x])[0][0] for x in cols], float)
    bot = np.array([np.nonzero(m[:, x])[0][-1] for x in cols], float)
    xs = np.arange(W)
    top, bot = (ndi.gaussian_filter1d(np.interp(xs, cols, e), 3, mode="nearest") for e in (top, bot))   # no column streaks
    Y, X = np.mgrid[0:H, 0:W].astype(float)
    s = np.clip((Y - top) / np.maximum(bot - top, 1.0), 0, 1)
    u = np.clip((X - (cols[0] + cols[-1]) / 2) / ((cols[-1] - cols[0]) / 2), -1, 1)
    lerp = lambda a, b, t: np.asarray(a, float) + (np.asarray(b, float) - np.asarray(a, float)) * t[..., None]
    rgb = lerp(*THROAT, smooth(0.0, 0.45, s))
    edge = 0.55 + 0.15 * u ** 2   # the tongue's dome: highest in the middle
    tongue = lerp(*TONGUE, smooth(edge, 0.88, s))
    tongue += 10 * np.exp(-((u / 0.35) ** 2 + ((s - 0.72) / 0.12) ** 2))[..., None]   # soft shine
    rgb = rgb + (tongue - rgb) * smooth(edge - 0.06, edge + 0.06, s)[..., None]
    rgb = rgb + (np.asarray(BOTTOM, float) - rgb) * smooth(0.9, 1.0, s)[..., None]
    rgb *= (1 - 0.12 * smooth(0.8, 1.0, np.abs(u)))[..., None]   # corners a little darker
    out = np.dstack([np.clip(rgb, 0, 255), im[..., 3]]).astype(np.uint8)
    return Image.fromarray(out, "RGBA")


def body(src):
    """The mask's body (the largest alpha component, not the thin ring around it)."""
    lab, n = ndi.label(np.asarray(Image.open(src).convert("RGBA"))[..., 3] > 127)
    return lab == 1 + np.argmax(ndi.sum(np.ones_like(lab), lab, range(1, n + 1)))


def strip_hooks(line, mask, keep=4.0, fade=4.0):
    """The lip line without its inner corner strokes: pixels deeper than keep px inside the mask's body fade out
    (over fade px). The outer stroke runs along the body's edge and stays; the hooks and the grey corner fill go."""
    L = layer(line); M = layer(MASK_FILE)
    im = np.asarray(Image.open(PARTS / L["file"]).convert("RGBA")).astype(float)
    b = body(PARTS / M["file"])
    depth = np.zeros(im.shape[:2])
    d = ndi.distance_transform_edt(b)
    ox, oy = M["left"] - L["left"], M["top"] - L["top"]   # mask pixel (x, y) -> line pixel (x + ox, y + oy)
    H, W = depth.shape
    ys, xs = np.mgrid[0:H, 0:W]
    mx, my = xs - ox, ys - oy
    ok = (mx >= 0) & (my >= 0) & (mx < d.shape[1]) & (my < d.shape[0])
    depth[ok] = d[my[ok], mx[ok]]
    im[..., 3] *= 1 - smooth(keep, keep + fade, depth)
    return Image.fromarray(im.astype(np.uint8), "RGBA")


def layer(name):
    import json
    return next(l for l in json.loads((PARTS / "layers_body.json").read_text(encoding="utf-8"))["layers"] if l["name"] == name)


def textures():
    OUT.mkdir(parents=True, exist_ok=True)
    paint(PARTS / "mouth_inner.png").save(OUT / "mouth_inner_painted.png")
    for f in (*EMPTY.values(), "teeth_upper.png"):
        Image.new("RGBA", Image.open(PARTS / f).size, (0, 0, 0, 0)).save(OUT / f"empty_{f}")
    for n in LINES.values():
        strip_hooks(n, MASK_FILE).save(OUT / f"{n}_nohooks.png")


def req():
    ov = msf.g.c.call("workspace_overview", {"request": {}})["data"]
    return {"state": ov["state"], "request_id": str(uuid.uuid4()), "project_id": ov.get("project_id")}


def sheet(out):
    """Rows: あ (no vowel), い, う, え, お; columns: the openings."""
    from p2l_review import pose_sheet
    kana = dict(zip(VOWELS, "あいうえお"))
    poses = [(f"{kana[v]} {o}", ",".join(f"{k}={x}" for k, x in {"ParamMouthOpenY": o, **({v: 1.0} if v else {})}.items()))
             for v in VOWELS for o in OPENS]
    pose_sheet(out, BOX, poses, tile=360, cols=len(OPENS))
    print("sheet", out, flush=True)


def layers():
    d = msf.g.c.call("workspace_overview", {"request": {"limit": 400}})["data"]["layers"]
    items = d["items"] if isinstance(d, dict) else d
    return items


def work(r, sheet_out):
    L = layers()
    by_name = {l["name"]: l["id"] for l in L}
    teeth = [l for l in L if any(k in (l.get("role", "") + l["name"]).lower() for k in ("teeth", "tooth", "牙", "齿"))]
    print([(l["id"], l.get("role")) for l in L if 22 <= int(l["id"].rsplit("#", 1)[-1] or 0) <= 33])
    print("teeth layers:", [(l["id"], l["role"]) for l in teeth])
    if sheet_out:
        sheet(str(sheet_out).replace(".png", "_before.png"))
    todo = [(by_name[MASK], OUT / "mouth_inner_painted.png")] + [(by_name[n], OUT / f"empty_{f}") for n, f in EMPTY.items()]
    todo += [(l["id"], OUT / "empty_teeth_upper.png") for l in teeth]
    if "--nohooks" in sys.argv:
        todo += [(by_name[n], OUT / f"{f}_nohooks.png") for n, f in LINES.items()]
    for lid, p in todo:
        d = msf.g.c.call("workspace_call", {"operation": "layer_replace_image", "wait_ms": 30000, "request": {
            **req(), "layer_id": lid, "path": str(p.resolve())}})
        body = d if "data" not in d else d["data"]
        msf.g.job(body)
        print("replaced", lid, "<-", p.name, flush=True)
    if sheet_out:
        sheet(sheet_out)


if __name__ == "__main__":
    src, dst = sys.argv[1:3]
    sheet_out = Path(sys.argv[sys.argv.index("--sheet") + 1]) if "--sheet" in sys.argv else None
    textures()
    msf.session(src, dst, lambda r: work(r, sheet_out))
