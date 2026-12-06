"""Rest-pose material for the 3D head proxy: per-layer RGBA renders at 1:1 over BOX and the key measurements.
usage (repo root, python, project loaded on 23999): python work/s3/ear3d/extract_rest.py"""
import sys, io, base64, json
import numpy as np
from PIL import Image
sys.path.insert(0, "harness/tools")
import glasses_fit as g
BOX = (300, 200, 1500, 1300)
OUT = "work/s3/ear3d"
L = g.layer_ids()
print([n for n in L if any(k in n for k in ("face", "ear", "iris", "eye", "hair", "nose", "neck"))])


def render(ids=None):
    req = {"viewport": {"mode": "canvas_rect", "left": BOX[0], "top": BOX[1], "width": BOX[2], "height": BOX[3]}, "columns": 1,
           "target_long_edge": max(BOX[2:]), "poses": [{}]}
    if ids: req["include_layer_ids"] = ids
    res = g.c.rpc("tools/call", {"name": "view", "arguments": {"op": "render_poses", "request": req}})
    im = next(Image.open(io.BytesIO(base64.b64decode(q["data"]))) for q in res["content"] if q["type"] == "image").convert("RGBA")
    im = np.array(im.crop((0, im.height - BOX[3], BOX[2], im.height)))
    im[0, :, 3] = 0   # the crop's first row is the label bar's last
    return Image.fromarray(im)


for name, ids in [("full", None), ("face", [L["face"]]), ("ear_r", [L["ear_r"]]), ("ear_l", [L["ear_l"]])]:
    render(ids).save(f"{OUT}/rest_{name}.png")
eyes = {s: g.bbox(L[f"iris_{s}"], {}) for s in "rl"}
ears = {s: g.bbox(L[f"ear_{s}"], {}) for s in "rl"}
json.dump({"box": BOX, "eyes": eyes, "ears": ears}, open(f"{OUT}/rest.json", "w"), indent=1)
print(json.dumps({"eyes": eyes, "ears": ears}, indent=0))

# face-only texture for the 3D head: every layer but hair, ears, glasses, neck and clothes
skip = ("back hair", "front hair", "neck", "topwear", "ear", "glasses", "face line")   # the 1 px outline smears on a turned head
render([i for n, i in L.items() if not n.startswith(skip)]).save(f"{OUT}/rest_headtex.png")
mask = np.asarray(Image.open(f"{OUT}/rest_face.png"))[..., 3] > 128
rows = {int(y + BOX[1]): [int(np.nonzero(mask[y])[0].min() + BOX[0]), int(np.nonzero(mask[y])[0].max() + BOX[0])]
        for y in range(mask.shape[0]) if mask[y].any() and 0 < np.nonzero(mask[y])[0].min() and np.nonzero(mask[y])[0].max() < BOX[2] - 1}
json.dump({"box": BOX, "eyes": eyes, "ears": ears, "face_rows": rows}, open(f"{OUT}/rest.json", "w"))
print("face rows", min(rows), max(rows))
