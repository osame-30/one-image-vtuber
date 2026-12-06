"""Merge face (work/s1/parts) and hair (work/s1/parts_hair) into one head PSD in the original image's stacking order.

usage (from the repo root): python examples/s1_material/91_merge_head.py   -> work/s1/head/layers.json + head_s1.psd
order (back -> front): Hair/Back, Ears, Face*, Eyes*, Brows, Hair/Base, side hair_R, Glasses, side hair_L, Hair/Front, Glasses/Over, Hair/Ahoge
(right sideburn sits behind the glasses, left sideburn in front of the left hinge - as drawn in the original)
"""
import json, subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "work/s1/head"
SRC = {"face": ROOT / "work/s1/parts/layers.json", "hair": ROOT / "work/s1/parts_hair/layers_hair.json"}
ORDER = [lambda L: L["group"] == "Hair/Back",
         lambda L: L["group"] == "Ears",
         lambda L: L["group"].startswith("Face"),
         lambda L: L["group"].startswith("Eyes"),
         lambda L: L["group"] == "Brows",
         lambda L: L["group"] == "Hair/Base",
         lambda L: L["name"] == "side hair_R",
         lambda L: L["group"] == "Glasses",
         lambda L: L["name"] == "side hair_L",
         lambda L: L["group"] == "Hair/Front",
         lambda L: L["group"] == "Glasses/Over",   # faint frame over the bangs, rides with the glasses (owner choice A, 11-16)
         lambda L: L["group"] == "Hair/Ahoge"]

layers, size = [], None
for key, path in SRC.items():
    spec = json.loads(path.read_text(encoding="utf-8"))
    size = size or (spec["width"], spec["height"])
    assert size == (spec["width"], spec["height"]), (key, size)
    for L in spec["layers"]:
        L = dict(L, file=str((path.parent / L["file"]).resolve().relative_to(ROOT / "work/s1")).replace("\\", "/"))
        L["file"] = "../" + L["file"]                 # relative to work/s1/head/
        L.setdefault("group", "")
        layers.append(L)

merged = []
for pick in ORDER:                                   # stable: keeps each source's own back-to-front order
    merged += [L for L in layers if pick(L) and L not in merged]
missing = [L["name"] for L in layers if L not in merged]
assert not missing, f"layers with no slot in ORDER: {missing}"

OUT.mkdir(parents=True, exist_ok=True)
(OUT / "layers.json").write_text(json.dumps({"width": size[0], "height": size[1], "layers": merged}, ensure_ascii=False, indent=1), encoding="utf-8")
subprocess.run(["node", str(ROOT / "harness/tools/psd_writer/build_psd.mjs"), str(OUT / "layers.json"), str(OUT / "head_s1.psd")], check=True)
print("\n".join(f'{L["group"]:<12} {L["name"]}' for L in merged))
