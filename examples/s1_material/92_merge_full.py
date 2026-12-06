"""Merge head (work/s1/head/layers.json) and body+mouth (work/s1/parts_body/layers_body.json) into the full S1 model.

usage (from the repo root): python examples/s1_material/92_merge_full.py   -> work/s1/model/layers.json + model_s1.psd
order (back -> front): Hair/Back, collar_back, Neck, Body, Ears, Face, Face/Nose, Mouth, Eyes ... (rest of the head order)
run 91_merge_head.py first when face or hair parts change.
"""
import json, subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "work/s1/model"


def load(path):
    spec = json.loads(path.read_text(encoding="utf-8"))
    for L in spec["layers"]:
        L["file"] = "../" + str((path.parent / L["file"]).resolve().relative_to(ROOT / "work/s1")).replace("\\", "/")
        L.setdefault("group", "")
    return spec


head = load(ROOT / "work/s1/head/layers.json")
body = load(ROOT / "work/s1/parts_body/layers_body.json")
assert (head["width"], head["height"]) == (body["width"], body["height"])

back = [L for L in body["layers"] if L["name"] == "collar_back"]
neck = [L for L in body["layers"] if L["group"] == "Neck"]
torso = [L for L in body["layers"] if L["group"] == "Body" and L["name"] != "collar_back"]
mouth = [L for L in body["layers"] if L["group"] == "Mouth"]
assert len(back + neck + torso + mouth) == len(body["layers"])

hl = head["layers"]
last_hair_back = max(i for i, L in enumerate(hl) if L["group"] == "Hair/Back")
last_nose = max(i for i, L in enumerate(hl) if L["group"].startswith("Face"))
merged = hl[:last_hair_back + 1] + back + neck + torso + hl[last_hair_back + 1:last_nose + 1] + mouth + hl[last_nose + 1:]
assert len(merged) == len(hl) + len(body["layers"])

OUT.mkdir(parents=True, exist_ok=True)
(OUT / "layers.json").write_text(json.dumps({"width": head["width"], "height": head["height"], "layers": merged},
                                            ensure_ascii=False, indent=1), encoding="utf-8")
subprocess.run(["node", str(ROOT / "harness/tools/psd_writer/build_psd.mjs"), str(OUT / "layers.json"), str(OUT / "model_s1.psd")], check=True)
print(" > ".join(L["name"] for L in merged))
