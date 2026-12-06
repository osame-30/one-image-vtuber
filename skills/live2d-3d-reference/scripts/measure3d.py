"""Turn the proxy's renders into ear targets per rig key (S3 ears, owner 2026-11-23).

For every pose and ear, from <name>_id.png (head drawn) and <name>_ears.png (head hidden: the whole ear):
  vis  visible ear area / rest            (hidden when < 0.05: the far ear on a turn)
  gap  change, vs rest, of the median px the whole ear's inner edge stands off the face art's edge (+ = out, skin shows)
  fw, fh  whole-ear bbox width / height vs rest (foreshortening)
  dcy  change, vs rest, of the ear centre's height below the pupils' midpoint (px, + = lower)
usage: python measure3d.py <render_dir> <poses.json> [targets.json]   -> measure.json, sheet_ref.png, targets.json
"""
import json, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

RD, poses = Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text())
TG = Path(sys.argv[3]) if len(sys.argv) > 3 else RD / "targets.json"
RB = json.loads((RD / "proxy.json").read_text())["render_box"]


def masks(path):
    a = np.asarray(Image.open(path).convert("RGBA")).astype(float) / 255
    r, g, b, al = a[..., 0] > .5, a[..., 1] > .5, a[..., 2] > .5, a[..., 3] > .5
    return {"face": r & ~g & ~b & al, "r": g & ~r & ~b & al, "l": b & ~r & ~g & al, "pupil": r & g & ~b & al}


out = {}
for p in poses:
    vis, whole = masks(RD / f"{p['name']}_id.png"), masks(RD / f"{p['name']}_ears.png")
    ys, xs = np.nonzero(whole["pupil"])   # head hidden: the markers sit on the pupil plane, inside the face surface
    res = {"pupil_cy": float(ys.mean() + RB[1]), "pupil_cx": float(xs.mean() + RB[0])}
    for s in "rl":
        e = whole[s]; ys, xs = np.nonzero(e); o = -1 if s == "r" else 1
        gaps = []
        for y in np.unique(ys):
            fx = np.nonzero(vis["face"][y])[0]
            if len(fx):
                ex = np.nonzero(e[y])[0]
                gaps.append(o * ((ex.max() if s == "r" else ex.min()) - (fx.min() if s == "r" else fx.max())))
        res[s] = {"vis_area": int(vis[s].sum()), "cx": float(xs.mean() + RB[0]), "cy": float(ys.mean() + RB[1]),
                  "w": int(xs.max() - xs.min() + 1), "h": int(ys.max() - ys.min() + 1), "gap": float(np.median(gaps)) if gaps else None}
    out[p["name"]] = {**p, **res}
(RD / "measure.json").write_text(json.dumps(out, indent=1))

rest = out["X+0Y+0"]
targets = {}
print(f"{'pose':11s} |  ear_r vis  gap   fw   fh  dcy |  ear_l vis  gap   fw   fh  dcy")
for n, v in out.items():
    key = f"{v['x']:g},{v['y']:g}"; targets[key] = {}
    row = f"{n:11s} |"
    for s in "rl":
        e, e0 = v[s], rest[s]
        t = {"vis": e["vis_area"] / e0["vis_area"], "fw": e["w"] / e0["w"], "fh": e["h"] / e0["h"],
             "gap": None if e["gap"] is None else e["gap"] - e0["gap"],
             "dcy": (e["cy"] - v["pupil_cy"]) - (e0["cy"] - rest["pupil_cy"])}
        targets[key][s] = t
        row += f"       {t['vis']:4.2f} {t['gap'] if t['gap'] is not None else float('nan'):4.0f} {t['fw']:4.2f} {t['fh']:4.2f} {t['dcy']:4.0f} |"
    print(row)
TG.write_text(json.dumps(targets, indent=1))
print("->", TG)

names = [p["name"] for p in poses]
W = Image.new("RGB", (5 * 300, 5 * 260), "white")
for i, n in enumerate(names):
    im = Image.open(RD / f"{n}_ref.png").convert("RGBA"); bg = Image.new("RGBA", im.size, (210, 210, 215, 255)); bg.alpha_composite(im)
    t = bg.convert("RGB").crop((400, 150, 1900, 1450)).resize((300, 260)); ImageDraw.Draw(t).text((3, 3), n, fill="black")
    W.paste(t, ((i // 5) * 300, (i % 5) * 260))
W.save(RD / "sheet_ref.png")
