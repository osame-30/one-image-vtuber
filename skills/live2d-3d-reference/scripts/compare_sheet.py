"""3D reference | VTS before | VTS after on the same canvas region, per key pose.
usage: python ear3d_ab.py <r_grid> <before_dir> <before_map json> <after_dir> <after_map json> <out.png> [near]
map json: {"s":..,"tx":..,"ty":..} (screen = s*canvas + t, from match_vts.py)"""
import json, sys
from PIL import Image, ImageDraw, ImageFont
RG, A, MA, B, MB, out = sys.argv[1:7]
near = len(sys.argv) > 7
MA, MB = json.loads(MA), json.loads(MB)   # a map may be {"0": {...}, "rest": {...}} when one shot was framed differently
RB = json.load(open(f"{RG}/proxy.json"))["render_box"]
font = ImageFont.truetype("C:/Windows/Fonts/meiryo.ttc", 22)
P = [(0, "正面", "X+0Y+0", "both"), (1, "右15", "X+22.5Y+0", "L"), (2, "右30", "X+45Y+0", "L"), (3, "左15", "X-22.5Y+0", "R"),
     (4, "左30", "X-45Y+0", "R"), (5, "上", "X+0Y+30", "both"), (6, "下", "X+0Y-30", "both"), (7, "右30上", "X+45Y+30", "L")]
OUT_SCALE = 0.62
rows = []
for i, lab, key, side in P:
    C = (480, 520, 1720, 1300)   # canvas region: whole head with both ears through every turn
    if near and side == "L": C = (480, 600, 1100, 1240)
    if near and side == "R": C = (1100, 600, 1720, 1240)
    if near and side == "both": C = (560, 600, 1600, 1240)
    size = (int((C[2] - C[0]) * OUT_SCALE), int((C[3] - C[1]) * OUT_SCALE))
    ref = Image.open(f"{RG}/{key}_ref.png").convert("RGBA"); bg = Image.new("RGBA", ref.size, (255, 222, 228, 255)); bg.alpha_composite(ref)
    tiles = [bg.convert("RGB").crop((C[0] - RB[0], C[1] - RB[1], C[2] - RB[0], C[3] - RB[1])).resize(size)]
    for d, m in ((A, MA), (B, MB)):
        m = m.get(str(i), m.get("rest", m)) if "s" not in m else m
        im = Image.open(f"{d}/{i:02d}.png").convert("RGB")
        tiles.append(im.crop(tuple(round(v) for v in (m["s"] * C[0] + m["tx"], m["s"] * C[1] + m["ty"], m["s"] * C[2] + m["tx"], m["s"] * C[3] + m["ty"]))).resize(size))
    w, h = size
    row = Image.new("RGB", (w * 3 + 20, h + 34), "white"); dr = ImageDraw.Draw(row)
    dr.text((6, 4), f"{lab}   左：3Dの頭（お手本） / 中：前回 / 右：今回", fill="black", font=font)
    for k, t in enumerate(tiles):
        row.paste(t, (k * (w + 10), 34))
    rows.append(row)
W = Image.new("RGB", (max(r.width for r in rows), sum(r.height for r in rows)), "white")
y = 0
for r in rows:
    W.paste(r, (0, y)); y += r.height
W.save(out); print(out, W.size)
