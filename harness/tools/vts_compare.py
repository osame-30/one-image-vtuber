"""Pair each VTube Studio capture from vts_pose.py with psd2live's render of the same Live2D values (S3 checks).

usage (from the repo root, model_baked loaded in the psd2live MCP server; python):
  python harness/tools/vts_compare.py work/s3/vts_check/vts_angles.png [--box 450 150 1250 1150] [--cols 3]
Reads <png>.json (vts_pose.py's read-back values), splits <png> into its tiles, writes <png stem>_vs_p2l.png:
each cell is the VTS tile (left) beside psd2live (right) at the same height.
"""
import argparse, json, sys
from pathlib import Path
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from p2l_review import pose_sheet

ap = argparse.ArgumentParser()
ap.add_argument("png"); ap.add_argument("--box", nargs=4, type=int, default=[450, 150, 1250, 1150])
ap.add_argument("--cols", type=int, default=3); ap.add_argument("--vts-cols", type=int, default=3)
a = ap.parse_args()
png = Path(a.png); rec = json.loads(png.with_suffix(".json").read_text(encoding="utf-8"))
sheet = Image.open(png); n = len(rec)
tw, th = sheet.width // a.vts_cols, sheet.height // ((n + a.vts_cols - 1) // a.vts_cols)
cells = []
for i, (name, r) in enumerate(rec.items()):
    vts = sheet.crop(((i % a.vts_cols) * tw, (i // a.vts_cols) * th, (i % a.vts_cols + 1) * tw, (i // a.vts_cols + 1) * th))
    vals = ",".join(f"{k}={v}" for k, v in r["live2d"].items())
    tmp = png.with_name(f"_p2l_{i}.png")
    pose_sheet(tmp, a.box, [(f"p2l {name}", vals)], tile=round(th * a.box[2] / a.box[3]), cols=1)
    p = Image.open(tmp); p.load(); tmp.unlink()
    p = p.resize((round(p.width * th / p.height), th))
    cell = Image.new("RGB", (tw + p.width + 6, th), (40, 40, 40)); cell.paste(vts, (0, 0)); cell.paste(p, (tw + 6, 0))
    cells.append(cell)
cw, ch = cells[0].size
out = Image.new("RGB", (cw * a.cols, ch * ((len(cells) + a.cols - 1) // a.cols)), (20, 20, 20))
for i, c in enumerate(cells):
    out.paste(c, ((i % a.cols) * cw, (i // a.cols) * ch))
dst = png.with_name(png.stem + "_vs_p2l.png"); out.save(dst); print(dst)
