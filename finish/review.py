"""確認用シート：psd2live で開いているモデルを、正面・上下左右・斜め・閉じ目・開いた口で描き、1 枚に並べる。
人とエージェントが「崩れていないか」「元の絵に似ているか」を目で見るためのもの。モデルは変えない。
python -m finish.review [--open モデル.psd2live] [--orig 元の絵] [--out フォルダ] [--frame cx,cy,顔の幅]"""
import argparse, os, sys, time
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from .__main__ import connect
from .p2l import ROOT

TILE = 360
FONTS = ("C:/Windows/Fonts/meiryo.ttc", "C:/Windows/Fonts/YuGothM.ttc", "C:/Windows/Fonts/msgothic.ttc")


def frame(layers):
    """The rectangle (x, y, w, h) to draw: the head with room to turn. None when no layer has bounds."""
    boxes = [l["bounds"] for l in layers if l.get("bounds")]
    if not boxes:
        return None
    faces = [l["bounds"] for l in layers if l.get("role") == "face" and l.get("bounds")]
    if faces:
        x0, y0, x1, y1 = max(faces, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
    else:
        x0, y0 = min(b[0] for b in boxes), min(b[1] for b in boxes)
        x1, y1 = max(b[2] for b in boxes), max(b[3] for b in boxes)
    fw, cx, cy = x1 - x0, (x0 + x1) / 2, (y0 + y1) / 2
    eyes = [l["bounds"] for l in layers if l.get("role") == "irides" and l.get("bounds")]
    if eyes:   # See-through sometimes makes the face layer far bigger than the face: frame on the eyes instead
        ex0, ey0 = min(b[0] for b in eyes), min(b[1] for b in eyes)
        ex1, ey1 = max(b[2] for b in eyes), max(b[3] for b in eyes)
        if fw > 3.5 * (ex1 - ex0):
            fw = 2.2 * (ex1 - ex0)
            cx, cy = (ex0 + ex1) / 2, (ey0 + ey1) / 2 + 0.15 * fw
    return rect_from(cx, cy, fw)


def rect_from(cx, cy, fw):
    w = fw * 2.0
    h = w * 1.2
    return int(cx - w / 2), int(cy - h * 0.52), int(w), int(h)


def poses(xm, ym):
    x, y = "ParamAngleX", "ParamAngleY"
    return [("正面", {}), ("左", {x: -xm}), ("右", {x: xm}), ("上", {y: ym}), ("下", {y: -ym}),
            ("左上", {x: -xm, y: ym}), ("右上", {x: xm, y: ym}), ("左下", {x: -xm, y: -ym}), ("右下", {x: xm, y: -ym}),
            ("閉じ目", {"ParamEyeLOpen": 0, "ParamEyeROpen": 0}), ("口を開ける", {"ParamMouthOpenY": 1})]


def font(size):
    for f in FONTS:
        if os.path.exists(f):
            return ImageFont.truetype(f, size)
    return ImageFont.load_default()   # no Japanese font: the labels turn into boxes, the pictures are still right


def main(argv=None):
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(prog="python -m finish.review", description="開いているモデルの確認用シートを作る")
    ap.add_argument("--port", type=int, default=23871)
    ap.add_argument("--token", help="psd2live の MCP のアクセストークン（環境変数 P2L_TOKEN でも可）")
    ap.add_argument("--open", help="このモデルを開いてから描く（保存していない変更は捨てる）")
    ap.add_argument("--orig", help="元の絵。シートの左に並べる")
    ap.add_argument("--out", help="置き場所（省くと work/review/<日時>）")
    ap.add_argument("--frame", help="描く範囲を手で決める：顔の中心 x,y と顔の幅（キャンバスの画素）。顔が枠から外れたとき用")
    ap.add_argument("--no-view", action="store_true", help="終わったあとシートを開かない")
    a = ap.parse_args(argv)
    p = connect(a.port, a.token)
    if p is None:
        return 2
    if a.open:
        p.edit("project_open", {"path": str(Path(a.open).resolve()), "discard_unsaved": True})
    if not p.inspect().get("loaded"):
        print("psd2live でモデルを開いてから、もう一度実行してください（--open でも開けます）。")
        return 2
    L = p.layers()
    rect = rect_from(*map(float, a.frame.split(","))) if a.frame else frame(L)
    if rect is None:
        print("レイヤーが無いので、何も描けませんでした。")
        return 2
    ids = [l["id"] for l in L if l.get("visible", True)]
    params = {q["id"]: q for q in p.call("workspace_overview", {})["parameters"]["items"]}
    xm = float(params.get("ParamAngleX", {}).get("max", 30.0))
    ym = float(params.get("ParamAngleY", {}).get("max", 30.0))

    tiles = []
    for name, q in poses(xm, ym):
        im = Image.fromarray(p.render(rect, ids, q, edge=TILE)).convert("RGBA")
        bg = Image.new("RGBA", im.size, (232, 234, 238, 255))
        bg.alpha_composite(im)
        tiles.append((name, bg.convert("RGB")))
    th, tw = max(t.height for _, t in tiles), max(t.width for _, t in tiles)
    o = None
    if a.orig:
        o = Image.open(a.orig).convert("RGB")
        o.thumbnail((tw, th))
    cols, top, gap, f = 6, 44, 10, font(24)
    cells = ([("元の絵", o)] if o else []) + tiles[:5] + ([] if o else [(None, None)])   # row 1: original + 5 poses
    cells += tiles[5:]                                                                    # row 2: diagonals, eyes, mouth
    rows = -(-len(cells) // cols)
    S = Image.new("RGB", (cols * (tw + gap) + gap, rows * (th + top) + gap), (255, 255, 255))
    d = ImageDraw.Draw(S)
    for i, (name, im) in enumerate(cells):
        if im is None:
            continue
        x, y = gap + (i % cols) * (tw + gap), (i // cols) * (th + top)
        d.text((x + 4, y + 8), name, font=f, fill=(60, 60, 60))
        S.paste(im, (x, y + top))
    out = Path(a.out) if a.out else ROOT / "work/review" / time.strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    S.save(out / "sheet.png")
    roles = sorted({l.get("role") for l in L if l.get("role")})
    print(f"確認用シート：{out / 'sheet.png'}（左右は角度 X ±{xm:g}、上下は角度 Y ±{ym:g}）")
    print(f"レイヤー {len(L)} 枚。psd2live が見分けたパーツ：" + "、".join(roles))
    if not a.no_view and os.name == "nt":
        os.startfile(out / "sheet.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
