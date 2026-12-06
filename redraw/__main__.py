"""パーツの描き直し補助。閉じ目・口（あ）・前髪の下のおでこを、PixAI などで描き直して取り込む。
  python -m redraw guide <元の絵> <See-through の PSD> [--out 置き場所]   下絵（塗る範囲と手順書）を作る
  python -m redraw auto [-n 枚数] [--model 名前] [--url URL]              自分の PC の Stable Diffusion で描き直す（PixAI の代わり）
  python -m redraw import [--out 置き場所]                               in フォルダの絵を取り込む
  python -m redraw psd [--out 置き場所]                                  psd2live 用の model.psd にまとめる
ダブルクリック用は 描き直し1_下絵.bat（元の絵と PSD をアイコンの上に落とす）、描き直し2_取り込み.bat、描き直し3_PSDにまとめる.bat。"""
import argparse, json, os, sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .align import import_one
from .guide import BASE, PARTS, write
from .layers import composite, load

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "work/redraw"
PICS = (".png", ".webp", ".jpg", ".jpeg")


def rgb(path):
    return np.asarray(Image.open(path).convert("RGB"))


def guide(a):
    psd = [Path(f) for f in a.files if f.lower().endswith(".psd")]
    pic = [Path(f) for f in a.files if f.lower().endswith(PICS)]
    if len(psd) != 1 or len(pic) > 1:
        print("元の絵（png・webp・jpg）を 1 枚と、See-through の PSD を 1 つ渡してください（元の絵は省けます）。")
        return 2
    base = rgb(pic[0]) if pic else composite(psd[0])
    L = load(psd[0], (base.shape[1], base.shape[0]))
    out = Path(a.out)
    made = write(out, base, L, {"image": str(pic[0].resolve()) if pic else None, "psd": str(psd[0].resolve()),
                                "size": [base.shape[1], base.shape[0]]})
    for folder, title, note in made:
        print(f"  {title}：" + (note or f"{folder} フォルダを作りました"))
    print(f"\n置き場所：{out}\n各フォルダの「手順.txt」を開いて、PixAI で描き直してください。")
    if not a.no_view and os.name == "nt":
        os.startfile(out)
    return 0


def sheet(base, r, mask):
    """ORIGINAL | REDRAWN (lined up, colour-corrected, mask outline) | RESULT (the part over the original)."""
    from scipy import ndimage
    from .masks import grow
    ys, xs = np.nonzero(grow(mask, 40))
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    a = r["part"][..., 3:4] / 255.0
    res = base * (1 - a) + r["part"][..., :3] * a
    red = r["fixed"].copy()
    red[ndimage.binary_dilation(mask, iterations=2) & ~mask] = (255, 0, 0)
    panels = [p[y0:y1, x0:x1] for p in (base, red, res)]
    s = max(1, min(4, 360 // (y1 - y0) + 1))
    w, h = (x1 - x0) * s, (y1 - y0) * s
    im = Image.new("RGB", (3 * w + 40, h + 30), (30, 30, 30))
    for i, (p, t) in enumerate(zip(panels, ("ORIGINAL", "REDRAWN", "RESULT"))):
        im.paste(Image.fromarray(p.round().clip(0, 255).astype(np.uint8)).resize((w, h), Image.LANCZOS), (i * (w + 20), 30))
        ImageDraw.Draw(im).text((i * (w + 20) + 6, 8), t, fill=(255, 255, 255))
    return im


def do_import(a):
    out = Path(a.out)
    if not (out / BASE).exists():
        print(f"下絵がありません（{out}）。先に「描き直し1_下絵.bat」で下絵を作ってください。")
        return 2
    base = rgb(out / BASE).astype(float)
    face = rgb(out / "face.png")[..., 0] > 127
    n = bad = 0
    for folder, title, *_ in PARTS:
        d = out / folder
        files = sorted(f for f in (d / "in").glob("*") if f.suffix.lower() in PICS) if (d / "in").exists() else []
        if not files:
            continue
        mask = rgb(d / "mask.png")[..., 0] > 127
        print(f"{title}：")
        for f in files:
            r = import_one(base, rgb(f), mask, face)
            if r["refused"]:
                print(f"  × {f.name}：{r['refused']}")
                bad += 1
                continue
            assert (r["part"][~mask, 3] == 0).all()          # nothing outside the mask
            Image.fromarray(r["part"]).save(d / f"result_{f.stem}.png")
            sheet(base, r, mask).save(d / f"compare_{f.stem}.png")
            o = r["offset"]
            print(f"  ○ {f.name}：ずれ（横 {r['dx']:+d}・縦 {r['dy']:+d} px）を戻し、色を 赤 {o[0]:+.0f}・緑 {o[1]:+.0f}・青 {o[2]:+.0f} 直しました"
                  f" → result_{f.stem}.png（比べる画像 compare_{f.stem}.png）")
            n += 1
    if n + bad == 0:
        print("取り込む絵がありません。各パーツのフォルダの「in」に、描き直した絵を保存してください。")
        return 2
    print(f"\n{n} 枚取り込みました" + (f"（{bad} 枚は取り込めませんでした）" if bad else "") + f"。置き場所：{out}")
    if not a.no_view and os.name == "nt":
        os.startfile(out)
    return 0 if n else 1


def do_auto(a):
    from .auto import NoWebUI, run
    out = Path(a.out)
    meta = out / "meta.json"
    if not meta.exists() or "prompts" not in json.loads(meta.read_text(encoding="utf-8")):
        print(f"下絵がありません（{out}）。先に「描き直し1_下絵.bat」で下絵を作ってください（古い下絵なら作り直してください）。")
        return 2
    try:
        made = run(out, a.n, a.url, a.model, a.parts.split(",") if a.parts else None)
    except NoWebUI as e:
        print(f"Stable Diffusion WebUI（Forge など）につながりません（{a.url}：{e}）。\n"
              "WebUI を --api を付けて起動してから、もう一度実行してください。")
        return 2
    print(f"\n{len(made)} 枚を各パーツの in フォルダに入れました。次は「描き直し2_取り込み.bat」です。")
    return 0


USE = {"eyes": "eyes_closed", "mouth": "mouth_a", "forehead": "forehead"}     # psd2live takes one open mouth: あ


def over(layers, skip=()):
    """The layers drawn over white, leaving out names that start with any of `skip`."""
    c = np.full(layers[0][1].shape[:2] + (3,), 255.0)
    for name, rgba in layers:
        if not name.startswith(tuple(skip)):
            a = rgba[..., 3:4] / 255.0
            c = c * (1 - a) + rgba[..., :3] * a
    return c


def do_psd(a):
    from .psd import EYES, assemble, save_psd
    from .layers import load_layers
    out = Path(a.out)
    meta = out / "meta.json"
    if not meta.exists():
        print(f"下絵がありません（{out}）。先に「描き直し1_下絵.bat」で下絵を作ってください。")
        return 2
    psd = Path(json.loads(meta.read_text(encoding="utf-8"))["psd"])
    if not psd.exists():
        print(f"See-through の PSD が見つかりません：{psd}\n下絵を作ったときの場所に戻すか、もう一度下絵を作ってください。")
        return 2
    base = rgb(out / BASE)
    parts = {}
    for key, folder in USE.items():
        res = sorted((out / folder).glob("result_*.png"), key=lambda f: f.stat().st_mtime)
        if res:
            parts[key] = np.asarray(Image.open(res[-1]).convert("RGBA"))
            title = next(t for f, t, *_ in PARTS if f == folder)
            print(f"  {title}：{res[-1].name} を使います" + (f"（ほかに {len(res) - 1} 枚。使うのはいちばん新しい 1 枚）" if len(res) > 1 else ""))
    if not parts:
        print("  描き直したパーツがまだ無いので、See-through のレイヤーだけでまとめます。")
    layers = assemble(load_layers(psd, (base.shape[1], base.shape[0])), parts, base)
    save_psd(layers, out / "model.psd")
    rest = over(layers, ("eye close", "mouth open"))
    moved = over(layers, EYES + ("mouth close",))
    face = next((r for n, r in layers if n == "face"), None)
    ys, xs = np.nonzero(face[..., 3] if face is not None else np.ones(base.shape[:2]))
    m = int(0.15 * (ys.max() - ys.min()))
    box = (max(xs.min() - m, 0), max(ys.min() - m, 0), min(xs.max() + m, base.shape[1]), min(ys.max() + m, base.shape[0]))
    panels = [Image.fromarray(p.round().clip(0, 255).astype(np.uint8)).crop(box) for p in (base.astype(float), rest, moved)]
    w, h = panels[0].size
    im = Image.new("RGB", (3 * w + 40, h + 30), (30, 30, 30))
    for i, (p, t) in enumerate(zip(panels, ("ORIGINAL", "PSD", "EYES CLOSED + MOUTH OPEN"))):
        im.paste(p, (i * (w + 20), 30))
        ImageDraw.Draw(im).text((i * (w + 20) + 6, 8), t, fill=(255, 255, 255))
    im.save(out / "model_preview.png")
    diff = np.abs(rest - base).mean()
    print(f"\n{len(layers)} 枚のレイヤーで model.psd を作りました（止まった姿と元の絵の差：平均 {diff:.1f}）。")
    print("  " + "、".join(n for n, _ in layers))
    print(f"置き場所：{out}\nmodel.psd を psd2live の画面に落とすと、モデルができます。見比べる画像は model_preview.png です。")
    if not a.no_view and os.name == "nt":
        os.startfile(out)
    return 0


def main(argv=None):
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(prog="python -m redraw", description="パーツの描き直し補助（閉じ目・口・おでこ）")
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("guide", help="下絵（塗る範囲と手順書）を作る")
    g.add_argument("files", nargs="+", help="元の絵と See-through の PSD（順番は自由。元の絵は省ける）")
    i = sub.add_parser("import", help="in フォルダの絵を取り込む")
    s = sub.add_parser("psd", help="See-through のレイヤーと取り込んだパーツを、psd2live 用の model.psd にまとめる")
    u = sub.add_parser("auto", help="自分の PC の Stable Diffusion WebUI で描き直し、in フォルダに入れる（PixAI の代わり）")
    u.add_argument("-n", type=int, default=4, help="パーツごとの枚数（省くと 4）")
    u.add_argument("--model", help="使うモデルの名前の一部（例：animagine。省くと WebUI で選ばれているもの）")
    u.add_argument("--url", default="http://127.0.0.1:7860", help="WebUI の場所")
    u.add_argument("--parts", help="描くパーツのフォルダ名。カンマ区切り（省くと全部）")
    for p in (g, i, s, u):
        p.add_argument("--out", default=str(OUT), help="置き場所（省くと work/redraw）")
        p.add_argument("--no-view", action="store_true", help="終わったあとフォルダを開かない")
    a = ap.parse_args(argv)
    return {"guide": guide, "import": do_import, "psd": do_psd, "auto": do_auto}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
