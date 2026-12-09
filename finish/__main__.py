"""仕上げツール：psd2live で開いているモデルの耳と、耳の横の輪郭線と、メガネを、顔を回したときに自然に見えるように直す。
ダブルクリックは 仕上げ.bat。エージェントからは  python -m finish [--port 23871] [--token T] [--parts ears,line,glasses]"""
import argparse, os, sys, time, urllib.error
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from . import glasses
from .ears import far_ear, near_ear, near_signs
from .line import apply_lines
from .p2l import P2L, P2LError, ROOT
from .parts import find_parts, rect_of, rest_change

TOKEN_FILE = ROOT / ".mcp_token"      # .gitignore に入っている
NO_APP = ("psd2live につながりません。psd2live を開き、設定 → MCP で「MCP サービスを有効にする」に印を付けて"
          "「適用して再起動」を押してから、もう一度実行してください（ポートは 23871）。")


def token(arg):
    if arg:
        return arg
    if os.environ.get("P2L_TOKEN"):
        return os.environ["P2L_TOKEN"]
    if TOKEN_FILE.exists():
        return TOKEN_FILE.read_text(encoding="utf-8").strip()
    print("初回だけ：psd2live の 設定 → MCP にある「アクセストークン」をコピーして、ここに貼り付けて Enter を押してください。")
    try:
        t = input("トークン> ").strip()
    except EOFError:      # no console (an agent): --token or P2L_TOKEN is the way
        t = ""
    if not t:
        print("トークンが無いので終わります（--token か環境変数 P2L_TOKEN でも渡せます）。")
        sys.exit(2)
    TOKEN_FILE.write_text(t, encoding="utf-8")
    return t


def connect(port, tok):
    """The psd2live connection, or None after telling the user what to do."""
    try:
        return P2L(port, token(tok))
    except urllib.error.HTTPError as e:
        if e.code == 401:
            TOKEN_FILE.unlink(missing_ok=True)
            print("トークンが違いました。もう一度実行して、psd2live の 設定 → MCP のトークンを貼り直してください。")
            return None
        raise
    except OSError:
        print(NO_APP)
        return None


def poses(xmax, ymax):
    xs = [-xmax, -xmax * 2 / 3, -xmax / 3, 0, xmax / 3, xmax * 2 / 3, xmax]
    return [{"ParamAngleX": x} for x in xs] + [{"ParamAngleX": -xmax, "ParamAngleY": ymax},
                                               {"ParamAngleX": xmax, "ParamAngleY": ymax}]


def compare(before, after, path):
    h = max(before.shape[0], after.shape[0])
    im = Image.new("RGB", (before.shape[1] + after.shape[1] + 20, h + 40), (30, 30, 30))
    for x, a, t in ((0, before, "BEFORE"), (before.shape[1] + 20, after, "AFTER")):
        im.paste(Image.fromarray(a).convert("RGB"), (x, 40))
        ImageDraw.Draw(im).text((x + 10, 12), t, fill=(255, 255, 255))
    im.save(path)


def main(argv=None):
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(prog="python -m finish", description="耳と、耳の横の輪郭線と、メガネを仕上げる")
    ap.add_argument("--port", type=int, default=23871)
    ap.add_argument("--token", help="psd2live の MCP のアクセストークン（省くと保存したものか、聞く）")
    ap.add_argument("--parts", default="ears,line,glasses",
                    help="ears（耳）、line（耳の横の輪郭線）、glasses（メガネ）。カンマ区切り")
    ap.add_argument("--out", help="比較画像の置き場所（省くと work/finish/<日時>）")
    ap.add_argument("--open", help="テスト用：このプロジェクトを開いてから仕上げる（保存していない変更は捨てる）")
    ap.add_argument("--save", help="うまくいったら、この場所に .psd2live として保存する（エージェント用）")
    ap.add_argument("--no-view", action="store_true", help="終わったあと比較画像を開かない")
    a = ap.parse_args(argv)
    parts = set(a.parts.split(","))
    p = connect(a.port, a.token)
    if p is None:
        return 2
    if a.open:
        p.edit("project_open", {"path": str(Path(a.open).resolve()), "discard_unsaved": True})
    ins = p.inspect()
    if not ins.get("loaded"):
        print("psd2live でモデルを開いてから、もう一度実行してください。")
        return 2
    L = p.layers()
    m = find_parts(L)
    for n in m.notes:
        print(n)
    if m.face is None:
        print("顔のレイヤー（役割 face）が見つからないので、何もしませんでした。")
        return 2
    m.glasses, note = glasses.find(L) if "glasses" in parts else (None, "")
    if note:
        print(note)
    if not m.ears and not m.glasses:
        print("直せるところが無かったので、何も変えていません。")
        return 0
    params = {q["id"]: q for q in p.call("workspace_overview", {})["parameters"]["items"]}
    m.xmax = float(params.get("ParamAngleX", {}).get("max", 30.0))
    ymax = float(params.get("ParamAngleY", {}).get("max", 30.0))
    m.rect = rect_of([m.face] + m.ears + ([m.glasses[0]] if m.glasses else []))
    out = Path(a.out) if a.out else ROOT / "work/finish" / time.strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=True)

    ids = [l["id"] for l in L]
    start = ins["history_node_id"]
    p.edit("history_annotation_put", {"node_id": start, "title": "仕上げの前", "note": "", "hidden": False})
    before = p.sheet(m.rect, ids, poses(m.xmax, ymax))
    edge = max(m.rect[2], m.rect[3])                     # about 1 image px per canvas px
    rest0 = p.render(m.rect, ids, {}, edge=edge)
    added = []
    try:
        if m.glasses:   # first: it regenerates the rig, which would drop the ear moves on generated warps
            glasses.fix(p, m, print)
        if m.ears:
            m.near = near_signs(p, m)
        if "ears" in parts and m.ears:
            far_ear(p, m, print)
            for side in "LR":
                near_ear(p, m, side, print)
        if "line" in parts and m.ears:
            added = apply_lines(p, m, print, out)
        rest1 = p.render(m.rect, ids + [l["id"] for l in added], {}, edge=edge)
        k = rest1.shape[1] / m.rect[2]
        seams = [((l["bounds"][0] - m.rect[0]) * k, (l["bounds"][1] - m.rect[1]) * k,
                  (l["bounds"][2] - m.rect[0]) * k, (l["bounds"][3] - m.rect[1]) * k) for l in added]
        bad = rest_change(rest0, rest1, seams, noise=1 if m.glasses else 0)
        if bad:
            raise P2LError(bad)
    except Exception as e:
        p.edit("history_checkout", {"node_id": start})
        print(f"うまくいかなかったので、仕上げの前に戻しました：{e}")
        return 1
    after = p.sheet(m.rect, ids + [l["id"] for l in added], poses(m.xmax, ymax))
    compare(before, after, out / "compare.png")
    x = m.xmax
    print(f"比較画像：{out / 'compare.png'}（左が前、右が後。A〜G は角度 X {-x:g}〜{x:g}、H・I は上を向いて左右）")
    if a.save:
        p.edit("project_save_as", {"path": str(Path(a.save).resolve())})
        print(f"保存しました：{a.save}")
    else:
        print("気に入ったら psd2live で保存してください（Ctrl+S）。戻すときは、psd2live の履歴で「仕上げの前」を選びます。")
    if not a.no_view and os.name == "nt":
        os.startfile(out / "compare.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
