"""S1 土台作り：base_2x.png と eye_close_2x_aligned.png と確認用の切り抜きを作る。実行場所: リポジトリ直下。
  uv run --quiet --no-project --python 3.11 --with pillow --with numpy --with scipy python examples/s1_material/02_build_base.py
入力: work/s1/upscale/ の <名前>_src.png と <名前>_realesr-animevideov3_x2.png（名前 = 元の絵, eye_crose）
作り方（元の絵・閉じ目とも同じ）:
  1. realesr-animevideov3 の2倍をそのまま使う（選んだ理由は 01_compare_upscalers.py の比較）
  2. 色戻し: 広い範囲(σ=8px)の色を「元の絵のLanczos2倍」に合わせる（v3は中間の明るさが+3〜5明るくなるため）
  3. 緑・水色にじみ除去: v3は線の脇の明るい所(フレームのハイライト、ヒヨコのくちばしの縁など)が緑〜水色に寄る。
     「緑−赤」「青−赤」が、元の絵の同じ場所の近く(7x7px)の最大値より2を超えて大きい画素だけ、赤を持ち上げて元の色みに戻す
閉じ目の位置合わせ:
  レンズごとに、輪郭の強さ(勾配)の相関が最大になる整数のずれを探す（再サンプリングしないので画素はぼけない）。
  左右のレンズでずれが違うときは、ブリッジの中央 x=SEAM_X を境に左右別々のずれで貼る（境目に1pxの段差ができる。
  使うのはレンズの内側だけなので実害はない）。データの無い所は透明。
出力: work/s1/base/base_2x.png, eye_close_2x_aligned.png, align_report.json, review/*.png
"""
import json, os, sys
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ni

sys.path.insert(0, os.path.dirname(__file__))
cmp_ = __import__("01_compare_upscalers")
UP, luma, color_restore = cmp_.UP, cmp_.luma, cmp_.color_restore

OUT = "work/s1/base/"
REV = OUT + "review/"
ORIG, CLOSE = "original", "eye_crose"
# レンズの楕円（2倍座標: 中心x, 中心y, 半径x, 半径y）。base_2x の切り抜きに目盛りを入れて読み取った値
LENS = {"L": (876, 850, 124, 116), "R": (1235, 816, 133, 119)}
SEAM_X = 1053  # 左右レンズの間（ブリッジの中央）
SEARCH = (range(-6, 19), range(8, 33))  # ずれの探索範囲 dx, dy（2倍px）。判定役の目安は (+6, +20)


def build(name):
    src = Image.open(f"{UP}{name}_src.png").convert("RGB")
    ref = src.resize((src.width * 2, src.height * 2), Image.LANCZOS)
    v3 = Image.open(f"{UP}{name}_realesr-animevideov3_x2.png").convert("RGB")
    a = np.asarray(color_restore(v3, ref)).astype(np.int16)
    r = np.asarray(ref).astype(np.int16)
    need = a[..., 0]  # 赤をここまで持ち上げれば、緑−赤・青−赤が元の絵の近く(7x7)の最大値に収まる
    for ch in (1, 2):
        need = np.maximum(need, a[..., ch] - ni.maximum_filter(r[..., ch] - r[..., 0], 7))
    bad = need > a[..., 0] + 2
    a[..., 0][bad] = np.minimum(need, 255)[bad]
    return src, a.astype(np.uint8), int(bad.sum())


def edges(rgb):
    return ni.gaussian_gradient_magnitude(luma(rgb.astype(np.float32)), 1.0)


def ncc(a, b):
    a = a - a.mean(); b = b - b.mean()
    return float((a * a).sum() and (a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))


def lens_box(l, pad=20):
    cx, cy, rx, ry = LENS[l]
    return cx - rx - pad, cy - ry - pad, cx + rx + pad, cy + ry + pad


def find_shift(B, E, box):
    """aligned(x,y) = close(x-dx, y-dy) としたとき、box内でBと最もよく重なる (dx,dy) と、放物線で補間した小数値。"""
    x0, y0, x1, y1 = box
    sc = {(dx, dy): ncc(B[y0:y1, x0:x1], E[y0 - dy:y1 - dy, x0 - dx:x1 - dx]) for dx in SEARCH[0] for dy in SEARCH[1]}
    (dx, dy), peak = max(sc.items(), key=lambda kv: kv[1])

    def sub(m, c, p):  # 3点の放物線の頂点
        d = m - 2 * c + p
        return 0.0 if d == 0 else 0.5 * (m - p) / d
    fx = dx + sub(sc.get((dx - 1, dy), peak), peak, sc.get((dx + 1, dy), peak))
    fy = dy + sub(sc.get((dx, dy - 1), peak), peak, sc.get((dx, dy + 1), peak))
    return (dx, dy), (round(fx, 2), round(fy, 2)), round(peak, 3)


def shifted(a, dx, dy):
    """aをRGBAにして (dx,dy) だけ右下へずらす。データの無い所は透明。"""
    h, w = a.shape[:2]
    out = np.zeros((h, w, 4), np.uint8)
    out[max(dy, 0):h + min(dy, 0), max(dx, 0):w + min(dx, 0), :3] = a[max(-dy, 0):h - max(dy, 0), max(-dx, 0):w - max(dx, 0)]
    out[max(dy, 0):h + min(dy, 0), max(dx, 0):w + min(dx, 0), 3] = 255
    return out


def ellipse_r(l, shape):
    """各画素の、レンズ楕円に対する正規化半径（1.0がフレームの位置）。"""
    cx, cy, rx, ry = LENS[l]
    y, x = np.mgrid[:shape[0], :shape[1]]
    return np.hypot((x - cx) / rx, (y - cy) / ry)


def rim_offsets(Lb, La, l, lower_only):
    """フレームの位置のずれ(2倍px)。レンズの中心から2度おきに外へ向かう線を引き、フレームを横切る明るさの並びを
    土台と閉じ目で比べて、いちばん重なる半径方向のずれ(0.5px刻み、±6pxまで)を角度ごとに出す。"""
    cx, cy, rx, ry = LENS[l]
    t = np.arange(-20, 20.01, 0.5)  # フレームの位置を0とした半径方向の距離(px)
    out = []
    for deg in range(0, 360, 2):
        th = np.deg2rad(deg)
        if lower_only and np.sin(th) <= 0.1:  # 下半分は髪がかからないので、純粋にフレームどうしを比べられる
            continue
        ex, ey = rx * np.cos(th), ry * np.sin(th)
        n = np.hypot(ex, ey)
        xs, ys = cx + ex + t * ex / n, cy + ey + t * ey / n
        pb = ni.map_coordinates(Lb, [ys, xs], order=1)
        pa = ni.map_coordinates(La, [ys, xs], order=1)
        if pb.std() < 5:  # フレームが見えない角度（髪の下など）
            continue
        core = slice(12, -12)  # 中央の±14px
        sc = {k: ncc(pb[core], pa[12 + k:len(t) - 12 + k]) for k in range(-12, 13)}
        out.append(max(sc, key=sc.get) * 0.5)
    d = np.abs(out)
    return {"測れた角度の数": len(out), "中央値": float(np.median(d)), "90%点": float(np.percentile(d, 90)), "最大": float(d.max()),
            "1px以内(元の絵で0.5px)": f"{(d <= 1).mean():.1%}", "2px以内(元の絵で1px)": f"{(d <= 2).mean():.1%}",
            "4px以内(元の絵で2px)": f"{(d <= 4).mean():.1%}"}


def crop_zoom(a, box, z):
    im = Image.fromarray(a).crop(box)
    return im.resize((im.width * z, im.height * z), Image.NEAREST)


def sheet(panels, path, cols=1):
    """(ラベル, 画像) を並べて保存する。"""
    w, h = panels[0][1].size
    rows = -(-len(panels) // cols)
    s = Image.new("RGB", (cols * (w + 4) - 4, rows * (h + 16)), "white")
    d = ImageDraw.Draw(s)
    for i, (label, im) in enumerate(panels):
        x, y = (i % cols) * (w + 4), (i // cols) * (h + 16)
        s.paste(im.convert("RGB"), (x, y + 16))
        d.text((x + 2, y + 2), label, fill="black")
    s.save(path)


if __name__ == "__main__":
    os.makedirs(REV, exist_ok=True)
    src, base, n_cyan = build(ORIG)
    _, close, n_cyan_c = build(CLOSE)
    Image.fromarray(base).save(OUT + "base_2x.png")
    report = {"土台": "realesr-animevideov3 x2 + 色戻し(σ=8) + 緑・水色にじみ除去", "緑・水色にじみを直した画素数": {"元の絵": n_cyan, "閉じ目": n_cyan_c}}

    # 元の絵からの変化（1/2に戻して比べる）
    back = np.asarray(Image.fromarray(base).resize(src.size, Image.BOX), float) - np.asarray(src, float)
    report["土台を1/2に戻して元の絵と比べた差"] = {"平均絶対差": round(float(np.abs(back).mean()), 2),
                                    "色ずれ(R,G,B)": [round(float(v), 2) for v in back.mean((0, 1))]}

    # --- 閉じ目の位置合わせ ---
    B, E = edges(base), edges(close)
    assert find_shift(B, np.roll(B, (-20, -6), (0, 1)), lens_box("L"))[0] == (6, 20)  # 自己テスト: 既知のずれを当てられるか
    found = {l: find_shift(B, E, lens_box(l)) for l in LENS}
    both = find_shift(B, E, (lens_box("L")[0], lens_box("R")[1], lens_box("R")[2], lens_box("L")[3]))
    sl, sr = shifted(close, *found["L"][0]), shifted(close, *found["R"][0])
    aligned = np.where((np.arange(base.shape[1]) < SEAM_X)[None, :, None], sl, sr)
    Image.fromarray(aligned).save(OUT + "eye_close_2x_aligned.png")

    A = edges(aligned[..., :3])
    Lb, La = luma(base.astype(np.float32)), luma(aligned[..., :3].astype(np.float32))
    assert rim_offsets(Lb, Lb, "L", True)["最大"] == 0  # 自己テスト: 同じ絵どうしならずれ0
    report["閉じ目のずれ(2倍px。+は右／下へ動かす)"] = {
        l: {"整数": found[l][0], "小数の推定": found[l][1], "相関": found[l][2]} for l in LENS}
    report["閉じ目のずれ(2倍px。+は右／下へ動かす)"]["両レンズまとめて測った場合"] = {"整数": both[0], "小数の推定": both[1], "相関": both[2]}
    report["境目"] = f"x={SEAM_X} の左は L のずれ、右は R のずれ" if found["L"][0] != found["R"][0] else "なし（左右同じずれ）"
    report["位置合わせ後の残り"] = {}
    for l in LENS:
        x0, y0, x1, y1 = lens_box(l)
        cx, cy, rx, ry = LENS[l]
        # 残りのずれ: 合わせた後にもう一度測って (0,0) になるか（小数で）
        sc = {(dx, dy): ncc(B[y0:y1, x0:x1], A[y0 - dy:y1 - dy, x0 - dx:x1 - dx]) for dx in (-1, 0, 1) for dy in (-1, 0, 1)}
        best = max(sc, key=sc.get)
        # 肌の色の差: レンズ内の下側（目より下でフレームより内側）の平均色
        r = ellipse_r(l, B.shape)
        skin = (r < 0.75) & (np.mgrid[:B.shape[0], :B.shape[1]][0] > cy + ry * 0.35) & (B < 4) & (A < 4)
        dc = aligned[..., :3][skin].astype(float).mean(0) - base[skin].astype(float).mean(0)
        report["位置合わせ後の残り"][l] = {
            "測り直したずれ(0,0なら合っている)": best,
            "フレーム全周のずれ": rim_offsets(Lb, La, l, False),
            "フレーム下半分のずれ(髪がかからない所)": rim_offsets(Lb, La, l, True),
            "レンズ内の肌の色の差(閉じ目−土台, R,G,B)": [round(float(v), 1) for v in dc],
        }
    json.dump(report, open(OUT + "align_report.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(report, ensure_ascii=False, indent=1))

    # --- 確認用の切り抜き（上: 元の絵の画素そのまま(2倍に引き伸ばしただけ)、下: 土台） ---
    src_nn = np.asarray(src.resize((src.width * 2, src.height * 2), Image.NEAREST))
    for name, box, z in [("eye_L", (790, 744, 970, 864), 5), ("eye_R", (1156, 696, 1344, 820), 5),
                         ("glasses", (720, 670, 1420, 1000), 2), ("glasses_bridge", (960, 730, 1140, 900), 5),
                         ("glasses_hinge_R", (1290, 700, 1430, 860), 5), ("bangs", (840, 520, 1240, 800), 3),
                         ("fine_hair", (1380, 240, 1660, 600), 3), ("ahoge", (860, 20, 1160, 200), 3),
                         ("chick", (700, 1980, 1420, 2640), 2), ("chick_face", (860, 2060, 1320, 2300), 3),
                         ("sweater", (300, 1760, 760, 2200), 2), ("mouth", (940, 980, 1240, 1080), 4),
                         ("chick_beak", (1010, 2150, 1190, 2260), 5), ("ear_R", (1380, 860, 1500, 980), 5)]:
        sheet([("original pixels (nearest x2)", crop_zoom(src_nn, box, z)), ("base_2x", crop_zoom(base, box, z))],
              f"{REV}base_{name}.png")
    # 閉じ目: 土台 / 位置合わせ後 / 半々に重ねたもの / 線の重なり（土台の線=赤が抜けて水色、閉じ目の線=赤。合えば黒）
    for l in LENS:
        box = lens_box(l, 30)
        b, a = base[box[1]:box[3], box[0]:box[2]], aligned[box[1]:box[3], box[0]:box[2], :3]
        lb, la = luma(b.astype(float)), luma(a.astype(float))
        ana = np.dstack([lb, la, la]).astype(np.uint8)
        mix = ((b.astype(int) + a) // 2).astype(np.uint8)
        full = (0, 0, b.shape[1], b.shape[0])
        sheet([("base_2x", crop_zoom(b, full, 3)), ("eye_close_2x_aligned", crop_zoom(a, full, 3)),
               ("50% blend", crop_zoom(mix, full, 3)), ("lines: base=cyan, close=red, match=black", crop_zoom(ana, full, 3))],
              f"{REV}close_overlay_{l}.png", cols=2)
    # 全体の縮小（色が変わっていないかを一目で見る用）
    w, h = src.width // 2, src.height // 2
    sheet([("original", src.resize((w, h), Image.LANCZOS)), ("base_2x", Image.fromarray(base).resize((w, h), Image.LANCZOS)),
           ("eye_close_2x_aligned", Image.fromarray(aligned).convert("RGB").resize((w, h), Image.LANCZOS))],
          f"{REV}overview.png", cols=3)
