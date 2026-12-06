"""閉じ目 左右、眉 左右、耳 左右。
  uv run --quiet --no-project --python 3.11 --with pillow --with numpy --with scipy python examples/s1_material/2x_50_closed_brow_ear.py
先に 2x_20_face.py と 2x_30_glasses.py を実行しておく。
  閉じ目 = eye_close_2x_aligned.png のレンズの内側だけから、線（まつ毛とまぶたの線）を取り出す。下地は閉じ目の絵そのものの肌。
          左は肌の色が土台とずれている（align_report.json: 閉じ目−土台 = +1.6, -3.7, -4.8）ので、その分を戻す。
  眉     = 形と隠れている所は 1234 eyebrow。base_2x に眉が見えている断片は base_2x の画素。1234 の色は断片の色に合わせる。
  耳     = 形と髪の下は 1234 ears。base_2x に耳が見えている所は base_2x の画素。
多角形の点は拡大切り抜き（目盛りつき）から読み取った。"""
import importlib, sys, os
import numpy as np
from PIL import Image
from scipy import ndimage as ni
sys.path.insert(0, os.path.dirname(__file__))
C = importlib.import_module("2x_00_common")

CLOSED = {"L": ([(770, 838), (820, 818), (870, 804), (925, 800), (938, 812), (936, 832), (900, 846), (850, 868), (790, 866)], (1.6, -3.7, -4.8)),
          "R": ([(1150, 800), (1170, 778), (1230, 768), (1300, 774), (1345, 790), (1340, 806), (1300, 824), (1240, 814), (1160, 816)], (0, 0, 0))}
BROW_SEEN = {"L": (846, 674, 920, 700), "R": (1156, 648, 1250, 672)}   # base_2x に眉が見えている範囲
SPLIT_X = 1053
# 眉のずれ (dx, dy)。眉の形（ぼかした透明度）と、base_2x の「まわりより暗い所」（明るさの σ2.5 と σ14 のぼかしの差）の
# 相関が最大になるずれを ±10px で探した結果: L (-2,+4) 0.256、R (+1,+3) 0.441。山がなだらかなので、左右とも下へ3pxだけ動かす。
BROW_SHIFT = (0, 3)
EAR_FIX = {"L": [(758, 916, 798, 948), (668, 860, 730, 904)], "R": [(1433, 778, 1459, 801)]}

if __name__ == "__main__":
    B = C.base()
    green = np.broadcast_to(np.array([64, 160, 96], np.float32), B.shape)

    # --- 閉じ目 ---
    E = np.asarray(Image.open("work/s1/base/eye_close_2x_aligned.png").convert("RGB")).astype(np.float32)
    rim = np.maximum(C.load("glasses_frame_L")[1], C.load("glasses_frame_R")[1])
    show = green.copy()
    for key, (pts, off) in CLOSED.items():
        Ek = np.clip(E - np.array(off, np.float32), 0, 255)
        skin = ~ni.binary_dilation(C.luma(Ek) < 190, iterations=4)
        bg = C.smooth_fill(Ek, skin, 6)
        rgb, a = C.unmix(Ek, bg, lo=0.15, core_min=80)
        reg = C.poly(pts, 1.0)
        # まつ毛の中は不透明にする（中の明るい筋は閉じ目の絵の画素のまま入れる）
        mass = ni.binary_fill_holes(ni.binary_closing((C.luma(Ek) < 185) & (reg > 0.5), iterations=2)) & (reg > 0.5)
        mass = ni.binary_opening(mass, iterations=1)
        a = np.maximum(a, ni.gaussian_filter(mass.astype(np.float32), 0.6)) * reg * (1 - rim)
        rgb = np.where(ni.binary_dilation(mass)[..., None], Ek, rgb)
        if key == "L":   # M3-1 / n1: 髪とリムで切れている目頭側を、細くしながら描き足す
            # まつ毛は先端 (960,817) へ。色は x925-932 の列から拾い、こげ茶から明るい茶へ横に変える。辺は4倍描きでなめらかに。
            for (ya, yb), tip, lighten in [((817, 838), (960, 817), 0.45), ((802, 814), (958, 806), 0.0)]:
                col = (a[ya:yb, 932] > 0.5)
                if not col.any():
                    continue
                ys = np.nonzero(col)[0] + ya
                src = (a[ya:yb, 925:933] > 0.8)
                dark_c = np.median(rgb[ya:yb, 925:933][src], 0)
                light_c = dark_c * (1 - lighten) + np.array([205, 150, 120], np.float32) * lighten
                g = np.clip((C.XX - 932) / (tip[0] - 932), 0, 1)[..., None]
                tri = C.poly_aa([(932, ys.min() - 0.5), (932, ys.max() + 0.5), tip]) * (C.XX >= 932)
                w = (tri * (1 - a))[..., None]                       # 元の絵がある所は元の絵を優先
                rgb = rgb * (1 - w) + (dark_c * (1 - g) + light_c * g) * w
                a = np.maximum(a, tri)
            bm = C.poly([(924, 800), (964, 800), (964, 815), (924, 815)], 1.5)   # 上の薄い線の継ぎ目の段を1pxぼかす
            a = a * (1 - bm) + ni.gaussian_filter(a, 1.0) * bm
        C.save(f"eye_closed_{key}", rgb, a)
        show = C.over(show, rgb, a)
    C.dbg("closed", show, (740, 740, 1380, 900), 2)

    # --- 眉 ---
    S, Sa = C.st("seed1234_eyebrow")
    # 3周目: 髪ごしに透けて見える base_2x の眉に合わせて、3px下げる（相関 L 0.22→0.25、R 0.38→0.44。測り方は BROW_SHIFT の説明）
    S, Sa = np.roll(S, BROW_SHIFT, (1, 0)), np.roll(Sa, BROW_SHIFT, (1, 0))
    show = C.over(C.load("face_fill")[0], S, Sa * 0)
    for key, (x0, y0, x1, y1) in BROW_SEEN.items():
        side = (C.XX < SPLIT_X) if key == "L" else (C.XX >= SPLIT_X)
        box = (C.XX >= x0) & (C.XX < x1) & (C.YY >= y0) & (C.YY < y1)
        seen = box & (Sa > 0.5) & (C.luma(B) < 170)
        off = np.median(B[seen], 0) - np.median(S[seen], 0)
        Sm = np.clip(S + off, 0, 255)
        rgb = Sm   # m5: base_2x の断片は髪の線が横切って四角い筋になるので貼らない。色だけ断片に合わせる
        C.save(f"eyebrow_{key}", rgb, Sa * side)
        show = C.over(show, rgb, Sa * side)
        print("eyebrow", key, "seen px", int(seen.sum()), "color offset", off.round(1).tolist())
    C.dbg("brows", show, (720, 620, 1400, 760), 2)
    C.dbg("brows_B", B, (720, 620, 1400, 760), 2)

    # --- 耳 ---
    S, Sa = C.st("seed1234_ears")
    show = green.copy()
    for key in "LR":
        side = (C.XX < SPLIT_X) if key == "L" else (C.XX >= SPLIT_X)
        a = Sa * side
        rough = (a > 0.99) & (np.abs(B - S).max(-1) < 40)
        Sm = C.match_color(S, B, ni.binary_erosion(rough, iterations=3), 10)
        seen = ni.binary_opening((a > 0.5) & (np.abs(B - Sm).max(-1) < 28), iterations=2)
        sw = ni.gaussian_filter(seen.astype(np.float32), 1.5)[..., None]
        rgb = B * sw + Sm * (1 - sw)
        # 判定 2026-11-14（M5 左のはね、m6）: 耳にかかった髪の線・むらの所は base_2x を使わず、1234 の画素にする
        for x0, y0, x1, y1 in EAR_FIX[key]:
            bm = C.poly([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], 3)[..., None]
            rgb = rgb * (1 - bm) + Sm * bm
        if key == "L":                                             # m6: 上の外側の線を、下の赤茶に寄せる
            up = (C.luma(rgb) < 110) & (C.YY < 900) & (C.XX < 720)
            rgb = np.where(up[..., None], rgb * 0.5 + np.array([125, 48, 34], np.float32) * 0.5, rgb)
        C.save(f"ear_{key}", rgb, a)
        show = C.over(show, rgb, a)
        print("ear", key, "base_2x pixels used", f"{seen[a > 0.5].mean():.0%}")
    C.dbg("ears", show, (640, 720, 1520, 1040), 1)
    C.dbg("ear_L", show, (650, 780, 830, 1030), 4)
    C.dbg("ear_R", show, (1340, 720, 1510, 1000), 4)
