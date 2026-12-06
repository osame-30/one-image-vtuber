"""顔の塗り・輪郭線・頬の赤み左右・頬のハイライト・鼻（線・影・ハイライト）。
  uv run --quiet --no-project --python 3.11 --with pillow --with numpy --with scipy python examples/s1_material/2x_20_face.py
作り方:
  顔の塗り = 2026 face（額と前髪の下が描かれている）から、頬の赤み・ハイライト・右目まわりの跡(m3)を消してなめらかにし、
            色を base_2x の「見えている肌」に合わせたもの。細かい模様は持たせない（跡が焼き込まれないようにするため）。
            見えている肌との差は、広い範囲の色の差（σ=10px）だけを足して合わせる。
  輪郭線   = 顔の縁の帯の中で、base_2x から線だけを取り出す（下地=塗り、線の色との混ざり具合を透明度にする）。
            髪に隠れている上のほうは、顔の縁に沿って同じ太さ・同じ色で引き直す（判定 2026-11-14 の M5）。
  頬・鼻の影・ハイライト = base_2x の画素を、ぼかした多角形で切り出して塗りの上に重ねる。
"""
import importlib, sys, os
import numpy as np
from scipy import ndimage as ni
sys.path.insert(0, os.path.dirname(__file__))
C = importlib.import_module("2x_00_common")

LINE_COLOR = (105, 35, 20)          # 輪郭線・鼻の線の濃い赤茶（base_2x のアゴの線から拾った）
# 2026 face から消す模様（塗りには持たせない）: 頬の赤み、頬のハイライト、右目まわりの跡(m3)
F_FEATURES = [dict(cx=872, cy=895, rx=105, ry=62), dict(cx=1225, cy=868, rx=95, ry=60),
              dict(cx=1315, cy=868, rx=50, ry=45), dict(cx=1264, cy=780, rx=130, ry=95)]
# base_2x から切り出す、やわらかい模様（多角形, ぼかし幅）。眼鏡のリムや髪にかからない範囲にしてある
SOFT = {
    "cheek_L": ([(790, 868), (850, 858), (930, 862), (975, 880), (978, 912), (940, 940), (870, 946), (812, 928), (788, 902)], 7),
    "cheek_R": ([(1140, 838), (1200, 822), (1262, 826), (1296, 850), (1290, 895), (1240, 922), (1180, 920), (1142, 890)], 7),
    "cheek_highlight_R": ([(1296, 846), (1316, 832), (1338, 838), (1343, 862), (1334, 892), (1310, 905), (1288, 895), (1282, 868)], 3),
    "nose_shadow": ([(1012, 842), (1046, 836), (1060, 852), (1064, 950), (1050, 966), (1016, 958), (994, 932), (1000, 900), (1008, 866)], 4),
    "nose_highlight": ([(1076, 870), (1096, 872), (1112, 888), (1118, 912), (1112, 934), (1092, 938), (1072, 926), (1066, 900)], 2.5),
}
NOSE_LINE_BOX = (1048, 938, 1072, 992)
REDRAW_BOXES = [(755, 915, 800, 950), (795, 995, 822, 1026), (1342, 960, 1370, 992)]   # M5: 左のはね、(808,1010) と (1355,975) の突起
EYES = [(862, 805, 120, 62), (1236, 770, 125, 62)]   # 目のまわり（中心x, 中心y, 半径x, 半径y）


def skin_like(B, ref, ok, thr, erode):
    """base_2x のうち「見えている素肌」とみなせる画素: 参照色に近く、線や境目から離れている。"""
    g = ni.gaussian_gradient_magnitude(C.luma(B), 1.0)
    m = ok & (np.abs(B - ref).max(-1) < thr) & (g < 3.0)
    return ni.binary_erosion(ni.binary_opening(m, iterations=2), iterations=erode)


def residual(B, S, vis, sigma):
    """見えている肌での「base_2x − 塗り」を広い範囲でならしたもの。見えている肌から遠い所では0に近づく。"""
    w = ni.gaussian_filter(vis.astype(np.float32), sigma)
    return np.dstack([ni.gaussian_filter((B - S)[..., c] * vis, sigma) for c in range(3)]) / np.maximum(w, 0.3)[..., None]


if __name__ == "__main__":
    B = C.base()
    F, Fa = C.st("seed2026_face")
    box = (slice(250, 1300), slice(620, 1500))                    # 計算は顔のまわりだけ
    Bc, Fc, Fac = B[box], F[box], Fa[box]
    yy, xx = C.YY[box], C.XX[box]

    # 1) 2026 face から模様を消す → 色を base_2x の見えている肌に合わせる
    feat = np.zeros(Fac.shape, bool)
    for e in F_FEATURES:
        feat |= np.hypot((xx - e["cx"]) / e["rx"], (yy - e["cy"]) / e["ry"]) < 1
    g = ni.gaussian_gradient_magnitude(C.luma(Fc), 1.5)
    plain = ni.binary_erosion((Fac > 0.99) & ~feat & (g < 2.0), iterations=6)   # 2026 の素肌（縁の線・模様を除く）
    S = C.smooth_fill(Fc, plain, 14)
    # 見えている素肌の候補: 顔の中で、前髪（1234 front hair の形）にかかっておらず、切り出す模様の外
    ok = (Fac > 0.99) & ~ni.binary_dilation(C.st_mask(1234, "front hair")[box] > 0.03, iterations=6)
    for e in F_FEATURES[:3]:
        ok &= ~(np.hypot((xx - e["cx"]) / e["rx"], (yy - e["cy"]) / e["ry"]) < 1)
    for pts, _ in SOFT.values():
        ok &= ~(C.poly(pts)[box] > 0)
    for cx, cy, rx, ry in EYES:                                    # 白目は肌に近い色なので、目のまわりは色合わせに使わない
        ok &= ~(np.hypot((xx - cx) / rx, (yy - cy) / ry) < 1)
    ok &= (yy > 740) & ~((xx > 990) & (xx < 1210) & (yy > 1030) & (yy < 1100))   # 額（髪の影が落ちている）と口のまわりも使わない
    S = S + C.smooth_fill(Bc - S, skin_like(Bc, S, ok, 30, 8), 30)  # 1回目: 大まかな色合わせ（遠い所にも同じ補正が届く）
    vis = skin_like(Bc, S, ok, 12, 4)
    resid = residual(Bc, S, vis, 10)                              # 2回目: 細かい色合わせ（見えている肌の近くだけ）
    fill = np.clip(S + resid, 0, 255)
    print("visible skin px", int(vis.sum()), "mean |resid|", np.abs(resid[vis]).mean().round(2),
          "mean |fill-B| on visible skin", np.abs(fill - Bc)[vis].mean().round(2))

    full = lambda a: np.pad(a, [(250, C.H - 1300), (620, C.W - 1500)] + [(0, 0)] * (a.ndim - 2))
    fill_f = full(fill)
    C.save("face_fill", fill_f, Fa)

    # 2) 輪郭線: 縁から内側9px・外側3pxの帯の中で、線だけを取り出す
    dist_in = ni.distance_transform_edt(Fac > 0.5); dist_out = ni.distance_transform_edt(Fac <= 0.5)
    band = np.clip((9 - dist_in) / 3, 0, 1) * np.clip((3.0 - dist_out) / 1.5, 0, 1)
    bg = C.fill_nearest(fill, Fac > 0.5)
    seen = ((yy > 935) & (xx < 1000)) | ((yy > 895) & (xx >= 1000))        # 輪郭が髪に隠れていない範囲
    for x0, y0, x1, y1 in REDRAW_BOXES:                                    # 髪・耳の線が混ざる所も引き直す
        seen &= ~((xx >= x0) & (xx < x1) & (yy >= y0) & (yy < y1))
    rgb_b, a_b = C.unmix(Bc, bg, lo=0.12)
    # 髪の下（左 (765,930)→(700,765)、右 (1395,890)→(1428,765)）は、顔の縁に沿って線を引き直す。
    # 太さと色は、すぐ下の見えている線に合わせる（左はこげ茶で太め、右は赤茶で細め）。上端は30pxかけて細く薄くする。
    sw = ni.gaussian_filter(seen.astype(np.float32), 4)
    core = (a_b * band >= 1) & seen
    near_rgb = ni.gaussian_filter(C.fill_nearest(Bc, core), (6, 6, 0))
    width = np.where(xx < 1000, 3.0 + 1.5 * np.clip((yy - 900) / 35, 0, 1), 3.0)   # n4: 左の延長（y770-900）は3px。下の見えている線（4.5px）へつなぐ
    taper = np.clip((yy - 765) / 30, 0, 1)
    a_s = np.clip((width * (0.4 + 0.6 * taper) - dist_in) + 0.5, 0, 1) * (Fac > 0.02) * np.clip(Fac * 2, 0, 1) * taper
    line_rgb = rgb_b * sw[..., None] + near_rgb * (1 - sw[..., None])
    line_a = a_b * band * sw + a_s * (1 - sw)
    C.save("face_outline", full(line_rgb), full(line_a))

    # 3) やわらかい模様: base_2x の画素。髪・リムが横切る所は、まわりの画素でなめらかに埋める
    comp = C.over(np.full_like(B, 255), fill_f, Fa)
    comp = C.over(comp, full(line_rgb), full(line_a))
    for name, (pts, feather) in SOFT.items():
        m = C.poly(pts, feather)
        dark = ni.binary_dilation(C.luma(Bc) < 150, iterations=3)     # 濃い線（髪・リム）だけ埋める。頬の斜線は薄いので残る
        rgb = full(np.where(dark[..., None], C.smooth_fill(Bc, ~dark, 2.5), Bc))
        C.save(name, rgb, m)
        comp = C.over(comp, rgb, m)

    # 4) 鼻の線
    x0, y0, x1, y1 = NOSE_LINE_BOX
    rgb_n, a_n = C.unmix(B[y0:y1, x0:x1], fill_f[y0:y1, x0:x1], lo=0.12)
    rgb_n, a_n = [np.pad(v, [(y0, C.H - y1), (x0, C.W - x1)] + [(0, 0)] * (v.ndim - 2)) for v in (rgb_n, a_n)]
    a_n = a_n * C.poly([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], 1.5)
    C.save("nose_line", rgb_n, a_n)
    comp = C.over(comp, rgb_n, a_n)

    # 確認用
    green = np.broadcast_to(np.array([64, 160, 96], np.float32), B.shape)
    C.dbg("face_fill", fill_f, (640, 280, 1480, 1260), 1, alpha=Fa)
    C.dbg("face_parts", comp, (640, 280, 1480, 1260), 1)
    C.dbg("face_outline", full(line_rgb), (640, 700, 1480, 1260), 1, alpha=full(line_a))
    d = np.abs(comp - B).max(-1) * (Fa > 0.5)
    C.dbg("face_diff_x8", np.dstack([d * 8] * 3), (640, 280, 1480, 1260), 1)
    C.dbg("face_vis_skin", np.dstack([full(vis.astype(np.float32)) * 255] * 3) * 0.5 + B * 0.5, (640, 280, 1480, 1260), 1)
    C.dbg("face_fill_contrast", (fill_f - 200) * 4, (640, 280, 1480, 1260), 1, alpha=Fa)
