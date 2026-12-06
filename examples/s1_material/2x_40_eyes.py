"""目のパーツ（左右別）: まぶたの影、白目、虹彩、ハイライト、下まつ毛、上まつ毛、二重線。
  uv run --quiet --no-project --python 3.11 --with pillow --with numpy --with scipy python examples/s1_material/2x_40_eyes.py
先に 2x_20_face.py と 2x_30_glasses.py を実行しておく。
作り方:
  まぶたの影 = 目のまわりの肌のやわらかい色（base_2x）。線・髪・リムを除いてなめらかに埋める。顔の塗りのすぐ上に置く。
  白目      = 形は 1234 eyewhite。色は、base_2x に白目が見えている所は base_2x、線が横切る所・まつ毛の下は 1234（色を合わせる）。
  虹彩      = 見えている輪郭に当てた楕円。見えている所は base_2x。まつ毛の下（上）と下まぶたの下は、
              いちばん近い見えている虹彩の色で埋め、縁の暗い輪は左右の見えている縁から回して描き足す（M1）。
  ハイライト = 虹彩の中の白い所を切り出す。虹彩の側はまわりの色で埋める。
  まつ毛・二重線 = 「base_2x と下地（塗り＋影＋白目＋虹彩）の差」から線だけを取り出し、折れ線で上まつ毛／下まつ毛／二重線に分ける。
              リムが横切る所だけ 1234 eyelash を使う。
折れ線・多角形の点は base_2x の拡大切り抜き（目盛りつき）から読み取った。"""
import importlib, sys, os
import numpy as np
from scipy import ndimage as ni
sys.path.insert(0, os.path.dirname(__file__))
C = importlib.import_module("2x_00_common")

EYES = {
    "L": dict(
        iris=(872, 807, 50.5, 50),
        iris_top=[(818, 806), (826, 797), (836, 790), (848, 784), (862, 782), (900, 783), (914, 787), (924, 793)],   # 上まつ毛の下の縁
        lid=[(750, 828), (786, 831), (800, 838), (815, 845), (832, 850), (841, 849), (860, 845), (880, 840), (900, 835), (920, 830),
             (940, 826), (960, 823), (990, 820)],                                                               # 下まぶたの線（白目の下の縁）
        region=[(757, 836), (762, 815), (780, 792), (800, 774), (830, 756), (860, 746), (900, 742), (938, 744), (946, 762), (954, 784),
                (968, 800), (972, 812), (965, 828), (940, 842), (900, 850), (860, 860), (830, 864), (800, 858), (775, 848)],
        du=[(750, 822), (775, 800), (800, 783), (830, 771), (850, 767), (900, 764), (940, 765), (970, 776), (990, 790)],   # 二重線｜上まつ毛
        ul=[(750, 833), (800, 826), (872, 815), (960, 812), (990, 812)],                                                 # 上まつ毛｜下まつ毛
        shade=[(748, 842), (756, 800), (790, 768), (840, 746), (900, 738), (950, 742), (985, 770), (992, 815), (985, 850), (940, 868),
               (880, 876), (820, 876), (775, 866)],
    ),
    "R": dict(
        iris=(1222, 771, 49, 49),
        iris_top=[(1172, 772), (1180, 763), (1190, 754), (1202, 749), (1240, 749), (1254, 754), (1264, 760), (1272, 768)],
        lid=[(1120, 792), (1140, 796), (1160, 800), (1262, 800), (1275, 797), (1295, 790), (1312, 780), (1328, 768), (1338, 762), (1360, 758)],
        region=[(1128, 782), (1140, 750), (1160, 730), (1190, 718), (1240, 713), (1290, 714), (1335, 734), (1356, 760), (1356, 776),
                (1340, 792), (1310, 806), (1270, 814), (1200, 814), (1170, 808), (1150, 800)],
        du=[(1120, 775), (1140, 760), (1160, 743), (1190, 731), (1220, 726.5), (1250, 725.5), (1290, 728), (1320, 740), (1340, 753), (1360, 765)],
        ul=[(1120, 790), (1180, 786), (1260, 780), (1310, 768), (1335, 762), (1360, 760)],
        shade=[(1118, 790), (1128, 750), (1160, 722), (1200, 708), (1250, 704), (1300, 712), (1340, 734), (1362, 765), (1358, 800),
               (1320, 826), (1260, 832), (1190, 830), (1140, 818)],
    ),
}
PARTS = ["eyelid_shade_lower", "eyelid_shade_upper", "eyewhite", "iris", "highlight", "lash_lower", "lash_upper", "eyelid_line"]   # 奥から手前


# --- 判定 2026-11-14 の指摘への対応（座標は判定レポートのもの） ---
SHADE_SPLIT = {"L": 800, "R": 765}                                  # M3: まぶたの影を上下に分ける高さ
HAIR_L = [(933, 738), (978, 738), (978, 816), (963, 816), (960, 803), (950, 791), (941, 780), (933, 764)]   # M1: 左目の目頭にかかる髪の束
LID_HAIR_L = [(853, 738), (952, 738), (952, 772), (938, 772), (931, 757), (853, 756)]                       # M2: 上の線（髪の縁）とかぎ形
SHADE_CUT = {"L": [(952, 806, 1000, 856), (944, 832, 962, 841)], "R": [(1136, 808, 1168, 832)]}                                  # M3-3, m8: 影に残った白い塊・髪の跡
WHITE_TOP_L = [(740, 0), (930, 0), (936, 787), (962, 818), (1000, 818)]                                    # M1: 白目の右端を目頭へ閉じる線


def box_mask(x0, y0, x1, y1, feather):
    return C.poly([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], feather)


def below(line):
    """折れ線より下（yが大きい側）なら1。境目は1pxでなめらかに。"""
    x, y = np.array(line, np.float32).T
    return np.clip(C.YY - np.interp(C.XX, x, y) + 0.5, 0, 1)


def polar_ring(B, vis, el, rho0=0.80):
    """虹彩の縁（暗い輪）を、見えている角度から隠れている角度へ回して描き足す。返り値: rgb（全キャンバス）と重み。"""
    cx, cy, rx, ry = el
    n_t, rhos = 720, np.linspace(rho0, 1.02, 24)
    th = np.deg2rad(np.arange(n_t) * 360 / n_t)
    xs = cx + rhos[:, None] * rx * np.cos(th)[None]
    ys = cy + rhos[:, None] * ry * np.sin(th)[None]
    P = np.dstack([ni.map_coordinates(B[..., c], [ys, xs], order=1) for c in range(3)])
    V = (ni.map_coordinates(vis.astype(np.float32), [ys, xs], order=1) > 0.99).all(0)   # その角度で、輪の幅が見えているか
    V = ni.binary_erosion(np.tile(V, 3), np.ones(9))[n_t:2 * n_t]
    i = np.arange(3 * n_t)
    v3 = np.tile(V, 3)
    for r in range(len(rhos)):
        for c in range(3):
            P[r, :, c] = np.interp(i, i[v3], np.tile(P[r, :, c], 3)[v3])[n_t:2 * n_t]
    dx, dy = (C.XX - cx) / rx, (C.YY - cy) / ry
    rho = np.hypot(dx, dy)
    t = (np.rad2deg(np.arctan2(dy, dx)) % 360) * n_t / 360
    ri = np.clip((rho - rhos[0]) / (rhos[1] - rhos[0]), 0, len(rhos) - 1)
    rgb = np.dstack([ni.map_coordinates(P[..., c], [ri, t], order=1, mode="wrap") for c in range(3)])
    return rgb, np.clip((rho - rho0) / 0.06, 0, 1)


if __name__ == "__main__":
    B = C.base()
    fill, fill_a = C.load("face_fill")
    frame = np.maximum(C.load("glasses_frame_L")[1], C.load("glasses_frame_R")[1])
    occl = ni.binary_dilation(frame > 0.05, iterations=2)          # リムが横切る所
    W_rgb, W_a = C.st("seed1234_eyewhite")
    L_rgb, L_a = C.st("seed1234_eyelash")
    dark = ni.binary_dilation(C.luma(B) < 175, iterations=3)       # 線（まつ毛・リム・髪の輪郭）とそのにじみ
    opening = W_a > 0.5
    under = fill.copy()                                             # 下地（線の取り出しに使う）
    for key, e in EYES.items():
        cx, cy, rx, ry = e["iris"]

        # --- まぶたの影 ---
        m = C.poly(e["shade"], 6)
        ok = ~dark & ~ni.binary_dilation(opening, iterations=3) & (m > 0)
        shade = np.where(ok[..., None], B, C.smooth_fill(B, ok, 2.5))
        sup = ni.gaussian_filter(ok.astype(np.float32), 6)         # 近くに見えている肌が無い所は、影を乗せない
        m = m * np.clip(sup / 0.25, 0, 1)
        for b in SHADE_CUT[key]:
            m = m * (1 - box_mask(*b, 8))
        if key == "L":
            m = m * (1 - C.poly(HAIR_L, 3))
        low = np.clip((C.YY - (SHADE_SPLIT[key] - 4)) / 8, 0, 1)     # 上下を8pxの幅で重ねてつなぐ
        C.save(f"eyelid_shade_lower_{key}", shade, m * low)
        C.save(f"eyelid_shade_upper_{key}", shade, m * (1 - low))    # 閉じ目のときは上まぶたと一緒に下げるか、消す
        under = C.over(under, shade, m)

        # --- 虹彩（見えている範囲）: 上まつ毛の下の縁（+2px）〜下まぶたの線（-4px）の間 ---
        el = C.ellipse_mask(cx, cy, rx, ry)
        lid = below([(x, y + 1) for x, y in e["lid"]])              # 下まぶたの線より下なら1
        between = (below([(x, y + 2) for x, y in e["iris_top"]]) >= 1) & (below([(x, y - 4) for x, y in e["lid"]]) <= 0)
        iris_vis = (C.ellipse_mask(cx, cy, rx - 1.5, ry - 1.5) > 0.99) & between

        # --- 白目（下まぶたの線より下にはみ出さないように切る） ---
        wa = W_a * C.poly(e["shade"]) * (1 - lid)
        wa = wa * (below(WHITE_TOP_L) if key == "L" else np.clip((C.XX - 1148) / 4, 0, 1))   # M1 / m1: 目頭の端を閉じる
        ref = opening & ~dark & ~(el > 0) & (np.abs(B - W_rgb).max(-1) < 30) & (wa > 0)
        Wm = C.match_color(W_rgb, B, ref, 12)
        Wm = C.fill_nearest(Wm, ni.binary_erosion(W_a > 0.95, iterations=3))   # 1234 の白目の縁の灰色の線は使わない（内側の色を縁まで伸ばす）
        seen = (wa > 0.99) & ~(el > 0.01) & ~dark & ~occl & (np.abs(B - Wm).max(-1) < 22)
        seen = ni.binary_opening(seen, iterations=1)
        sw = ni.gaussian_filter(seen.astype(np.float32), 1.0)[..., None]
        white = B * sw + Wm * (1 - sw)
        C.save(f"eyewhite_{key}", white, wa)
        under = C.over(under, white, wa)

        # --- ハイライト（虹彩の中の白い所） ---
        hl = ni.binary_dilation(iris_vis & (C.luma(B) > 222) & (C.YY < cy + 5), iterations=1)
        hl_soft = ni.gaussian_filter(hl.astype(np.float32), 0.7)

        # --- 虹彩: 隠れている所を埋める ---
        src_ok = iris_vis & ~ni.binary_dilation(hl, iterations=3)
        near = ni.gaussian_filter(C.fill_nearest(B, src_ok), (3.0, 8.0, 0))   # いちばん近い見えている虹彩の色（上端・下端の色が伸びる）
        ring, rw = polar_ring(B, between, e["iris"])
        hidden = near * (1 - rw[..., None]) + ring * rw[..., None]
        keep = ni.gaussian_filter(src_ok.astype(np.float32), 0.8)[..., None]
        iris = B * keep + hidden * (1 - keep)
        if key == "L":                                              # m4: 上の帯の縦の色の段を横にならす
            bm = box_mask(850, 756, 900, 776, 2)[..., None] * (1 - keep)
            iris = iris * (1 - bm) + ni.gaussian_filter(iris, (0, 6, 0)) * bm
        C.save(f"iris_{key}", iris, el)
        C.save(f"highlight_{key}", B, hl_soft)
        under = C.over(under, iris, el * wa)                        # 虹彩は白目の形で切り抜いて表示する（リグでも同じ）
        under = C.over(under, B, hl_soft * wa)

        # --- まつ毛・二重線: 下地との差から線を取り出す ---
        reg = C.poly(e["region"], 1.0)
        rgb, a = C.unmix(B, under, lo=0.15, core_min=110)
        a = np.where(occl, L_a, a) * reg                           # リムの下は 1234 eyelash
        rgb = np.where(occl[..., None], L_rgb, rgb)
        up, lowr = 1 - below(e["du"]), below(e["ul"])
        zone_up = (1 - up) * (1 - lowr)
        # 上まつ毛は中まで不透明にする（中の明るい毛の筋は base_2x の画素のまま入れる）
        eye_seen = ni.binary_erosion(iris_vis | seen, iterations=1) | hl
        mass = (C.luma(B) < 185) & (zone_up > 0.5) & (reg > 0.5) & ~eye_seen & ~occl
        mass = ni.binary_opening(ni.binary_fill_holes(ni.binary_closing(mass, iterations=2)), iterations=1) & (zone_up > 0.5) & (reg > 0.5) & ~eye_seen
        a_up = np.where(eye_seen, 0, np.maximum(a * zone_up, ni.gaussian_filter(mass.astype(np.float32), 0.6)))
        rgb_up = np.where((ni.binary_dilation(mass) & ~occl)[..., None], B, rgb)
        a_low, a_line = a * lowr, a * up
        if key == "L":
            cut = 1 - C.poly(HAIR_L, 1.2)                           # M1: 髪の束を消し、まつ毛の目頭側を細く閉じる
            a_up, a_low, a_line = a_up * cut, a_low * cut * np.clip((962 - C.XX) / 4, 0, 1), a_line * cut
            for b in [(954, 794, 963, 806), (946, 834, 961, 839)]:   # n2: 目頭に残った細い線（灰色・茶色）
                a_up, a_low = a_up * (1 - box_mask(*b, 1)), a_low * (1 - box_mask(*b, 1))
            a_line = a_line * (1 - C.poly(LID_HAIR_L, 1.0)) * np.clip((946 - C.XX) / 13, 0, 1)   # M2: 下の線だけ残し、目頭へ薄く消す
        else:
            corner = (box_mask(1135, 765, 1165, 792, 0) > 0) & (C.luma(rgb) > 170)             # m1: 目頭の白・灰色の画素
            a_up, a_low = np.where(corner & (C.luma(rgb_up) > 170), 0, a_up), np.where(corner, 0, a_low)
            a_low = a_low * np.where(C.YY > 790, np.clip((C.XX - 1180) / 15, 0, 1), 1)         # m2: 線の左端を細く消す
            bm = (box_mask(1205, 792, 1255, 808, 3) * (a_low > 0))[..., None]                  # m2: 橙→灰茶の段を横20pxでつなぐ
            wsum = ni.gaussian_filter(a_low, (0, 8))
            blur = np.dstack([ni.gaussian_filter(rgb[..., c] * a_low, (0, 8)) for c in range(3)]) / np.maximum(wsum, 1e-3)[..., None]
            rgb_low = rgb * (1 - bm) + blur * bm
        C.save(f"lash_lower_{key}", rgb_low if key == "R" else rgb, a_low)
        C.save(f"lash_upper_{key}", rgb_up, a_up)
        C.save(f"eyelid_line_{key}", rgb, a_line)

    # 確認用: パーツごとに緑の上に置いたもの
    for name in PARTS:
        green = np.broadcast_to(np.array([64, 160, 96], np.float32), B.shape).copy()
        for key in "LR":
            green = C.over(green, *C.load(f"{name}_{key}"))
        C.dbg(f"eye_{name}_L", green, (740, 720, 1000, 880), 4)
        C.dbg(f"eye_{name}_R", green, (1110, 690, 1370, 850), 4)
