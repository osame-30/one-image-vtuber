"""base_2x から「見えている髪」を1枚に切り出す（このあと 3x_20 で束に分ける）。
  uv run --quiet --no-project --python 3.11 --with pillow --with numpy --with scipy python examples/s1_material/3x_10_hair_visible.py
作り方:
  最初に顔パーツ（work/s1/parts/ の layers.json と PNG）の写しを _work/face/ に取る（以後の 3x_* は写しを読む）。
  下地 U = 白い背景の上に顔パーツ（閉じ目など hidden は除く）を重ねたもの。
  base_2x が U と違う所 = 髪（髪が生える範囲 ZONE の中だけ）。
  芯（差が大きい所）は不透明で base_2x の画素そのまま。縁の3pxは「B = a*髪色 + (1-a)*U」で a を出し、
  色は近くの芯の色にする（白い背景や肌の色がフチに残らないようにするため）。
出力: work/s1/parts_hair/_work/hair_visible.png（全キャンバス RGBA）, under.png（U）"""
import importlib, sys, os
import numpy as np
from scipy import ndimage as ni
sys.path.insert(0, os.path.dirname(__file__))
K = importlib.import_module("3x_00_common")
C = K.C

T_SOLID = 18        # 白い背景の上: これ以上 U と違えば髪の芯（色の差、0-255）
T_SKIN = 30         # 顔・耳の上: 同上（髪の影が落ちた肌を髪にしないように高め）
T_LIGHT = 8         # 髪の線に囲まれた内側は、これ以上違えば髪（画面右の白っぽいハイライト）
EDGE = 3            # 縁の半透明の幅(px)
# えり足（アゴ・首の線に接している）。線を巻き込まないように範囲を手で区切る
NAPE_L = [(852, 1090), (872, 1096), (911, 1124), (910, 1185), (880, 1185), (850, 1150)]   # 右の縁は首の線の手前まで
# 画面右、アゴの線と首の線のすぐ外にある薄茶の細い束（x1262〜1316, y1066〜1152）。線の赤・橙は入れない
NAPE_LOCK_R = [(1300, 1066), (1286, 1088), (1277, 1100), (1273, 1115), (1266, 1140), (1262, 1152), (1272, 1152), (1279, 1130),
               (1289, 1110), (1301, 1092), (1313, 1076), (1316, 1066)]
NAPE_R = [(1338, 990), (1375, 990), (1378, 1050), (1338, 1058), (1338, 1130), (1300, 1130), (1296, 1070), (1318, 1036)]

# 見えている耳（もみあげの下の縁より下）。耳パーツは See-through 由来で base_2x と色が違うので、差では髪と区別できない
EAR_SEEN = [[(664, 872), (700, 896), (740, 920), (772, 938), (800, 950), (800, 960), (650, 960), (655, 885)],
            [(1447, 817), (1456, 795), (1463, 772), (1470, 775), (1477, 783), (1482, 795), (1486, 803), (1492, 806), (1500, 806),
             (1505, 960), (1436, 960), (1440, 830)]]          # 画面右は、耳にかかる毛先の輪郭に沿わせる
# 耳にかかる毛先（画面右）。耳パーツとの色の差に頼らず、base_2x の画素をそのまま髪に入れる
HAIR_FORCE = [[(1463, 772), (1500, 762), (1500, 804), (1486, 803), (1482, 795), (1477, 783), (1470, 775)],
              [(1484, 764), (1503, 758), (1497, 780), (1492, 800), (1493, 814), (1484, 814)]]   # 耳の上のすき間をふさぐ（下へ10px、耳に重ねる）
BAND = 6                                  # 眼鏡の帯の幅（パーツから何px広げるか）
RIM_PARTS = ["glasses_frame_L", "glasses_frame_R", "glasses_hinge_L", "glasses_hinge_R", "glasses_bridge", "glasses_pad_L", "glasses_pad_R"]
UNDER_HAIR = ["glasses_hinge_L"]   # 元の絵では画面左の丁番はもみあげに隠れている（下地に入れると、そこが髪の穴になる）

def strand_fill(img, valid, M, fallback, steps=70):
    """M の中を、束の向きに沿って両側の髪（valid）から持ってきた画素でつなぐ。
    束の向きは、valid の画素だけで作った構造テンソル（σ=10px）から決める。M の各画素から束の向きの前後へ 1px ずつ進み、
    最初に当たった valid の画素の色を、距離に応じて混ぜる。片側しか当たらなければその色。
    両側とも当たらない所、束の向きがそろっていない所（毛先が入り乱れる所）は fallback（ならした髪色）。"""
    lum = C.luma(img)
    gx, gy = ni.gaussian_filter(lum, 1.2, order=(0, 1)), ni.gaussian_filter(lum, 1.2, order=(1, 0))
    w = ni.gaussian_filter(valid.astype(np.float32), 10) + 1e-3
    jxx, jxy, jyy = (ni.gaussian_filter(v * valid, 10) / w for v in (gx * gx, gx * gy, gy * gy))
    th = 0.5 * np.arctan2(2 * jxy, jxx - jyy)                     # 明るさの変わる向き。束はこれに直角
    ys, xs = np.nonzero(M)
    dx, dy = -np.sin(th[ys, xs]), np.cos(th[ys, xs])
    col = np.zeros((2, len(ys), 3), np.float32)
    dist = np.full((2, len(ys)), np.inf, np.float32)
    for k, sign in enumerate((1, -1)):
        for st in range(1, steps + 1):
            px = np.clip(np.round(xs + sign * st * dx).astype(int), 0, img.shape[1] - 1)
            py = np.clip(np.round(ys + sign * st * dy).astype(int), 0, img.shape[0] - 1)
            hit = valid[py, px] & np.isinf(dist[k])
            col[k, hit] = img[py[hit], px[hit]]
            dist[k, hit] = st
    w0, w1 = 1 / dist[0], 1 / dist[1]                             # 近い側ほど強く（当たらなかった側は 0）
    tot = w0 + w1
    out = fallback.copy()
    coh = np.hypot(jxx - jyy, 2 * jxy) / np.maximum(jxx + jyy, 1e-3)      # 束の向きのそろい具合（0〜1）
    ok = (tot > 0) & (coh[ys, xs] > 0.25) & (np.minimum(dist[0], dist[1]) <= 40)   # 向きが定まらない所・遠すぎる所は fallback
    out[ys[ok], xs[ok]] = (col[0, ok] * w0[ok, None] + col[1, ok] * w1[ok, None]) / tot[ok, None]
    soft = np.dstack([ni.gaussian_filter(out[..., c], 0.6) for c in range(3)])   # となりの画素とのがたつき（縞）を軽くならす
    return np.where(M[..., None], soft, out)


if __name__ == "__main__":
    B = C.base()
    K.snapshot_face()                                             # 顔パーツは別の作業で更新中のことがあるので、写しを取って使う
    U = K.face_composite(np.full_like(B, 255), skip=UNDER_HAIR)
    cover = np.zeros((C.H, C.W), np.float32)                      # 顔パーツがある所
    for n in ("face_fill", "ear_L", "ear_R"):
        cover = np.maximum(cover, K.face_load(n)[1])
    d = np.abs(B - U).max(-1)

    # 髪が生える範囲: See-through の前髪の形のまわり + 顔パーツの外で y<960 + えり足
    st_front = C.st_mask(1234, "front hair")
    front = ni.distance_transform_edt(st_front <= 0.1) <= 20
    near = ni.binary_dilation(cover > 0.5, iterations=6)           # 顔・耳とその縁（縁の線のにじみを髪にしない）
    nape = (C.poly(NAPE_L) > 0) | (C.poly(NAPE_R) > 0) | (C.poly(NAPE_LOCK_R) > 0)
    nape &= ~((B[..., 0] - B[..., 2] > 90) & (C.poly(NAPE_LOCK_R) > 0))       # アゴ・首の赤茶〜橙の線は髪にしない
    nape &= B.min(-1) <= 215                                                   # 束と首の線のあいだの白っぽいすき間は髪にしない
    zone = front | (~near & (C.YY < 960)) | nape
    zone &= ~((cover > 0.5) & (C.YY > 925) & (C.XX > 805) & (C.XX < 1330))          # 頬・鼻・口には髪はかからない

    for pts in EAR_SEEN:                                           # 見えている耳の中（耳パーツと base_2x の色の差を髪にしない）
        zone &= ~(C.poly(pts) > 0)
    # 髪の影が落ちただけの肌（U を一様に少し暗くした色）は髪にしない
    skin = near & (C.YY > 560)                                     # 肌や耳が実際に見える高さ（額の上のほうは全部髪の下）
    r = B / (U + 1)
    shadow = skin & (r.max(-1) - r.min(-1) < 0.06) & (r.mean(-1) > 0.8)
    raw = (d > np.where(skin, T_SKIN, T_SOLID)) & zone
    # 眉の上: 眉パーツと base_2x の眉は色が少し違うので、差では髪と区別できない。See-through の前髪の形か、濃い髪の線だけを髪にする
    brow = ni.binary_dilation(np.maximum(K.face_load("eyebrow_L")[1], K.face_load("eyebrow_R")[1]) > 0.2, iterations=3)
    raw &= ~brow | (st_front > 0.5) | (C.luma(B) < 55)
    s0 = raw & ~shadow
    solid = s0 | (ni.binary_fill_holes(ni.binary_closing(s0, iterations=1)) & (d > T_LIGHT) & zone & ~shadow & (B.min(-1) < 246))
    solid = ni.binary_opening(solid, iterations=1) | (s0 & (d > 60))                 # 1pxの粒は捨てる（濃い細線は残す）
    # リムが髪ごしに透けて見えている細いすき間は髪に入れる（See-through の前髪の形の内側だけ）
    solid |= ni.binary_closing(solid | raw, iterations=5) & ni.binary_erosion(st_front > 0.5, iterations=4)
    lab, n = ni.label(solid)
    size = ni.sum(solid, lab, np.arange(n + 1))
    solid &= size[lab] >= np.where(skin, 1500, 40)                                                         # 離れ小島のゴミを捨てる

    holes = ni.binary_fill_holes(solid) & ~solid                    # 髪の中の針穴（小さい穴）は髪に入れる
    lab, n = ni.label(holes)
    solid |= holes & (ni.sum(holes, lab, np.arange(n + 1))[lab] < 800)
    forced = np.zeros_like(solid)
    for pts in HAIR_FORCE:
        forced |= (C.poly(pts) > 0) & (B.min(-1) < 250)
    solid |= forced
    # 元の絵の白い背景を髪に入れない: 紙の白そのもの（顔の外）と、透明な所につながっている白っぽい画素
    minc = B.min(-1)
    n0 = int(solid.sum())
    solid &= ~((minc > 250) & (cover < 0.5))
    white = solid & (minc > 235)
    lab, n = ni.label(white, structure=np.ones((3, 3)))
    touch = np.unique(lab[white & ni.binary_dilation(~solid, structure=np.ones((3, 3)))])
    solid &= ~np.isin(lab, touch[touch > 0]) | forced
    print("white background px removed from hair:", n0 - int(solid.sum()))
    for _ in range(2):                                              # 白い背景との境目の薄い画素（にじみ）は芯から外し、縁として扱う
        solid &= ~((d < 60) & ~skin & (cover < 0.5) & ni.binary_dilation(~solid))

    fg = C.fill_nearest(B, solid)
    dist = ni.distance_transform_edt(~solid)
    dv = U - fg
    a = ((U - B) * dv).sum(-1) / np.maximum((dv * dv).sum(-1), 1e-3)
    a = np.clip((a - 0.1) / 0.75, 0, 1) * (dist <= EDGE) * zone
    # 縁のうち、「髪色と下地の混色」では説明できない画素（束の縁の明るいハイライトなど）は、髪の画素としてそのまま入れる
    miss = np.abs(B - (fg * a[..., None] + U * (1 - a[..., None]))).max(-1)
    solid |= (dist <= EDGE) & zone & (miss > 20) & (d > 12) & (cover > 0.5) & ~shadow & ~(brow & (st_front <= 0.5))
    a = np.where(solid, 1, a)
    rgb = np.where(solid[..., None], B, fg)

    # --- 眼鏡の帯: 前髪から眼鏡を抜いて、ふつうの髪にする（オーナー決定 2026-11-16 の A 案） ---
    # 帯 Bd = 眼鏡パーツ（フレーム・丁番・ブリッジ・鼻あて。6px広げる）と髪が重なる所。
    # 帯の中の髪は不透明のまま、色だけを「束の向きに沿って帯の両側から持ってきた髪の画素」で置き換える（ぼかした帯にしない）。
    # 帯の外は base_2x の画素そのまま。前髪ごしに薄く見えるフレームは、別レイヤー glasses_frame_over_L/R（3x_20）が受け持つ。
    Uf = K.face_composite(np.full_like(B, 255))
    core = np.maximum.reduce([K.face_load(n)[1] for n in RIM_PARTS]) > 0.1
    near_rim = ni.distance_transform_edt(~core)
    band = near_rim <= BAND
    # 帯の中の髪の有無: 元の髪の形のまま。ただしリムそのもの（±3px）の形に開いた穴は、両側に髪があればふさぐ。
    closed = ni.binary_closing(a > 0.5, iterations=9)
    has = (a > 0.5) | (closed & (near_rim <= 3))
    Bd = band & has
    src = solid & (near_rim > BAND + 1)                           # 帯の外の髪（色を持ってくる元）
    Hc = strand_fill(B, src, band, C.smooth_fill(B, src, 5))
    # 眼鏡より奥に置く髪（画面右のもみあげ。3x_20 が範囲を決める）用の別版: リム・丁番の下まで髪を続ける
    has_b = (closed & band) | (a > 0.5)
    a_b = np.where(band, ni.gaussian_filter((ni.gaussian_filter(has_b.astype(np.float32), 2.0) > 0.5).astype(np.float32), 1.2), a)
    K.save_full(K.WORK + "hair_visible_behind.png", np.where((band & has_b)[..., None], Hc, rgb), a_b)
    has_s = ni.gaussian_filter((ni.gaussian_filter(has.astype(np.float32), 2.0) > 0.5).astype(np.float32), 1.2)   # 角を丸めた髪の有無
    a = np.where(band, has_s, a)
    rgb = np.where(Bd[..., None], Hc, rgb)
    # 肌の上に残った小さな破片を消す
    lab, n = ni.label(a > 0.3)
    a = np.where((ni.sum(a > 0.3, lab, np.arange(n + 1))[lab] < 300) & skin, 0, a)
    # 毛先の白いフチ: 白い背景に接する縁から2px以内の白っぽい画素は、色を内側の髪の色にして、白さの分だけ透明にする
    # （白い背景の上では元の絵と同じ見え方のまま、髪の画素から白が抜ける）
    fix = (a > 0) & (rgb.min(-1) > 225) & (ni.distance_transform_edt(a > 0) <= 2) & (cover < 0.5) & ~band
    inner = C.fill_nearest(rgb, (a > 0.99) & ~fix & (rgb.min(-1) <= 225))
    dw = 255 - inner
    aw = np.clip(((255 - B) * dw).sum(-1) / np.maximum((dw * dw).sum(-1), 1e-3), 0, 1)
    rgb = np.where(fix[..., None], inner, rgb)
    a = np.where(fix, np.minimum(a, aw), a)
    K.save_full(K.WORK + "hair_visible.png", rgb, a)
    K.save_full(K.WORK + "under.png", Uf, np.ones_like(a))
    K.save_full(K.WORK + "rim_mask.png", np.zeros_like(B), Bd.astype(np.float32))
    print(f"band Bd: {int(Bd.sum())} px (hair made plain and opaque there)")
    print("hair px", int((a > 0.5).sum()))

    # 自己チェック: U の上に髪を重ねると、髪の範囲では base_2x に戻るはず
    back = C.over(Uf, rgb, a)
    err = np.abs(back - B).max(-1)[(a > 0) & ~Bd]
    print(f"outside band: hair px {err.size}, |still - base| >= 12: {int((err >= 12).sum())} ({100 * (err >= 12).mean():.2f}%)")
    e2 = np.abs(back - B).max(-1)
    hz = (a > 0) & ~Bd
    print("  of which: recolored tip edge", int((e2[hz & fix] >= 12).sum()), "/ within 3px of band", int((e2[hz & ~fix & (near_rim <= BAND + 3)] >= 12).sum()),
          "/ other", int((e2[hz & ~fix & (near_rim > BAND + 3)] >= 12).sum()))
    print("recompose error: mean", err.mean().round(2), "p99", np.percentile(err, 99).round(1))
    assert err.mean() < 1.5

    for tag, box, z in [("all", (440, 0, 1700, 1300), 0.75), ("L", (560, 500, 1100, 960), 2), ("R", (1000, 450, 1560, 960), 2),
                        ("top", (740, 0, 1240, 260), 2.4), ("napeL", (820, 1060, 960, 1200), 5), ("napeR", (1260, 940, 1420, 1150), 5),
                        ("wispL", (440, 180, 760, 500), 3), ("wispR", (1420, 220, 1680, 480), 3), ("lowL", (560, 680, 800, 960), 4),
                        ("lowR", (1380, 540, 1640, 820), 4),
                        ("earL", (620, 760, 820, 1000), 4), ("earR", (1300, 700, 1540, 1000), 4), ("mid", (780, 600, 1320, 860), 3),
                        ("eyeL", (720, 640, 1020, 870), 4), ("eyeR", (1140, 620, 1430, 880), 4)]:
        K.view(f"{K.DBG}vis_{tag}.png", rgb, box, z, alpha=a, bg=(255, 0, 255))
        K.view(f"{K.DBG}vis_{tag}_base.png", B, box, z)
