"""見えている髪（3x_10 の出力）をパーツに分け、隠れている所を描き足す。後ろ髪は M2 どおり塗り直す。
  uv run --quiet --no-project --python 3.11 --with pillow --with numpy --with scipy python examples/s1_material/3x_20_hair_split.py
分け方（座標は拡大切り抜きの目盛りから読んだ）:
  ahoge        頭頂のつむじから左へ弧を描く長い毛（弧＋根元の房）
  stray hair   外周の細い毛（左の跳ね毛・左下の輪・右の跳ね毛）
  side hair    耳の前のもみあげ。元の絵では眼鏡の丁番とリムより奥なので、眼鏡の下になる所を描き足す
  nape         アゴ・首の横に見える毛先（y>960）。根元を顔の裏へ描き足す
  front hair   根元の線 ROOT(x) より下を、境界線 BOUNDS で左から 1〜7 に分ける。
               境界は BOUNDS の左右60pxの中で、濃い線（束の輪郭）か髪のすき間をたどるように自動で寄せる。
               根元は60pxかけて透明にする（下に hair base の同じ画素があるので、止まっている時は元の絵と同じ）。
               重ね順で上にある束の下へ 25px、となりの束の実画素をそのまま持たせる（同じ画素が両方の束に入る）。
  hair base    根元の線+70px より上の髪（base_2x の画素）＋その下120pxの下地（ならした色、下へ行くほど透明）。
  back hair    1234 back hair の形。耳の後ろの暗い髪色で塗り、縁の線と、毛先に束の線6本を引く。
               止まっている時に見えてしまう所（元の絵では白い背景の所）は切り落とす。
描き足しは「見えている髪の下」にだけ置く（止まっている時にはみ出さない）。"""
import importlib, json, sys, os
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ni
sys.path.insert(0, os.path.dirname(__file__))
K = importlib.import_module("3x_00_common")
C = K.C
R = importlib.import_module("3x_25_s2_hair_repair")
V = importlib.import_module("3x_10_hair_visible")               # 毛先の切り出し範囲（NAPE_LOCK_R）を共有する

AHOGE = [(740, 0), (1160, 0), (1160, 60), (1150, 78), (1112, 90), (1098, 72), (1075, 55), (1040, 42), (1000, 38), (950, 45),
         (900, 62), (850, 88), (800, 122), (770, 150), (740, 160)]
STRAY_BOXES = [(470, 220, 640, 305), (440, 380, 600, 660), (430, 690, 575, 760), (1490, 225, 1700, 345), (1440, 225, 1500, 315)]
SIDE = {"L": [(655, 845), (690, 812), (750, 795), (778, 812), (800, 925), (700, 935), (650, 880)],
        "R": [(1340, 745), (1400, 740), (1445, 800), (1450, 850), (1380, 905), (1300, 905), (1300, 800)]}
SIDE_R_TOP = [(1298, 800), (1340, 748), (1400, 742), (1470, 742)]      # 画面右のもみあげの上の切り口の目安 (x, y)
SIDE_R_RIGHT = [(700, 1400), (740, 1400), (800, 1445), (850, 1452), (910, 1452)]   # 同、右の切り口の目安 (y, x)
# 後ろ髪の縁を作り直す範囲（全体判定の M4 と m9）と、頭が右へ何px動いても隠れたままにするか（再判定の m3: 右は30px）
SPIKE_BOXES = [((1240, 1040, 1330, 1160), 30), ((880, 1100, 940, 1180), 0)]
LOCK_R_TOP = 1088                                               # これより下だけ広げる（上は束がアゴの線に接している）
LOCK_R_WIDEN = 6                                               # 画面右の薄茶の束を、首の下へ左に広げる幅(px)（再判定の m2）
OVER_K_DEFAULT = 0.5                                           # 上掛けの濃さ（round3_rest.png が無いときに使う値）
ROOT = lambda x: 470 + 110 * ((x - 1050) / 500) ** 2            # 前髪の根元の線
# 束の境界（左から。(y, x) の折れ線）。BOUNDS[k] は front hair_{k+1} と _{k+2} の境目
BOUNDS = [[(380, 720), (560, 712), (700, 700), (790, 690), (960, 662)],
          [(380, 890), (560, 900), (640, 900), (700, 893), (760, 882), (960, 875)],
          [(380, 1000), (560, 1005), (680, 1000), (760, 990), (960, 985)],
          [(380, 1150), (520, 1170), (560, 1180), (960, 1180)],
          [(380, 1290), (560, 1300), (640, 1320), (700, 1335), (960, 1340)],
          [(380, 1420), (560, 1440), (700, 1450), (960, 1455)]]
Z_ORDER = [1, 7, 2, 6, 3, 5, 4]                                  # 前髪の重ね順（奥→手前）。中央の束がいちばん手前
FEATHER, BASE_KEEP, BASE_FADE, UNDER = 60, 70, 120, 25
BOX = (slice(0, 1300), slice(400, 1750))                         # 計算は頭のまわりだけ


def full(a):
    return np.pad(a, [(0, C.H - 1300), (400, C.W - 1750)] + [(0, 0)] * (a.ndim - 2))


def extend(rgb, own, into, reach, soft=10, real=False):
    """own（自分の見えている画素）から into（描き足してよい所）へ reach px 描き足す。
    real=True: となりの髪の実画素をそのまま持たせる（同じ画素が両方のパーツに入る）。
    real=False: own の色をならしたもので塗る（眼鏡や顔の裏など、実画素が無い所用）。遠い側は soft px かけて消える。
    返り値: 描き足し込みの rgb と、描き足した所の透明度。"""
    dist = ni.distance_transform_edt(~own)
    if real:
        return rgb, ((dist <= reach) & into & ~own).astype(np.float32)
    a = np.clip((reach - dist) / soft, 0, 1) * into * ~own
    fill = C.smooth_fill(rgb, own, 6)
    return np.where(own[..., None], rgb, fill), a


def seam(lum, xc, reach=60, drift=0.05, turn=10.0, maxstep=2, start=BOX[1].start, smooth=6.0):
    """境界線 xc(y) の左右 reach px の中で、暗い線（束の輪郭）か髪の外をたどる道を探す。
    1行で maxstep px まで横に動ける（斜めの線を追える）。横に動くと 1px につき turn の罰（線から線へ飛び移るジグザグを防ぐ）。
    最後にならして（σ=smooth px）なめらかな曲線にする。
    lum は [行, 列] の明るさ。xc は行ごとの中心の列（絵の座標）。横向きの境界は lum.T と start=0 を渡す。"""
    n, offs = len(xc), np.arange(-reach, reach + 1)
    cols = np.clip(np.round(xc).astype(int)[:, None] + offs[None] - start, 0, lum.shape[1] - 1)
    cost = lum[np.arange(n)[:, None], cols] + drift * np.abs(offs)[None]
    acc, back = cost.copy(), np.zeros(cost.shape, int)
    steps = np.arange(-maxstep, maxstep + 1)                       # 前の行からの横の動き（今の位置 − 前の位置）
    for y in range(1, n):
        prev = np.full((len(steps), len(offs)), np.inf)
        for k, s in enumerate(steps):
            if s > 0:
                prev[k, s:] = acc[y - 1, :-s]
            elif s < 0:
                prev[k, :s] = acc[y - 1, -s:]
            else:
                prev[k] = acc[y - 1]
            prev[k] += turn * abs(s)
        back[y] = steps[prev.argmin(0)]
        acc[y] += prev.min(0)
    o = np.zeros(n, int)
    o[-1] = acc[-1].argmin()
    for y in range(n - 1, 0, -1):
        o[y - 1] = o[y] - back[y, o[y]]
    return ni.gaussian_filter1d(np.round(xc) + offs[o], smooth)


def back_hair(B, vis, cover):
    """M2: 1234 の形だけ使い、暗い髪色で塗る。縁の線と毛先の束の線を引く。"""
    a = C.st("seed1234_back_hair")[1]
    dark_box = vis & (C.XX > 600) & (C.XX < 690) & (C.YY > 600) & (C.YY < 770)       # 画面左の耳の後ろの髪
    px = B[dark_box]
    lum = C.luma(px)
    fill = np.median(px[(lum > np.percentile(lum, 25)) & (lum < np.percentile(lum, 60))], 0)   # 塗りの色（線を除いた暗めの面）
    line = np.median(px[lum < np.percentile(lum, 4)], 0)                              # 線の色
    print("back hair fill", fill.round(0), "line", line.round(0))
    inside = ni.distance_transform_edt(a > 0.5)
    shade = 1 - 0.12 * np.clip((C.YY - 700) / 450, 0, 1)                              # 下へ行くほど少し暗く（頭の影）
    rgb = fill * shade[..., None]
    edge = np.clip((4.5 - inside) / 1.5, 0, 1)[..., None]                             # 縁の線（幅3〜4px）
    rgb = rgb * (1 - edge) + line * edge
    # 毛先の束の線: 下の輪郭の「切れ込み」から上へ。6本
    xs = np.arange(880, 1300)
    yb = np.array([np.nonzero(a[:, x] > 0.5)[0].max() for x in xs]).astype(float)
    ys = ni.gaussian_filter1d(yb, 4)
    cand = [i for i in range(8, len(xs) - 8) if ys[i] == ys[i - 8:i + 9].min()]
    cand = sorted(sorted(cand, key=lambda i: ys[i])[:6])
    S = 4
    im = Image.new("L", (1024 * S, 400 * S), 0)                                       # x 512〜1536, y 900〜1300 を4倍で描く
    dr = ImageDraw.Draw(im)
    for i in cand:
        x0, y0 = xs[i], yb[i] - 3
        length = 150 if abs(x0 - 1085) < 140 else 110
        pts = [(x0 + (1085 - x0) * 0.10 * t * t + 6 * np.sin(t * 3.0), y0 - length * t) for t in np.linspace(0, 1, 24)]
        for k in range(len(pts) - 1):
            w = 3.2 * (1 - k / len(pts)) + 0.8
            dr.line([((pts[k][0] - 512) * S, (pts[k][1] - 900) * S), ((pts[k + 1][0] - 512) * S, (pts[k + 1][1] - 900) * S)],
                    fill=255, width=int(round(w * S)))
        print("  tip line from", (int(x0), int(y0)), "length", length)
    la = np.zeros((C.H, C.W), np.float32)
    la[900:1300, 512:1536] = np.asarray(im.resize((1024, 400), Image.LANCZOS)).astype(np.float32) / 255
    rgb = rgb * (1 - la[..., None]) + line * la[..., None]
    # 止まっている時に元の絵に無い所へはみ出さないよう、「見えている髪・顔・耳・首や服」の下（3px内側）だけに置く
    body = (B.min(-1) < 250) & (C.YY > 1000)
    hidden = ni.binary_closing(vis | (cover > 0.99) | body, iterations=3)
    a = a * np.clip((ni.distance_transform_edt(hidden) - 3) / 2, 0, 1)
    # アゴの下の左右（SPIKE_BOXES）: 元の絵では白い背景と薄茶の細い束が見える所。後ろ髪が顔と首のすき間からギザギザに
    # はみ出さないよう、ここでは顔・耳・首パーツの下（3px内側）だけに置き、縁は2pxでなめらかにする。
    neck = json.load(open("work/s1/parts_body/layers_body.json"))
    L = next(l for l in neck["layers"] if l["name"] == "neck")
    na = K._place("work/s1/parts_body/" + L["file"], L["left"], L["top"])[1]
    for (x0, y0, x1, y1), shift in SPIKE_BOXES:
        # shift: 頭がその px 数だけ右へ動いても首の下に残る所だけに置く（首を左へ shift px ずらした形との重なり）
        stay = (na > 0.99) & (np.roll(na, -shift, axis=1) > 0.99)
        under = ni.binary_erosion((cover > 0.99) | stay, iterations=3)
        soft = np.clip((ni.gaussian_filter(under.astype(np.float32), 2.0) - 0.5) * 2 + 0.5, 0, 1)
        box = ni.gaussian_filter(((C.XX >= x0) & (C.XX < x1) & (C.YY >= y0) & (C.YY < y1)).astype(np.float32), 4.0)   # 範囲の境目もなめらかに
        a = a * (1 - box) + np.minimum(a, soft) * box
    return R.repair_back(rgb, a, cover)


if __name__ == "__main__":
    B = C.base()
    Hrgb, Ha = K.load_full(K.WORK + "hair_visible.png")
    cover = np.maximum.reduce([K.face_load(n)[1] for n in ("face_fill", "ear_L", "ear_R")])
    glasses = np.maximum.reduce([K.face_load(L["name"])[1] for L in K.face_layers() if L["group"] == "Glasses" and "lens" not in L["name"]])

    K.save("back hair", *back_hair(B, Ha > 0.99, cover))

    rgb, a, cov, gl = Hrgb[BOX], Ha[BOX], cover[BOX], glasses[BOX]
    yy, xx = C.YY[BOX], C.XX[BOX]
    vis = a > 0
    under_ok = ni.binary_erosion(a > 0.99, iterations=2)          # 描き足してよい所 = 見えている髪の下（縁から2px内側）
    P = lambda pts: C.poly(pts)[BOX] > 0

    # --- 小さいパーツの持ち分 ---
    m_ahoge = vis & P(AHOGE)
    thick = ni.binary_dilation(ni.binary_opening(a > 0.5, iterations=12), iterations=3)
    m_stray = np.zeros_like(vis)
    for x0, y0, x1, y1 in STRAY_BOXES:
        m_stray |= vis & ~thick & (xx >= x0) & (xx < x1) & (yy >= y0) & (yy < y1)
    m_nape = vis & (yy > 960)
    m_side = {k: vis & P(pts) & ~m_nape for k, pts in SIDE.items()}
    # 画面右のもみあげの上と右の切り口は、直線ではなく、近くの濃い線（丁番の上の縁・つるの線・束の輪郭）に沿わせる
    lum0 = np.where(vis, ni.gaussian_filter(C.luma(rgb), 1.0), 0)
    yt = seam(lum0.T, np.interp(xx[0], *zip(*SIDE_R_TOP)), reach=14, start=0, smooth=3.0)[None, :]
    xr = seam(lum0, np.interp(yy[:, 0], *zip(*SIDE_R_RIGHT)), reach=14, smooth=3.0)[:, None]
    region_r = (xx >= 1298) & (yy <= 908) & (yy >= yt) & (xx <= xr)
    # 画面右のもみあげは眼鏡より奥。半透明にしていない別版（3x_10 の hair_visible_behind.png）の画素を使う
    rgb_b, a_b = (v[BOX] for v in K.load_full(K.WORK + "hair_visible_behind.png"))
    m_side["R"] = (a_b > 0) & region_r & ~m_nape
    rest = vis & ~m_ahoge & ~m_stray & ~m_nape & ~m_side["L"] & ~region_r

    # --- 前髪の束 ---
    root = ROOT(xx)
    lum = np.where(vis, ni.gaussian_filter(C.luma(rgb), 1.0), 0)   # 境界は濃い線（束の線）か、髪のすき間を通す
    bx = [seam(lum, np.interp(yy[:, 0], [p[0] for p in b], [p[1] for p in b]))[:, None] for b in BOUNDS]
    idx = sum((xx >= b).astype(int) for b in bx) + 1              # 1〜7
    m_front = {i: rest & (idx == i) & (yy >= root) for i in range(1, 8)}
    ramp = np.clip((yy - root) / FEATHER, 0, 1)
    parts = {}
    for zi, i in enumerate(Z_ORDER):
        above = np.zeros_like(vis)
        for j in Z_ORDER[zi + 1:]:
            above |= m_front[j]
        frgb, fa = extend(rgb, m_front[i], above, UNDER, real=True)   # 上に重なる束の実画素を 25px 持たせる
        parts[f"front hair_{i}"] = (frgb, a * (m_front[i] | (fa > 0)) * ramp)

    # --- 髪のベース ---
    all_front = np.logical_or.reduce(list(m_front.values()))
    m_base = (rest & (yy < root + BASE_KEEP)) | (m_ahoge & ~ni.binary_erosion(P(AHOGE), iterations=14))   # アホ毛の根元は14px重ねる
    brgb, _ = extend(rgb, m_base, all_front, 1)
    under_fill = all_front & under_ok & ~m_base                   # 下地（ならした色）。白っぽくなりすぎないように明るさを抑える
    brgb = np.where(under_fill[..., None], brgb * np.minimum(1, 225 / np.maximum(brgb.min(-1), 1))[..., None], brgb)
    fade = np.clip(1 - (yy - root - BASE_KEEP) / BASE_FADE, 0, 1)
    parts["hair base"] = (brgb, a * m_base + (all_front & under_ok & ~m_base) * fade)

    # --- アホ毛・遊び毛 ---
    parts["ahoge"] = (rgb, a * m_ahoge)
    parts["stray hair"] = (rgb, a * m_stray)

    # --- 横髪（もみあげ）: 眼鏡の下と、前髪の束の下を描き足す ---
    for k in "LR":
        m = m_side[k]
        rgb_k, a_k = (rgb_b, a_b) if k == "R" else (rgb, a)
        hull = ni.binary_closing(m, iterations=14) & P(SIDE[k])
        under_gl = hull & ~m & ni.binary_dilation(gl > 0.05, iterations=3) & (k == "R")   # 眼鏡が髪より手前なのは画面右だけ
        srgb = extend(rgb_k, m, under_gl, 60)[0]                   # 眼鏡の下は実画素が無いので、まわりの髪の色をならしたもの
        fa = extend(rgb, m, all_front & ~under_gl, UNDER, real=True)[1] > 0   # 前髪の束の下は、束の実画素を 25px
        srgb = np.where(fa[..., None], rgb, srgb)
        parts[f"side hair_{k}"] = (srgb, np.where(under_gl & ~m, 1, np.where(m, a_k, a * fa)))

    # --- えり足: 根元を顔・耳の裏へ 30px 描き足す ---
    behind = ni.binary_erosion(cov > 0.99, iterations=3)
    for k, side in (("L", xx < 1100), ("R", xx >= 1100)):
        m = m_nape & side
        nrgb, na = extend(rgb, m, behind, UNDER)
        if k == "R":                                              # 薄茶の束を左へ広げて、首の線の下まで届かせる（すき間から背景が見えないように）
            lock = m & ni.binary_dilation(P(V.NAPE_LOCK_R), iterations=3)   # 3x_10 で切り出した束の範囲（となりの束は広げない）
            left = np.logical_or.reduce([np.roll(lock, -s, axis=1) for s in range(1, LOCK_R_WIDEN + 3)]) & ~m & (yy >= LOCK_R_TOP)
            wrgb, wa = extend(rgb, lock, left, LOCK_R_WIDEN + 2, soft=2)
            nrgb = np.where(((wa > 0) & ~m)[..., None], wrgb, nrgb)
            na = np.maximum(na, wa)
        parts[f"back hair_nape_{k}"] = (nrgb, a * m + na)

    # --- 眼鏡の上掛け（Glasses/Over）: 前髪ごしに薄く見えるフレーム。眼鏡と一緒に動き、前髪より手前に描く ---
    # 中身は眼鏡パーツ（フレーム・丁番・ブリッジ・鼻あて。レンズは入れない）の画素そのまま。
    # 置くのは、止まっている時に眼鏡より手前の髪（前髪の束と画面左のもみあげ）が眼鏡を隠している所だけ（髪の縁は1pxぼかす）。
    # 濃さ k は、「ふつうの髪＋上掛け」が第3ラウンドの静止の合成（_work/round3_rest.png）にいちばん近くなる値（最小二乗）。
    g_acc, g_a = np.zeros_like(rgb), np.zeros_like(a)
    for L in K.face_layers():
        if L["group"] == "Glasses" and "lens" not in L["name"] and not L["hidden"]:
            lr, la = (v[BOX] for v in K.face_load(L["name"]))
            g_acc = g_acc * (1 - la[..., None]) + lr * la[..., None]
            g_a = g_a + la * (1 - g_a)
    g_rgb = g_acc / np.maximum(g_a, 1e-6)[..., None]
    covered = np.maximum.reduce([pa for n, (_, pa) in parts.items() if n.startswith("front hair") or n == "side hair_L"])
    cov = np.minimum(covered, ni.gaussian_filter(ni.binary_erosion(covered > 0.5).astype(np.float32), 0.7))
    w_over = g_a * cov
    k_over = OVER_K_DEFAULT
    if os.path.exists(K.WORK + "round3_rest.png"):
        target = np.asarray(Image.open(K.WORK + "round3_rest.png").convert("RGB")).astype(np.float32)[BOX]
        dvec = (g_rgb - rgb) * w_over[..., None]                  # 上掛けを濃さ1で置いたときの色の変化
        sel = w_over > 0.05
        k_fit = float(((target - rgb) * dvec)[sel].sum() / max((dvec * dvec)[sel].sum(), 1e-3))
        k_over = float(np.clip(k_fit, 0.1, 1.0))
        print(f"overlay opacity k: fitted {k_fit:.3f} -> used {k_over:.3f}  ({int(sel.sum())} px)")
    bl = next(l for l in K.face_layers() if l["name"] == "glasses_bridge")
    ba = K.face_load("glasses_bridge")[1]
    bxs = np.nonzero((ba > 0.5).any(0))[0]
    split_x = (bxs.min() + bxs.max() + 1) // 2                    # ブリッジの不透明な範囲のまん中の列
    print("overlay split column x =", int(split_x))
    parts["glasses_frame_over_L"] = (g_rgb, k_over * w_over * (xx < split_x))
    parts["glasses_frame_over_R"] = (g_rgb, k_over * w_over * (xx >= split_x))

    # S2: repair after fitting the overlay; Glasses/Over and all seam decisions remain unchanged.
    parts = R.repair_parts(parts, rgb, a, K.load_full(K.WORK + "rim_mask.png")[1][BOX])

    for name, (prgb, pa) in parts.items():
        K.save(name, full(prgb), full(pa))

    # 自己チェック: 見えている髪の画素は、どれか1つ以上のパーツに入っている
    owned = m_ahoge | m_stray | m_nape | m_side["L"] | m_side["R"] | m_base | all_front
    lost = vis & ~owned & ~region_r
    print("unassigned visible hair px:", int(lost.sum()))
    assert lost.sum() == 0
    np.save(K.WORK + "front_idx.npy", full(np.where(all_front, idx, 0).astype(np.uint8)))
    # Final local S2 r3 repairs run on the freshly saved, quantized materials.
    importlib.import_module("3x_26_s2r3_hair").main(apply=True, current=True)
