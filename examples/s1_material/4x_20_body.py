"""首・チョーカー・襟・シャツ・セーター・ヒヨコ・袖のパーツを作る。先に 4x_10_labels.py を実行しておく。
  uv run --quiet --no-project --python 3.11 --with pillow --with numpy --with scipy --with scikit-image python examples/s1_material/4x_20_body.py
考え方（奥から手前の順に作り、できた分を U に重ねていく）:
  - 見えている所（ラベルの内側）は base_2x の画素。
  - 手前のパーツとの境目から MARGIN px は base を使わず、内側の色をならして埋める（手前の線の半分が奥に残って二重線になるのを防ぐ）。
  - 手前のパーツの下（隠れ部分）は、指定の素材（See-through / nochick）か、内側の色のならしで埋める。
  - 奥のパーツとの境目は、線をこのパーツが持つ。外へ BAND px の帯の透明度は「B = a*線 + (1-a)*U」で出す（C.unmix）。
確認: 全部重ねた U と base_2x の差を _dbg/body_diff.png に出す。"""
import importlib, sys, os
import numpy as np
from scipy import ndimage as ni
sys.path.insert(0, os.path.dirname(__file__))
K = importlib.import_module("4x_00_common"); C = K.C
LB = importlib.import_module("4x_10_labels"); ID = LB.ID
W, H, XX, YY = K.W, K.H, C.XX, C.YY
MARGIN, BAND = 6, 7
ORDER = ["collar_back", "neck", "choker", "shirt_front", "sweater", "sleeve_R", "chick", "sleeve_L", "collar_L", "collar_R", "head"]   # 奥 → 手前
RANK = {n: i for i, n in enumerate(ORDER)}

B = C.base()
lab = np.load(K.WORK + "labels.npy")
dil = K.dil
is_ = lambda *names: np.isin(lab, [ID[n] for n in names])
# ヒヨコの輪郭線は太く、watershed の境目が線の内側に落ちた所は線がセーター側に残る。まわりのセーターの色（ヒヨコの外14pxより外からの埋め）と違う画素をヒヨコに入れる
_near = dil(is_("chick"), 14)
lab[_near & is_("sweater") & (np.abs(B - K.fill(B, ~_near, 6)).sum(-1) > 45)] = ID["chick"]
# 判定 M1: 襟の葉（collar_L / collar_R）のラベルに、チョーカーの黒（無彩色の暗い画素）が数px入り込んでいた。チョーカーから8px以内の分はチョーカーに戻す
_blk = (C.luma(B) < 70) & ((B.max(-1) - B.min(-1)) < 28)
lab[_blk & is_("collar_L", "collar_R") & dil(is_("choker"), 8)] = ID["choker"]
# 襟の葉の内側の折り線（collar_back 側のラベルに入っていた細い暗い線）は、葉のラベルに入れる。葉から10px以内で、まわりより20以上暗い画素
_L = C.luma(B)
_line = (ni.grey_closing(_L, 9) - _L) > 20
for _leaf in ("collar_L", "collar_R"):
    lab[_line & is_("collar_back") & dil(is_(_leaf), 10)] = ID[_leaf]
# 襟の葉のラベルに入り込んだ首の肌（チョーカーの下端の横の小さな三角）は、首に戻す
_skin = ((B.max(-1) - B.min(-1)) > 22) & (_L > 150) & (B[..., 0] > B[..., 2] + 15)
lab[_skin & is_("collar_L") & dil(is_("neck"), 10) & (XX > 900) & (XX < 1000) & (YY > 1340) & (YY < 1400)] = ID["neck"]
# collar_L's thin highlight strip next to the choker's left end was labelled collar_back; give it to collar_L so the choker can continue under it (verdict M1)
_strip = is_("collar_back") & (XX >= 886) & (XX <= 912) & (YY >= 1286) & (YY <= 1332) & (C.luma(B) > 183)      # only the light strip, not the grey inner collar
_cl, _ = ni.label(_strip | is_("collar_L"))
lab[_strip & (_cl == _cl[1400, 850])] = ID["collar_L"]                    # (850,1400) is inside collar_L: keep only the part connected to the leaf
SOFT_Y = 2250   # 画面左の腕: これより上は、腕の縁の近く(25px以内)に線が無いので、ぼかしてつなぐ。下は硬く切る（判定 m8: 胴に腕の線を残さない）
# 腕の縁から10pxは胴も base の画素を持ち、腕の透明度をその中でなだらかに落とす（静止状態で base と一致し、動かしたときに段差が出にくい）
d_sw = ni.distance_transform_edt(~is_("sweater"))
softzone = is_("sleeve_L") & (d_sw <= 10) & (YY < SOFT_Y)


def front_of(p):
    f = is_(*[n for n in ORDER if RANK[n] > RANK[p]])
    return f & ~softzone if p == "sweater" else f


def edge(U):
    """奥のパーツ（U）の上に乗る線の帯の、色と透明度。まず C.unmix（線の色 + 透明度）。それで base に戻らない画素（線の芯が近くに無い薄い線など）は、
    base の色そのまま + 「U との差」に比例した透明度にする（差が24以上で不透明。重ねた結果は base から最大6しかずれない）。"""
    lr, la = C.unmix(B, U)
    bad = np.abs(C.over(U, lr, la) - B).sum(-1) > 12
    a2 = np.clip(np.abs(B - U).sum(-1) / 24, 0, 1)
    return np.where(bad[..., None], B, lr), np.where(bad, a2, la)


def keep_of(p):
    """base の画素をそのまま使う範囲。手前のパーツの境目から MARGIN px（頭は不透明度0.5で切ってあるので3px）は外す。"""
    f = front_of(p)
    return (is_(p) | (softzone if p == "sweater" else False)) & ~dil(f & ~is_("head"), MARGIN) & ~dil(is_("head"), 3)


def drop_floating(alpha, body):
    """本体（body）につながっていない不透明の欠片を消す（判定 M1: 本体の外に浮いた線）。"""
    cl, n = ni.label(alpha > 0.02)
    ok = np.zeros(n + 1, bool); ok[np.unique(cl[body])] = True; ok[0] = False
    return alpha * ok[cl]


def defringe(rgb, alpha, body):
    """判定 M5: 外周1pxのうち、白っぽく(min(RGB)>225)、3px内側より30以上明るい画素を直す。
    本体の外の帯にある画素は透明にして剥がす（3回まで。色だけ替えると、不透明な白い画素が線の色の点になって並ぶため）。
    本体の縁に残った分は、判定の指示どおり 3px 内側の色に替える（透明度はそのまま）。
    返り値: rgb, alpha, 直す前の白フチの割合, 直した後の割合（外周1pxの画素数に対して）"""
    def white(rgb, alpha):
        op = alpha > 0
        depth = ni.distance_transform_edt(op)
        outer = op & (depth <= 1)
        idx = ni.distance_transform_edt(depth < 3, return_distances=False, return_indices=True)
        inner = rgb[idx[0], idx[1]]
        return outer & (rgb.min(-1) > 225) & (C.luma(rgb) - C.luma(inner) >= 30), inner, outer
    w0, _, o0 = white(rgb, alpha)
    for _ in range(3):
        w, _, _ = white(rgb, alpha)
        alpha = np.where(w & ~body, 0, alpha)
    w, inner, _ = white(rgb, alpha)
    rgb = np.where(w[..., None], inner, rgb)
    w1, _, o1 = white(rgb, alpha)
    return rgb, alpha, w0.sum() / max(o0.sum(), 1), w1.sum() / max(o1.sum(), 1)


def build(p, U, ext=None, fills=(), src=None, grow=40, kill=None, deep_only=False, band_fg=None, band_ok=None, fill_ok=None):
    """パーツ p を作る。ext: 隠れ部分として足す範囲（手前のパーツの下だけ有効）。fills: [(範囲, 画素)] 隠れ部分に使う素材。
    grow: 手前のパーツの下へ延ばす幅(px。範囲のマスクでも可)。kill: base の画素を使わない範囲。deep_only: 隠れ部分を「線から離れた画素」だけで埋める。
    band_fg: 外側の線の帯の色を固定する。band_ok: 帯に入れてよい画素。
    返り値: rgb, alpha, keep（base の画素をそのまま使った範囲）"""
    src = B if src is None else src
    R = is_(p) | (softzone if p == "sweater" else False)
    front = front_of(p)
    keep = keep_of(p)
    if kill is not None:
        keep &= ~kill
    E = (grow if isinstance(grow, np.ndarray) else dil(R, grow)) & front
    if ext is not None:
        E |= ext & front
    E &= ni.binary_opening(E | R, iterations=3)                          # 細い糸のような隠れ部分は作らない（判定 M1: 本体の外に浮いた線）
    # 埋め: 境目から数pxは近くの画素（境目にかかる線が途切れない）。その奥は、手前のパーツの線から十分離れた画素だけから埋める（線の色が帯になって伸びない）
    deep = keep & ~dil(front, MARGIN + 6)
    near = keep
    if fill_ok is not None:                                              # fill_ok: pixels allowed as the source of the hidden fill
        deep, near = deep & fill_ok, keep & fill_ok
    w = np.clip((ni.distance_transform_edt(~keep) - 4) / 6, 0, 1)[..., None]
    if deep_only:
        w = np.ones_like(w)
    if kill is not None:
        w = np.maximum(w, kill[..., None])
    rgb = np.where(keep[..., None], src, K.fill(src, near, 4) * (1 - w) + K.fill(src, deep, 6) * w)
    for m, px in fills:
        m = m & E & ~keep
        rgb[m] = px[m]
    body = R | E
    lr, la = edge(U) if band_fg is None else C.unmix(B, U, fg=band_fg)
    band = dil(R, BAND) & ~R & ~front & ~is_("hairback")
    if band_ok is not None:
        band &= band_ok
    alpha = drop_floating(np.where(body, 1, la * band), body)
    rgb = np.where(body[..., None], rgb, lr)
    return rgb, alpha.astype(np.float32), body


def main():
    U = np.full_like(B, 255.0)
    out = {}

    # ---- 襟の後ろ側（首の後ろの帯）: 見えている両端は base、首の裏は seed42 topwear ----
    t42, a42 = C.st("seed42_topwear")
    inner = K.box((a42 > 0.5).astype(np.float32), 880, 1200, 1300, 1450) > 0
    R = is_("collar_back")
    ext = inner & is_("neck", "choker", "head")
    t42m = K.match(t42, B, keep_of("collar_back") & (a42 > 0.9), 40)
    # 判定 M1: チョーカーの左端の色が残らないよう、チョーカーから14pxは base を使わない。seed42 は襟の葉から10px以上離れた所だけ（葉の縁の黒い線が入っていた）
    use42 = (a42 > 0.5) & ext & ~dil(is_("collar_L", "collar_R"), 10)
    out["collar_back"] = build("collar_back", U, ext, [(use42, t42m)], kill=dil(is_("choker"), 14), deep_only=True)
    U = C.over(U, *out["collar_back"][:2])

    # ---- 首 + アゴの影 ----
    U, out["neck"], out["chin_shadow"] = neck(U)

    # ---- チョーカー: 見えている所は base。襟の葉の下は、見えている帯の色（線から離れた画素）をそのまま延ばす。左端は25px、ほかは12px（判定 M1）。
    # seed1234 neckwear は使わない（白い筋と離れた塊の原因だった）。外側の線の帯は黒に固定（肌色まじりの白フチを出さない）
    R = is_("choker")
    # 襟の葉の下へは14px。左では、帯の下の縁の延長線より下には延ばさない（葉が動いたとき、帯の下に黒い欠片が出ないように）
    grow = dil(R, 14) & ((XX >= 1000) | (YY < 1375 + (XX - 945) * 0.49))
    out["choker"] = build("choker", U, grow=grow, band_fg=(22, 20, 20), fill_ok=C.luma(B) < 60)   # hidden part: black only (no grey gloss blotches)
    U = C.over(U, *out["choker"][:2])

    out["shirt_front"] = build("shirt_front", U)
    U = C.over(U, *out["shirt_front"][:2])

    # ---- セーター: ヒヨコの下は nochick_02、画面左の腕の裏は seed1234 topwear ----
    N = K.pixai("pixai_nochick_02")
    nc_ok = (XX >= 744) & (XX <= 1384) & (YY >= 2016) & (YY <= 2596)      # 描き直しマスク(2x: x720-1408, y1992-2620)の縁から24px(元の絵で12px)は使わない
    chick_d = dil(is_("chick"), MARGIN + 2)
    src = np.where((chick_d & nc_ok)[..., None], N, B)                      # ヒヨコの下に nochick を入れた絵
    keep_s = (is_("sweater") | softzone) & ~dil(front_of("sweater"), MARGIN) & ~chick_d
    src = np.where((chick_d & ~nc_ok)[..., None], K.fill(src, keep_s | (chick_d & nc_ok), 4), src)   # マスクの縁の帯は、まわりからならして埋める
    t12, a12 = C.st("seed1234_topwear")
    t12m = K.match(t12, B, keep_s & (XX < 900) & (a12 > 0.9), 40)
    arm = is_("sleeve_L") & ~softzone & (a12 > 0.5)
    # 判定 m8: 腕の線が胴に残っていた帯と、右下の黒い点は、まわりの色でならす（どちらも袖の下）
    m8 = (((XX >= 578) & (XX <= 608) & (YY >= 2240) & (YY <= 2620)) | ((XX >= 1640) & (XX <= 1710) & (YY >= 2940) & (YY <= 3000))) & is_("sleeve_L", "sleeve_R")
    rgb, alpha, keep = build("sweater", U, is_("chick") | arm, [(arm & ~dil(m8, 6), t12m), (chick_d, src)], kill=dil(m8, 6) & is_("sleeve_L", "sleeve_R"))
    U = C.over(U, rgb, alpha)
    # 首リブ: 胴との境目に線が無いので、境目から10pxでなだらかに切る。胴はリブの下12pxまで base、その奥はぼかして埋める（リブの線が胴に残らないように）
    P = C.poly([(560, 1300), (600, 1410), (640, 1480), (700, 1560), (770, 1640), (850, 1700), (950, 1750), (1050, 1785), (1150, 1795), (1250, 1775),
                (1330, 1740), (1400, 1690), (1460, 1600), (1520, 1500), (1560, 1380), (1300, 1150), (900, 1150)]) > 0.5
    dP = ni.distance_transform_edt(P)
    out["sweater_rib"] = (rgb, alpha * np.clip(dP / 10, 0, 1), keep)
    deep = dP > 12
    out["sweater_body"] = (np.where(deep[..., None], K.fill(rgb, (alpha > 0.99) & ~deep, 8), rgb), alpha, keep)

    for p in ["sleeve_R", "chick", "sleeve_L", "collar_L", "collar_R"]:
        # 判定 M1: 襟の葉の内側の縁に、チョーカーの黒が三角に付いていた。帯には赤茶の線だけ入れ、無彩色の黒は入れない
        black = (C.luma(B) < 70) & ((B.max(-1) - B.min(-1)) < 28)
        rgb, alpha, keep = build(p, U, band_ok=~(black & is_("choker")) if p == "collar_L" else None)
        if p == "sleeve_L":
            alpha = np.where(YY < SOFT_Y, alpha * np.clip((d_sw - 1) / 8, 0, 1), alpha)
        out[p] = (rgb, alpha, keep)
        U = C.over(U, rgb, alpha)

    for n, (rgb, alpha, _) in out.items():                                 # 3つ目は本体（ラベルの内側 + 隠れ部分）の範囲
        if n != "chin_shadow":
            rgb, alpha, f0, f1 = defringe(rgb, alpha, _)
            print("white fringe %-13s %.1f%% -> %.1f%%" % (n, f0 * 100, f1 * 100))
        K.save(n, rgb, alpha)
    # 確認: 体のパーツを全部重ねたものと base の差（頭の範囲は除く）
    body = ~is_("head", "bg", "hairback") | (dil(~is_("head", "bg", "hairback"), 8) & is_("bg"))
    diff = np.abs(U - B).sum(-1) * body
    print("base との差: 平均 %.2f / 最大 %d / 差が30を超える画素 %d" % (diff[body].mean(), diff.max(), (diff > 30).sum()))
    K.view(K.DBG + "body_diff.png", np.clip(diff[..., None] * 6, 0, 255).repeat(3, -1), (0, 1000, W, H), 0.5, step=100)
    K.save_full(K.WORK + "body_only.png", U, np.ones((H, W), np.float32))
    importlib.import_module("4x_40_corner").main()                         # verdict 2026-11-16: rebuild the choker-left corner from polyline E, rim cleanup, neck minors


def neck(U):
    """首（アゴの裏・チョーカーの下・襟の中まで）と、アゴの影。
    アゴの影は base の首に描かれている影を「色 S の半透明」として抜き出したもの。首 = (base - a*S)/(1-a) なので、重ねると base に戻る。"""
    R, front = is_("neck"), front_of("neck")
    keep = keep_of("neck")
    cl, _ = ni.label(R)
    upper = cl == cl[1290, 1000]                                           # アゴとチョーカーの間
    L0, S = np.array([236, 213, 203], np.float32), np.array([180, 130, 112], np.float32)   # 明るい肌 / 影の色（base の影 (208,170,155) より濃くして、透明度を0.5前後にする）
    raw = ((L0 - B) * (L0 - S)).sum(-1) / ((L0 - S) ** 2).sum()
    a = np.clip(raw, 0, 0.7)
    a = np.minimum(a, np.minimum(((255 - B) / (255 - S)).min(-1), (B / S).min(-1)) * 0.98)   # 首の色が 0〜255 に収まる範囲に抑える
    a = np.where(a < 0.08, 0, a)
    # 判定 M3: 影は輪郭線の上でも途切れさせない。線から離れた内側（interior）の値を、線の上・首の外へそのまま延ばす。
    # 線の画素では 首 = (base - a*S)/(1-a) が 0 を下回ることがあり、そこは 0 で止める（静止状態で線の色がわずかに変わる）
    interior = ni.binary_erosion(upper & keep, iterations=8) & (raw < 0.85)
    a_s = C.fill_nearest(a[..., None], interior)[..., 0]
    a_s = np.where(interior, a_s, ni.gaussian_filter(a_s, 1.5))
    a_in = np.where(upper & keep, a_s, 0)
    ns = np.clip((B - a_in[..., None] * S) / (1 - a_in[..., None]), 0, 255)
    # 隠れ部分: アゴの裏（左右の輪郭を上へ延ばした形）と、seed2026 neck の形（チョーカーより下）
    sil = C.poly_aa(LB.NECK_SIL)
    top = (YY < 1150) & ~R & ~is_("hairback") & (sil > 0)                  # アゴの裏。縁は sil でなめらかにする（判定 M2: 階段状の縁）
    a26 = (C.st("seed2026_neck")[1] > 0.5) & (YY > 1290)
    E = ((((sil > 0.5) & (YY < 1262)) | a26 | (dil(R, 40) & ((YY >= 1262) | (sil > 0.5)))) & front) | top
    body = R | E
    # 埋め: 境目から2pxまでは近くの画素、その奥は「線でない肌」だけから埋める（判定 M2: 輪郭線の赤茶が塊になって残っていた）
    skin = keep & (C.luma(ns) > 185) & ((ns.max(-1) - ns.min(-1)) < 70)
    skin = ni.binary_erosion(skin, iterations=2)
    d = ni.distance_transform_edt(~keep)
    w = np.where(top, np.clip((d - 1) / 3, 0, 1), np.clip((d - 4) / 6, 0, 1))[..., None]      # top (chin underside): switch to skin-only fill quickly; elsewhere keep nearby pixels for 4px
    # skin for the hidden fill is taken from the same side of the choker (above: shadow-free skin, below: the skin as drawn), so a moved choker/collar never reveals the other side's colour
    lo = ni.distance_transform_edt(~(keep & ~upper)) < ni.distance_transform_edt(~(keep & upper))
    deepfill = np.where(lo[..., None], K.fill(ns, skin & ~upper, 6), K.fill(ns, skin & upper, 6))
    rgb = np.where(keep[..., None], ns, K.fill(ns, keep, 5) * (1 - w) + deepfill * w)
    # アゴの裏は、境目から12〜40pxかけて「x1200〜1240 の肌の色」に寄せる（判定 M2: 右上が黄色っぽく外れていた）
    c0 = np.median(ns[1150:1250, 1200:1240][skin[1150:1250, 1200:1240]], 0)
    wt = (np.clip((ni.distance_transform_edt(~keep) - 12) / 28, 0, 1) * top)[..., None]
    rgb = rgb * (1 - wt) + c0 * wt
    # アゴの裏の左右の輪郭線は、見えている輪郭線の色・太さ6pxで上端まで引き直す
    from PIL import Image, ImageDraw
    for pts, (cx, cy) in ((LB.NECK_SIL[1:3], (919, 1180)), (LB.NECK_SIL[3:7], (1262, 1180))):
        col = B[cy - 15:cy + 15, cx - 3:cx + 4].reshape(-1, 3)
        col = col[np.argsort(C.luma(col))[:30]].mean(0)                    # 線の芯の色
        im = Image.new("L", (W, H), 0)
        ImageDraw.Draw(im).line([(x + (3 if x < 1000 else -3), y) for x, y in pts], fill=255, width=6, joint="curve")
        ln = ni.gaussian_filter(np.asarray(im).astype(np.float32) / 255, 0.7) * (E & ~R)
        rgb = C.over(rgb, np.broadcast_to(col, rgb.shape), ln)
    # 外側の線の帯は首の線の色（オレンジ〜赤茶）だけ。暗い無彩色（後ろ髪やチョーカーの黒）は入れない（判定 M2: 輪郭の外の細い黒線）
    lr, la = edge(U)
    dark = (C.luma(lr) < 80) & ((lr.max(-1) - lr.min(-1)) < 40)
    band = dil(R, BAND) & ~R & ~front & ~is_("hairback") & ~dark
    alpha = np.where(body, 1, la * band)
    alpha = np.where(top, sil, alpha)
    alpha = drop_floating(alpha, body).astype(np.float32)
    rgb = np.where(body[..., None], rgb, lr)
    U = C.over(U, rgb, alpha)
    # 影の範囲: x865〜1345、上は y990、下は「見えている首の上半分 + チョーカーの下30px」の下端（列ごと。首の外の列は近い列の値）。S2 では neck でクリッピングする
    base_reg = upper | (dil(upper, 30) & is_("choker"))
    cols = np.nonzero(base_reg.any(0))[0]
    bottom = np.interp(np.arange(W), cols, (H - 1 - base_reg[::-1].argmax(0))[cols])
    reg = (XX >= 865) & (XX <= 1345) & (YY >= 950) & (YY <= bottom[None, :])
    a_ext = a_s * reg
    sh = np.broadcast_to(S, B.shape)
    U = C.over(U, sh, a_ext * alpha)                                       # 確認用の合成では neck の不透明な所で切る
    return U, (rgb, alpha, body), (sh, a_ext.astype(np.float32), body)


if __name__ == "__main__":
    main()
