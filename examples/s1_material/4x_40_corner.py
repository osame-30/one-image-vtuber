"""判定 2026-11-16 の直し。4x_20 の最後に呼ばれる（単独でも実行できるが、その前に 4x_20 を実行してパーツを作り直すこと。2回続けてかけない）。
  M1: チョーカー左端の一角（x850-990, y1215-1400）の4レイヤーを、ラベルではなく折れ線 E から作り直す
  m1: 服の外周の、内側より明るい1pxを透明にする（2回）
  m2: 首の右の輪郭線の外に残った細い線を消す（x1268-1290, y1105-1155）
  m4: 首の左の輪郭線の欠け（y1135 付近）を線で埋める
確認用: _dbg/corner_lines.png（base_2x に E・チョーカーの左端・帯の下の線を重ねた絵）
S2 r3既存素材への局所適用: 指定Python -B このファイル --s2r3
この経路は保存済みS2 r3基準からm-1/m-5だけ再現し、旧処理と影の再生成を行わない。"""
import importlib, sys, os
import numpy as np
from scipy import ndimage as ni
sys.path.insert(0, os.path.dirname(__file__))
K = importlib.import_module("4x_00_common"); C = K.C
LB = importlib.import_module("4x_10_labels")
W, H, XX, YY = K.W, K.H, C.XX, C.YY
BX = (850, 1215, 990, 1400)                                              # 作り直す一角
E0 = [(868, 1245), (880, 1280), (896, 1305), (905, 1320), (925, 1345), (940, 1365), (955, 1385), (968, 1405)]   # 判定役の P0-P7（±3px）
EDGE = [(920, 1242), (903, 1250), (900, 1262), (900, 1300)]             # チョーカーの帯の本物の左端（y1242-1305）。ここは延ばさない
LOW = ((950, 1377), 0.49)                                                # 帯の下の輪郭線をまっすぐ延ばした線: y = 1377 + (x-950)*0.49。延長部はこれより上だけ
BODY = ["collar_back", "neck", "choker", "shirt_front", "sweater_body", "chick", "sweater_rib", "sleeve_R", "sleeve_L", "collar_L", "collar_R"]


def snap(B):
    """E の各点を、base_2x の線の芯（左右±3pxでいちばん暗い所）に寄せる。"""
    L = ni.gaussian_filter(C.luma(B), 1.0)
    return [(x - 3 + int(np.argmin(L[y, x - 3:x + 4])), y) for x, y in E0]


def x_at(pts, y):
    """折れ線 pts の、行 y での x（範囲の外は端の線分をそのまま延ばす）。"""
    ys, xs = np.array([p[1] for p in pts], float), np.array([p[0] for p in pts], float)
    out = np.interp(y, ys, xs)
    out = np.where(y < ys[0], xs[0] + (y - ys[0]) * (xs[1] - xs[0]) / (ys[1] - ys[0]), out)
    return np.where(y > ys[-1], xs[-1] + (y - ys[-1]) * (xs[-1] - xs[-2]) / (ys[-1] - ys[-2]), out)


def corner(B, P):
    E = snap(B)
    box = (XX >= BX[0]) & (XX < BX[2]) & (YY >= BX[1]) & (YY < BX[3])
    UP = [(880, 1215), (876, 1222), (872, 1232)]                         # P0 より上: 葉の上の丸み（白い所）の右の縁。base_2x から読んだ
    d = XX - x_at(UP + E, YY)                                            # E の線の芯からの横の距離（右が正）
    rowsE = box & (YY >= E[0][1])
    seg = box & (YY >= E[2][1]) & (YY <= E[6][1])                       # P2-P6 の区間
    above_low = YY <= LOW[0][1] + (XX - LOW[0][0]) * LOW[1]
    K.grid(K.DBG + "corner_lines.png", B, (840, 1205, 1000, 1410), 5, 10,
           polys=[E + [(x - 20, y) for x, y in E[6:1:-1]], EDGE + [E[2]], [(880, 1377 + (880 - 950) * 0.49), (1000, 1377 + 50 * 0.49)]])

    # ---- collar_L: E の線（芯から右へ3pxまで）を含め、その右は透明。線とその左8pxは base_2x の画素 ----
    rgb, a = P["collar_L"]
    ramp = np.clip(2.5 - d, 0, 1)                                        # 線の右端: d=1.5 まで不透明、2.5 で透明（線の幅は芯から左右2px）
    put = rowsE & (d >= -8) & (d <= 2.5)
    rgb = np.where(put[..., None], B, rgb)
    a = np.where(put, ramp, a)
    a = np.where(rowsE & (d > 2.5), 0, a)
    # P0 より上（y1215-1245）は UP の線で切る: 左は葉（base の画素。襟の内側だった所も葉に入れる）、右は透明。ギザギザのラベル境界をなくす
    upper = box & (YY < E[0][1])
    inside = upper & (d <= 2.5) & ((a > 0) | (P["collar_back"][1] > 0.5))
    rgb = np.where(inside[..., None], B, rgb)
    a = np.where(inside, np.maximum(a, ramp * (P["collar_back"][1] > 0.5)), a)
    a = np.where(upper & (d > 2.5), 0, a)
    P["collar_L"] = (rgb, a)

    # ---- choker: 左上の端は base の帯の縁のまま。P2-P6 だけ、E から真左へ20px、帯の色1色で延ばす。ほかの塊は消す ----
    rgb, a = P["choker"]
    px = B[seg & (d >= 4) & (d <= 7)]                                    # E の3px内側の帯の画素
    c_ext = np.median(px[np.argsort(C.luma(px))[:max(len(px) // 4, 1)]], 0)   # verdict 11-16b m-2: median of the darkest quarter (the plain median was lighter than the band)
    left_edge = x_at(EDGE + [E[2]], YY)
    vis = box & np.where(YY < E[2][1], XX >= left_edge, d > 3)          # 見えている帯（E の線より右、または本物の左端より右）
    solid = ni.binary_fill_holes(ni.binary_closing(a > 0.5, iterations=2))
    a_new = np.where(vis, np.maximum(a, solid), 0)
    near = seg & (d > 3) & (d <= 10) & above_low                        # 線のすぐ右は必ず不透明（延長部とのつなぎ目に穴を作らない）
    a_new = np.where(near, 1, a_new)
    isband = C.luma(B) < 140
    rgb_new = np.where((vis & isband)[..., None], B, np.where((vis & (a_new > 0))[..., None], c_ext, rgb))
    ext = seg & (d >= -20) & (d <= 3) & above_low
    a_new = np.where(ext, 1, a_new)
    rgb_new = np.where(ext[..., None], c_ext, rgb_new)
    a_new = np.where(box & (d < 14) & (YY >= E[2][1]) & ~above_low, 0, a_new)   # E のそばで、帯の下の線より下に残った切れ端は消す
    a = np.where(box, a_new, a); rgb = np.where(box[..., None], rgb_new, rgb)
    soft = np.clip(ni.gaussian_filter(a, 0.7) * 1.6 - 0.3, 0, 1)         # 作り直した縁の階段をなめらかにする
    a = np.where(box & (XX < BX[2] - 4) & (YY < BX[3] - 4) & (YY > BX[1] + 4), soft, a)
    cl, n = ni.label(a > 0.5)
    if n > 1:                                                            # 不透明部分は1つの塊にする
        big = 1 + np.argmax(ni.sum(a > 0.5, cl, range(1, n + 1)))
        a = np.where((cl == big) | ((a <= 0.5) & ni.binary_dilation(cl == big, iterations=2)), a, 0)
    assert ni.label(a > 0.5)[1] == 1
    P["choker"] = (rgb, a)

    # ---- neck: y1240-1400 は x<917 を透明に、x>=917 は穴を肌色で埋めてベタにする ----
    rgb, a = P["neck"]
    rows = (YY >= 1240) & (YY < 1400)
    filled = ni.binary_fill_holes(ni.binary_closing(a > 0.5, iterations=3)) & rows & (XX >= 917) & (XX < BX[2])
    hole = filled & (a < 0.999)
    rgb = np.where(hole[..., None], K.fill(rgb, (a > 0.999) & (C.luma(rgb) > 150), 4), rgb)
    a = np.where(filled, 1, a)
    a = np.where(rows & (XX < 917), 0, a)
    P["neck"] = (rgb, a)

    # ---- collar_back: 一角を穴なしで埋める（下は y1400 まで）。見えていて base と同じ画素以外は、くさび部分の色1色 ----
    rgb, a = P["collar_back"]
    c_cb = np.median(B[1262:1278, 884:896].reshape(-1, 3), 0)
    lab = np.load(K.WORK + "labels.npy")
    region = box & ((YY >= 1245) | ni.binary_fill_holes(ni.binary_closing(a > 0.5, iterations=3)))
    keepb = (lab == LB.ID["collar_back"]) & (a > 0.999) & (np.abs(rgb - B).sum(-1) < 12) & (d > 2.5)      # E より右の、見えている所だけ base のまま
    rgb = np.where((region & ~keepb)[..., None], c_cb, rgb)
    a = np.where(region, 1, a)
    P["collar_back"] = (rgb, a)


def neck_minor(B, P):
    rgb, a = P["neck"]
    # m2: 右の輪郭線（NECK_SIL の右の辺）より4px以上外は透明
    edge = x_at(sorted(LB.NECK_SIL[3:], key=lambda p: p[1]), YY)
    m2 = (XX >= 1268) & (XX <= 1290) & (YY >= 1105) & (YY <= 1155) & (XX > edge + 4)
    a = np.where(m2, 0, a)
    # m4: 左の輪郭線の欠け（x913-923, y1127-1143）を、すぐ下の行（y1146）の線の断面で埋める
    for y in range(1127, 1144):
        rgb[y, 913:923] = rgb[1146, 913:923]; a[y, 913:923] = np.maximum(a[y, 913:923], a[1146, 913:923])   # line columns only (a wider paste left a light rectangle on the skin)
    # verdict 11-16b m-1 (choker right end): cut the outline-less bulge of the neck and the red-brown clump of the choker, so moving the neck group shows no step
    a = np.where((YY >= 1260) & (YY < 1400) & (XX > 1257), 0, a)
    P["neck"] = (rgb, a)
    rgb, a = P["choker"]
    P["choker"] = (rgb, np.where((YY >= 1265) & (YY <= 1298) & (XX > 1262), 0, a))


def rim(P):
    """m1: 体全体の外周（どのレイヤーにも覆われていない側の縁）の1pxで、明るさが「3-6px内側の平均 + 25」を超える画素を透明にする。2回。"""
    for _ in range(4):                                                   # 判定の指示は2回。右袖（白い布）は2回では 7.8% 残ったので4回
        union = np.zeros((H, W), bool)
        for n in BODY:
            union |= P[n][1] > 0
        near_out = ni.binary_dilation(~union, iterations=2)
        near_out[[0, -1], :] = False; near_out[:, [0, -1]] = False       # キャンバスの端で切れている辺は外周ではない
        for n in BODY:
            rgb, a = P[n]
            op = a > 0
            depth = ni.distance_transform_edt(op)
            w = ni.gaussian_filter(op.astype(np.float32), 1.5)
            Lb = ni.gaussian_filter(C.luma(rgb) * op, 1.5) / np.maximum(w, 1e-6)   # 不透明な所だけの平均の明るさ
            ref = np.full((H, W), 1e9, np.float32)                       # 3px・4.5px・6px 内側のうち、いちばん暗い所と比べる（輪郭線の外に明るい画素が2-3px残っている所も拾う）
            for dd in (3, 4.5, 6):
                idx = ni.distance_transform_edt(depth < dd, return_distances=False, return_indices=True)
                ref = np.minimum(ref, Lb[idx[0], idx[1]])
            bright = op & (depth <= 1) & near_out & (C.luma(rgb) > ref + 25) & ((C.luma(rgb) >= 120) | (n != "neck"))   # line pixels (brightness < 120) are skipped on neck only (S2 verdict 11-16b: on the clothes this rule brought the grey rim back)
            P[n] = (rgb, np.where(bright, 0, a))


def rim_count(P, bg=(40, 40, 60)):
    """判定役の数え方（こちらの解釈）: 体だけを暗い背景に重ね、y1500-2999 の各行で、左端（右端）の不透明画素の明るさが
    3-6px内側の平均より25以上明るい行を数える。"""
    comp = np.broadcast_to(np.array(bg, np.float32), (H, W, 3)).copy(); union = np.zeros((H, W), bool)
    for n in BODY:
        rgb, a = P[n]
        comp = C.over(comp, rgb, a); union |= a > 0.5
    L, out = C.luma(comp), []
    for sgn in (1, -1):
        cnt = 0
        for y in range(1500, 3000):
            xs = np.nonzero(union[y])[0]
            if len(xs) < 20:
                continue
            x0 = xs[0] if sgn == 1 else xs[-1]
            if x0 in (0, W - 1):
                continue
            inner = L[y, [x0 + sgn * k for k in (3, 4, 5, 6)]].mean()
            cnt += L[y, x0] >= inner + 25
        out.append(int(cnt))
    return out


def main():
    B = C.base()
    P = {n: K.load(n) for n in BODY}
    print("rim rows brighter than inside (left, right) / 1500 before:", rim_count(P))
    corner(B, P)
    neck_minor(B, P)
    pre = P["neck"][0].copy(), P["neck"][1].copy()
    rim(P)
    # verdict 11-16b m-3: the rim pass thinned the neck's left outline (x914-924, y1135-1245). Put that strip back as it was before the rim pass (base_2x pixels)
    rgb, a = P["neck"]
    rgb[1135:1246, 914:925] = pre[0][1135:1246, 914:925]; a[1135:1246, 914:925] = pre[1][1135:1246, 914:925]
    P["neck"] = (rgb, a)
    print("rim rows brighter than inside (left, right) / 1500 after: ", rim_count(P))
    P["chin_shadow"] = K.load("chin_shadow")
    importlib.import_module("4x_45_rigfix").main(P)                      # S2 round-2 verdict: collar_back clump, chin_shadow redraw, neck streak, neck_line, m-6
    importlib.import_module("4x_46_s2r3_body").repair(P)                  # S2 r3, after the neck/line separation
    for n in BODY + ["chin_shadow", "neck_line"]:
        K.save(n, *P[n])


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--s2r3', action='store_true', help='only m-1/m-5 from the saved S2 r3 baseline')
    if parser.parse_args().s2r3:
        importlib.import_module("4x_46_s2r3_body").main(apply=True)
    else:
        main()
