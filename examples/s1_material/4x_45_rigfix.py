"""S2（リグ）第2回の判定（harness/review/model_p2l/qa/fable_s2_report_2026-11-16b.md）で素材に戻った分。4x_40 の main から呼ばれる（単独では実行しない）。
  B-1  collar_back の黒い塊（首の左、x905-945, y1158-1203）を襟の内側の色に塗り替え、上の縁に輪郭線を引く
  M-1  chin_shadow を描き直す: 単色 (180,130,112)、最大40%、内側は一様、下の縁は24pxでぼかす。静止の見た目が変わらないよう、差は neck 側に持たせる
  M-1(2) neck のアゴの線に沿った白っぽいV字の筋を、まわりの色でなだらかに埋め直す
  neck_line  首の輪郭線を neck から抜いて、新しいレイヤー neck_line にする（chin_shadow の上に置く。影で線が薄くならない）
  m-6  首の右の輪郭線を、襟（collar_R）の下へ約25px延ばす"""
import importlib, sys, os
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ni
sys.path.insert(0, os.path.dirname(__file__))
K = importlib.import_module("4x_00_common"); C = K.C
LB = importlib.import_module("4x_10_labels")
W, H, XX, YY = K.W, K.H, C.XX, C.YY
S = np.array([180, 130, 112], np.float32)                               # 影の色（前と同じ）
A_MAX, FADE = 0.40, 24                                                   # 影の最大の不透明度、下の縁のぼかし幅(px)
X0, X1, Y0 = 757, 1422, 950                                              # 影の範囲: 首の両端 (917, 1262) から各160px外、上は y950


def collar_back(P):
    rgb, a = P["collar_back"]
    rgb = rgb.copy(); a = a.copy()
    fin = (YY >= 1150) & (YY < 1196) & (XX >= 895) & (XX <= 960)         # the tab of collar_back that sticks up above the collar's top outline, behind the neck
    a = np.where(fin & (XX < 917), 0, a)                                 # left of the neck's edge there is nothing in base_2x (background): make it transparent
    up = fin & (XX >= 917)
    low = (XX >= 918) & (XX <= 955) & (YY >= 1196) & (YY <= 1203)        # the old outline row, only where the neck hides it (x<917 is visible at rest and stays)
    inner = rgb[1204:1212, 915:926].reshape(-1, 3)
    c_in = np.median(inner[C.luma(inner) > 120], 0)                      # すぐ下の襟の内側の色
    top = rgb[1195:1205, 1000:1040].reshape(-1, 3)
    c_line = np.median(top[C.luma(top) < 80], 0)                         # 襟の上の輪郭線の色
    dark = (up | low) & (a > 0) & (C.luma(rgb) < 100)
    rgb = np.where(dark[..., None], c_in, rgb)
    # 塗り替えた所の外側の縁（上と左右）に、襟のほかの部分と同じ色・約4pxの輪郭線を引く
    op = a > 0.5
    edge = op & ~ni.binary_erosion(op, iterations=4) & up
    rgb = np.where(edge[..., None], c_line, rgb)
    # 真下の階段状の白い欠片（x925-940, y1195-1205）をならす
    sm = np.dstack([ni.gaussian_filter(rgb[..., c], 1.5) for c in range(3)])
    step = (XX >= 925) & (XX <= 943) & (YY >= 1193) & (YY <= 1207) & (a > 0)
    P["collar_back"] = (np.where(step[..., None], sm, rgb), a)


def neck_and_shadow(P):
    lab = np.load(K.WORK + "labels.npy")
    ha = np.load(K.WORK + "head_alpha.npy").astype(np.float32)          # 後ろ髪以外の頭のパーツの不透明度
    rgb, a = P["neck"]
    rgb = rgb.copy(); a = a.copy()
    a_old = P["chin_shadow"][1]
    rest = C.over(rgb, np.broadcast_to(S, rgb.shape), a_old * (a > 0))   # 今の静止の見た目（neck に影を重ねたもの）
    vis = ha < 0.5                                                       # 静止で顔に隠れていない所

    # ---- m-6: 右の輪郭線を y1285 まで延ばす（今ある線・塗りは変えず、足りない所だけ足す） ----
    right = [(1262, 1180), (1250, 1262), (1247, 1285)]
    cy, cx = 1180, 1262
    col = rgb[cy - 15:cy + 15, cx - 3:cx + 4].reshape(-1, 3)
    c_r = col[np.argsort(C.luma(col))[:30]].mean(0)                      # 右の線の芯の色
    im = Image.new("L", (W, H), 0)
    ImageDraw.Draw(im).line([(x - 3, y) for x, y in right[1:]] , fill=255, width=6)
    ln = ni.gaussian_filter(np.asarray(im).astype(np.float32) / 255, 0.7) * (YY >= 1240) * (YY <= 1288)
    xr = np.interp(YY, [1240, 1262, 1285], [1253, 1250, 1247])
    cover = (P["choker"][1] > 0.99) | (P["collar_R"][1] > 0.99)        # only where the choker or the collar hides it at rest (the resting look must not change)
    gap = (YY >= 1240) & (YY <= 1288) & (XX <= xr) & (XX >= xr - 40) & (a < 0.999) & cover
    rgb = np.where(gap[..., None], K.fill(rgb, (a > 0.999) & (C.luma(rgb) > 150), 3), rgb)
    a = np.where(gap, 1, a)
    add = ln * (C.luma(rgb) > 150) * cover                               # もう線がある所には足さない
    rgb = C.over(rgb, np.broadcast_to(c_r, rgb.shape), add)
    rest = np.where((gap | (add > 0))[..., None], rgb, rest)

    # ---- neck_line: 輪郭線（明るさ120未満、または右のオレンジの線）を別レイヤーへ。色は静止の見た目のまま ----
    d_in = ni.distance_transform_edt(a > 0.5)
    orange = (rgb[..., 0] - rgb[..., 2] > 110) & (C.luma(rgb) < 170)
    line = (a > 0.3) & ((C.luma(rgb) < 120) | orange) & (d_in <= 14)
    line = ni.binary_opening(line | ni.binary_dilation(line), iterations=1) & (a > 0.3)   # 縁のなめらかな画素を1px含める
    line_rgb = np.where(vis[..., None], rest, rgb)
    P["neck_line"] = (line_rgb, np.where(line, a, 0).astype(np.float32))
    under = ni.binary_dilation(line, iterations=2) & (a > 0)             # 線の下の首は、まわりの肌で埋める
    rgb = np.where(under[..., None], K.fill(rgb, (a > 0.999) & ~under, 2), rgb)
    rest = np.where(under[..., None], K.fill(rest, (a > 0.999) & ~under, 2), rest)

    # ---- chin_shadow: 範囲 = 「アゴの線より上（静止では顔の下）」と「今見えている影」。下・右の縁は内側へ24pxかけて消す ----
    cols = np.arange(W)
    face = (ha > 0.5) & (YY < 1262)
    low = np.where(face.any(0), H - 1 - face[::-1].argmax(0), 0).astype(np.float32)   # 列ごとの、頭のいちばん下
    ok = (cols >= 925) & (cols <= 1255) & (low > Y0)
    chin = np.interp(cols, cols[ok], ni.gaussian_filter1d(ni.median_filter(low[ok], 41), 6))
    seen = ni.binary_closing((a_old > 0.2) & (YY > chin[None, :] - 2), iterations=6)
    rows = seen[:, 866:874].any(1)
    seen |= rows[:, None] & (XX >= X0) & (XX < 870)                      # 左は首の外160pxまで同じ形で延ばす
    reg = (YY <= chin[None, :]) | seen
    pad = reg | (YY < Y0) | (XX < X0) | (XX > X1)                        # 上と左右の端では消さない
    A = A_MAX * np.clip(ni.distance_transform_edt(pad) / FADE, 0, 1) * ((YY >= Y0) & (XX >= X0) & (XX <= X1))
    P["chin_shadow"] = (np.broadcast_to(S, rgb.shape).copy(), A.astype(np.float32))

    # ---- neck: 新しい影を重ねて今の静止の見た目に戻るように、影のぶんを引く ----
    An = A * (a > 0)
    new = np.clip((rest - An[..., None] * S) / (1 - An[..., None]), 0, 255)
    # 顔に隠れている所と、アゴの線から8px（白っぽいV字の筋が出ていた帯）は、見えている首の色をなだらかに延ばして埋め直す
    target = (a > 0) & ni.binary_dilation(~vis, iterations=8) & (YY < 1262)
    valid = (lab == LB.ID["neck"]) & (a > 0.999) & ~target & ~under & (YY < 1300)
    d = ni.distance_transform_edt(~valid)
    f = K.fill(new, valid, 10)
    g = np.dstack([ni.gaussian_filter(f[..., c], 25) for c in range(3)])
    w = np.clip((d - 20) / 60, 0, 1)[..., None]
    new = np.where(target[..., None], f * (1 - w) + g * w, new)
    P["neck"] = (new, a)


def main(P):
    collar_back(P)
    neck_and_shadow(P)
