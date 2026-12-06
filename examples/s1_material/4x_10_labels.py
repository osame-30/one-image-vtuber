"""体まわりの「見えている範囲」を部位ごとに塗り分ける（ラベル地図）。出力: parts_body/_work/labels.npy と確認用の重ね絵。
  uv run --quiet --no-project --python 3.11 --with pillow --with numpy --with scipy --with scikit-image python examples/s1_material/4x_10_labels.py
作り方: 各部位の内側に手で種（点）を置き、線の強さ（暗い細線 + 色の段差）を壁とする watershed で広げる。
境目は線の上か線の縁に落ちる。線をどちらの部位が持つかは 4x_20 以降で決める（手前の部位が持つ）。
頭（後ろ髪以外の頭パーツの不透明な所）と、seed1234 handwear の内側（画面左の腕）は、種ではなく面で固定する。"""
import importlib, sys, os
import numpy as np
from scipy import ndimage as ni
sys.path.insert(0, os.path.dirname(__file__))
K = importlib.import_module("4x_00_common"); C = K.C

NAMES = ["", "bg", "head", "neck", "choker", "collar_back", "collar_L", "collar_R", "shirt_front", "sweater", "chick", "sleeve_L", "sleeve_R", "hairback"]
ID = {n: i for i, n in enumerate(NAMES)}
SEEDS = {
    "bg": [(100, 1300), (1950, 1300), (720, 1280), (1400, 1350), (1500, 1450), (600, 1350), (1700, 1560), (2030, 2200), (20, 2300), (300, 1450)],
    "neck": [(1000, 1290), (1150, 1250), (1100, 1470), (1200, 1440), (960, 1220), (1210, 1220), (1040, 1420), (1235, 1200), (930, 1200)],
    "choker": [(1000, 1365), (1150, 1375), (880, 1300), (1220, 1330), (1100, 1385)],
    "collar_back": [(870, 1230), (1278, 1330), (1280, 1390)],
    "collar_L": [(800, 1400), (850, 1500), (790, 1600), (930, 1440), (880, 1380), (780, 1330), (1000, 1460)],
    "collar_R": [(1340, 1400), (1330, 1560), (1430, 1560), (1320, 1480), (1360, 1640), (1300, 1540)],
    "shirt_front": [(1080, 1620), (1200, 1620), (1000, 1600), (1280, 1600), (1090, 1560), (1160, 1660), (950, 1560)],
    "sweater": [(700, 1450), (900, 1750), (1200, 1760), (1000, 1900), (1400, 1800), (1500, 2500), (900, 2900), (700, 2300), (1300, 2900),
                (1600, 2000), (800, 1700), (1330, 1690), (1550, 1650), (700, 1900), (1630, 2900), (1100, 2750), (740, 3000), (1680, 1700), (660, 1380)],
    "chick": [(1050, 2250), (950, 2560), (1180, 2580), (800, 2350), (1350, 2400), (1090, 2020), (1050, 2400)],
    "sleeve_R": [(1850, 2000), (1800, 2600), (1950, 2800), (1800, 1800), (1900, 2300), (1750, 3000), (1720, 2500), (1990, 3050)],
}
# 首の輪郭（左右の線を上へ延ばした形）。この外に見えている後ろ髪は「hairback」として固定し、体のパーツが上に乗らないようにする
# 右の輪郭は y1100〜1160 の向きのまま y1000 まで延ばす（判定 M2）
# 上端は y960 まで（頭を上へ25pxずらしても、平らな上端が見えないように）
NECK_SIL = [(916, 1262), (918, 1140), (909, 960), (1330, 960), (1284, 1100), (1270, 1130), (1266, 1150), (1262, 1180), (1250, 1262)]
WALLS = [[(1776, 1714), (1790, 1700), (1810, 1708)]]   # 画面右の腕の線の上端 → 肩の輪郭   # 線が途切れている所に手で足す壁（点の列）。[(x,y),...]


def cost(B):
    """線の強さ 0-255。暗い細線（黒帽）と、色の段差（勾配）の大きいほう。"""
    L = C.luma(B)
    hat = ni.grey_closing(L, 9) - L
    grad = np.sqrt(sum(ni.gaussian_gradient_magnitude(B[..., c], 1.0) ** 2 for c in range(3)))
    return np.clip(np.maximum(hat * 3, grad * 2), 0, 255)


def main():
    from PIL import Image, ImageDraw
    B = C.base()
    cst = cost(B)
    wall = Image.new("L", (K.W, K.H), 0)
    for w in WALLS:
        ImageDraw.Draw(wall).line(w, fill=255, width=3)
    cst = np.maximum(cst, np.asarray(wall)).astype(np.uint8)
    mk = np.zeros((K.H, K.W), np.int16)
    head = K.head_composite(np.zeros((K.H, K.W, 3), np.float32) , lambda L: L["group"] != "Hair/Back")   # 色は使わない
    ha = np.zeros((K.H, K.W), np.float32)
    for L in K.head_layers():
        if not L["hidden"] and L["group"] != "Hair/Back":
            ha = np.maximum(ha, K.H3._place(K.HEAD + L["file"], L["left"], L["top"])[1])
    hb = np.zeros((K.H, K.W), np.float32)
    for L in K.head_layers():
        if L["group"] == "Hair/Back":
            hb = np.maximum(hb, K.H3._place(K.HEAD + L["file"], L["left"], L["top"])[1])
    mk[(hb > 0.5) & (C.poly(NECK_SIL) < 0.5)] = ID["hairback"]
    mk[ha > 0.5] = ID["head"]
    mk[:1000] = np.where(mk[:1000] == 0, ID["bg"], mk[:1000])                      # 頭より上は体のパーツなし
    hw = C.st("seed1234_handwear")[1]
    arm = ni.binary_erosion(hw > 0.9, iterations=14)
    arm[:1580] = False                                                              # 肩口は線が無いので、あとで handwear の形でぼかしてつなぐ
    mk[arm] = ID["sleeve_L"]
    for n, pts in SEEDS.items():
        for x, y in pts:
            assert mk[y, x] in (0, ID[n]), (n, x, y, NAMES[mk[y, x]])
            mk[y - 2:y + 3, x - 2:x + 3] = ID[n]
    from skimage.segmentation import watershed                                      # scipy の watershed_ift は大きい種が全部を取ってしまったので使わない
    lab = watershed(ni.gaussian_filter(cst.astype(np.float32), 1.0), mk)
    # 画面左の腕: 上のほう(y<2440)は腕と胴の間に線が無いので handwear の形をそのまま使う。下は線に沿った watershed の結果（handwear から6px以上はみ出した分は胴に戻す）
    hb = hw > 0.5
    both = (lab == ID["sleeve_L"]) | (lab == ID["sweater"])
    low = (lab == ID["sleeve_L"]) & ni.binary_dilation(hb, iterations=6)
    arm2 = np.where(np.arange(K.H)[:, None] < 2440, hb, low)
    first = np.where(hb.any(1), hb.argmax(1), 0)                                    # handwear の左端。それより左に残る細い帯（輪郭線）も腕に入れる
    arm2 |= (np.arange(K.W)[None, :] < first[:, None]) & (np.arange(K.H)[:, None] > 1560)
    lab[both] = np.where(arm2[both], ID["sleeve_L"], ID["sweater"])
    np.save(K.WORK + "labels.npy", lab.astype(np.uint8))
    np.save(K.WORK + "head_alpha.npy", ha.astype(np.float16))
    # 確認用: 部位ごとに色をつけて元の絵に半透明で重ねる
    pal = np.array([(0, 0, 0), (255, 255, 255), (128, 128, 128), (255, 120, 120), (0, 0, 0), (255, 0, 255), (0, 200, 0), (0, 120, 255),
                    (255, 255, 0), (0, 0, 160), (255, 140, 0), (0, 200, 200), (160, 0, 200), (90, 60, 30)], np.float32)
    ov = B * 0.45 + pal[lab] * 0.55
    edge = ni.maximum_filter(lab, 3) != ni.minimum_filter(lab, 3)
    ov[edge] = (255, 0, 0)
    for n, pts in SEEDS.items():
        for x, y in pts:
            ov[y - 3:y + 4, x - 3:x + 4] = (255, 255, 255)
    for nm, bx, z in [("all", (0, 1000, 2048, 3072), 0.5), ("collar", (620, 1140, 1500, 1800), 1.5), ("neckL", (720, 1160, 1080, 1520), 3), ("neckR", (1160, 1160, 1500, 1520), 3),
                      ("shirt", (840, 1440, 1480, 1760), 2), ("chick", (680, 1960, 1440, 2680), 1.3), ("armR", (1500, 1500, 2048, 3072), 0.7), ("armL", (0, 1300, 800, 3072), 0.6)]:
        K.grid(K.DBG + f"lab_{nm}.png", ov, bx, z, 100 if z < 1 else 50 if z < 3 else 20)
    ed = B.copy(); ed[edge] = (255, 0, 0)
    for nm, bx, z in [("neckL", (720, 1160, 1080, 1520), 3), ("neckR", (1160, 1160, 1500, 1520), 3), ("shirt", (840, 1440, 1480, 1760), 2)]:
        K.grid(K.DBG + f"labe_{nm}.png", ed, bx, z, 20)


if __name__ == "__main__":
    main()
