"""眼鏡の小物: 鼻あて左右、丁番左右。鼻あてと丁番Rは base_2x に見えている形を多角形で切り出す。丁番Lは引き直し（m4: 1234 の塊は使わない）。
  uv run --quiet --no-project --python 3.11 --with pillow --with numpy --with scipy python examples/s1_material/2x_32_glasses_small.py
先に 2x_30_glasses.py を実行しておく（リムと重なる所は、リムの側に任せて抜く）。
多角形の点は base_2x の拡大切り抜き（目盛りつき）から読み取った。"""
import importlib, sys, os
import numpy as np
from scipy import ndimage as ni
sys.path.insert(0, os.path.dirname(__file__))
C = importlib.import_module("2x_00_common")

PARTS = {
    # 鼻あてL: レンズ内側の葉っぱ形 ＋ リムの右の腕
    "glasses_pad_L": [[(999, 842), (991, 850), (985, 861), (983, 872), (987, 882), (996, 891), (1001, 884), (1002, 860)],
                      [(1004, 827), (1016, 825), (1016, 848), (1011, 868), (1004, 885), (1000, 884), (1003, 860)]],
    # 鼻あてR: レンズ内側の葉っぱ形 ＋ リムの左に薄く見える向こう側のパッド
    "glasses_pad_R": [[(1116, 829), (1125, 835), (1133, 847), (1139, 861), (1140, 872), (1136, 878), (1130, 875), (1122, 863), (1113, 847), (1111, 836)],
                      [(1079, 839), (1090, 841), (1102, 849), (1111, 858), (1109, 865), (1096, 859), (1084, 849)]],
    # 丁番R: 上の棒・右端の縦棒・下の線（中の四角は髪が見えているので抜く）
    "glasses_hinge_R": [[(1353, 740), (1366, 743), (1385, 748), (1403, 753), (1408, 758), (1407, 772), (1405, 787), (1397, 787), (1380, 783), (1366, 781), (1362, 775)]],
}
HOLES = {"glasses_hinge_R": [(1367, 756), (1380, 759), (1394, 763), (1393, 776), (1380, 775), (1368, 773)]}

if __name__ == "__main__":
    B = C.base()
    rim = np.maximum(C.load("glasses_frame_L")[1], C.load("glasses_frame_R")[1])
    show = B.copy()
    for name, polys in PARTS.items():
        a = np.max([C.poly(p, 0.7) for p in polys], 0)
        if name in HOLES:
            a = a * (1 - C.poly(HOLES[name], 0.7))
        a = a * (1 - rim)
        if name == "glasses_hinge_R":
            seed = (C.luma(B) < 120) & (a > 0.5)
            lab, n = ni.label(ni.binary_dilation(seed))               # 丁番の線だけ残す（離れた髪の線のかけらは捨てる）
            seed &= lab == (1 + np.argmax(ni.sum(seed, lab, range(1, n + 1))))
            line = ni.binary_dilation(seed, iterations=2)            # n3: 線の外側2pxより外は切る
            a = np.where(a < 40 / 255, 0, a) * ni.gaussian_filter(line.astype(np.float32), 0.5)
        C.save(name, B, a)
        show = C.over(show, np.broadcast_to(np.array([0, 255, 0], np.float32), B.shape), a * 0.4)
    # 丁番L（判定 2026-11-14 の M4）: 丁番R と同じ作り（クリーム色＋こげ茶の線、中は透明）で引き直す。
    # 上の棒と左端の縦棒はリムと同じ太さ、下は暗い線だけ。右端はリムの外側の縁に2px重ねる。
    G = importlib.import_module("2x_30_glasses")
    r = np.load(C.OUT + "_rims.npz")
    cols = r["L_cols"][0]
    w = float(np.median(r["L_dout"] - r["L_din"])) + G.LINE
    bar = [(757, 812), (734, 817), (713, 822)]   # 右端はリム（この高さで外側の縁 x≈757）に重ねる
    end = [(713, 822), (715, 834), (718, 845)]
    st = lambda pts, wd: G.stroke(pts, wd, x0=512)
    outer = np.maximum(st(bar, w), st(end, w))
    inner = np.maximum(st(bar, w - 2 * G.LINE), st(end, w - 2 * G.LINE))
    bottom = st([(718, 845), (736, 840), (758, 835)], 2.5)
    a = np.maximum(outer, bottom)
    rgb = np.broadcast_to((cols[0] + cols[2]) / 2, B.shape) * (1 - inner[..., None]) + cols[1] * inner[..., None]
    C.save("glasses_hinge_L", rgb, a)
    show = C.over(show, np.broadcast_to(np.array([0, 255, 0], np.float32), B.shape), a * 0.4)
    C.dbg("small_pads", show, (960, 800, 1160, 910), 6)
    C.dbg("small_hingeL", show, (680, 770, 790, 870), 7)
    C.dbg("small_hingeR", show, (1340, 720, 1440, 820), 7)
