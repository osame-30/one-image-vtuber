"""眼鏡のパーツ: フレーム左右（リム）、ブリッジ（A案 = 1234 の細い直線型を引き直し）、レンズの塗り（ごく薄く）。
  uv run --quiet --no-project --python 3.11 --with pillow --with numpy --with scipy python examples/s1_material/2x_30_glasses.py
先に 2x_10_rims.py を実行しておく（_rims.npz を読む）。鼻あて・丁番は 2x_32_glasses_small.py。
リムの作り方:
  - 見えている角度: base_2x の画素そのまま。帯の幅は、その角度で測った暗い線の位置から決める。
  - 隠れている角度（髪が横切る所）: 両端の見えている所の「暗い線の位置・3色（内側の線/クリーム/外側の線）」を補間して、
    同じ太さ・同じ色で弧を引き直す。
"""
import importlib, sys, os
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ni
from scipy.spatial import cKDTree
sys.path.insert(0, os.path.dirname(__file__))
C = importlib.import_module("2x_00_common")

LINE = 2.0     # 暗い線の太さ(px)。base_2x の実測
SS = 4         # ブリッジを描くときの拡大率（縁をなめらかにする）
# ブリッジの中心線（1234 eyewear の形をなぞった点。両端はリムの中心線に届かせる）
BRIDGE = [(995, 818), (1002, 813), (1010, 808), (1024, 803), (1042, 800), (1064, 797), (1084, 794), (1094, 795), (1101, 800), (1107, 806)]


def rim_coords(r, key):
    """リムの近くの画素について、いちばん近い中心線の点の番号 idx と、符号つき距離 rho（外側が+）を返す。"""
    pts, nrm = r[key + "_pts"], r[key + "_nrm"]
    x0, y0 = np.floor(pts.min(0)).astype(int) - 12
    x1, y1 = np.ceil(pts.max(0)).astype(int) + 12
    yy, xx = np.mgrid[y0:y1, x0:x1]
    d, idx = cKDTree(pts).query(np.stack([xx.ravel(), yy.ravel()], 1).astype(np.float32))
    v = np.stack([xx.ravel(), yy.ravel()], 1) - pts[idx]
    rho = (v * nrm[idx]).sum(1)                                   # 法線方向の成分（点が細かいので距離とほぼ同じ）
    return (slice(y0, y1), slice(x0, x1)), idx.reshape(yy.shape), rho.reshape(yy.shape)


def rim_layer(B, r, key):
    box, idx, rho = rim_coords(r, key)
    din, dout, cols = r[key + "_din"][idx], r[key + "_dout"][idx], r[key + "_cols"][idx]
    half = LINE / 2
    ramp = lambda x: np.clip(x + 0.5, 0, 1)
    alpha = ramp(rho - (din - half)) * ramp((dout + half) - rho)
    # 引き直し: 暗い線2本（太さ LINE）とその間のクリーム色
    wd_in, wd_out = ramp(half - np.abs(rho - din)), ramp(half - np.abs(rho - dout))
    synth = cols[..., 1, :] * (1 - np.maximum(wd_in, wd_out))[..., None] + cols[..., 0, :] * wd_in[..., None] + cols[..., 2, :] * wd_out[..., None]
    vis = ni.gaussian_filter1d(np.tile(r[key + "_vis"].astype(np.float32), 3), 4)[len(r[key + "_vis"]):2 * len(r[key + "_vis"])]
    w = np.clip((vis[idx] - 0.5) * 4 + 0.5, 0, 1)[..., None]      # 見えている所=1。境目は約2度でつなぐ
    rgb = np.zeros_like(B); a = np.zeros(B.shape[:2], np.float32)
    rgb[box] = B[box] * w + synth * (1 - w)
    a[box] = alpha
    syn = np.zeros_like(a); syn[box] = (1 - w[..., 0]) * (alpha > 0)
    return rgb, a, syn


def stroke(points, width, x0=768):
    """折れ線をなめらかにつないで、太さ width(px) で描いたマスク（0-1）。"""
    p = np.array(points, np.float32)
    t = np.linspace(0, len(p) - 1, 400)
    from scipy.interpolate import CubicSpline
    cs = CubicSpline(np.arange(len(p)), p)
    q = cs(t) * SS
    im = Image.new("L", (C.W * SS // 4, C.H * SS // 4), 0)        # 描く範囲は x0〜x0+512, y384〜1152（これを拡大して描く）
    ox, oy = x0 * SS, 384 * SS
    d = ImageDraw.Draw(im)
    wpx = width * SS
    for (xa, ya), (xb, yb) in zip(q[:-1], q[1:]):
        d.line([(xa - ox, ya - oy), (xb - ox, yb - oy)], fill=255, width=int(round(wpx)))
    for x, y in q:
        d.ellipse([x - ox - wpx / 2, y - oy - wpx / 2, x - ox + wpx / 2, y - oy + wpx / 2], fill=255)
    small = np.asarray(im.resize((im.width // SS, im.height // SS), Image.BOX)).astype(np.float32) / 255
    m = np.zeros((C.H, C.W), np.float32)
    m[384:384 + small.shape[0], x0:x0 + small.shape[1]] = small
    return m


if __name__ == "__main__":
    B = C.base()
    r = np.load(C.OUT + "_rims.npz")
    redrawn = np.zeros(B.shape[:2], np.float32)
    rims = {}
    for key in "LR":
        rgb, a, syn = rim_layer(B, r, key)
        if key == "L":                                             # m3: 頬の赤みが映った桃色の区間を、隣のクリーム色で塗る
            for x0, y0, x1, y1 in [(808, 944, 849, 964), (858, 956, 874, 968)]:
                m = (C.XX >= x0) & (C.XX < x1) & (C.YY >= y0) & (C.YY < y1) & (C.luma(rgb) > 150) & (a > 0)
                rgb[m] = r["L_cols"][0, 1]
        C.save(f"glasses_frame_{key}", rgb, a)
        rims[key] = (rgb, a); redrawn = np.maximum(redrawn, syn)
        # レンズの塗り: リムの中心線の内側を白でごく薄く（反射は入れない＝オーナーの決定）
        im = Image.new("L", (C.W, C.H), 0)
        ImageDraw.Draw(im).polygon([tuple(p) for p in r[key + "_pts"]], fill=255)
        C.save(f"glasses_lens_{key}", np.full_like(B, 255), np.asarray(im).astype(np.float32) / 255 * 0.04)

    # ブリッジ: リムと同じ太さ・同じ色（両リムの色の中央値）で引く
    cols = np.median(np.concatenate([r["L_cols"][r["L_vis"]], r["R_cols"][r["R_vis"]]]), 0)
    width = float(np.median(np.concatenate([r["L_dout"] - r["L_din"], r["R_dout"] - r["R_din"]]))) + LINE
    outer, inner = stroke(BRIDGE, width), stroke(BRIDGE, width - 2 * LINE)
    rgb = np.broadcast_to((cols[0] + cols[2]) / 2, B.shape) * (1 - inner[..., None]) + cols[1] * inner[..., None]
    C.save("glasses_bridge", rgb, outer)
    print("bridge width", round(width, 1), "colors", cols.astype(int).tolist())

    # 確認用: 緑の上に眼鏡だけ／引き直した所を赤で示す
    canvas = np.broadcast_to(np.array([64, 160, 96], np.float32), B.shape).copy()
    canvas = C.over(canvas, rgb, outer)
    mark = B.copy()
    for key in "LR":
        canvas = C.over(canvas, *rims[key])
    mark = C.over(mark, np.broadcast_to(np.array([255, 0, 0], np.float32), B.shape), redrawn * 0.6)
    C.dbg("glasses_only", canvas, (720, 690, 1420, 990), 2)
    C.dbg("glasses_L_top", canvas, (740, 700, 1020, 860), 5)
    C.dbg("glasses_R_top", canvas, (1090, 670, 1380, 830), 5)
    C.dbg("glasses_bridge", canvas, (950, 750, 1160, 910), 5)
    C.dbg("glasses_redrawn_mark", mark, (720, 690, 1420, 990), 2)
