"""S1 パーツ作り（顔まわり）の共通部品。2x_10〜2x_90 から読み込む。実行場所: リポジトリ直下。
座標はすべて base_2x（2048x3072）。L/R は「画面の左／右」。
パーツは work/s1/parts/<名前>.png（切り抜き）と _meta.json（left/top）に保存する。"""
import json, os
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ni

OUT = "work/s1/parts/"
DBG = OUT + "_dbg/"
UP2X = "work/s1/seethrough/up2x/"
W, H = 2048, 3072
YY, XX = np.mgrid[:H, :W].astype(np.float32)


def base():
    return np.asarray(Image.open("work/s1/base/base_2x.png").convert("RGB")).astype(np.float32)


def st(name):
    """See-through の拡大版（RGBA, float）。rgb 0-255, alpha 0-1。"""
    a = np.asarray(Image.open(f"{UP2X}{name}.png").convert("RGBA")).astype(np.float32)
    return a[..., :3], a[..., 3] / 255


def luma(rgb):
    return rgb @ np.array([0.299, 0.587, 0.114], np.float32)


def poly(points, feather=0.0):
    """多角形のマスク（0-1）。feather はぼかしの半径(px)。"""
    im = Image.new("L", (W, H), 0)
    ImageDraw.Draw(im).polygon([tuple(p) for p in points], fill=255)
    m = np.asarray(im).astype(np.float32) / 255
    return ni.gaussian_filter(m, feather) if feather else m


def poly_aa(points, ss=4):
    """多角形のマスク（0-1）。4倍で描いて縮めるので、斜めの辺がなめらかになる。"""
    p = np.array(points, np.float32)
    x0, y0 = np.floor(p.min(0)).astype(int) - 2
    x1, y1 = np.ceil(p.max(0)).astype(int) + 2
    im = Image.new("L", ((x1 - x0) * ss, (y1 - y0) * ss), 0)
    ImageDraw.Draw(im).polygon([((x - x0) * ss, (y - y0) * ss) for x, y in p], fill=255)
    m = np.zeros((H, W), np.float32)
    m[y0:y1, x0:x1] = np.asarray(im.resize((x1 - x0, y1 - y0), Image.BOX)).astype(np.float32) / 255
    return m


def ellipse_mask(cx, cy, rx, ry, deg=0.0, feather=0.0):
    """回転つき楕円の内側（0-1、縁は1pxのなめらかな境目）。"""
    t = np.deg2rad(deg)
    dx, dy = XX - cx, YY - cy
    u, v = dx * np.cos(t) + dy * np.sin(t), -dx * np.sin(t) + dy * np.cos(t)
    r = np.hypot(u / rx, v / ry)
    m = np.clip((1 - r) * min(rx, ry) + 0.5, 0, 1)
    return ni.gaussian_filter(m, feather) if feather else m


def fill_nearest(rgb, valid):
    """valid でない画素を、いちばん近い valid の画素の色で埋める。"""
    idx = ni.distance_transform_edt(~valid, return_distances=False, return_indices=True)
    return rgb[idx[0], idx[1]]


def smooth_fill(rgb, valid, sigma):
    """valid の画素だけを使ったぼかし（正規化たたみ込み）。valid でない所をなめらかに埋める用。
    近くに valid が無い所は、3倍・9倍の広さのぼかしで埋め、それでも無ければ valid 全体の平均色にする。"""
    out = np.broadcast_to(rgb[valid].mean(0), rgb.shape)             # いちばん粗い下地は、valid 全体の平均色
    for s in (sigma * 9, sigma * 3, sigma):                          # 粗い順に作り、細かいほうで上書きしていく
        w = ni.gaussian_filter(valid.astype(np.float32), s)
        sm = np.dstack([ni.gaussian_filter(rgb[..., c] * valid, s) for c in range(3)]) / np.maximum(w, 1e-6)[..., None]
        t = np.clip((w - 0.02) / 0.08, 0, 1)[..., None]            # 支えが十分ある所だけ使う（境目はなめらかに）
        out = out * (1 - t) + sm * t
    return out


def st_mask(seed, name):
    """See-through 1280 のレイヤーの透明度だけを base_2x 座標に拡大したもの（0-1）。形の目安に使う（画素は使わない）。"""
    im = Image.open(f"work/s1/seethrough/out/seed{seed}/input/{name}.png").convert("RGBA").split()[3]
    return np.asarray(im.resize((3072, 3072), Image.LANCZOS).crop((512, 0, 2560, 3072))).astype(np.float32) / 255


def match_color(src, ref, mask, sigma=40):
    """src の広い範囲の色を ref に合わせる（mask の中の差を sigma でならして足す）。"""
    d = smooth_fill(ref - src, mask, sigma)
    return np.clip(src + d, 0, 255)


def unmix(B, bg, fg=None, lo=0.08, hi=0.85, core_min=60):
    """線の切り出し。B = a*fg + (1-a)*bg とみなして a を出す（fg は線の色、bg は下地）。
    fg を渡さないときは、近くでいちばん下地から離れた画素（線の芯）の色を、その場所の線の色とする。
    色は、a が高い所は B そのまま、縁の半透明の所は線の色。返り値: rgb, alpha。"""
    if fg is None:
        dist = np.abs(bg - B).sum(-1)
        core = (dist >= ni.maximum_filter(dist, 7)) & (dist > core_min)
        if not core.any():
            return B, np.zeros(B.shape[:2], np.float32)
        fg = fill_nearest(B, core)
    else:
        fg = np.broadcast_to(np.asarray(fg, np.float32), B.shape)
    d = bg - fg
    a = ((bg - B) * d).sum(-1) / np.maximum((d * d).sum(-1), 1e-3)
    a = np.clip((a - lo) / (hi - lo), 0, 1)
    a = np.where(a > 0.95, 1, a)
    return np.where(a[..., None] >= 1, B, fg), a


def save(name, rgb, alpha, pad=2):
    """パーツを切り抜いて保存し、_meta.json に位置を書く。"""
    a8 = np.clip(alpha * 255 + 0.5, 0, 255).astype(np.uint8)
    ys, xs = np.nonzero(a8)
    assert len(ys), f"{name}: 空のパーツ"
    y0, y1, x0, x1 = max(ys.min() - pad, 0), min(ys.max() + pad + 1, H), max(xs.min() - pad, 0), min(xs.max() + pad + 1, W)
    out = np.dstack([np.clip(rgb + 0.5, 0, 255).astype(np.uint8), a8])[y0:y1, x0:x1]
    out[out[..., 3] == 0] = 0
    os.makedirs(OUT, exist_ok=True)
    Image.fromarray(out).save(f"{OUT}{name}.png")
    mp = OUT + "_meta.json"
    meta = json.load(open(mp)) if os.path.exists(mp) else {}
    meta[name] = {"left": int(x0), "top": int(y0)}
    json.dump(meta, open(mp, "w"), indent=1)
    print(f"{name}: x{x0}-{x1} y{y0}-{y1}")


def load(name):
    """保存済みのパーツを全キャンバスの (rgb, alpha) で読む。"""
    meta = json.load(open(OUT + "_meta.json"))[name]
    im = np.asarray(Image.open(f"{OUT}{name}.png").convert("RGBA")).astype(np.float32)
    rgb, a = np.zeros((H, W, 3), np.float32), np.zeros((H, W), np.float32)
    y, x = meta["top"], meta["left"]
    rgb[y:y + im.shape[0], x:x + im.shape[1]] = im[..., :3]
    a[y:y + im.shape[0], x:x + im.shape[1]] = im[..., 3] / 255
    return rgb, a


def over(dst, rgb, a):
    """不透明な dst(rgb) の上に重ねる。"""
    return dst * (1 - a[..., None]) + rgb * a[..., None]


def dbg(name, rgb, box, z=3, bg=None, alpha=None):
    """確認用の拡大切り抜きを _dbg/ に保存する（alpha を渡すと bg 色の上に重ねる）。目盛りつき。"""
    os.makedirs(DBG, exist_ok=True)
    x0, y0, x1, y1 = box
    c = rgb[y0:y1, x0:x1]
    if alpha is not None:
        c = over(np.broadcast_to(np.array(bg or (64, 160, 96), np.float32), c.shape), c, alpha[y0:y1, x0:x1])
    im = Image.fromarray(np.clip(c, 0, 255).astype(np.uint8)).resize(((x1 - x0) * z, (y1 - y0) * z), Image.LANCZOS)
    d = ImageDraw.Draw(im)
    step = 100 if x1 - x0 > 500 else 50 if x1 - x0 > 300 else 20
    for x in range((x0 // step + 1) * step, x1, step):
        d.line([((x - x0) * z, 0), ((x - x0) * z, 8)], fill=(0, 160, 255)); d.text(((x - x0) * z + 2, 10), str(x), fill=(255, 0, 0))
    for y in range((y0 // step + 1) * step, y1, step):
        d.line([(0, (y - y0) * z), (8, (y - y0) * z)], fill=(0, 160, 255)); d.text((10, (y - y0) * z - 4), str(y), fill=(255, 0, 0))
    im.save(f"{DBG}{name}.png")
