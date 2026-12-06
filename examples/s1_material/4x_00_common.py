"""S1 パーツ作り（口・首・服）の共通部品。4x_10〜4x_90 から読み込む。実行場所: リポジトリ直下。
座標は base_2x（2048x3072）。L/R は「画面の左／右」。書き込むのは work/s1/parts_body/ だけ。
頭（work/s1/head/layers.json とその PNG）は読むだけ。"""
import importlib, json, os, sys
import numpy as np
from PIL import Image
from scipy import ndimage as ni
sys.path.insert(0, os.path.dirname(__file__))
C = importlib.import_module("2x_00_common")          # base, st, poly, smooth_fill, unmix, over など
H3 = importlib.import_module("3x_00_common")         # save, load, view, save_full, load_full, _place
OUT = H3.OUT = "work/s1/parts_body/"                 # 3x の save/load の書き込み先を parts_body に向ける
WORK, DBG, REVIEW = OUT + "_work/", OUT + "_dbg/", OUT + "review/"
for d in (WORK, DBG, REVIEW):
    os.makedirs(d, exist_ok=True)
W, H = C.W, C.H
save, load, view, save_full, load_full = H3.save, H3.load, H3.view, H3.save_full, H3.load_full
HEAD = "work/s1/head/"


def pixai(name):
    """PixAI差分の2倍版に、base_2x と同じ色補正（02_build_base.build）をかけたもの。_work/ に置いて使い回す。"""
    p = f"{WORK}{name}_cc.png"
    if not os.path.exists(p):
        Image.fromarray(importlib.import_module("02_build_base").build(name)[1]).save(p)
    return np.asarray(Image.open(p).convert("RGB")).astype(np.float32)


def head_layers():
    return json.load(open(HEAD + "layers.json", encoding="utf-8"))["layers"]


def head_composite(bottom, pick=lambda L: True):
    """頭のパーツ（hidden 以外で pick が真のもの）を bottom に重ねる。虹彩とハイライトは白目で切り抜く（3x と同じ扱い）。"""
    out, clip = bottom.copy(), {}
    for L in head_layers():
        if L["hidden"] or not pick(L):
            continue
        rgb, a = H3._place(HEAD + L["file"], L["left"], L["top"])
        n, k = L["name"], L["name"][-1]
        if n.startswith("eyewhite"):
            clip[k] = a
        if n.startswith(("iris", "highlight_")) and k in clip:
            a = a * clip[k]
        out = C.over(out, rgb, a)
    return out


def box(a, x0, y0, x1, y1):
    """a（0-1のマスク）を箱の中だけ残す。"""
    m = np.zeros_like(a); m[y0:y1, x0:x1] = a[y0:y1, x0:x1]
    return m


def grid(path, rgb, bx, z=3, step=20, alpha=None, bg=(255, 0, 255), polys=()):
    """座標を読むための拡大切り抜き（step ごとに薄い格子と数字）。polys を渡すと多角形の線を重ねる（確認用）。"""
    from PIL import ImageDraw
    x0, y0, x1, y1 = bx
    c = rgb[y0:y1, x0:x1]
    if alpha is not None:
        c = C.over(np.broadcast_to(np.array(bg, np.float32), c.shape), c, alpha[y0:y1, x0:x1])
    im = Image.fromarray(np.clip(c, 0, 255).astype(np.uint8)).resize((int((x1 - x0) * z), int((y1 - y0) * z)), Image.LANCZOS).convert("RGBA")
    ov = Image.new("RGBA", im.size, (0, 0, 0, 0)); d = ImageDraw.Draw(ov)
    for x in range((x0 // step + 1) * step, x1, step):
        d.line([((x - x0) * z, 0), ((x - x0) * z, im.height)], fill=(0, 120, 255, 70)); d.text(((x - x0) * z + 2, 2), str(x), fill=(255, 0, 0, 255))
    for y in range((y0 // step + 1) * step, y1, step):
        d.line([(0, (y - y0) * z), (im.width, (y - y0) * z)], fill=(0, 120, 255, 70)); d.text((2, (y - y0) * z + 1), str(y), fill=(255, 0, 0, 255))
    for i, p in enumerate(polys):
        col = [(255, 0, 0, 255), (0, 200, 0, 255), (0, 0, 255, 255), (255, 0, 255, 255), (0, 200, 200, 255), (255, 140, 0, 255)][i % 6]
        d.line([((x - x0) * z, (y - y0) * z) for x, y in list(p) + [p[0]]], fill=col, width=1)
    Image.alpha_composite(im, ov).convert("RGB").save(path)


# ---- 速い版（C.smooth_fill / C.match_color は全画面で広いぼかしを何度もかけるので、体の大きさだと1回に1分かかる） ----
def dil(m, n):
    """n px 太らせる（距離で計算）。"""
    return ni.distance_transform_edt(~m) <= n


def fill(rgb, valid, sigma):
    """valid でない所を、いちばん近い valid の色で埋める。valid から3pxまではそのまま（境目にかかる線がにじまない）、
    そこから8pxかけて sigma のぼかしに移る。隠れ部分の埋め用。"""
    d, idx = ni.distance_transform_edt(~valid, return_indices=True)
    f = rgb[idx[0], idx[1]]
    g = np.dstack([ni.gaussian_filter(f[..., c], sigma) for c in range(3)])
    w = np.clip((d - 3) / 8, 0, 1)[..., None]
    return f * (1 - w) + g * w


def match(src, ref, mask, sigma=40, q=8):
    """src の広い範囲の色を ref に合わせる（mask の中の差を sigma でならして足す）。1/q に縮めて計算する。"""
    h, w = (H // q) * q, (W // q) * q
    small = lambda a: a[:h, :w].reshape(h // q, q, w // q, q, -1).mean((1, 3))
    wgt = small(mask[..., None].astype(np.float32))[..., 0]
    d = small((ref - src) * mask[..., None])
    wb = ni.gaussian_filter(wgt, sigma / q)
    db = np.dstack([ni.gaussian_filter(d[..., c], sigma / q) for c in range(3)]) / np.maximum(wb, 1e-6)[..., None]
    db = C.fill_nearest(db, wb > 0.02)
    up = np.dstack([ni.zoom(db[..., c], q, order=1) for c in range(3)])
    out = np.zeros_like(src); out[:h, :w] = up
    return np.clip(src + out, 0, 255)
