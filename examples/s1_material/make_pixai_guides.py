"""PixAIの部分描き直し用のガイド画像・マスク画像を作る。
実行場所: リポジトリ直下。出力: work/s1/pixai_guides/
座標はすべて元の絵（1024x1536）基準。範囲を直すときは下の POLY / 定数を書き換えて再実行する。"""
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from scipy import ndimage as ndi

ORIG = "input/original.webp"
OUT = "work/s1/pixai_guides/"
W, H = 1024, 1536
PAD = 160  # 袖用：キャンバスを左に広げる幅
FONT = ImageFont.truetype("C:/Windows/Fonts/meiryo.ttc", 26)
RED, BLUE = (255, 0, 0), (0, 90, 255)

# --- 前髪なし：前髪の束が顔にかかっている範囲（生え際〜毛先）。下の縁は目の下まつ毛のすぐ下 ---
BANGS = [(390, 432), (387, 400), (360, 372), (350, 330), (372, 285), (420, 250), (480, 232), (540, 226),
         (600, 232), (655, 250), (695, 285), (715, 330), (712, 360), (672, 368), (666, 398), (656, 414),
         (610, 418), (578, 436), (560, 462), (525, 472), (485, 464), (440, 452), (400, 446)]
# 塗ってはいけない場所：眼鏡のつる（ちょうつがい）と耳
KEEP_BANGS = [
    [(336, 402), (373, 402), (377, 434), (398, 442), (400, 500), (362, 514), (338, 470)],            # 画面左
    [(684, 372), (706, 372), (712, 394), (748, 400), (748, 470), (722, 498), (700, 470), (700, 402), (680, 400)],  # 画面右
]
# --- 口：閉じた口の線（x489〜595, y515〜530）を中心にした楕円 ---
MOUTH = (542, 540, 70, 42)  # 中心x, 中心y, 横半径, 縦半径
KEEP_MOUTH = [[(524, 466), (542, 466), (546, 496), (528, 496)]]  # 鼻の線
# --- ヒヨコ：色で自動検出する範囲と、まわりに取る余白 ---
CHICK_BOX, CHICK_MARGIN = (350, 985, 725, 1325), 16
# --- 袖：広げたキャンバス（1184x1536）上の座標。元の絵と40px重ねる ---
SLEEVE = [(0, 1180), (PAD, 1180), (PAD, 1240), (PAD + 40, 1252), (PAD + 40, H), (0, H)]


def poly_mask(size, polys, soften=6):
    m = Image.new("L", size, 0)
    d = ImageDraw.Draw(m)
    for p in polys:
        d.polygon(p, fill=255)
    if soften:  # 角を丸めて、筆でなぞりやすい形にする
        m = m.filter(ImageFilter.GaussianBlur(soften)).point(lambda v: 255 if v >= 128 else 0)
    return np.asarray(m) > 0


def chick_mask(rgb):
    a = np.asarray(rgb).astype(int)
    x0, y0, x1, y1 = CHICK_BOX
    m = np.zeros((H, W), bool)
    m[y0:y1, x0:x1] = (a[y0:y1, x0:x1, 0] > a[y0:y1, x0:x1, 2] + 5)  # セーターは青が強い。ヒヨコは赤が強い
    m = ndi.binary_opening(m, iterations=2)
    m = ndi.binary_fill_holes(ndi.binary_closing(m, iterations=12))
    return ndi.binary_dilation(m, iterations=CHICK_MARGIN)


def overlay(base, mask, color, alpha=0.38, line=3):
    a = np.asarray(base).astype(float)
    a[mask] = a[mask] * (1 - alpha) + np.array(color) * alpha
    edge = ndi.binary_dilation(mask, iterations=line) & ~mask
    a[edge] = color
    return Image.fromarray(a.astype(np.uint8))


def save_set(name, base, mask, keep=None, title=""):
    assert mask.any() and mask.mean() < 0.25, name
    if keep is not None:
        mask = mask & ~ndi.binary_dilation(keep, iterations=4)  # 塗らない場所を優先し、すき間を4px空ける
        assert not (mask & keep).any(), f"{name}: 塗る範囲と塗らない範囲が重なっている"
    Image.fromarray((mask * 255).astype(np.uint8)).save(f"{OUT}mask_{name}.png")
    g = overlay(base, mask, RED)
    if keep is not None:
        g = overlay(g, keep, BLUE)
    ys, xs = np.where(mask | (keep if keep is not None else False))
    box = (max(xs.min() - 70, 0), max(ys.min() - 70, 0), min(xs.max() + 70, g.width), min(ys.max() + 70, g.height))
    s = 3 if box[2] - box[0] < 350 else 2
    z = g.crop(box).resize(((box[2] - box[0]) * s, (box[3] - box[1]) * s), Image.LANCZOS)
    for im in (g, z):
        d = ImageDraw.Draw(im)
        txt = f"{title}　赤＝塗る" + ("　青＝塗らない" if keep is not None else "")
        d.rectangle([0, 0, d.textlength(txt, font=FONT) + 16, 40], fill=(255, 255, 255))
        d.text((8, 4), txt, font=FONT, fill=(0, 0, 0))
    g.save(f"{OUT}guide_{name}.png")
    z.save(f"{OUT}guide_{name}_zoom.png")
    print(name, "塗る範囲 x%d〜%d y%d〜%d" % (xs.min(), xs.max(), ys.min(), ys.max()))


orig = Image.open(ORIG).convert("RGB")
assert orig.size == (W, H)

save_set("nobangs", orig, poly_mask((W, H), [BANGS]), poly_mask((W, H), KEEP_BANGS, 0), "前髪なし")
save_set("nochick", orig, chick_mask(orig), None, "ヒヨコなし")

cx, cy, rx, ry = MOUTH
yy, xx = np.mgrid[:H, :W]
save_set("mouth", orig, ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2 <= 1, poly_mask((W, H), KEEP_MOUTH, 0), "口を開ける")

canvas = Image.new("RGB", (W + PAD, H), (255, 255, 255))
canvas.paste(orig, (PAD, 0))
canvas.save(f"{OUT}canvas_sleeve_1184x1536.png")  # アウトペイント機能が無いとき、これをPixAIに読み込ませる
save_set("sleeve", canvas, poly_mask((W + PAD, H), [SLEEVE], 0), None, "袖の外側（左に160px広げたキャンバス）")
