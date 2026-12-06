"""S1 土台選び：拡大方法の候補を並べて比べる。実行場所: リポジトリ直下。
  uv run --quiet --no-project --python 3.11 --with pillow --with numpy --with scipy python examples/s1_material/01_compare_upscalers.py
候補（すべて 2048x3072）:
  src_lanczos : 元の絵を Lanczos で2倍（AIなしの基準）
  v3_x2       : realesr-animevideov3 の2倍そのまま
  x4_lanczos  : realesrgan-x4plus-anime の4倍を Lanczos で1/2
  x4_box      : 同じ4倍を 2x2 平均で1/2
  v3_cc / x4_box_cc : 上の2つに「色戻し」をかけたもの（広い範囲の色だけ元の絵に合わせる。線の鋭さはそのまま）
出力: work/s1/base/compare/cmp_<部位>.png（上段 src_lanczos, v3_x2, x4_lanczos／下段 x4_box, v3_cc, x4_box_cc）と、標準出力に数字。
数字の意味:
  忠実度 = 候補を1/2に戻して元の絵と比べた平均絶対差（小さいほど元の絵どおり）
  色ずれ = 同じ比較の符号つき平均（R,G,B）。0から離れると色が変わっている
  鋭さ   = 輝度の勾配の99パーセンタイル（大きいほど線が立っている）
"""
import os
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ni

UP = "work/s1/upscale/"
OUT = "work/s1/base/compare/"
NAME = "original"
# 部位（元の絵 1024x1536 の座標）と、比較画像での拡大率（2倍画像に対する倍率）
REGIONS = {
    "eye_L": ((395, 372, 485, 432), 3),
    "eye_R": ((578, 348, 672, 410), 3),
    "glasses_bridge": ((470, 365, 600, 450), 2),
    "glasses_rim_R": ((640, 340, 730, 470), 3),
    "bangs": ((430, 270, 610, 400), 2),
    "fine_hair": ((690, 120, 830, 300), 2),
    "chick_face": ((430, 1030, 660, 1150), 2),
    "chick_foot": ((420, 1230, 640, 1320), 2),
    "sweater": ((150, 880, 380, 1100), 2),
    "mouth_chin": ((470, 490, 620, 620), 2),
    "hair_texture": ((345, 325, 405, 385), 4),
    "ear_line_R": ((690, 435, 745, 480), 4),
    "hair_tip": ((760, 130, 830, 190), 4),
}


CC_SIGMA = 8  # 色戻しのぼかし幅（2倍画像のpx）。これより広い範囲の色を元の絵に合わせる


def color_restore(cand, ref, sigma=CC_SIGMA):
    """候補の細部はそのままに、ぼかして見える広い範囲の色だけを ref（元の絵のLanczos2倍）に合わせる。"""
    c, r = np.asarray(cand, np.float32), np.asarray(ref, np.float32)
    low = ni.gaussian_filter(r - c, (sigma, sigma, 0))
    return Image.fromarray(np.clip(c + low + 0.5, 0, 255).astype(np.uint8))


def candidates(name=NAME):
    src = Image.open(f"{UP}{name}_src.png").convert("RGB")
    x4 = Image.open(f"{UP}{name}_realesrgan-x4plus-anime_x4.png").convert("RGB")
    size = (src.width * 2, src.height * 2)
    c = {
        "src_lanczos": src.resize(size, Image.LANCZOS),
        "v3_x2": Image.open(f"{UP}{name}_realesr-animevideov3_x2.png").convert("RGB"),
        "x4_lanczos": x4.resize(size, Image.LANCZOS),
        "x4_box": x4.resize(size, Image.BOX),
    }
    c["v3_cc"] = color_restore(c["v3_x2"], c["src_lanczos"])
    c["x4_box_cc"] = color_restore(c["x4_box"], c["src_lanczos"])
    return src, c


def luma(a):
    return a[..., 0] * 0.299 + a[..., 1] * 0.587 + a[..., 2] * 0.114


def sharp(a):
    gy, gx = np.gradient(luma(a))
    return np.percentile(np.hypot(gx, gy), 99)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    src, cands = candidates()
    s = np.asarray(src, float)
    for rname, ((x0, y0, x1, y1), z) in REGIONS.items():
        box2 = (x0 * 2, y0 * 2, x1 * 2, y1 * 2)
        w, h = (x1 - x0) * 2 * z, (y1 - y0) * 2 * z
        sheet = Image.new("RGB", (w * 3 + 8, (h + 16) * 2), "white")
        d = ImageDraw.Draw(sheet)
        print(f"[{rname}] {x0},{y0}-{x1},{y1}")
        for i, (cname, im) in enumerate(cands.items()):
            crop = im.crop(box2)
            px, py = (i % 3) * (w + 4), (i // 3) * (h + 16)
            sheet.paste(crop.resize((w, h), Image.NEAREST), (px, py + 16))
            d.text((px + 2, py + 2), cname, fill="black")
            back = np.asarray(crop.resize((x1 - x0, y1 - y0), Image.BOX), float)
            diff = back - s[y0:y1, x0:x1]
            sh = diff.mean((0, 1))
            print(f"  {cname:12s} 忠実度 {np.abs(diff).mean():5.2f}  色ずれ ({sh[0]:+.2f},{sh[1]:+.2f},{sh[2]:+.2f})"
                  f"  鋭さ {sharp(np.asarray(crop, float)):5.1f}")
        sheet.save(f"{OUT}cmp_{rname}.png")
