"""See-through の PSD（または同じ名前の付け方の PSD。psd2live の作例も同じ）から、部位ごとの形を元の絵の座標で取り出す。
See-through は、絵に余白を足して正方形にしてから縮める。その逆をたどって元の絵に重ねる。"""
import re

import numpy as np
from PIL import Image
from psd_tools import PSDImage

ALIASES = {"mouth close": "mouth", "mouth open": None}     # kirishima-mio: the closed mouth is the mouth line


def base_name(name):
    """'eyewhite-l' -> 'eyewhite', 'neckwear 2' -> 'neckwear'. None for layers this tool must not use."""
    n = re.sub(r"\s+", " ", name.strip().lower())
    n = re.sub(r"[-_ ](l|r)$", "", n)
    n = re.sub(r" \d+$", "", n)
    return ALIASES.get(n, n)


def fit(psd_size, image_size):
    """(s, ox, oy): picture x = psd x * s - ox (same for y). The picture sits in the middle of the PSD, scaled to fit."""
    (sw, sh), (w, h) = psd_size, image_size
    s = max(w, h) / max(sw, sh)
    return s, (sw * s - w) / 2, (sh * s - h) / 2


def _to_picture(a, psd_size, image_size):
    s, ox, oy = fit(psd_size, image_size)
    if s == 1 and ox == 0 and oy == 0:
        return a
    big = Image.fromarray(a).resize((round(psd_size[0] * s), round(psd_size[1] * s)), Image.BILINEAR)
    return np.asarray(big.crop((round(ox), round(oy), round(ox) + image_size[0], round(oy) + image_size[1])))


def _pixel_layers(path):
    """(PSD size, [(name, RGBA on the whole PSD canvas)]) bottom to top; groups and hidden layers left out."""
    psd = PSDImage.open(path)
    sw, sh = psd.size
    out = []
    for l in psd.descendants():
        if l.is_group() or not l.visible:
            continue
        im = l.topil()
        if im is None:
            continue
        a = np.zeros((sh, sw, 4), np.uint8)
        x0, y0 = l.left, l.top
        px = np.asarray(im.convert("RGBA"))
        ys, xs = slice(max(y0, 0), min(y0 + px.shape[0], sh)), slice(max(x0, 0), min(x0 + px.shape[1], sw))
        a[ys, xs] = px[ys.start - y0:ys.stop - y0, xs.start - x0:xs.stop - x0]
        out.append((l.name, a))
    return (sw, sh), out


def load(path, image_size):
    """{base name: alpha (H, W) uint8} in the picture's coordinates. Left and right layers are merged."""
    size, layers = _pixel_layers(path)
    out = {}
    for name, a in layers:
        n = base_name(name)
        if n is not None:
            out[n] = np.maximum(out[n], a[..., 3]) if n in out else a[..., 3]
    return {n: _to_picture(a, size, image_size) for n, a in out.items()}


def load_layers(path, image_size):
    """[(name, RGBA (H, W, 4) uint8)] bottom to top, in the picture's coordinates, names as they are in the PSD."""
    size, layers = _pixel_layers(path)
    return [(name, _to_picture(a, size, image_size)) for name, a in layers]


def composite(path):
    """The PSD as one picture (RGB), for when the original picture is not given."""
    return np.asarray(PSDImage.open(path).composite(force=True).convert("RGB"))
