"""See-through のレイヤーと描き直したパーツを、psd2live がそのまま読める PSD にまとめる。
- 元の絵の大きさで作り、見えている画素の色を元の絵に寄せる（ぼけと色のずれだけ。位置のずれた部位は直さない）。
- 左右は名前で分ける。psd2live の左右はキャラから見た側なので、画面の左が「-r」、右が「-l」。
- 閉じ目は「eye close」、開いた口（あ）は「mouth open」、元の口は「mouth close」。どちらも肌を抜いて絵だけにする。
- おでこは、顔のレイヤーの前髪に隠れた肌だけを描き直した絵にする。"""
import re

import numpy as np
from scipy import ndimage

from .layers import base_name
from .masks import grow

SIDED = ("ears", "eyewhite", "irides", "eyelash", "eyebrow", "eye close")
EYES = ("eyewhite", "irides", "eyelash")
SOLID = 0.5         # the topmost layer at least this opaque takes the colour fix
FIX_LO, FIX_HI = 32, 64   # colour error fixed in full / not at all (max channel)
SHOWN = 0.5         # the character covers at least this much of the pixel: its colours are fixed to the picture
SKIN_LO, SKIN_HI = 12, 40   # max channel difference from the skin: below LO it is skin, above HI it is the drawing


def _a(rgba):
    return rgba[..., 3] / 255.0


def _find(layers, base):
    return [i for i, (n, _) in enumerate(layers) if base_name(n) == base]


def reproject(layers, picture):
    """Colours fixed so that the layers drawn over the picture's background give the picture itself: See-through works
    on a smaller copy of the picture, so its colours are soft and a little off. At each pixel only the topmost layer
    that is at least SOLID opaque takes the fix, and only small errors are fixed: a large one is a part See-through put
    a few px elsewhere (a glasses rim, an iris), and fixing it would paint that part into the layer under it, where it
    shows as a ghost when the head turns. Faint pixels (lenses, wisps of hair) and mostly-background pixels keep
    See-through's colours."""
    P = picture.astype(np.float32)
    T = np.ones(P.shape[:2], np.float32)                       # what still shows through from below
    C = np.zeros_like(P)
    top = np.full(P.shape[:2], -1)
    wtop = np.zeros(P.shape[:2], np.float32)
    for i in reversed(range(len(layers))):
        rgba = layers[i][1]
        a = rgba[..., 3].astype(np.float32) / 255
        w = a * T
        new = (top < 0) & (a >= SOLID)
        top[new], wtop[new] = i, w[new]
        C += w[..., None] * rgba[..., :3]
        T *= 1 - a
    bg = np.median(P[T > 0.98], 0) if (T > 0.98).sum() > 100 else np.full(3, 255.0)
    r = P - C - T[..., None] * bg
    k = np.clip((FIX_HI - np.abs(r).max(-1)) / (FIX_HI - FIX_LO), 0, 1) * (T <= 1 - SHOWN) * (wtop > 0.1)
    d = (k / np.maximum(wtop, 1e-6))[..., None] * r
    out = []
    for i, (name, rgba) in enumerate(layers):
        rgba = rgba.copy()
        m = top == i
        rgba[m, :3] = np.clip(np.round(rgba[m, :3] + d[m]), 0, 255)
        out.append((name, rgba))
    return out


def eyes_in_order(layers):
    """Irides right above the eye whites, as psd2live and its samples have them. See-through puts them under the
    whites; then the picture's iris was fixed into the whites and showed twice when the eyes moved."""
    wi, ii = _find(layers, "eyewhite"), _find(layers, "irides")
    if not wi or not ii or min(ii) > max(wi):
        return layers
    irides = [layers[i] for i in ii]
    rest = [L for i, L in enumerate(layers) if i not in ii]
    at = max(_find(rest, "eyewhite")) + 1
    return rest[:at] + irides + rest[at:]


def split_sides(base, rgba, mid):
    """[(base-r, …), (base-l, …)]: each connected piece goes whole to the side its centre is on. Screen left is the
    character's right ("-r"). A side with nothing on it is left out."""
    lab, n = ndimage.label(ndimage.binary_dilation(rgba[..., 3] > 0, iterations=3))   # lash fragments stay together
    if n == 0:
        return []
    xs = ndimage.center_of_mass(rgba[..., 3].astype(float), lab, range(1, n + 1))
    right = np.isin(lab, [i + 1 for i, (_, x) in enumerate(xs) if x < mid])
    out = []
    for side, m in (("r", right), ("l", ~right)):
        part = rgba.copy()
        part[~m] = 0
        if part[..., 3].any():
            out.append((f"{base}-{side}", part))
    return out


def matte(part, skin, hide=None, dark=False):
    """The part's own drawing without the skin it was drawn on: transparent where it is the skin's colour, opaque where
    it differs by SKIN_HI or more (dark: only where it is darker; lashes are, glare on the lenses is not). hide (0-1):
    left out (hair and glasses baked into the redrawn picture). Specks away from the drawing are dropped."""
    diff = skin[..., :3].astype(float) - part[..., :3]
    d = (np.maximum(diff, 0) if dark else np.abs(diff)).max(-1)
    a = np.clip((d - SKIN_LO) / (SKIN_HI - SKIN_LO), 0, 1) * _a(part)
    if hide is not None:
        a *= 1 - hide
    lab, n = ndimage.label(a > 0.05)
    if n > 1:
        size = ndimage.sum(a, lab, range(1, n + 1))
        a[~np.isin(lab, 1 + np.nonzero(size >= 0.05 * size.max())[0])] = 0
    out = part.copy()
    out[..., 3] = np.round(a * 255)
    return out


def _cover(layers, bases):
    c = np.zeros(layers[0][1].shape[:2])
    for n, rgba in layers:
        if base_name(n) in bases:
            c += _a(rgba) * (1 - c)
    return c


def assemble(layers, parts, picture):
    """layers: See-through's [(name, RGBA)] in the picture's coordinates, bottom to top. parts: {"eyes" / "mouth" /
    "forehead": RGBA} from the redraw import (the mouth is あ). Returns the layers for psd2live, bottom to top."""
    layers = reproject(eyes_in_order(layers), picture)
    face = _find(layers, "face")
    skin = layers[face[0]][1] if face else None
    if skin is not None and "forehead" in parts:
        p = parts["forehead"]
        others = _cover(layers, ("eyebrow", "eyewear", "nose") + EYES) > 0
        w = _a(p) * _cover(layers, ("front hair",)) * ~grow(others, 3) * _a(skin)
        skin = skin.copy()
        skin[..., :3] = np.round(skin[..., :3] * (1 - w[..., None]) + p[..., :3] * w[..., None])
        layers[face[0]] = (layers[face[0]][0], skin)
    if skin is not None and "eyes" in parts and _find(layers, "eyelash") + _find(layers, "eyewhite"):
        at = max(i for b in EYES for i in _find(layers, b)) + 1
        eyes = _cover(layers, EYES) > 0.1
        ys = np.nonzero(eyes.any(1))[0]
        # PixAI redraws the hair and the glasses a few px off: leave out a little more than they cover, and keep only
        # what is near the open eyes (the closed lash line is drawn inside them)
        hide = np.maximum(_cover(layers, ("front hair",)), grow(_cover(layers, ("front hair",)) > 0.5, 2))
        hide = np.maximum(hide, grow(_cover(layers, ("eyewear",)) > 0.5, 3))
        hide[~grow(eyes, max(4.0, 0.25 * (ys.max() - ys.min() + 1)))] = 1
        layers.insert(at, ("eye close", matte(parts["eyes"], skin, hide, dark=True)))
    if skin is not None and "mouth" in parts:
        m = _find(layers, "mouth")
        at = m[-1] + 1 if m else face[0] + 1
        for i in m:
            if layers[i][0].strip().lower() == "mouth":        # See-through's closed mouth ("mouth close" stays as it is)
                layers[i] = ("mouth close", layers[i][1])
        layers.insert(at, ("mouth open", matte(parts["mouth"], skin, _cover(layers, ("front hair",)))))
    nose, f = (_find(layers, b) for b in ("nose", "face"))
    ref = layers[(nose or f or [0])[0]][1][..., 3].astype(float)
    mid = ndimage.center_of_mass(ref)[1] if ref.any() else picture.shape[1] / 2
    out = []
    for name, rgba in layers:
        sided = re.search(r"[-_ ](l|r)$", name.strip().lower())
        out += split_sides(name, rgba, mid) if base_name(name) in SIDED and not sided else [(name, rgba)]
    return out


def save_psd(layers, path):
    """An RGB 8-bit PSD, bottom to top, each layer cut to what it draws. Empty layers are left out.
    Names must be ASCII (psd-tools writes only the legacy name field); See-through and psd2live names are."""
    from psd_tools import PSDImage
    h, w = layers[0][1].shape[:2]
    psd = PSDImage.new("RGB", (w, h))
    for name, rgba in layers:
        ys, xs = np.nonzero(rgba[..., 3])
        if not len(ys):
            continue
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        psd.create_pixel_layer_from_array(np.ascontiguousarray(rgba[y0:y1, x0:x1]), name=name, top=int(y0), left=int(x0))
    psd.save(str(path))
