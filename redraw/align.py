"""描き直した絵を取り込む：大きさをそろえる → ずれを測って戻す → 肌の色の差を打ち消す → マスクの中だけを切り出す。
切り出したパーツは、マスクの外が透明（元の絵の画素はそのまま使われる）。"""
import numpy as np
from PIL import Image
from scipy import ndimage

from .masks import grow

LUMA = np.array([0.299, 0.587, 0.114])
SEARCH = 24          # px. Farther than this is not "a little off": the picture itself was redrawn
MAX_RESID = 10.0     # mean grey difference far from the mask once lined up; above it the picture itself changed
MAX_DRIFT = 2        # px between the shift next to the mask and far from it; more means it was redrawn, not moved
MAX_COLOR = 15.0     # the largest skin colour difference still corrected; beyond it the hair and lines drift too (teal hair)
FEATHER = 6          # px of soft edge inside the mask


def gray(a):
    return a[..., :3] @ LUMA


def translate(a, dx, dy):
    """out[y, x] = a[y + dy, x + dx]; the edges repeat."""
    H, W = a.shape[:2]
    return a[np.clip(np.arange(H) + dy, 0, H - 1)][:, np.clip(np.arange(W) + dx, 0, W - 1)]


def ring(mask, inner, outer, border=SEARCH):
    """The pixels inner..outer px outside the mask, away from the picture's edges."""
    H, W = mask.shape
    r = grow(mask, outer) & ~grow(mask, inner)
    r[:border] = r[H - border:] = False
    r[:, :border] = r[:, W - border:] = False
    return r


def find_shift(base, red, mask, search=SEARCH, inner=16, outer=64):
    """(dx, dy, residual): red[y + dy, x + dx] matches base[y, x] in the ring inner..outer px outside the mask.
    Coarse search on blurred pictures every 2 px, then every px nearby."""
    r = ring(mask, inner, outer, search)
    if r.sum() < 100:
        r = ring(mask, inner, 10 ** 6, search)
    ys, xs = np.nonzero(r)
    g0, g1 = gray(base), gray(red)
    b0, b1 = ndimage.gaussian_filter(g0, 2), ndimage.gaussian_filter(g1, 2)

    def cost(a0, a1, dx, dy, k):
        y, x = ys[::k], xs[::k]
        return float(np.abs(a0[y, x] - a1[y + dy, x + dx]).mean())

    k = max(1, len(ys) // 20000)
    _, bx, by = min((cost(b0, b1, dx, dy, k), dx, dy)
                    for dy in range(-search, search + 1, 2) for dx in range(-search, search + 1, 2))
    near = lambda v: range(max(v - 3, -search), min(v + 3, search) + 1)
    c, bx, by = min((cost(g0, g1, dx, dy, 1), dx, dy) for dy in near(by) for dx in near(bx))
    return bx, by, c


def skin_offset(base, red, mask, face, near=80):
    """What to add to the redrawn picture so that its skin matches the original skin around the mask (RGB).
    0 when there is no skin to compare (the redrawn skin is taken 12 px or more inside the mask)."""
    zone = grow(mask, near) & ~grow(mask, 16) & face
    if zone.sum() < 200:
        return np.zeros(3)
    c = base[zone][:, :3]
    ref = np.median(c[np.linalg.norm(c - np.median(c, 0), axis=1) < 25], 0)
    s = red[ndimage.distance_transform_edt(mask) > 12][:, :3]
    s = s[np.linalg.norm(s - ref, axis=1) < 40]
    if len(s) < 200:
        return np.zeros(3)
    return ref - np.median(s, 0)


def cut(img, mask, feather=FEATHER):
    """RGBA: the picture inside the mask, transparent outside, with a soft edge `feather` px wide inside the mask."""
    a = np.clip(ndimage.distance_transform_edt(mask) / feather, 0, 1)
    return np.dstack([img[..., :3], 255 * a]).round().clip(0, 255).astype(np.uint8)


def import_one(base, red, mask, face):
    """base, red: RGB float arrays; mask, face: bool (H, W). Returns a dict: dx, dy, resid, offset, fixed (the redrawn
    picture lined up and colour-corrected), part (RGBA uint8), refused (None, or the reason in Japanese)."""
    H, W = mask.shape
    r = {"dx": 0, "dy": 0, "resid": None, "offset": np.zeros(3), "fixed": None, "part": None, "refused": None}
    red = np.asarray(red, float)[..., :3]
    if red.shape[:2] != (H, W):
        h, w = red.shape[:2]
        if abs(w / h - W / H) > 0.01 * W / H:
            r["refused"] = (f"絵の縦横の比が元の絵と違います（{w}×{h}、元は {W}×{H}）。"
                            "PixAI で大きさや切り抜きを変えずに保存してください")
            return r
        red = np.asarray(Image.fromarray(red.round().clip(0, 255).astype(np.uint8)).resize((W, H), Image.LANCZOS), float)
    dx, dy, resid = find_shift(base, red, mask)                   # next to the mask: where the part must line up
    drift = 0
    if ring(mask, 120, 240).sum() >= 2000:                          # far from it: the same picture, only moved?
        fx, fy, resid = find_shift(base, red, mask, inner=120, outer=240)
        drift = max(abs(fx - dx), abs(fy - dy))
    r.update(dx=dx, dy=dy, resid=resid)
    if max(abs(dx), abs(dy)) >= SEARCH or drift > MAX_DRIFT or resid > MAX_RESID:
        r["refused"] = ("塗った所の外まで絵が変わっています（髪型や顔の位置まで描き直されたようです）。"
                        "PixAI の「リペイント」で、塗った所だけを描き直してください")
        return r
    fixed = translate(red, dx, dy)
    off = skin_offset(base, fixed, mask, face)
    r["offset"] = off
    if np.abs(off).max() > MAX_COLOR:
        r["refused"] = ("肌の色が元の絵と違いすぎます（赤 {:+.0f}・緑 {:+.0f}・青 {:+.0f}）。"
                        "描き直してください（PixAI なら「元画像の色味に合わせる」をオンに。自動の描き直しなら、もう 1 枚）").format(*(-off))
        return r
    r["fixed"] = np.clip(fixed + off, 0, 255)
    r["part"] = cut(r["fixed"], mask)
    return r
