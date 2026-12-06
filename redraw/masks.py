"""描き直す範囲（マスク）を、See-through の部位の形から作る。どれも (mask, keep, note) を返す。
mask は描き直す所、keep は塗ってはいけない所（ガイドに青で出す）。作れないときは mask が None で、note に理由。
大きさは顔の幅に合わせる（作例 5 体と、今回のキャラの手作りのマスクに合わせた値）。"""
import numpy as np
from scipy import ndimage


def _b(L, name):
    a = L.get(name)
    if a is None:
        return np.zeros(next(iter(L.values())).shape, bool)
    return a if a.dtype == bool else a > 127


def _width(m):
    xs = np.nonzero(m.any(0))[0]
    return float(xs[-1] - xs[0] + 1) if len(xs) else 0.0


def grow(m, r):
    """m widened by r px (round)."""
    return ndimage.distance_transform_edt(~m) <= r if m.any() else m.copy()


def _eyes(L):
    return _b(L, "eyewhite") | _b(L, "irides") | _b(L, "eyelash")


def eyes(L):
    """閉じ目：両目をまとめて。眉は塗らない。"""
    e = _eyes(L)
    if e.sum() < 30:
        return None, None, "目のレイヤー（eyewhite・irides・eyelash）が無いので、閉じ目は作りません"
    fw = _width(_b(L, "face")) or _width(e) / 0.6
    m = ndimage.binary_fill_holes(grow(e, max(10.0, 0.04 * fw)))   # wider than the part's soft edge (6 px): no old lashes show
    keep = grow(_b(L, "eyebrow"), 3)
    return m & ~keep, keep, ""


def mouth(L):
    """口：閉じた口の線を中心にした横長の楕円。下は口からあごまでの 3 分の 2。鼻とあごの線は塗らない。"""
    f, mo = _b(L, "face"), _b(L, "mouth")
    if mo.sum() < 10:
        return None, None, "口のレイヤー（mouth）が無いので、口は作りません"
    if not f.any():
        return None, None, "顔のレイヤー（face）が無いので、口は作りません"
    ys, xs = np.nonzero(mo)
    cx, cy, mw = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2, xs.max() - xs.min() + 1
    fw = _width(f)
    col = np.nonzero(f[:, int(round(cx))])[0]
    d = max((col.max() if len(col) else cy + mw) - cy, 4)       # mouth line to chin
    top, bot = cy - 0.3 * d, cy + 0.67 * d
    rx, ry, ecy = max(0.66 * mw, 0.12 * fw), (bot - top) / 2, (top + bot) / 2
    yy, xx = np.mgrid[:f.shape[0], :f.shape[1]]
    m = (((xx - cx) / rx) ** 2 + ((yy - ecy) / ry) ** 2 <= 1) | grow(mo, max(10.0, 0.03 * fw))   # the old line's tips too
    m &= ndimage.distance_transform_edt(f) >= max(3.0, 0.03 * fw)    # off the jaw line
    keep = grow(_b(L, "nose"), 4)
    return m & ~keep, keep, ""


def forehead(L):
    """前髪の下のおでこ：顔にかかっている前髪を、生え際のあたり（眉の上、顔の幅の 4 分の 1）から目のすぐ下まで。
    頭のてっぺんの髪は塗らない（塗ると、おでこが大きく描かれる）。耳とメガネのつるも塗らない。"""
    f, h = _b(L, "face"), _b(L, "front hair")
    over = h & f
    if not f.any() or over.sum() < 0.01 * f.sum():
        return None, None, "前髪が顔にかかっていないので、おでこは作りません"
    e = _eyes(L)
    if e.any():
        ys = np.nonzero(e.any(1))[0]
        ylim = ys.max() + 0.25 * (ys.max() - ys.min() + 1)
    else:
        ys = np.nonzero(f.any(1))[0]
        ylim = ys.min() + 0.5 * (ys.max() - ys.min())
    fw = _width(f)
    brow = _b(L, "eyebrow")
    top = (np.nonzero(brow.any(1))[0].min() - 0.25 * fw if brow.any()
           else np.nonzero(e.any(1))[0].min() - 0.35 * fw if e.any() else 0)
    m = grow(over, 4) & grow(f, 6)
    m[int(ylim) + 1:] = False
    m[:max(int(top), 0)] = False
    keep = grow(_b(L, "ears"), 4) | grow(_b(L, "eyewear") & ~f, 4)
    m &= ~keep
    lab, n = ndimage.label(m)
    if n > 1:                                                         # drop crumbs
        sizes = ndimage.sum(m, lab, range(1, n + 1))
        m = np.isin(lab, 1 + np.nonzero(sizes >= 0.002 * f.sum())[0])
    return m, keep, ""


MAKERS = {"eyes": eyes, "mouth": mouth, "forehead": forehead}
