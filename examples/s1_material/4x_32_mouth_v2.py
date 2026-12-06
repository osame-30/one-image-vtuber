"""Generate the maximum A drawing and both upper dental rows in base_2x coordinates.

From the project root in PowerShell:
  python -B examples/s1_material/4x_32_mouth_v2.py
4x_90 also runs this step before assembly. The immutable closed-mouth extraction
and base_2x are the only drawing inputs. The two upper teeth PNGs share one crop.
"""
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
from scipy.spatial import cKDTree


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "work/s1/parts_body"
SOURCE = ROOT / "work/s1/base/base_2x.png"
CLOSED_SOURCE = OUT / "_work/mouth_redraw_input"
BOX = (960, 1006, 1212, 1146)
WIDTH, HEIGHT = BOX[2] - BOX[0], BOX[3] - BOX[1]
SS = 8
UPPER_RISE = 13.5
LOWEST_Y = 1124


def ease(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def mix(a, b, t):
    a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
    return a + (b - a) * t[..., None]


def closed_source():
    meta = json.loads((CLOSED_SOURCE / "_meta.json").read_text())["mouth_close"]
    xy = np.array([meta["left"], meta["top"]])
    with Image.open(CLOSED_SOURCE / "mouth_close.png") as im, Image.open(SOURCE) as base:
        original = np.array(im.convert("RGBA"))
        rgb = np.array(base.crop((*xy, *(xy + im.size))).convert("RGB"))

    # A distance ridge finds the centres of the two round ink pools, independently
    # of the skin-coloured pixels in the old extraction and the tilt of the smile.
    ink = (rgb[..., 1] < 80) & (original[..., 3] >= 200)
    depth = ndimage.distance_transform_edt(ink)
    yy, xx = np.indices(ink.shape)
    ink_x = xx[ink]
    corners = []
    for end in (xx <= ink_x.min() + 18, xx >= ink_x.max() - 18):
        core = end & (depth >= depth[end].max() - .5)
        centre = np.average(np.stack((xx[core], yy[core]), axis=1), axis=0, weights=depth[core])
        corners.append(xy + np.rint(centre).astype(int))
    return xy, original, rgb, np.array(corners)


def clean_closed(original, rgb, xy):
    # The face subtraction left a stippled matte next to the original ink.
    # Read undisturbed skin on either side of the smile to distinguish the
    # natural warm lip glaze from those skin-coloured specks.
    alpha = original[..., 3]
    ink = (rgb[..., 1] < 190) & (alpha >= 192)
    h, w = alpha.shape
    x = np.arange(w)
    columns = x[ink.any(axis=0)]
    ridge = ndimage.gaussian_filter1d(np.interp(x, columns, rgb[..., 1].argmin(axis=0)[columns]), 1.3)
    with Image.open(SOURCE) as base:
        strip = np.array(base.crop((xy[0], xy[1]-32, xy[0]+w, xy[1]+h+32)).convert("RGB"))
    row = np.rint(ridge).astype(int)+32
    above = np.median(np.stack([strip[row-k, x] for k in range(9, 17)]), axis=0)
    below = np.median(np.stack([strip[row+k, x] for k in range(21, 28)]), axis=0)
    along = np.clip((np.arange(h)[:, None]-ridge+12)/36, 0, 1)
    skin = mix(above, below, along)
    source = rgb.astype(np.float32)
    redness = (source[..., 0]-source[..., 1]) - (skin[..., 0]-skin[..., 1])
    signal = ndimage.gaussian_filter(np.maximum(skin[..., 1]-source[..., 1], .8*redness), .65)
    distance = ndimage.distance_transform_edt(~ink)
    coverage = ease((signal-2.2)/18.5) * (1-ease((distance-4)/11))
    coverage *= ease(ndimage.gaussian_filter(alpha.astype(float)/255, 1.4)/.36)
    cleaned = np.dstack((rgb, np.rint(255*coverage).astype(np.uint8)))
    cleaned[ink] = original[ink]
    cleaned[cleaned[..., 3] == 0] = 0
    assert np.array_equal(cleaned[ink], original[ink])
    return cleaned


class Mouth:
    """u follows the measured corner chord; v points toward the chin."""

    def __init__(self, corners):
        delta = corners[1] - corners[0]
        self.radius = np.linalg.norm(delta) / 2
        self.centre = corners.mean(axis=0)
        self.tangent = delta / (2 * self.radius)
        self.normal = np.array([-self.tangent[1], self.tangent[0]])
        # Find the deepest smooth ellipse compatible with the absolute bound,
        # accounting for the face tilt, the lower ink radius and pixel coverage.
        q = np.cos(np.linspace(.0001, np.pi - .0001, 2049))
        budget = LOWEST_Y + .4 - self.centre[1] - q*self.radius*self.tangent[1]
        budget -= self.lower_width(q) / 2
        self.depth = min(100., float(np.min(budget / (self.normal[1] * self.belly(q)))))

    @staticmethod
    def belly(q):
        # Cut the ellipse slightly below its equator so the sides enter the
        # shared corners at a slight slant. Its chin remains broad and round.
        cut = .34
        return np.maximum(0., (np.sqrt(np.maximum(0., 1-(1-cut*cut)*np.abs(q)**2.18))-cut)/(1-cut))

    @staticmethod
    def lower_width(q):
        return 2.05 + 1.75 * np.maximum(0., 1 - q*q)**.85

    @staticmethod
    def upper(q):
        return -UPPER_RISE * (1 - q*q)

    def screen(self, u, v):
        return self.centre + np.asarray(u)[..., None]*self.tangent + np.asarray(v)[..., None]*self.normal

    def grid(self, sampling):
        x = BOX[0] - .5 + (np.arange(WIDTH*sampling, dtype=np.float32) + .5) / sampling
        y = BOX[1] - .5 + (np.arange(HEIGHT*sampling, dtype=np.float32) + .5) / sampling
        x, y = x[None, :] - np.float32(self.centre[0]), y[:, None] - np.float32(self.centre[1])
        tx, ty = self.tangent.astype(np.float32)
        return x*tx + y*ty, -x*ty + y*tx


def polygon_alpha(points, caps=()):
    im = Image.new("L", (WIDTH*SS, HEIGHT*SS))
    draw = ImageDraw.Draw(im)
    p = (points - BOX[:2] + .5)*SS - .5
    draw.polygon([tuple(v) for v in np.rint(p).astype(int)], fill=255)
    for centre, radius in caps:
        c = (centre - BOX[:2] + .5)*SS - .5
        draw.ellipse((*np.rint(c-radius*SS), *np.rint(c+radius*SS)), fill=255)
    return np.array(im.resize((WIDTH, HEIGHT), Image.Resampling.BOX))


def stroke(points, width):
    direction = np.gradient(points, axis=0)
    normals = np.column_stack((-direction[:, 1], direction[:, 0]))
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    r = width[:, None] / 2
    # Identical round caps on both strokes leave a single joined corner.
    caps = [(points[i], float(r[i, 0])) for i in (0, -1)]
    alpha = polygon_alpha(np.vstack((points + normals*r, (points - normals*r)[::-1])), caps)
    return alpha, normals


def ink_colours(mouth, corners, xy, rgb, original, lower):
    # Sample actual ink along the closed smile. Its nearly skin-coloured break
    # at rest is too light for the outline of an open cavity. Sample the
    # adjacent warm half-tones there. Each final RGB is an actual base_2x pixel.
    source_x = [0, .18, .30 if lower else .28, .69, .84, 1]
    positions = [0, .21, .53, .73, .86, 1]
    luma = rgb @ np.array([.21, .72, .07])
    knots = []
    for f in source_x:
        col = round(corners[0, 0] + f*(corners[1, 0]-corners[0, 0])) - xy[0]
        row = np.where(original[:, col, 3] >= 200, luma[:, col], np.inf).argmin()
        knots.append(rgb[row, col])
    knots = np.array(knots)
    u, _ = mouth.grid(1)
    t = (u/mouth.radius + 1) / 2
    target = np.stack([np.interp(t, positions, channel) for channel in knots.T], axis=-1)
    donors = np.unique(rgb[(original[..., 3] >= 200) & (rgb[..., 1] <= 130)], axis=0)
    _, index = cKDTree(donors).query(target)
    return donors[index]


def covered_rgba(mask, colour):
    """Average colour over covered subsamples only, including hairline fang edges."""
    y, x = np.nonzero(mask)
    i = (y//SS)*WIDTH + x//SS
    count = np.bincount(i, minlength=WIDTH*HEIGHT)
    samples = colour(y, x)
    rgba = np.zeros((WIDTH*HEIGHT, 4), np.uint8)
    for c in range(3):
        total = np.bincount(i, weights=samples[:, c], minlength=count.size)
        rgba[:, c] = np.rint(total/np.maximum(count, 1)).clip(0, 255)
    rgba[:, 3] = np.rint(count * (255 / SS**2))
    return rgba.reshape(HEIGHT, WIDTH, 4)


def dental_row(mouth, u, v, *, lower=False, fang=False):
    q = u / mouth.radius
    if lower:
        half = .60 * mouth.radius
        centre = mouth.depth * mouth.belly(q) - 5.7
        cap = np.sqrt(1 - np.clip((np.abs(u)-half+3)/3, 0, 1)**2)
        top, edge = centre-4*cap, centre+4*cap
        mask = (np.abs(u) < half) & (v >= top) & (v <= edge)
    else:
        top = mouth.upper(q) - .25
        # Slight scallops on the incisal edge, with no dividing grid.
        edge = top + 13.0
        for join in (-.52, -.255, .012, .275, .54):
            edge = edge - .40*np.exp(-((u-join*mouth.radius)/1.55)**2)
        fang_base = edge
        fang_side = (u - .65*mouth.radius) / 4
        if fang:
            edge = fang_base + 9*np.maximum(0, 1-np.abs(fang_side))
        mask = (np.abs(u) <= mouth.radius+6) & (v >= top) & (v <= edge)

    def colour(y, x):
        margin = edge[y, x] - v[y, x]
        shade = 1 - ease(margin / 3)
        teeth = mix((246, 240, 236), (225, 214, 210), shade)
        teeth -= ease((np.abs(q[y, x])-.72)/.32)[:, None] * np.array([6., 8., 9.])
        if fang:
            # A soft, subpixel warm-grey rim only on the descending flanks.
            distance = margin / np.hypot(1., 9/4)
            rim = (np.abs(fang_side[y, x]) < 1) * (1-ease(distance/.8))
            rim *= ease((v[y, x]-fang_base[y, x]+1.3)/1.7)
            inside = rim > 0
            teeth[inside] = mix(teeth[inside], (173, 154, 147), rim[inside])
        return teeth

    return covered_rgba(mask, colour)


def tongue(mouth, u, v):
    z = u / (.70*mouth.radius)
    side = np.sqrt(np.maximum(0, 1-z*z))
    equator = .84*mouth.depth
    crest = -UPPER_RISE + .55*(mouth.depth+UPPER_RISE)
    notch = 4.5*np.exp(-((z+.035)/.22)**2)
    top = equator - (equator-crest+2.0-notch-.9*z)*side
    bottom = equator + (mouth.depth+10-equator)*side
    mask = (np.abs(z) < 1) & (v >= top) & (v <= bottom)

    def colour(y, x):
        t = v[y, x] - top[y, x]
        zz = z[y, x]
        volume = np.exp(-((zz-.04)/.92)**2 - ((v[y, x]-crest-18)/34)**2)
        flesh = mix((214, 127, 116), (224, 138, 126), volume)
        groove = 2.3*np.exp(-((zz+.035)/.17)**2-t/9)
        return mix((196, 108, 98), flesh-groove[:, None], ease(t/5.5))

    return covered_rgba(mask, colour)


def make_open(mouth, corners, xy, rgb, original):
    q = -np.cos(np.linspace(0, np.pi, 1401))
    upper = mouth.screen(q*mouth.radius, mouth.upper(q))
    lower = mouth.screen(q*mouth.radius, mouth.depth*mouth.belly(q))
    upper[[0, -1]] = lower[[0, -1]] = corners
    uw, lw = 2.05 + .95*(1-q*q)**.55, mouth.lower_width(q)
    ua, un = stroke(upper, uw)
    la, ln = stroke(lower, lw)
    # Underlap the ink by 0.8 px. This hides the mask's binary edge under the
    # antialiased strokes without crossing either exterior outline.
    top = upper + un*(uw[:, None]/2-.8)
    bottom = lower - ln*(lw[:, None]/2-.8)
    inner = polygon_alpha(np.vstack((top, bottom[::-1]))) >= 128
    base = ndimage.distance_transform_edt(~inner) <= 12
    u, v = mouth.grid(1)
    ceiling = mouth.upper(np.clip(u/mouth.radius, -1, 1)) + 12
    t = ease((v-ceiling) / (mouth.depth-ceiling))
    cavity = np.rint(mix((118, 52, 46), (150, 72, 62), t)).astype(np.uint8)
    parts = {
        "mouth_inner": np.dstack((cavity, inner.astype(np.uint8)*255)),
        "mouth_inner_base": np.dstack((cavity, base.astype(np.uint8)*255)),
        "mouth_open_line_lower": np.dstack((ink_colours(mouth, corners, xy, rgb, original, True), la)),
        "mouth_open_line_upper": np.dstack((ink_colours(mouth, corners, xy, rgb, original, False), ua)),
    }
    u, v = mouth.grid(SS)
    parts["teeth_lower"] = dental_row(mouth, u, v, lower=True)
    parts["tongue"] = tongue(mouth, u, v)
    parts["teeth_upper"] = dental_row(mouth, u, v)
    parts["teeth_upper_fang"] = dental_row(mouth, u, v, fang=True)
    for x, y in corners:
        assert min(la[y-BOX[1], x-BOX[0]], ua[y-BOX[1], x-BOX[0]]) >= 240
    assert np.nonzero(la)[0].max() + BOX[1] <= LOWEST_Y
    return parts


def padded_crop(alpha):
    y, x = np.nonzero(alpha)
    return int(x.min()-2), int(y.min()-2), int(x.max()+3), int(y.max()+3)


def main():
    xy, original, rgb, corners = closed_source()
    closed = clean_closed(original, rgb, xy)
    mouth = Mouth(corners)
    parts = make_open(mouth, corners, xy, rgb, original)
    meta_path = OUT / "_meta.json"
    meta = json.loads(meta_path.read_text())
    Image.fromarray(closed).save(OUT / "mouth_close.png")
    meta["mouth_close"] = dict(left=int(xy[0]), top=int(xy[1]))
    shared = padded_crop(np.maximum(parts["teeth_upper"][..., 3], parts["teeth_upper_fang"][..., 3]))
    for name, rgba in parts.items():
        left, top, right, bottom = shared if name.startswith("teeth_upper") else padded_crop(rgba[..., 3])
        assert 0 <= left < right <= WIDTH and 0 <= top < bottom <= HEIGHT
        rgba[rgba[..., 3] == 0] = 0
        Image.fromarray(rgba[top:bottom, left:right]).save(OUT / (name + ".png"))
        meta[name] = dict(left=left+BOX[0], top=top+BOX[1])
    meta_path.write_text(json.dumps(meta, indent=1))
    yy, xx = np.nonzero(closed[..., 3] != original[..., 3])
    lower_y = np.nonzero(parts["mouth_open_line_lower"][..., 3])[0].max() + BOX[1]
    print(f"Shared corners {corners.tolist()}, central rise {UPPER_RISE:.1f}, depth {mouth.depth:.2f} px normal to chord, last ink y={lower_y}")
    print(f"Closed matte: {len(yy)} alpha edits; inclusive x={xx.min()+xy[0]}..{xx.max()+xy[0]}, y={yy.min()+xy[1]}..{yy.max()+xy[1]}")


if __name__ == "__main__":
    main()
