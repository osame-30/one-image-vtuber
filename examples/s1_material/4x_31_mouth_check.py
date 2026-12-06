"""Mouth redraw evidence/checks. Use Python 3.11 and -B.
--snapshot: capture the immutable pre-edit source once. --psd: also inspect the built PSD.
"""
import hashlib
import importlib
import json
from pathlib import Path
import shutil
import sys

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ni

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "work/s1/parts_body"
SNAP = OUT / "_work/mouth_redraw_input"
REVIEW = OUT / "review"
NAMES = ["mouth_inner", "tongue", "teeth_upper", "mouth_open_line_lower", "mouth_open_line_upper", "mouth_close"]
BOX = (930, 1000, 1190, 1150)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(name, folder=OUT, box=BOX):
    meta = json.loads((folder / "_meta.json").read_text())[name]
    out = Image.new("RGBA", (box[2] - box[0], box[3] - box[1]))
    out.paste(Image.open(folder / f"{name}.png"), (meta["left"] - box[0], meta["top"] - box[1]))
    return np.array(out)


def sheet(path, tiles, zoom=4, columns=2):
    w, h = tiles[0][1].size
    page = Image.new("RGB", (columns * w * zoom, ((len(tiles) + columns - 1) // columns) * (h * zoom + 24)), (235, 235, 235))
    d = ImageDraw.Draw(page)
    for i, (label, im) in enumerate(tiles):
        x, y = i % columns * w * zoom, i // columns * (h * zoom + 24)
        d.text((x + 5, y + 5), label, fill=(0, 0, 0))
        page.paste(im.resize((w * zoom, h * zoom), Image.Resampling.NEAREST), (x, y + 24))
    page.save(path)


def on_gray(rgba):
    bg = Image.new("RGBA", (rgba.shape[1], rgba.shape[0]), (190, 190, 190, 255))
    return Image.alpha_composite(bg, Image.fromarray(rgba)).convert("RGB")


def snapshot():
    if SNAP.exists():
        raise RuntimeError(f"Already captured: {SNAP}")
    SNAP.mkdir(parents=True)
    for name in NAMES:
        shutil.copy2(OUT / f"{name}.png", SNAP)
    for name in ("_meta.json", "layers_body.json"):
        shutil.copy2(OUT / name, SNAP)
    for name in ("4x_30_mouth.py", "4x_90_assemble.py", "4x_95_shift_tests.py"):
        shutil.copy2(Path(__file__).with_name(name), SNAP)
    hashes = {p.name: digest(p) for p in OUT.glob("*.png")}
    (SNAP / "original_png_sha256.json").write_text(json.dumps(hashes, indent=2))
    A = importlib.import_module("4x_90_assemble")
    st = A.merged(json.loads((OUT / "layers_body.json").read_text())["layers"])
    for name, opts in (("opened", {"hide": ("mouth_close",), "show": A.OPEN}), ("rest", {})):
        im = A.compose(st, **opts)
        Image.fromarray(im.clip(0, 255).astype(np.uint8)).save(SNAP / f"{name}.png")
    sheet(REVIEW / "m3_before_parts_x4.png", [(n, on_gray(read(n, SNAP))) for n in NAMES])
    src = Image.open(OUT / "_work/pixai_mouth_01_cc.png").convert("RGB")
    sheet(REVIEW / "m3_before_source_x4.png", [("Before composite", Image.open(SNAP / "opened.png").crop(BOX)), ("Original open-mouth source + DY12", src.crop((BOX[0], BOX[1] - 12, BOX[2], BOX[3] - 12)))])
    for n in NAMES[3:5]:
        a = read(n, SNAP)[..., 3]
        ys, xs = np.nonzero(a)
        print(n, "bbox", (int(xs.min() + BOX[0]), int(ys.min() + BOX[1]), int(xs.max() + BOX[0]), int(ys.max() + BOX[1])))
        for x in (993, 994, 995, 996, 998, 1000, 1010, 1030, 1060, 1085, 1100, 1130, 1160, 1170, 1175, 1177, 1178):
            col = a[:, x - BOX[0]]
            nz = np.nonzero(col)[0]
            if len(nz):
                print(x, "peak y", int(col.argmax() + BOX[1]), "alpha", int(col.max()), "sum", round(float(col.sum()/255), 2), "range", [int(nz.min() + BOX[1]), int(nz.max() + BOX[1])])
    print("Snapshot captured", SNAP)



def check():
    A = importlib.import_module('4x_90_assemble')
    G = np.load(OUT / '_work/m3_geometry.npz')
    new = {n: read(n) for n in NAMES + ['mouth_inner_base']}
    inner = new['mouth_inner'][..., 3] > 0
    base = new['mouth_inner_base'][..., 3] > 0
    checks = {}
    hashes = json.loads((SNAP / 'original_png_sha256.json').read_text())
    changed = set(NAMES) - {'mouth_close'}
    checks['other_parts_and_mouth_close_unchanged'] = all(digest(OUT / n) == h for n, h in hashes.items() if Path(n).stem not in changed)
    meta = json.loads((OUT / '_meta.json').read_text())
    original_meta = json.loads((SNAP / '_meta.json').read_text())
    checks['untouched_part_positions_unchanged'] = all(v == meta[n] for n, v in original_meta.items() if n not in changed)
    checks['interior_opaque'] = set(np.unique(new['mouth_inner'][..., 3])) == {0, 255}
    checks['interior_rgb_153_70_55'] = bool(np.all(new['mouth_inner'][inner, :3] == [153, 70, 55]))
    checks['base_dilated_exactly_10px'] = bool(np.array_equal(base, ni.distance_transform_edt(~inner) <= 10))
    checks['base_rgb_153_70_55'] = bool(np.all(new['mouth_inner_base'][base, :3] == [153, 70, 55]))
    source = np.array(Image.open(OUT / '_work/pixai_mouth_01_cc.png').convert('RGB').crop((BOX[0], BOX[1]-12, BOX[2], BOX[3]-12)))
    for label in ('upper', 'lower'):
        n = 'mouth_open_line_' + label
        a = new[n][..., 3]
        checks[label + '_one_connected_line'] = ni.label(a > 0, np.ones((3, 3)))[1] == 1
        # Unlike a component-only check, this also detects a weak/broken central ridge.
        checks[label + '_continuous_central_core'] = bool(np.all(a[:, 1006-BOX[0]:1166-BOX[0]].max(0) >= 128))
        checks[label + '_exact_shared_endpoints'] = bool(np.array_equal(G[label][[0, -1]], G['corners']))
        for x, y in G['corners'].astype(int):
            col = a[:, x-BOX[0]]
            checks[f'{label}_tip_{x}_{y}'] = bool(col[y-BOX[1]] > 0)
        idx = G[label + '_donors']
        checks[label + '_rgb_copied_from_source'] = bool(np.array_equal(new[n][a > 0, :3], source[idx[0], idx[1]][a > 0]))
    # Pixel centres of the cavity must lie between the two inner stroke edges.
    yy, xx = np.nonzero(inner)
    xu, yu = G['upper_inner'].T
    xl, yl = G['lower_inner'].T
    checks['interior_inside_inner_edges'] = bool(np.all((yy+BOX[1] >= np.interp(xx+BOX[0], xu, yu)-.55) &
                                                        (yy+BOX[1] <= np.interp(xx+BOX[0], xl, yl)+.55)))
    for n in ('tongue', 'teeth_upper'):
        old = read(n, SNAP)
        checks[n + '_nothing_outside_cavity'] = not np.any(new[n][~inner, 3])
        checks[n + '_inside_pixels_preserved'] = bool(np.array_equal(new[n][inner & (old[..., 3] > 0)], old[inner & (old[..., 3] > 0)]))
    body = A.spec()
    names = [L['name'] for L in body]
    checks['base_immediately_in_front_of_inner'] = names[names.index('mouth_inner')+1] == 'mouth_inner_base'
    st = A.merged(body)
    opened = A.compose(st, hide=('mouth_close',), show=A.OPEN).clip(0, 255).astype(np.uint8)
    rest = A.compose(st).clip(0, 255).astype(np.uint8)
    checks['rest_composite_unchanged'] = bool(np.array_equal(rest, np.array(Image.open(SNAP / 'rest.png'))))
    before = np.array(Image.open(SNAP / 'opened.png'))
    delta = np.abs(opened.astype(np.int16) - before.astype(np.int16))
    crop = delta[BOX[1]:BOX[3], BOX[0]:BOX[2]]
    exterior = delta.copy(); exterior[BOX[1]:BOX[3], BOX[0]:BOX[2]] = 0
    checks['open_composite_unchanged_outside_roi'] = not np.any(exterior)
    # Extra base pixels must not affect the composite at all.
    without_base = A.compose(st, hide=('mouth_close', 'mouth_inner_base'), show=A.OPEN).clip(0,255).astype(np.uint8)
    checks['base_is_clipped_in_preview'] = bool(np.array_equal(opened, without_base))
    metrics = {'roi_xyxy_exclusive': BOX, 'pixels': crop.shape[0]*crop.shape[1],
               'mean_absolute_rgb_channel_difference_0_to_255': float(crop.mean()),
               'mean_sum_absolute_rgb_difference_0_to_765': float(crop.sum(-1).mean()),
               'changed_pixels': int(np.any(crop, axis=-1).sum()),
               'maximum_channel_difference': int(crop.max()), 'checks': checks}
    Image.fromarray(opened).save(REVIEW / 'm3_after_open_full.png')
    b, a = Image.fromarray(before).crop(BOX), Image.fromarray(opened).crop(BOX)
    sheet(REVIEW / 'm3_before_after_x4.png', [('Before', b), ('After', a)])
    sheet(REVIEW / 'm3_diff_x4.png', [('Absolute RGB difference x4', Image.fromarray((crop*4).clip(0,255).astype(np.uint8)))], columns=1)
    parts = [(n, on_gray(new[n])) for n in ['mouth_inner','mouth_inner_base','tongue','teeth_upper','mouth_open_line_lower','mouth_open_line_upper']]
    sheet(REVIEW / 'm3_after_parts_x4.png', parts)
    tiles = []
    for label, box in [('left', (981,1034,1021,1069)), ('right', (1151,1016,1191,1051))]:
        tiles.extend([(label+' before', Image.fromarray(before).crop(box)), (label+' after', Image.fromarray(opened).crop(box))])
    sheet(REVIEW / 'm3_corners_x12.png', tiles, zoom=12)
    box = (1056,1078,1128,1108)
    sheet(REVIEW / 'm3_lower_center_x12.png', [('Before lower centre', Image.fromarray(before).crop(box)), ('After lower centre', Image.fromarray(opened).crop(box))], zoom=12)
    if '--psd' in sys.argv:
        from psd_tools import PSDImage
        psd = PSDImage.open(OUT / 'parts_body.psd')  # Read-only. Never save using psd-tools.
        mouth = next(L for L in psd if L.name == 'Mouth')
        leaves = {L.name: L for L in mouth}
        checks['psd_mouth_layers_present'] = set(A.OPEN + ['mouth_close']) == set(leaves)
        checks['psd_layer_pixels_match_png'] = all(np.array_equal(np.array(leaves[n].topil().convert('RGBA')), np.array(Image.open(OUT / (n+'.png')).convert('RGBA'))) for n in leaves)
        checks['psd_layer_positions_match_meta'] = all((leaves[n].left, leaves[n].top) == (meta[n]['left'], meta[n]['top']) for n in leaves)
        checks['psd_open_layers_hidden_close_visible'] = all(not leaves[n].visible for n in A.OPEN) and leaves['mouth_close'].visible
    (REVIEW / 'm3_metrics.json').write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    failures = [k for k, v in checks.items() if not v]
    assert not failures, failures


if __name__ == '__main__':
    if '--snapshot' in sys.argv:
        snapshot()
    else:
        check()
