"""S3: two 330px glasses temples behind their hinges, initially hidden.

PowerShell, from the repo root:
  python -B examples/s1_material/2x_34_s3_temple.py
Use --inspect for source measurements only. Run after 2x_90 if rebuilding the
face manifest. This script writes only work/. It does not run the exporter or rig.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFont
from scipy import ndimage as ni

ROOT = Path(__file__).resolve().parents[2]
PARTS = ROOT / 'work/s1/parts'
REVIEW = ROOT / 'work/s1/parts_hair/review/s3_temple'
SIZE = (2048, 3072)
BG = (174, 184, 192, 255)
FONT = ImageFont.truetype('C:/Windows/Fonts/consola.ttf', 18)
ANCHOR = {'L': (713.0, 822.0), 'R': (1404.0, 763.0)}
FULL_BOX = {'L': (370, 800, 790, 900), 'R': (1330, 730, 1750, 830)}
JOIN_BOX = {'L': (680, 800, 785, 860), 'R': (1340, 735, 1445, 795)}
NAMES = {f'glasses_temple_{side}' for side in 'LR'}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')


def read_spec():
    return json.loads((PARTS / 'layers.json').read_text(encoding='utf-8'))


def render(layers, box, force_visible=False, bg=BG):
    out = Image.new('RGBA', (box[2] - box[0], box[3] - box[1]), bg)
    clip = {}
    for layer in layers:
        if layer.get('hidden', False) and not force_visible:
            continue
        name = layer['name']
        with Image.open(PARTS / layer['file']) as source:
            im = source.convert('RGBA')
        xy = (layer['left'] - box[0], layer['top'] - box[1])
        if name == 'neck' or name.startswith('eyewhite_'):
            key = 'neck' if name == 'neck' else name[-1]
            mask = Image.new('L', out.size)
            mask.paste(im.getchannel('A'), xy)
            clip[key] = mask
        key = 'neck' if name == 'chin_shadow' else name[-1]
        if (name == 'chin_shadow' or name.startswith(('iris_', 'highlight_'))) and key in clip:
            bounds = (*xy, xy[0] + im.width, xy[1] + im.height)
            im.putalpha(ImageChops.multiply(im.getchannel('A'), clip[key].crop(bounds)))
        out.alpha_composite(im, xy)
    return out


def sheet(panels, dest, scale=4):
    """Panels are (caption, already-cropped PIL image); nearest scaling shows pixels."""
    width = max(im.width for _, im in panels) * scale
    height = max(im.height for _, im in panels) * scale + 34
    out = Image.new('RGB', (width * len(panels), height), (245, 245, 245))
    draw = ImageDraw.Draw(out)
    for i, (caption, im) in enumerate(panels):
        draw.text((i * width + 8, 8), caption, fill=(30, 30, 30), font=FONT)
        out.paste(im.convert('RGB').resize((im.width * scale, im.height * scale), Image.Resampling.NEAREST), (i * width, 34))
    out.save(REVIEW / dest)


def inspect(spec):
    panels, samples = [], {}
    for side, box in (('L', (680, 790, 805, 875)), ('R', (1335, 725, 1460, 810))):
        layers = [v for v in spec['layers'] if v['name'] in (f'glasses_hinge_{side}', f'glasses_frame_{side}')]
        panels.append((f'SOURCE {side} {box[:2]}', render(layers, box)))
        hinge = next(v for v in layers if v['name'].startswith('glasses_hinge'))
        a = np.asarray(Image.open(PARTS / hinge['file']).convert('RGBA'))
        opaque = a[..., 3] > 230
        lum = a[..., :3].mean(2)
        y, x = np.where(a[..., 3] > 8)
        samples[side] = {
            'alpha_gt8_bbox_inclusive': [int(x.min() + hinge['left']), int(y.min() + hinge['top']), int(x.max() + hinge['left']), int(y.max() + hinge['top'])],
            'dark_median': np.median(a[..., :3][opaque & (lum < 110)], axis=0).tolist(),
            'metal_median': np.median(a[..., :3][opaque & (lum > 190)], axis=0).tolist(),
            'cross_sections': {},
        }
        for gx in ([711, 713, 716, 725] if side == 'L' else [1402, 1404, 1406, 1408]):
            values = a[:, gx - hinge['left']]
            samples[side]['cross_sections'][str(gx)] = [[int(gy + hinge['top']), *v.tolist()] for gy, v in enumerate(values) if v[3] > 100]
    sheet(panels, 'source_reference.png', 6)
    write_json(REVIEW / 'source_measurements.json', samples)
    return samples


def temple(side, colors):
    # Straight for 292px; only the last 38px bend gently to a 32-degree tangent.
    # Centreline samples are spaced at 0.25px. Supersampling is limited to this small part.
    step, length, straight, ss = 0.25, 330.0, 292.0, 8
    s = np.arange(step / 2, length, step)
    t = np.clip((s - straight) / (length - straight), 0, 1)
    angle = np.deg2rad(7 + 25 * t * t * (3 - 2 * t))
    sign = -1 if side == 'L' else 1
    delta = step * np.column_stack((sign * np.cos(angle), np.sin(angle)))
    points = np.vstack((np.zeros(2), np.cumsum(delta, axis=0))) + ANCHOR[side]
    width, outline = 8.0, 2.0   # source hinge_L at x725 has an 8px bar and 2px outlines
    lo = np.floor(points.min(0) - width / 2 - 2).astype(int)
    hi = np.ceil(points.max(0) + width / 2 + 2).astype(int)
    small_size = tuple((hi - lo).tolist())
    im = Image.new('RGBA', tuple(v * ss for v in small_size))
    draw = ImageDraw.Draw(im)
    p = [tuple(v) for v in ((points - lo) * ss)]
    for thick, key in ((width, 'dark_median'), (width - 2 * outline, 'metal_median')):
        color = (*np.rint(colors[key]).astype(int).tolist(), 255)
        draw.line(p, fill=color, width=int(thick * ss), joint='curve')
        radius = thick * ss / 2
        for x, y in (p[0], p[-1]):
            draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=color)
    im = im.resize(small_size, Image.Resampling.BOX)
    name = f'glasses_temple_{side}'
    im.save(PARTS / f'{name}.png')
    layer = {'name': name, 'file': f'{name}.png', 'left': int(lo[0]), 'top': int(lo[1]), 'group': 'Glasses', 'hidden': True}
    a = np.asarray(im)
    labels, count = ni.label(a[..., 3] > 8, np.ones((3, 3)))
    assert count == 1, (name, count)
    info = {'anchor_center_psd': ANCHOR[side], 'tip_center_psd': points[-1].tolist(),
            'centerline_length_px': float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum()),
            'straight_length_px': straight, 'straight_angle_down_deg': 7, 'tip_final_angle_down_deg': 32,
            'width_px': width, 'outline_each_px': outline, 'palette': {key: colors[key] for key in ('dark_median', 'metal_median')},
            'png_size': im.size, 'left': layer['left'], 'top': layer['top'], 'alpha_gt8_components_8_neighbor': count,
            'painted_pixels_alpha_gt0': int((a[..., 3] > 0).sum()), 'sha256': sha(PARTS / f'{name}.png')}
    return layer, info


def difference(a, b):
    d = np.abs(np.asarray(a.convert('RGB'), dtype=np.int16) - np.asarray(b.convert('RGB'), dtype=np.int16))
    return {'mean_abs_rgb_0_255': float(d.mean()), 'max_channel_difference': int(d.max()),
            'changed_pixels': int((d != 0).any(2).sum()), 'roi_pixels': int(d.shape[0] * d.shape[1])}


def build():
    REVIEW.mkdir(parents=True, exist_ok=True)
    spec = read_spec()
    before_dir = REVIEW / '_before'
    if not before_dir.exists():
        assert not any(v['name'] in NAMES for v in spec['layers']), 'Baseline must precede new temples'
        before_dir.mkdir()
        (before_dir / 'layers.json').write_bytes((PARTS / 'layers.json').read_bytes())
        protected = [p for p in PARTS.glob('*.png') if p.stem not in NAMES] + [PARTS / '_meta.json']
        write_json(before_dir / 'protected_hashes.json', {str(p.relative_to(ROOT)): sha(p) for p in protected})
    original = json.loads((before_dir / 'layers.json').read_text(encoding='utf-8'))
    old_layers = [v for v in spec['layers'] if v['name'] not in NAMES]
    assert {**spec, 'layers': old_layers} == original, 'Existing layer records changed after baseline'
    protected = json.loads((before_dir / 'protected_hashes.json').read_text(encoding='utf-8'))
    assert all(sha(ROOT / p) == value for p, value in protected.items()), 'Existing source changed after baseline'
    colors = inspect(original)
    new, measures = {}, {}
    for side in 'LR':
        new[side], measures[side] = temple(side, colors[side])
    updated = []
    for layer in old_layers:
        if layer['name'].startswith('glasses_hinge_'):
            updated.append(new[layer['name'][-1]])
        updated.append(layer)
    assert len(updated) == len(old_layers) + 2
    assert [v for v in updated if v['name'] not in NAMES] == old_layers
    for side in 'LR':
        idx = next(i for i, v in enumerate(updated) if v['name'] == f'glasses_hinge_{side}')
        assert updated[idx - 1] == new[side] and new[side]['hidden']
    write_json(PARTS / 'layers.json', {**spec, 'layers': updated})
    results = {'geometry': measures, 'difference_definition': 'Mean absolute RGB channel difference (0..255), including unchanged ROI pixels', 'material_comparisons': {}}
    for side in 'LR':
        names = {f'glasses_frame_{side}', f'glasses_hinge_{side}', f'glasses_temple_{side}'}
        before_layers = [v for v in old_layers if v['name'] in names]
        after_layers = [v for v in updated if v['name'] in names]
        box = FULL_BOX[side]
        a, b = render(before_layers, box), render(after_layers, box, True)
        sheet([('BEFORE / no temple', a), ('AFTER / temple visible', b)], f'temple_{side}_before_after.png', 2)
        join = JOIN_BOX[side]
        sheet([('BEFORE / hinge', render(before_layers, join)), ('AFTER / temple behind hinge', render(after_layers, join, True))], f'attachment_{side}_6x.png', 6)
        results['material_comparisons'][side] = {'roi_half_open': box, 'temple_visible_on_gray': difference(a, b)}
        temple_mask = np.asarray(render([new[side]], join, True, (0, 0, 0, 0)))[..., 3] > 8
        hinge_mask = np.asarray(render([v for v in before_layers if v['name'].startswith('glasses_hinge_')], join, True, (0, 0, 0, 0)))[..., 3] > 8
        overlap = int((temple_mask & hinge_mask).sum())
        assert overlap > 0, (side, 'no hinge overlap')
        # All connected source-alpha belongs to one union around the attachment.
        labels, count = ni.label(temple_mask | hinge_mask, np.ones((3, 3)))
        assert count == 1, (side, 'detached attachment', count)
        results['geometry'][side]['hinge_overlap_pixels_alpha_gt8'] = overlap
        results['geometry'][side]['joined_components_alpha_gt8'] = count
        center = ANCHOR[side]
        cap = (int(center[0]) - 345 if side == 'L' else int(center[0]) + 285,
               int(center[1]) + 18,
               int(center[0]) - 285 if side == 'L' else int(center[0]) + 345,
               int(center[1]) + 78)
        sheet([(f'{side} / rounded tip', render([new[side]], cap, True))], f'tip_{side}_6x.png', 6)
    # Insert the actual new records at the intended places in the current whole-model
    # stack. Hidden layers remain in the stack; visibility is not simulated by omission.
    model_dir = ROOT / 'work/s1/model'
    model_spec = json.loads((model_dir / 'layers.json').read_text(encoding='utf-8'))
    before_model, after_model = [], []
    for layer in model_spec['layers']:
        assert layer['name'] not in NAMES, 'Baseline model already contains temples'
        layer = {**layer, 'file': str((model_dir / layer['file']).resolve())}
        before_model.append(layer)
        if layer['name'].startswith('glasses_hinge_'):
            item = new[layer['name'][-1]]
            after_model.append({**item, 'file': str(PARTS / item['file'])})
        after_model.append(layer)
    assert len(after_model) == len(before_model) + 2
    full_box = (0, 0, *SIZE)
    a = render(before_model, full_box, bg=(255, 255, 255, 255))
    b = render(after_model, full_box, bg=(255, 255, 255, 255))
    a.convert('RGB').save(REVIEW / 'rest_before.png')
    b.convert('RGB').save(REVIEW / 'rest_after.png')
    results['rest_full_model_hidden_temples'] = difference(a, b)
    assert results['rest_full_model_hidden_temples']['max_channel_difference'] == 0
    sheet([('BEFORE / rest', a.crop((280, 640, 1810, 1030))), ('AFTER / temples hidden', b.crop((280, 640, 1810, 1030)))], 'rest_before_after.png', 1)
    for side in 'LR':
        box = FULL_BOX[side]
        results['material_comparisons'][side]['rest_roi'] = difference(a.crop(box), b.crop(box))
    assert all(sha(ROOT / p) == value for p, value in protected.items())
    results['unchanged_original_png_count'] = len(protected) - 1
    results['unchanged_meta_json'] = True
    results['original_layer_count'] = len(old_layers)
    results['updated_layer_count'] = len(updated)
    results['layers_json_sha256'] = sha(PARTS / 'layers.json')
    results['handoff'] = {'initial_visibility': 'hidden=true; exporter resets visibility, so rig MUST hide at front',
                          'exporter_registration_required': 'Add glasses_temple -> glasses temple to NAMES; screen L -> character r, R -> l',
                          'external_export_rig_bake_executed': False}
    write_json(REVIEW / 'metrics.json', results)
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inspect', action='store_true')
    args = parser.parse_args()
    REVIEW.mkdir(parents=True, exist_ok=True)
    if args.inspect:
        inspect(read_spec())
        print('Saved source_reference.png and source_measurements.json')
    else:
        build()
