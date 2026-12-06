"""S2 r3 baseline, local comparisons and read-only PSD verification.
Run with the Python 3.11 and -B.
Commands: snapshot | preview_hair | preview_body | compare | reproduce | psd.
Writes only work/; snapshot must run before any material edits.
"""
from pathlib import Path
import hashlib, json, shutil, sys
import numpy as np
from PIL import Image, ImageChops, ImageDraw
from scipy import ndimage as ni

ROOT = Path(__file__).resolve().parents[2]
HAIR = ROOT / 'work/s1/parts_hair'
BODY = ROOT / 'work/s1/parts_body'
BEFORE = HAIR / '_work/s2r3_before'
REVIEW = HAIR / 'review/s2r3_repair'
SIZE = (2048, 3072)
BOXES = {'m2': (500, 695, 570, 750), 'm5': (1250, 1180, 1311, 1341),
         'm6': (695, 790, 798, 874), 'm3': (865, 670, 916, 706),
         'm1': (917, 1158, 962, 1212), 'm4': (560, 800, 851, 1151)}
VIEWS = {'m2': (500, 695, 570, 750), 'm5': (1220, 1180, 1330, 1350),
         'm6': (680, 775, 810, 890), 'm3': (850, 650, 930, 720),
         'm1': (890, 1145, 980, 1220), 'm4': (550, 790, 860, 1160)}
TARGETS = {'hair': ['back hair', 'side hair_L', 'front hair_2', 'front hair_3'],
           'body': ['neck', 'neck_line', 'collar_back']}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def metadata(folder):
    return json.loads((Path(folder) / '_meta.json').read_text(encoding='utf-8'))


def load(folder, name):
    m = metadata(folder)[name]
    out = Image.new('RGBA', SIZE)
    out.paste(Image.open(Path(folder) / (name + '.png')).convert('RGBA'), (m['left'], m['top']))
    return np.array(out)


def save(folder, name, rgba):
    """Keep the existing rectangle unless added pixels require a larger one."""
    folder = Path(folder)
    meta = metadata(folder)
    m = meta[name]
    with Image.open(folder / (name + '.png')) as im:
        x0, y0 = m['left'], m['top']
        x1, y1 = x0 + im.width, y0 + im.height
    ys, xs = np.nonzero(rgba[..., 3])
    assert len(xs), name
    x0, y0 = min(x0, int(xs.min())), min(y0, int(ys.min()))
    x1, y1 = max(x1, int(xs.max()) + 1), max(y1, int(ys.max()) + 1)
    Image.fromarray(rgba[y0:y1, x0:x1]).save(folder / (name + '.png'))
    meta[name] = {'left': x0, 'top': y0}
    if meta[name] != m:
        (folder / '_meta.json').write_text(json.dumps(meta, indent=1), encoding='utf-8')


def composite(hair=HAIR, body=BODY, only=None, bg=(255, 255, 255), skip=(), replace=None, shift=None):
    layers = json.loads((ROOT / 'work/s1/model/layers.json').read_text(encoding='utf-8'))['layers']
    metas = {str(HAIR): metadata(hair), str(BODY): metadata(body)}
    out = Image.new('RGBA', SIZE, (*bg, 255))
    clip = {}
    for layer in layers:
        n = layer['name']
        if layer['hidden'] or n in skip or (only is not None and n not in only):
            continue
        p = (ROOT / 'work/s1/model' / layer['file']).resolve()
        folder = p.parent
        m = layer
        if str(folder) in metas:
            m = metas[str(folder)][n]
            p = (Path(hair) if folder == HAIR else Path(body)) / p.name
        if replace and n in replace:
            m = metadata(replace[n])[n]
            p = Path(replace[n]) / (n + '.png')
        im = Image.open(p).convert('RGBA')
        dx,dy = (shift or {}).get(n,(0,0))
        xy = (m['left']+dx, m['top']+dy)
        if n == 'neck' or n.startswith('eyewhite_'):
            key = 'neck' if n == 'neck' else n[-1]
            a = Image.new('L', SIZE)
            a.paste(im.getchannel('A'), xy)
            clip[key] = a
        key = 'neck' if n == 'chin_shadow' else n[-1]
        if (n == 'chin_shadow' or n.startswith(('iris_', 'highlight_'))) and key in clip:
            bounds = (*xy, xy[0] + im.width, xy[1] + im.height)
            im.putalpha(ImageChops.multiply(im.getchannel('A'), clip[key].crop(bounds)))
        out.alpha_composite(im, xy)
    return out.convert('RGB')


def sheet(images, labels, box, dest, scale=4, cols=2):
    w, h = (box[2] - box[0]) * scale, (box[3] - box[1]) * scale
    canvas = Image.new('RGB', (cols * (w + 8) + 8, ((len(images) + cols - 1) // cols) * (h + 28) + 8), (35, 35, 35))
    d = ImageDraw.Draw(canvas)
    for i, (im, label) in enumerate(zip(images, labels)):
        x, y = 8 + i % cols * (w + 8), 8 + i // cols * (h + 28)
        d.text((x, y), label, fill='white')
        canvas.paste(im.crop(box).resize((w, h), Image.Resampling.NEAREST), (x, y + 20))
    canvas.save(dest)


def snapshot():
    assert not BEFORE.exists(), 'Immutable baseline already exists'
    for key, folder in [('hair', HAIR), ('body', BODY)]:
        dest = BEFORE / key
        dest.mkdir(parents=True)
        for p in folder.iterdir():
            if p.suffix == '.png' or p.name in ('_meta.json', 'layers_hair.json', 'layers_body.json'):
                shutil.copy2(p, dest / p.name)
    (BEFORE / 'scripts').mkdir()
    for n in ['3x_20_hair_split.py', '3x_26_s2r3_hair.py', '4x_40_corner.py']:
        shutil.copy2(ROOT / 'work/s1/scripts' / n, BEFORE / 'scripts' / n)
    protected = [ROOT / 'work/s1/base/base_2x.png', ROOT / 'work/s1/model/layers.json', ROOT / 'work/s1/head/layers.json']
    protected += list((ROOT / 'work/s1/parts').glob('*.png')) + [ROOT / 'work/s1/parts/layers.json']
    for key, folder in [('hair', HAIR), ('body', BODY)]:
        protected += [p for p in folder.glob('*.png') if p.stem not in TARGETS[key]]
    (BEFORE / 'protected_hashes.json').write_text(json.dumps({str(p): sha(p) for p in protected}, indent=2), encoding='utf-8')
    composite(BEFORE / 'hair', BEFORE / 'body').save(BEFORE / 'rest.png')
    print('Saved immutable baseline:', BEFORE)


def metric(a, b, mask):
    delta = np.abs(np.asarray(a, dtype=np.int16) - np.asarray(b, dtype=np.int16))[mask]
    return {'pixels': int(mask.sum()), 'mean_abs_rgb_0_255': float(delta.mean()),
            'max_channel_difference': int(delta.max()), 'changed_pixels': int(np.any(delta, axis=-1).sum())}


def preview(kind):
    hair, body = BEFORE / 'hair', BEFORE / 'body'
    if kind == 'body': body = REVIEW / 'candidate_body'
    else: hair = REVIEW / 'candidate_hair'
    before, after = composite(BEFORE / 'hair', BEFORE / 'body'), composite(hair, body)
    groups = ({'m5': ['neck', 'neck_line'], 'm1': ['collar_back']} if kind == 'body' else
              {'m2': ['back hair'], 'm4': ['back hair'], 'm6': ['side hair_L'], 'm3': ['front hair_2', 'front hair_3']})
    for tag, names in groups.items():
        a = composite(BEFORE / 'hair', BEFORE / 'body', only=names, bg=(88, 135, 110))
        b = composite(hair, body, only=names, bg=(88, 135, 110))
        sheet([before, after, a, b], ['before static', 'candidate static', 'before material', 'candidate material'],
              VIEWS[tag], REVIEW / ('candidate_' + tag + '.png'), 2 if tag == 'm4' else 4)
    print('Saved candidate sheets:', kind)


def compare():
    before = Image.open(BEFORE / 'rest.png').convert('RGB')
    after = composite()
    after.save(REVIEW / 'after_rest.png')
    allowed = np.zeros((SIZE[1], SIZE[0]), bool)
    for box in BOXES.values():
        x0, y0, x1, y1 = box
        allowed[y0:y1, x0:x1] = True
    old_back, new_back = load(BEFORE / 'hair', 'back hair'), load(HAIR, 'back hair')
    island_change = old_back[..., 3] != new_back[..., 3]
    allowed |= island_change
    groups = {'m2': ['back hair'], 'm4': ['back hair'], 'm6': ['side hair_L'],
              'm3': ['front hair_2', 'front hair_3'], 'm5': ['neck', 'neck_line'], 'm1': ['collar_back']}
    results = {}
    for tag, names in groups.items():
        a = composite(BEFORE / 'hair', BEFORE / 'body', only=names, bg=(88, 135, 110))
        b = composite(only=names, bg=(88, 135, 110))
        sheet([before, after, a, b], ['before static', 'after static', 'before material', 'after material'],
              VIEWS[tag], REVIEW / ('compare_' + tag + '.png'), 2 if tag == 'm4' else 4)
        mask = np.zeros_like(allowed)
        x0, y0, x1, y1 = BOXES[tag]
        mask[y0:y1, x0:x1] = True
        replacement = {n: HAIR if n in TARGETS['hair'] else BODY for n in names}
        target = composite(BEFORE/'hair', BEFORE/'body', replace=replacement)
        results[tag] = {'box_half_open': BOXES[tag], 'static_all_repairs': metric(before, after, mask),
                        'static_target_layers_only': metric(before, target, mask), 'material_on_green': metric(a, b, mask)}
    results['outside_repairs'] = metric(before, after, ~allowed)
    assert results['outside_repairs']['max_channel_difference'] == 0, results['outside_repairs']
    layer_checks = {}
    tags = {'back hair': 'm4', 'side hair_L': 'm6', 'front hair_2': 'm3', 'front hair_3': 'm3',
            'neck': 'm5', 'neck_line': 'm5', 'collar_back': 'm1'}
    for key, folder in [('hair', HAIR), ('body', BODY)]:
        for name in TARGETS[key]:
            a, b = load(BEFORE / key, name), load(folder, name)
            changed = np.any(a != b, axis=-1)
            local = np.zeros_like(allowed)
            x0,y0,x1,y1 = BOXES[tags[name]]
            local[y0:y1,x0:x1] = True
            if name == 'back hair': local |= island_change
            assert not (changed & ~local).any(), name
            layer_checks[name] = {'changed_rgba_pixels': int(changed.sum()), 'changed_alpha_pixels': int((a[..., 3] != b[..., 3]).sum()), 'sha256': sha(folder / (name + '.png'))}
    import importlib
    repair = importlib.import_module('3x_26_s2r3_hair')
    clean_back, islands = repair.remove_back_islands(old_back)
    assert np.array_equal(clean_back[...,3], new_back[...,3]), 'back alpha changed beyond islands'
    shading = np.any(clean_back != new_back, axis=-1)
    cover = repair.hidden_cover(BEFORE/'body')
    assert not (shading & ~cover).any(), 'm4 has visible edits'
    assert results['m4']['static_target_layers_only']['max_channel_difference'] == 0
    assert results['m5']['static_target_layers_only']['max_channel_difference'] == 0
    collar = load(BEFORE/'body','collar_R')[...,3] == 255
    for name in ('neck','neck_line'):
        changed = np.any(load(BEFORE/'body',name) != load(BODY,name),axis=-1)
        assert not (changed & ~collar).any(), 'm5 not fully under collar_R'
    shadow = load(BEFORE / 'body', 'chin_shadow')[..., 3] > 0
    assert np.array_equal(load(BODY, 'neck')[shadow], load(BEFORE / 'body', 'neck')[shadow]), 'neck shadow area changed'
    protected = json.loads((BEFORE / 'protected_hashes.json').read_text(encoding='utf-8'))
    assert all(sha(p) == h for p, h in protected.items()), 'protected input changed'
    count = ni.label(new_back[..., 3] > 8, structure=np.ones((3, 3)))[1]
    assert count == 1, count
    sheet([before, after], ['before static', 'after static'], (440, 0, 1700, 1460), REVIEW / 'compare_head_neck.png', 1)
    delta = np.abs(np.asarray(before, dtype=np.int16) - np.asarray(after, dtype=np.int16))
    Image.fromarray(np.clip(delta * 6, 0, 255).astype('uint8')).crop((440, 0, 1700, 1460)).save(REVIEW / 'difference_x6.png')
    report = {'formula': 'mean(abs(after RGB - before RGB)), all pixels and RGB channels, 0..255; static S1 composite, not S2 poses',
              'regions': results, 'layers': layer_checks, 'back_components_alpha_gt_8_8_connected': count,
              'island_removal': islands, 'hidden_back_rgb_pixels': int(shading.sum()),
              'back_alpha_unchanged_except_islands': True, 'neck_extension_fully_under_collar_R': True,
              'protected_inputs_unchanged': True, 'neck_shadow_area_unchanged': True}
    (REVIEW / 'metrics.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))


def reproduce():
    """Rebuild candidates from the immutable baseline and compare final PNG bytes."""
    import ast, importlib
    for n in ('3x_20_hair_split.py','3x_26_s2r3_hair.py','4x_40_corner.py','4x_46_s2r3_body.py','99_s2r3_review.py'):
        ast.parse((ROOT/'work/s1/scripts'/n).read_text(encoding='utf-8'))
    importlib.import_module('3x_26_s2r3_hair').main()
    importlib.import_module('4x_46_s2r3_body').main()
    checks = {}
    for key, folder in [('hair',HAIR),('body',BODY)]:
        for n in TARGETS[key]:
            candidate = REVIEW/('candidate_'+key)/(n+'.png')
            expected = folder/(n+'.png')
            assert sha(candidate) == sha(expected), n + ': not reproducible'
            assert metadata(candidate.parent)[n] == metadata(folder)[n]
            checks[n] = sha(candidate)
    (REVIEW/'reproducibility.json').write_text(json.dumps({'baseline_to_candidate_equals_final_pngs':True,'sha256':checks},indent=2),encoding='utf-8')
    print('Reproduction: all 7 final PNG byte hashes and placements match.')


def psd(baseline=BEFORE, review=REVIEW, allowed_changes=()):
    from psd_tools import PSDImage
    expected = json.loads((review/'metrics.json').read_text(encoding='utf-8'))['layers']
    for key, folder in [('hair',HAIR),('body',BODY)]:
        for n in TARGETS[key]:
            assert sha(folder/(n+'.png')) == expected[n]['sha256'], n + ': changed since visual comparison'
    protected = json.loads((baseline/'protected_hashes.json').read_text(encoding='utf-8'))
    assert all(sha(p)==h for p,h in protected.items() if Path(p) not in allowed_changes), 'protected input changed during assembly'
    checks = {}
    for folder, spec, filename in [(HAIR, 'layers_hair.json', 'hair_s1.psd'), (BODY, 'layers_body.json', 'parts_body.psd')]:
        layers = json.loads((folder / spec).read_text(encoding='utf-8'))['layers']
        image = PSDImage.open(folder / filename)
        actual = {l.name: l for l in image.descendants() if not l.is_group()}
        assert image.size == SIZE and set(actual) == {l['name'] for l in layers}
        for l in layers:
            p = actual[l['name']]
            assert (p.left, p.top) == (l['left'], l['top'])
            assert p.visible == (not l['hidden'])
            assert np.array_equal(np.asarray(p.topil().convert('RGBA')), np.asarray(Image.open(folder / l['file']).convert('RGBA'))), l['name']
        checks[filename] = {'leaf_layers': len(actual), 'png_rgba_positions_visibility_equal': True, 'sha256': sha(folder / filename)}
    (review / 'psd_check.json').write_text(json.dumps(checks, indent=2), encoding='utf-8')
    print(json.dumps(checks, indent=2))


if __name__ == '__main__':
    {'snapshot': snapshot, 'compare': compare, 'psd': psd, 'reproduce': reproduce,
     'preview_body': lambda: preview('body'), 'preview_hair': lambda: preview('hair')}[sys.argv[1]]()
