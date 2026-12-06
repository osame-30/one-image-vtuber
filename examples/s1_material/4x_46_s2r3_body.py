"""S2 local repairs and S3 fading open neck top; never redraw shadow.
Standalone: Python 3.11 -B this_file.py [--apply] [--current].
Default input is the immutable S2 r3 baseline, default output is a candidate.
4x_40 --s2r3 calls main(apply=True); a full rebuild calls repair(P) after 4x_45.
"""
import argparse, importlib, json, shutil
import numpy as np
from scipy import ndimage as ni
from PIL import Image

R = importlib.import_module('99_s2r3_review')


def neck_extension(neck, line, collar, choker):
    neck, line, collar = neck.copy(), line.copy(), collar.copy()
    # R4 replaces the r3 hook entirely. The input here is the pre-hook baseline
    # (or freshly split 4x_45 buffers), never the already extended r3 material.
    x0, y0, x1, y1 = (1238, 1258, 1258, 1341)
    sl = np.s_[y0:y1, x0:x1]
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(float)
    # Join the existing upper outline over its original direction; below the
    # short brown line (y1280) the extension is straight down, outer x1250.
    edge = 1250 + np.clip((1278-yy)/20,0,1)*2
    cover = (collar[sl][...,3]==255) | (choker[sl][...,3]==255)
    oldn,oldl = neck[sl].copy(),line[sl].copy()
    # Original collar-edge pixels were stranded on the moving neck.
    # Transfer their exact composited pixels to the fixed collar (rest stays
    # byte-identical); otherwise a small branch remains after removing the hook.
    transfer=(xx>np.ceil(edge)) & ~cover & (oldn[...,3]>0)
    assert not np.any(transfer & ((collar[sl][...,3]>0)|(choker[sl][...,3]>0)))
    pair=np.array(Image.alpha_composite(Image.fromarray(oldn),Image.fromarray(oldl)))
    collar[sl][transfer]=pair[transfer]
    cover |= transfer
    na = np.clip(edge+.5-xx,0,1)
    skin = np.repeat(neck[y0:y1,1236:1237,:3],x1-x0,axis=1)
    fill = cover & (na>0) & (oldn[...,3]<255)
    block = oldn.copy()
    block[cover & (na==0)] = 0
    block[..., :3][fill] = skin[fill]
    block[...,3][fill] = np.rint(na[fill]*255).astype('uint8')
    neck[sl]=block
    # R4 minor m-3: sample only opaque pixels from the intact orange outline.
    # The old y1255 sample started at a transparent black pixel, creating an
    # inner grey spur; blending to a brown sample also shifted the ink centre.
    # Use one six-pixel cross-section throughout the retained extension.
    sx = xx-edge+1250
    profile=line[1248,1248:1254]
    assert np.all(profile[:,3]==255), 'outline reference must be opaque'
    # The original line narrows to three ink pixels at y1257. Offset the
    # sampled ramp by 0.8px so its ink centre continues that line, rather than
    # letting the pale six-pixel support move the coloured core inward.
    color=np.stack([np.interp(sx+2.2,np.arange(1248,1254),profile[:,c]) for c in range(3)],-1)
    la=np.clip(xx-(edge-5)+.5,0,1)*na
    patch=oldl.copy()
    patch[cover]=0
    put=(la>0)&cover
    patch[...,:3][put]=np.rint(color[put]).astype('uint8')
    patch[...,3][put]=np.rint(la[put]*255).astype('uint8')
    # At the choker's translucent inner rim, retain the original visible skin
    # pixels. Put the same skin under the line, so there is no transparent slit.
    pale=(la>0)&~cover&(oldl[...,3]==0)&(oldn[...,3]==255)
    patch[...,:3][pale]=oldn[...,:3][pale]
    patch[...,3][pale]=np.rint(la[pale]*255).astype('uint8')
    line[sl]=patch
    lab,_=ni.label(line[...,3]>8,np.ones((3,3)))
    assert lab[1280,1248] and lab[1340,1248]==lab[1280,1248], 'extension disconnected'
    assert not np.any((patch[...,3]>8)&(neck[sl][...,3]==0)), 'outline lacks skin support'
    assert not np.any((patch[...,3]>oldl[...,3])&(xx>np.ceil(edge))), 'new pixels to the right of outline'
    return neck, line, collar


def collar_arc(rgba):
    out = rgba.copy()
    x0, y0, x1, y1 = (917, 1158, 962, 1212)
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(float)
    # Shallow cubic arc joins the intact left and right top edge. The extra
    # 6px at the right and 12px below the reported box include its AA/white step.
    t = np.clip((xx - 915) / (962 - 915), 0, 1)
    edge = (1-t)**3*1199 + 3*(1-t)**2*t*1195 + 3*(1-t)*t*t*1197 + t**3*1200
    depth = yy - edge
    target_a = np.clip(depth + 0.5, 0, 1) * 255
    # Reuse the neighbouring collar cross-sections, including their real
    # outline thickness and white inner edge, instead of painting a black rim.
    blend = t*t*(3-2*t)
    colors = []
    for c in range(3):
        left = ni.map_coordinates(rgba[..., c].astype(float), [1199 + depth, np.full_like(xx, 914)], order=1, mode='nearest')
        right = ni.map_coordinates(rgba[..., c].astype(float), [1200 + depth, np.full_like(xx, 970)], order=1, mode='nearest')
        colors.append(left*(1-blend) + right*blend)
    color = np.stack(colors, -1)
    # Join the original lower fabric over the last four rows.
    fade = np.clip((1211 - yy) / 4, 0, 1)
    old = rgba[y0:y1, x0:x1].astype(float)
    rgb = color*fade[..., None] + old[..., :3]*(1-fade[..., None])
    alpha = target_a*fade + old[..., 3]*(1-fade)
    patch = np.dstack([rgb, alpha]).round().clip(0, 255).astype('uint8')
    patch[patch[..., 3] == 0] = 0
    out[y0:y1, x0:x1] = patch
    return out


def neck_top_cover():
    """Only opaque face/ear/front/side pixels may hide the new neck material."""
    layers = json.loads((R.ROOT/'work/s1/model/layers.json').read_text(encoding='utf-8'))['layers']
    cover = np.zeros((3072,2048),bool)
    for layer in layers:
        if layer['hidden'] or not (layer['group'] in ('Ears','Hair/Front','Hair/Side') or layer['name']=='face_fill'):
            continue
        path = (R.ROOT/'work/s1/model'/layer['file']).resolve()
        m = R.metadata(path.parent)[layer['name']] if (path.parent/'_meta.json').exists() else layer
        a = np.array(Image.open(path).convert('RGBA'))[...,3]
        y,x = m['top'],m['left']
        cover[y:y+a.shape[0],x:x+a.shape[1]] |= a==255
    return cover


def neck_top(neck, line, shadow):
    """S3 neck2: open-ended sides and a transparent top, without a cap outline."""
    neck, line = neck.copy(), line.copy()
    x0,y0,x1,y1 = 900,850,1360,974
    sl = np.s_[y0:y1,x0:x1]
    yy,xx = np.mgrid[y0:y1,x0:x1].astype(float)
    smooth = lambda t: np.clip(t,0,1)**2*(3-2*np.clip(t,0,1))
    # Continue the neighbouring side directions, not the previous closing arc.
    # The right edge follows the intact line's ~0.325px-per-row inclination.
    left_edge = 908.5 + .06*(yy-960)
    right_edge = 1329.56 - .325*(yy-960)
    left_depth, right_depth = xx-left_edge, right_edge-xx
    side_alpha = np.clip(left_depth+.5,0,1)*np.clip(right_depth+.5,0,1)
    top_alpha = smooth((yy-860)/40)
    na = np.rint(side_alpha*top_alpha*255).astype('uint8')
    # Continue the colour after the unchanged chin shadow is baked at export.
    # Above its y950 boundary use the shaded reference; inside it solve for
    # underlying skin. Never change the shadow PNG or original neck below y960.
    profile = neck[960]
    xs = np.flatnonzero(profile[:,3]==255)
    sa = shadow[960,:,3:4].astype(float)/255
    reference = profile[:,:3]*(1-sa)+shadow[960,:,:3]*sa
    target = np.stack([np.interp(xx,xs,reference[xs,c]) for c in range(3)],-1)
    sa = shadow[sl][...,3:4].astype(float)/255
    assert np.all(sa<1), 'cannot invert an opaque shadow'
    skin = np.clip((target-shadow[sl][...,:3]*sa)/(1-sa),0,255)
    new_neck = np.dstack([np.rint(skin).astype('uint8'),na])
    # Separate side strokes taper in both width and opacity towards y884.
    # There is deliberately no segment across the top of the neck.
    taper = smooth((yy-884)/48)
    width = 6.75*taper
    left = line[980,910:917,:3].astype(float)
    right_x = np.flatnonzero(line[980,1200:,3]>8)+1200
    right = line[980,right_x[::-1],:3].astype(float)
    new_line = np.zeros_like(new_neck)
    for depth, colors in ((left_depth,left),(right_depth,right)):
        # Integrate the strip across one pixel; multiplying two AA ramps
        # squares edge coverage and disconnects a subpixel tapered tip.
        coverage = np.clip(np.minimum(depth+.5,width)-np.maximum(depth-.5,0),0,1)
        alpha = coverage*taper*top_alpha
        color = np.stack([np.interp(depth/np.maximum(taper,.001),np.arange(len(colors)),colors[:,c]) for c in range(3)],-1)
        put = alpha>0
        new_line[...,:3][put] = np.rint(color[put]).astype('uint8')
        new_line[...,3][put] = np.rint(alpha[put]*255).astype('uint8')
    # Retain the original skin and blend the side ink into the intact outlines.
    fade = np.clip((973-yy)/10,0,1)
    cover = neck_top_cover()[sl]
    for out,patch in ((neck,new_neck),(line,new_line)):
        old = out[sl].copy()
        if out is neck:
            mixed = patch.copy()
            keep = (yy>=960)&(old[...,3]>0)
            mixed[keep] = old[keep]
        else:
            a = patch[...,3:4]*fade[...,None]+old[...,3:4]*(1-fade[...,None])
            rgb = (patch[...,:3].astype(float)*patch[...,3:4]*fade[...,None]+
                   old[...,:3].astype(float)*old[...,3:4]*(1-fade[...,None]))/np.maximum(a,1)
            mixed = np.rint(np.dstack([rgb,a])).clip(0,255).astype('uint8')
        mixed[mixed[...,3]==0] = 0
        changed = np.any(mixed!=old,-1)
        assert not np.any(changed & ~cover), 'neck top escapes opaque head coverage'
        out[sl] = mixed
    assert not np.any(line[850:974,940:1300,3]), 'top outline remains'
    return neck,line

def repair_arrays(parts, choker, shadow):
    parts['neck'], parts['neck_line'], parts['collar_R'] = neck_extension(parts['neck'], parts['neck_line'], parts['collar_R'], choker)
    parts['collar_back'] = collar_arc(parts['collar_back'])
    parts['neck'],parts['neck_line'] = neck_top(parts['neck'],parts['neck_line'],shadow)
    return parts


def repair(P):
    """Adapter for fresh float buffers in 4x_40's complete regeneration path."""
    names = R.TARGETS['body']+['collar_R']
    pack = lambda p: np.dstack([p[0], p[1]*255]).round().clip(0,255).astype('uint8')
    parts = repair_arrays({n: pack(P[n]) for n in names}, pack(P['choker']), pack(P['chin_shadow']))
    for n, v in parts.items():
        P[n] = (v[..., :3].astype(np.float32), v[..., 3].astype(np.float32)/255)


def main(apply=False, current=False):
    source = R.BODY if current else R.BEFORE / 'body'
    dest = R.BODY if apply else R.REVIEW / 'candidate_body'
    if not apply:
        dest.mkdir(exist_ok=True)
        for p in source.iterdir():
            if p.is_file(): shutil.copy2(p, dest / p.name)
    parts = {n: R.load(source, n) for n in R.TARGETS['body']+['collar_R']}
    originals = {n: a.copy() for n, a in parts.items()}
    choker = R.load(source, 'choker')
    shadow_rgba = R.load(source, 'chin_shadow')
    repair_arrays(parts, choker, shadow_rgba)
    cover = (originals['collar_R'][...,3]==255)|(choker[...,3]==255)|neck_top_cover()
    pair = lambda p: np.asarray(Image.alpha_composite(Image.alpha_composite(Image.fromarray(p['neck']),Image.fromarray(p['neck_line'])),Image.fromarray(p['collar_R'])))
    assert np.array_equal(pair(parts)[~cover],pair(originals)[~cover]), 'visible neck pixels changed'
    # S3 intentionally adds skin where neck was transparent. Keep every
    # previously existing neck pixel beneath the shadow byte-identical.
    shadow = (shadow_rgba[...,3]>0)&(originals['neck'][...,3]>0)
    assert np.array_equal(parts['neck'][shadow], originals['neck'][shadow])
    for n, v in parts.items(): R.save(dest, n, v)
    print('S2 r3 body:', dest)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--apply', action='store_true')
    p.add_argument('--current', action='store_true')
    main(**vars(p.parse_args()))


