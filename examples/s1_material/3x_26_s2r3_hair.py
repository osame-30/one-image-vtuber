"""S2 r3 m-2 / m-6 / m-3 / m-4. Deterministic, bounded material repairs.
Workspace Python -B this_file.py [--apply] [--current].
Default: immutable baseline -> review/s2r3_repair/candidate_hair.
3x_20 calls main(apply=True, current=True) after saving freshly split parts.
"""
import argparse, importlib, json, shutil
import numpy as np
from scipy import ndimage as ni
from scipy.interpolate import PchipInterpolator

R = importlib.import_module('99_s2r3_review')


def remove_back_islands(rgba):
    """Keep the largest alpha > 8, 8-neighbour component and its AA fringe."""
    a = rgba[..., 3]
    labels, n = ni.label(a > 8, structure=np.ones((3, 3), dtype=bool))
    assert n > 0, 'back hair has no opaque component'
    sizes = np.bincount(labels.ravel())
    main = 1 + int(np.argmax(sizes[1:]))
    # Assign faint edge pixels to the nearest >8 core; remove each island's fringe too.
    indices = ni.distance_transform_edt(labels == 0, return_distances=False, return_indices=True)
    owner = labels[tuple(indices)]
    remove = (a > 0) & (owner != main)
    out = rgba.copy()
    out[remove] = 0
    assert ni.label(out[..., 3] > 8, structure=np.ones((3, 3), dtype=bool))[1] == 1
    assert np.array_equal(out[labels == main], rgba[labels == main])
    assert np.array_equal(out[~remove], rgba[~remove])
    return out, {'components_before': int(n), 'components_after': 1,
                 'removed_core_pixels': int(sizes[1:].sum() - sizes[main]),
                 'removed_pixels_with_fringe': int(remove.sum())}


def hinge_flow(rgba):
    """Join existing upper/lower strand cross-sections along smooth curved paths."""
    out = rgba.copy()
    x0, y0, x1, y1 = R.BOXES['m6']
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(float)
    t = np.clip((yy - 790) / 83, 0, 1)
    top = np.array([660, 700, 713, 726, 748, 761, 796, 820.])
    bottom = np.array([640, 684, 698, 716, 734, 777, 800, 840.])
    # Match the slope of intact strands at both ends, turning through the curl.
    h00, h10, h01, h11 = 2*t**3-3*t*t+1, t**3-2*t*t+t, -2*t**3+3*t*t, t**3-t*t
    paths = (h00[..., None]*top + h01[..., None]*bottom
             + h10[..., None]*83*(-0.92) + h11[..., None]*83*0.95
             - 10*np.sin(np.pi*t[..., None])**2)
    upper, lower = np.empty_like(xx), np.empty_like(xx)
    for row in range(yy.shape[0]):
        upper[row] = np.interp(xx[row], paths[row, 0], top)
        lower[row] = np.interp(xx[row], paths[row, 0], bottom)
    colors = []
    for c in range(3):
        a = ni.map_coordinates(rgba[..., c].astype(float), [np.full_like(yy,790), upper], order=1)
        b = ni.map_coordinates(rgba[..., c].astype(float), [np.full_like(yy,873), lower], order=1)
        colors.append(a*(1-t) + b*t)
    color = np.stack(colors, -1)
    fade = np.clip(np.minimum.reduce([xx-x0, yy-y0, x1-1-xx, y1-1-yy])/4, 0, 1)
    # Keep the original silhouette and its outermost antialiasing pixels.
    inset = ni.distance_transform_edt(rgba[..., 3] > 128)[y0:y1, x0:x1]
    fade *= np.clip((inset-1)/2, 0, 1)
    old = rgba[y0:y1, x0:x1, :3]
    out[y0:y1, x0:x1, :3] = np.rint(old*(1-fade[..., None])+color*fade[..., None]).clip(0,255).astype('uint8')
    assert np.array_equal(out[..., 3], rgba[..., 3])
    return out


def gap_edge_r3(rgba):
    """Smooth only the small facing contour defects; retain the hair texture."""
    out = rgba.copy()
    x0, y0, x1, y1 = R.BOXES['m3']
    pad = 8
    a = rgba[y0-pad:y1+pad, x0-pad:x1+pad, 3].astype(float)/255
    core = a > 0.5
    signed = ni.distance_transform_edt(core)-ni.distance_transform_edt(~core)
    signed += a - np.where(core, 1.5, -0.5)
    target = np.clip(ni.gaussian_filter(signed, 1.25)+0.5, 0, 1)[pad:-pad, pad:-pad]
    yy, xx = np.mgrid[y0:y1, x0:x1]
    fade = np.clip(np.minimum.reduce([xx-x0, yy-y0, x1-1-xx, y1-1-yy])/3, 0, 1)
    old = rgba[y0:y1, x0:x1].copy()
    alpha = np.rint((old[...,3]/255*(1-fade)+target*fade)*255).astype('uint8')
    # Newly covered edge pixels inherit the nearest intact material colour.
    near = ni.distance_transform_edt(a < 0.98, return_distances=False, return_indices=True)
    rgb = rgba[y0-pad:y1+pad, x0-pad:x1+pad, :3][tuple(near)][pad:-pad, pad:-pad]
    old[..., :3] = np.where(((alpha>old[...,3]) & (old[...,3]<16))[...,None], rgb, old[...,:3])
    old[...,3] = alpha
    old[alpha==0] = 0
    out[y0:y1, x0:x1] = old
    return out


def gap_edge(rgba, name):
    """R4: explicit facing curves; the right fringe belongs to BOTH front layers."""
    out = gap_edge_r3(rgba)
    # Remove the scalloped skin-coloured fringe next to the right hair outline.
    # The lower bend joins the intact fringe below the eyebrow opening.
    x0,y0,x1,y1 = 900,670,925,717
    yy,xx = np.mgrid[y0:y1,x0:x1].astype(float)
    edge = PchipInterpolator([670,675,681,690,698,706,716],
                             [900,912.5,916,917,917.5,914.5,914.5])(yy)
    if name=='front hair_3': edge=np.maximum(edge,913.1)
    target = np.clip(xx-edge+0.5,0,1)*255
    fade = np.clip((716-yy)/5,0,1)
    old = out[y0:y1,x0:x1].copy()
    old[...,3] = np.rint(old[...,3]*(1-fade)+np.minimum(old[...,3],target)*fade).astype('uint8')
    old[old[...,3]==0]=0
    out[y0:y1,x0:x1]=old
    if name=='front hair_2':
        x0,y0,x1,y1 = 865,670,897,693
        yy,xx = np.mgrid[y0:y1,x0:x1].astype(float)
        edge = PchipInterpolator([865,871,878,885,891,896],
                                 [690,684,680.2,677.8,675.1,671])(xx)
        target = np.clip(edge-yy+0.5,0,1)*255
        fade = np.clip(np.minimum(xx-x0,x1-1-xx)/3,0,1)
        old=out[y0:y1,x0:x1].copy()
        old[...,3]=np.rint(old[...,3]*(1-fade)+np.minimum(old[...,3],target)*fade).astype('uint8')
        old[old[...,3]==0]=0
        out[y0:y1,x0:x1]=old
    return out


def hidden_cover(body, hair=None):
    masks = [R.load(R.ROOT/'work/s1/parts', n)[...,3] == 255 for n in ('face_fill','ear_L','ear_R')]
    masks.append(R.load(body,'neck')[...,3] == 255)
    cover=np.logical_or.reduce(masks)
    if hair is not None:
        # Crown and side repairs may also lie behind other hair layers.
        for n in R.metadata(hair):
            if n!='back hair': cover |= R.load(hair,n)[...,3]==255
    return cover


def back_flow(rgba, cover):
    """R4 minor m-2: curved lock shading in both occluded flat surfaces."""
    out = rgba.copy()
    safe = cover & (rgba[...,3] == 255)
    inset=ni.distance_transform_edt(safe)
    for crown,box in [(False,(560,800,851,1151)),(True,(620,100,1001,381))]:
        x0,y0,x1,y1=box
        yy,xx=np.mgrid[y0:y1,x0:x1].astype(float)
        fade=np.clip(np.minimum.reduce([inset[y0:y1,x0:x1]-2,xx-x0,yy-y0,x1-1-xx,y1-1-yy])/9,0,1)
        fade=fade*fade*(3-2*fade)
        if crown:
            fade*=np.clip(np.minimum(xx-x0,x1-1-xx)/28,0,1)
            arc=PchipInterpolator([620,650,700,750,800,850,900,950,1000],
                                  [337,288,228,182,151,131,118,109,113])(xx)
            flow=(yy-arc)/(1-.22*(xx-620)/380)
            locks=[(17,.36,1.9),(48,.43,2.4),(89,.32,2.1),(138,.39,2.7),(193,.28,2.0)]
        else:
            bend=PchipInterpolator([800,900,1000,1150],[625,695,805,930])(yy)
            flow=xx-bend
            locks=[(8,.33,2.0),(42,.40,2.4),(83,.35,2.7),(128,.40,2.3),(175,.30,2.0)]
        shade=np.zeros_like(xx)
        for offset,strength,width in locks:
            d=flow-offset
            shade+=(-strength*np.exp(-.5*(d/width)**2)
                    -.07*np.exp(-.5*((d-7)/10)**2)
                    +.20*np.exp(-.5*((d+11)/8)**2))
        old=rgba[y0:y1,x0:x1,:3]
        out[y0:y1,x0:x1,:3]=np.rint(old*(1+shade[...,None]*fade[...,None])).clip(0,255).astype('uint8')
    changed = np.any(out!=rgba,axis=-1)
    assert not (changed & ~cover).any(), 'back shading is visible at rest'
    assert np.array_equal(out[...,3],rgba[...,3]), 'back silhouette changed'
    return out


def main(apply=False, current=False):
    source = R.HAIR if current else R.BEFORE/'hair'
    dest = R.HAIR if apply else R.REVIEW/'candidate_hair'
    if not apply:
        dest.mkdir(exist_ok=True)
        for p in source.iterdir():
            if p.is_file(): shutil.copy2(p,dest/p.name)
    parts = {n:R.load(source,n) for n in R.TARGETS['hair']}
    parts['back hair'], report = remove_back_islands(parts['back hair'])
    parts['back hair'] = back_flow(parts['back hair'], hidden_cover(R.BODY if current else R.BEFORE/'body',source))
    parts['side hair_L'] = hinge_flow(parts['side hair_L'])
    for n in ('front hair_2','front hair_3'): parts[n] = gap_edge(parts[n], n)
    for n,v in parts.items(): R.save(dest,n,v)
    report.update(applied_to_material=apply, input=str(source), output=str(dest))
    (R.REVIEW/('hair_repair.json' if apply else 'hair_repair_candidate.json')).write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--apply', action='store_true')
    parser.add_argument('--current', action='store_true')
    main(**vars(parser.parse_args()))
