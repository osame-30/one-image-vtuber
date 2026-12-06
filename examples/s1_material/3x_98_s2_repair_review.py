"""S2 hair repair baseline / local image review. Run from the repo root.
PowerShell: python -B examples/s1_material/3x_98_s2_repair_review.py snapshot|inspect|compare
Does not write outside work/. Baseline is immutable; never replaces round3_rest.png.
"""
from pathlib import Path
import hashlib, importlib, json, shutil, sys
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ni

HAIR = Path('work/s1/parts_hair')
BEFORE = HAIR / '_work/s2_repair_before'
REVIEW = HAIR / 'review/s2_repair'
SIZE = (2048, 3072)
BOXES = {
    'bridge': (950, 735, 1150, 865),
    'hinge_L': (690, 785, 805, 878),
    'stripe_R': (1195, 650, 1320, 735),
    'gap': (855, 650, 925, 710),
    'stray_L': (440, 380, 610, 765),
    'back_L': (550, 790, 770, 1160),
    'stray_tip': (510, 712, 572, 764),
}

def spec_at(folder):
    return json.loads((folder / 'layers_hair.json').read_text())

def layer(folder, L):
    out = Image.new('RGBA', SIZE)
    out.paste(Image.open(folder / L['file']).convert('RGBA'), (L['left'], L['top']))
    return out

def hair_only(folder, groups=None):
    out = Image.new('RGBA', SIZE)
    for L in spec_at(folder)['layers']:
        if L['group'].startswith('Glasses') or (groups and L['group'] not in groups):
            continue
        out.alpha_composite(layer(folder, L))
    return out

def render(folder, with_over=True, baseline_back=False):
    # Reuse the established whole-model ordering, substituting current hair positions.
    model = Path('work/s1/model')
    layers = json.loads((model / 'layers.json').read_text())['layers']
    hs = {L['name']: L for L in spec_at(folder)['layers']}
    if not any(L['group'].startswith('Glasses/Over') for L in layers):
        i = max(i for i,L in enumerate(layers) if L['group']=='Hair/Front') + 1
        layers[i:i] = [dict(L, file='../parts_hair/'+L['file']) for L in hs.values() if L['group']=='Glasses/Over']
    out = Image.new('RGBA', SIZE, (255,255,255,255))
    for L in layers:
        if L.get('hidden') or (not with_over and L['group'].startswith('Glasses/Over')):
            continue
        if 'parts_hair/' in L['file'] and L['name'] in hs:
            if baseline_back and L['name']=='back hair':
                original=next(v for v in spec_at(BEFORE)['layers'] if v['name']=='back hair')
                out.alpha_composite(layer(BEFORE,original))
            else:
                out.alpha_composite(layer(folder,hs[L['name']]))
        else:
            out.alpha_composite(Image.open(model/L['file']).convert('RGBA'), (L['left'],L['top']))
    return out.convert('RGB')

def background(im, color=(88,135,110)):
    out=Image.new('RGBA',SIZE,(*color,255)); out.alpha_composite(im)
    return out.convert('RGB')

def sheet(images, box, labels, outfile, scale=4, cols=3, grid=False):
    w,h=(box[2]-box[0])*scale,(box[3]-box[1])*scale
    canvas=Image.new('RGB',(cols*(w+8)+8,((len(images)+cols-1)//cols)*(h+28)+8),(40,40,40))
    d=ImageDraw.Draw(canvas)
    for i,(im,label) in enumerate(zip(images,labels)):
        x,y=8+(i%cols)*(w+8),8+(i//cols)*(h+28)
        tile=im.crop(box).convert('RGB').resize((w,h),Image.Resampling.NEAREST if grid else Image.Resampling.LANCZOS)
        if grid:
            td=ImageDraw.Draw(tile)
            for gx in range(((box[0]+9)//10)*10,box[2],10):
                tx=(gx-box[0])*scale; td.line((tx,0,tx,9),fill=(255,0,0)); td.text((tx+1,10),str(gx),fill=(255,20,20))
            for gy in range(((box[1]+9)//10)*10,box[3],10):
                ty=(gy-box[1])*scale; td.line((0,ty,9,ty),fill=(255,0,0)); td.text((1,ty+1),str(gy),fill=(255,20,20))
        d.text((x,y),label,fill='white');canvas.paste(tile,(x,y+20))
    canvas.save(outfile)

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def snapshot():
    assert not BEFORE.exists(), 'Baseline already exists; do not overwrite it.'
    BEFORE.mkdir(parents=True)
    for p in HAIR.glob('*.png'): shutil.copy2(p,BEFORE/p.name)
    for f in ['_meta.json','layers_hair.json']: shutil.copy2(HAIR/f,BEFORE/f)
    for f in ['hair_visible.png','hair_visible_behind.png','rim_mask.png','round3_rest.png']:
        shutil.copy2(HAIR/'_work'/f,BEFORE/f)
    (BEFORE/'scripts').mkdir()
    for f in ['3x_10_hair_visible.py','3x_20_hair_split.py','3x_90_hair_assemble.py']:
        shutil.copy2(Path('work/s1/scripts')/f,BEFORE/'scripts'/f)
    for f in ['over_bridge.png','over_eyeL.png','over_eyeR.png']:
        shutil.copy2(HAIR/'review'/f,BEFORE/f)
    render(HAIR).save(BEFORE/'rest.png')
    render(HAIR,False).save(BEFORE/'no_over.png')
    protected = [HAIR/'_work/round3_rest.png',Path('work/s1/base/base_2x.png'),Path('work/s1/model/layers.json'),Path('work/s1/parts_body/layers_body.json')]
    for L in json.loads(Path('work/s1/model/layers.json').read_text())['layers']:
        p=Path('work/s1/model')/L['file']
        if 'parts_hair/' not in L['file']:protected.append(p)
    for L in json.loads(Path('work/s1/parts/layers.json').read_text())['layers']:
        protected.append(Path('work/s1/parts')/L['file'])
    protected += [Path('work/s1/parts/layers.json')]
    (BEFORE/'protected_hashes.json').write_text(json.dumps({str(p):sha(p) for p in protected},indent=2))
    print('Saved immutable baseline:',BEFORE)

def inspect():
    REVIEW.mkdir(parents=True,exist_ok=True)
    base=Image.open('work/s1/base/base_2x.png').convert('RGB')
    hv=Image.open(BEFORE/'hair_visible.png').convert('RGBA')
    rest=Image.open(BEFORE/'rest.png').convert('RGB')
    for tag,box in BOXES.items():
        sc=6 if tag in ('stripe_R','gap') else 4 if tag in ('bridge','hinge_L') else 2
        sheet([base,rest,background(hv),hv.getchannel('A')],box,['base_2x','before: full model','before: visible hair','before: alpha'],REVIEW/f'inspect_{tag}.png',sc,2,True)
    out={}
    for L in spec_at(BEFORE)['layers']:
        if L['group'].startswith('Glasses'):continue
        a=np.asarray(Image.open(BEFORE/L['file']))[...,3]
        lab,n=ni.label(a>0,structure=np.ones((3,3)))
        counts=np.bincount(lab.ravel())
        islands=[]
        for k in np.flatnonzero((counts<100)&(np.arange(len(counts))>0)):
            ys,xs=np.nonzero(lab==k)
            islands.append({'pixels':int(counts[k]),'alpha_max':int(a[lab==k].max()),'box':[int(xs.min()+L['left']),int(ys.min()+L['top']),int(xs.max()+L['left']+1),int(ys.max()+L['top']+1)]})
        out[L['name']]=islands
    (REVIEW/'islands_before.json').write_text(json.dumps(out,indent=2))
    print('Saved inspection sheets and islands_before.json')


def metrics(a,b,mask):
    d=np.abs(np.asarray(a,dtype=np.int16)-np.asarray(b,dtype=np.int16))
    values=d[mask]
    return {'pixels':int(mask.sum()),'mean_abs_rgb':float(values.mean()),
            'mean_max_rgb':float(values.max(-1).mean()),'max':int(values.max()),
            'changed_pixels':int(np.any(values!=0,axis=-1).sum())}

def compare(folder=HAIR):
    repair=importlib.import_module('3x_25_s2_hair_repair')
    old=Image.open(BEFORE/'rest.png').convert('RGB')
    new=render(folder)
    no_over=render(folder,False)
    new.save(REVIEW/'after_rest.png')
    no_over.save(REVIEW/'after_no_over.png')
    base=Image.open('work/s1/base/base_2x.png').convert('RGB')
    front_groups=['Hair/Front','Hair/Side','Hair/Base','Hair/Ahoge']
    h0=hair_only(BEFORE,front_groups);h1=hair_only(folder,front_groups)
    for tag,box in BOXES.items():
        u,v=h0,h1
        if tag=='back_L':
            u=layer(BEFORE,next(L for L in spec_at(BEFORE)['layers'] if L['name']=='back hair'))
            v=layer(folder,next(L for L in spec_at(folder)['layers'] if L['name']=='back hair'))
        scale=4 if tag in ('bridge','hinge_L') else 6 if tag in ('stripe_R','gap','stray_tip') else 2
        sheet([old,new,background(u),background(v)],box,
              ['before: full model','after: full model','before: hair / no over','after: hair / no over'],
              REVIEW/f'compare_{tag}.png',scale,2)
        if tag in ('bridge','hinge_L','stripe_R','gap'):
            sheet([u.getchannel('A'),v.getchannel('A'),background(u,(35,35,35)),background(v,(35,35,35))],box,
                  ['before alpha','after alpha','before on dark','after on dark'],
                  REVIEW/f'alpha_{tag}.png',scale,2)
    delta=np.abs(np.asarray(new,dtype=np.int16)-np.asarray(old,dtype=np.int16))
    heat=Image.fromarray(np.clip(delta*5,0,255).astype('uint8'))
    sheet([old,new],(440,0,1700,1300),['before full head','after full head'],REVIEW/'compare_head.png',1,2)
    sheet([heat],(440,0,1700,1300),['absolute RGB difference x5'],REVIEW/'difference_head_x5.png',1,1)
    allowed=np.zeros((SIZE[1],SIZE[0]),bool)
    for x0,y0,x1,y1 in list(repair.REPAIR_BOXES.values())+[(440,380,600,780),(560,800,760,1150)]:
        allowed[y0:y1,x0:x1]=True
    boxes={**repair.REPAIR_BOXES,
        'bridge_requested':(1000,780,1120,830),'round_blob':(1000,800,1015,830),
        'hinge_requested':(700,800,790,860),'stripe_requested':(1213,677,1230,682),
        'gap_requested':(869,668,911,690),'stray_left':(440,380,600,780),
        'stray_fragment':(541,724,559,744),'back_left':(560,800,760,1150)}
    results={}
    for name,box in boxes.items():
        mask=np.zeros_like(allowed);x0,y0,x1,y1=box;mask[y0:y1,x0:x1]=True
        results[name]={'box':box,**metrics(new,old,mask)}
    results['outside_repairs']=metrics(new,old,~allowed)
    results['whole_canvas']=metrics(new,old,np.ones_like(allowed))
    back_delta=metrics(new,render(folder,baseline_back=True),np.ones_like(allowed))
    assert back_delta['max']==0,'back hair repair affects the static composite'
    old_spec=spec_at(BEFORE);new_spec=spec_at(folder)
    assert [L['name'] for L in old_spec['layers']]==[L['name'] for L in new_spec['layers']]
    by_name={L['name']:L for L in new_spec['layers']}
    layers={}
    for L in old_spec['layers']:
        N=by_name[L['name']]
        aa=np.asarray(layer(BEFORE,L));bb=np.asarray(layer(folder,N))
        change=np.any(aa!=bb,axis=-1)
        layers[L['name']]={'changed_rgba_pixels':int(change.sum()),'alpha_changed_pixels':int((aa[...,3]!=bb[...,3]).sum()),
                          'outside_allowed_pixels':int((change&~allowed).sum()),
                          'sha256':sha(folder/N['file'])}
        assert not np.any(change&~allowed),L['name']
        if L['name'].startswith('glasses_frame_over'):
            assert not change.any(),L['name']
            assert L==N,L['name']
        if L['name']=='back hair':
            K=importlib.import_module('3x_00_common')
            cover=np.maximum.reduce([K.face_load(n)[1] for n in ('face_fill','ear_L','ear_R')])
            assert np.all(cover[change]==1),'back repair is not completely covered by face/ears'
            layers[L['name']]['all_changed_pixels_behind_opaque_face_ear']=True
    protected=json.loads((BEFORE/'protected_hashes.json').read_text())
    changed_inputs=[p for p,h in protected.items() if sha(p)!=h]
    assert not changed_inputs,changed_inputs
    assert results['outside_repairs']['max']==0,results['outside_repairs']
    stats={'formula':'mean(abs(after RGB - before RGB)), all pixels and all 3 channels, 0..255; static S1 whole-model PNG composite, not an S2 pose render',
           'regions':results,'layers':layers,'protected_inputs_unchanged':True,
           'overlay_rgba_and_positions_identical':True,'back_only_static_difference':back_delta}
    (REVIEW/'metrics.json').write_text(json.dumps(stats,indent=2))
    print(json.dumps({'regions':results,'changed_layers':{n:d['changed_rgba_pixels'] for n,d in layers.items() if d['changed_rgba_pixels']},
                      'overlay_unchanged':True,'protected_inputs_unchanged':True},indent=2))
    if folder==HAIR:
        from psd_tools import PSDImage
        psd=PSDImage.open(HAIR/'hair_s1.psd')
        psd_layers={L.name:L for L in psd.descendants() if not L.is_group()}
        assert psd.size==SIZE
        assert set(psd_layers)==set(by_name)
        for name,L in psd_layers.items():
            N=by_name[name];im=Image.open(HAIR/N['file']).convert('RGBA')
            assert (L.left,L.top)==(N['left'],N['top']),name
            assert np.array_equal(np.asarray(L.topil().convert('RGBA')),np.asarray(im)),name
        check={'size':psd.size,'leaf_layers':len(psd_layers),'all_layer_png_pixels_and_positions_equal':True,'psd_sha256':sha(HAIR/'hair_s1.psd')}
        (REVIEW/'psd_check.json').write_text(json.dumps(check,indent=2))
        print('PSD read-only verification:',check)


if __name__=='__main__':
    {'snapshot':snapshot,'inspect':inspect,'compare':compare,'candidate':lambda:compare(HAIR/'_work/s2_repair_candidate')}[sys.argv[1]]()
