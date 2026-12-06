"""S2 M-2 / m-1 / m-3 / m-5: local deterministic hair repairs.
Called by 3x_20 after split/overlay fitting, so the overlay and seam decisions do not change.
Preview from the immutable baseline:
python -B examples/s1_material/3x_25_s2_hair_repair.py
All coordinates are PSD pixels. No source image or external tool is modified.
"""
import importlib, json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ni

ORIGIN = 400
# Bounds include the antialiasing fringe around the approximate reviewer coordinates.
REPAIR_BOXES = {'bridge':(970,774,1152,855), 'hinge_L':(695,790,797,873),
                'stripe_R':(1230,683,1300,721), 'gap':(861,666,918,704)}

def curve(start, segments):
    pts=[start]
    p0=np.array(start,float)
    for p1,p2,p3 in segments:
        t=np.linspace(0,1,41)[1:,None]
        q=(1-t)**3*p0+3*(1-t)**2*t*np.array(p1)+3*(1-t)*t*t*np.array(p2)+t**3*np.array(p3)
        pts.extend(map(tuple,q));p0=np.array(p3,float)
    return pts

def raster(points, box):
    x0,y0,x1,y1=box; s=8
    im=Image.new('L',((x1-x0)*s,(y1-y0)*s))
    ImageDraw.Draw(im).polygon([((x-x0)*s,(y-y0)*s) for x,y in points],fill=255)
    return np.asarray(im.resize((x1-x0,y1-y0),Image.Resampling.BOX),dtype=np.float32)/255

def silhouette(tag,box):
    if tag=='bridge':
        # Main V tip and three tapered side tips, following the original hair directions.
        edge=curve((1103,789),[
            ((1106,797),(1121,808),(1137,815)),
            ((1127,813),(1116,809),(1106,805)),
            ((1116,817),(1130,822),(1147,824)),
            ((1122,824),(1095,811),(1080,800)),
            ((1074,797),(1067,799),(1062,802)),
            ((1072,817),(1093,834),(1110,844)),
            ((1087,838),(1055,815),(1039,811)),
            ((1031,808),(1027,811),(1022,814)),
            ((1014,819),(1004,824),(996,827)),
            ((989,825),(979,822),(967,814)),
        ])
        return raster([(950,730),(1160,730),(1137,746),(1112,771)]+edge+[(950,794)],box)
    if tag=='hinge_L':
        edge=curve((786,788),[
            ((774,797),(754,814),(752,831)),
            ((752,844),(765,861),(779,875)),
        ])
        return raster([(680,780),(800,780)]+edge+[(680,880)],box)
    if tag=='stripe_R':
        edge=curve((1230,650),[
            ((1237,664),(1247,679),(1254,687)),
            ((1266,699),(1288,711),(1303,723)),
            ((1306,725),(1308,727),(1310,728)),
        ])
        return raster([(1315,640),(1225,640)]+edge+[(1315,720)],box)
    raise ValueError(tag)

def repaired_color(rgb,a,damaged,tag,x0,y0,full_rgb,full_a):
    # Reproject a clean cross-section of the original hair along the inspected local flow.
    yy,xx=np.mgrid[y0:y0+a.shape[0],x0:x0+a.shape[1]].astype(np.float32)
    if tag=='bridge':
        sx=xx+0.80*(yy-778)
        sx=np.where(xx<995,xx-0.45*(yy-778),sx)
        sy=np.full_like(sx,778)
    elif tag=='hinge_L':
        sx=xx+0.92*(yy-794)
        sy=np.full_like(sx,794)
        lower_mix=np.clip((yy-(834+0.28*(xx-710)))/10,0,1)
    else:
        sx=xx-0.68*(yy-680)
        sy=np.full_like(sx,680)
    coords=[sy,sx-ORIGIN]
    color=np.dstack([ni.map_coordinates(full_rgb[...,c],coords,order=1,mode='nearest') for c in range(3)])
    sample_a=ni.map_coordinates(full_a,coords,order=1,mode='nearest')
    if tag=='hinge_L':
        lower_coords=[np.full_like(yy,863),xx-0.95*(yy-863)-ORIGIN]
        lower_color=np.dstack([ni.map_coordinates(full_rgb[...,c],lower_coords,order=1,mode='nearest') for c in range(3)])
        lower_a=ni.map_coordinates(full_a,lower_coords,order=1,mode='nearest')
        color=color*(1-lower_mix[...,None])+lower_color*lower_mix[...,None]
        sample_a=sample_a*(1-lower_mix)+lower_a*lower_mix
    lum=rgb @ np.array([0.299,0.587,0.114],np.float32)
    valid=(a>0.98)&~damaged&(lum>85)&(lum<197)
    fallback=np.median(rgb[valid],axis=0)
    if tag!='hinge_L': color=np.where((sample_a>0.98)[...,None],color,fallback)
    return np.clip(color,0,255)


def repair_parts(parts, visible_rgb, visible_a, rim):
    """Input arrays cover x400:1750, y0:1300, as in 3x_20.BOX.
    Only front / left side / stray / base layers are candidates; no Glasses/Over writes.
    """
    names=[n for n in parts if n.startswith('front hair') or n in ('side hair_L','hair base','stray hair')]
    edited={}
    for tag,box in REPAIR_BOXES.items():
        x0,y0,x1,y1=box
        sl=np.s_[y0:y1,x0-ORIGIN:x1-ORIGIN]
        olda=visible_a[sl]
        oldrgb=visible_rgb[sl]
        if tag=='gap':
            # Smooth the contour, not the hair texture. All replacement colours are sampled pixels.
            smooth=ni.gaussian_filter(ni.binary_opening(olda>0.5,iterations=2).astype(np.float32),1.0)
            target=np.minimum(olda,np.clip((smooth-0.35)/0.30,0,1))
            # Feather the repair into the unmodified contour over the outer 3 pixels.
            yy,xx=np.mgrid[:y1-y0,:x1-x0]
            fade=np.clip(np.minimum.reduce([xx,yy,x1-x0-1-xx,y1-y0-1-yy])/3,0,1)
            target=olda*(1-fade)+target*fade
            color=oldrgb
            recolor=np.zeros_like(olda,dtype=bool)
        else:
            target=silhouette(tag,box)
            # Limit the repair to the drawn boundary; original opaque cores outside the erasure retain their RGB.
            damaged=ni.binary_dilation(rim[sl]>0.5,iterations=3)
            if tag=='bridge':
                yy,xx=np.mgrid[y0:y1,x0:x1]
                damaged|=((xx<1019)&(yy>801))|((xx>1028)&(yy>793)&(yy<809))
            if tag=='stripe_R':
                damaged|=np.mgrid[y0:y1,x0:x1][0]>688
            valid=(olda>0.98)&~damaged
            assert valid.any(),tag
            color=repaired_color(oldrgb,olda,damaged,tag,x0,y0,visible_rgb,visible_a)
            # Smoothly join the silhouette to intact contours at the patch boundary.
            yy,xx=np.mgrid[y0:y1,x0:x1]
            fade=np.clip(np.minimum.reduce([xx-x0,yy-y0,x1-1-xx,y1-1-yy])/4,0,1)
            if tag=='bridge': fade=np.clip(np.minimum.reduce([xx-x0,yy-y0,x1-1-xx,y1-1-yy])/2,0,1)
            if tag=='stripe_R': fade*=np.clip((yy-685)/4,0,1)
            target=olda*(1-fade)+target*fade
            # Restore a narrow outline only where the erased band meets the new edge.
            inside=ni.distance_transform_edt(target>0.5)
            edge=np.clip((2.0-inside)/1.2,0,1)
            dark=np.percentile(oldrgb[valid],5,axis=0)
            color=color*(1-edge[...,None])+dark*edge[...,None]
            recolor=damaged | ((target>olda)&(olda<0.99))
            blend=ni.gaussian_filter(recolor.astype(np.float32),0.7)
            blend=np.maximum(blend,recolor.astype(np.float32)*0.95)
            margin=np.clip(np.minimum.reduce([xx-x0,yy-y0,x1-1-xx,y1-1-yy])/4,0,1)
            blend*=margin
            color=oldrgb*(1-blend[...,None])+color*blend[...,None]
        for name in names:
            prgb,pa=parts[name]
            local=pa[sl]
            if not np.any(local>0):continue
            # Retain the layer ownership and existing overlaps. New edge pixels belong to the nearest owned hair.
            owned=local>0.1
            near=ni.distance_transform_edt(~(olda>0.1),return_distances=False,return_indices=True)
            own=owned | (owned[near[0],near[1]] & (olda<0.1))
            ratio=np.divide(local,olda,out=np.zeros_like(local),where=olda>0.001)
            ratio=np.where((olda<0.1)&own,1,ratio)
            na=np.minimum(target*np.clip(ratio,0,1),1)*own
            # Shared rgb buffers belong to the extractor; copy before editing a single part.
            if name not in edited:
                prgb=prgb.copy();pa=pa.copy();parts[name]=(prgb,pa);edited[name]=True
            prgb[sl]=np.where((recolor&own)[...,None],color,prgb[sl])
            pa[sl]=na
    # Remove detached small cores on the left. 8-bit alpha <=16 must not join a floating fragment to a real lock.
    removed={}
    for name in names:
        prgb,pa=parts[name]
        lab,n=ni.label(pa>16/255,structure=np.ones((3,3)))
        size=np.bincount(lab.ravel())
        doomed=[]
        for k in np.flatnonzero((size<=100)&(np.arange(len(size))>0)):
            ys,xs=np.nonzero(lab==k)
            if xs.min()+ORIGIN>=440 and xs.max()+ORIGIN<600 and ys.min()>=380 and ys.max()<780:doomed.append(k)
        if not doomed:continue
        near=ni.distance_transform_edt(lab==0,return_distances=False,return_indices=True)
        remove=np.isin(lab[near[0],near[1]],doomed)&(pa>0)
        if name not in edited:prgb=prgb.copy();pa=pa.copy();parts[name]=(prgb,pa);edited[name]=True
        removed[name]=int(remove.sum());pa[remove]=0
    # Patch-edge feathering can retain faint disconnected pixels. Remove only tiny
    # quantized islands wholly inside a repair box; do not touch intact hair elsewhere.
    faint={}
    for name in names:
        prgb,pa=parts[name]
        lab,_=ni.label(pa>=0.5/255,structure=np.ones((3,3)))
        size=np.bincount(lab.ravel())
        for k in np.flatnonzero((size<=8)&(np.arange(len(size))>0)):
            ys,xs=np.nonzero(lab==k)
            if not any(xs.min()+ORIGIN>=x0 and xs.max()+ORIGIN<x1 and ys.min()>=y0 and ys.max()<y1 for x0,y0,x1,y1 in REPAIR_BOXES.values()):continue
            if name not in edited:prgb=prgb.copy();pa=pa.copy();parts[name]=(prgb,pa);edited[name]=True
            pa[lab==k]=0
            faint[name]=faint.get(name,0)+int(size[k])
    print('S2 removed faint patch islands:',faint)
    print('S2 removed left detached alpha pixels:',removed)
    print('S2 repaired layers:',', '.join(edited))
    return parts

def repair_back(rgb,a,cover):
    """m-5: three small notches and restrained light/dark strands, strictly under opaque face/ear pixels."""
    x0,y0,x1,y1=560,800,760,1150
    sl=np.s_[y0:y1,x0:x1]
    hidden=ni.binary_erosion(cover>0.999,iterations=2)[sl]
    yy,xx=np.mgrid[y0:y1,x0:x1]
    old=a[sl].copy()
    # Create tapered notches in the old silhouette without extending it into the visible white background.
    dist=ni.distance_transform_edt(a>0.5)[sl]
    cut=np.zeros_like(old)
    for cy,depth,width in [(909,9,13),(952,12,16),(997,10,15)]:
        cut=np.maximum(cut,depth*np.maximum(0,1-np.abs(yy-cy)/width))
    inset=np.minimum(ni.distance_transform_edt(hidden),np.minimum.reduce([xx-x0,yy-y0,x1-1-xx,y1-1-yy]))
    weight=np.clip((inset-1)/12,0,1)
    weight=weight*weight*(3-2*weight)
    cut*=weight
    edge=np.clip(dist-cut,0,1)
    na=old*np.where(hidden,edge,1)
    phase=(xx-0.28*(yy-850)-625)/47
    shade=(0.075*np.sin(phase*2*np.pi)-0.025*np.cos(phase*4*np.pi))*weight
    color=np.clip(rgb[sl]*(1+shade[...,None]),0,255)
    new_edge=np.clip((2-ni.distance_transform_edt(na>0.5))/1.5,0,1)*hidden*(cut>0)*(na>0)
    color=color*(1-new_edge[...,None])+np.array([53,43,37])*new_edge[...,None]
    changed=int(np.any(color!=rgb[sl],axis=-1).sum())
    assert not np.any((na!=old)&~hidden)
    assert not np.any(np.any(color!=rgb[sl],axis=-1)&~hidden)
    rgb=rgb.copy();a=a.copy();rgb[sl]=color;a[sl]=na
    print('S2 back hidden RGB pixels:',changed,'alpha pixels:',int((na!=old).sum()))
    return rgb,a

def preview():
    R=importlib.import_module('3x_98_s2_repair_review')
    before=R.BEFORE;dest=Path('work/s1/parts_hair/_work/s2_repair_candidate')
    dest.mkdir(exist_ok=True)
    spec=R.spec_at(before);parts={}
    crop=(400,0,1750,1300)
    for L in spec['layers']:
        if L['name']=='back hair':continue
        v=np.asarray(R.layer(before,L).crop(crop),dtype=np.float32)
        parts[L['name']]=(v[...,:3],v[...,3]/255)
    hv=np.asarray(Image.open(before/'hair_visible.png').crop(crop),dtype=np.float32)
    rim=np.asarray(Image.open(before/'rim_mask.png').crop(crop))[...,3]/255
    repair_parts(parts,hv[...,:3],hv[...,3]/255,rim)
    meta={}
    for L in spec['layers']:
        n=L['name']
        if n=='back hair':
            K=importlib.import_module('3x_00_common')
            cover=np.maximum.reduce([K.face_load(k)[1] for k in ('face_fill','ear_L','ear_R')])
            v=np.asarray(R.layer(before,L),dtype=np.float32)
            br,ba=repair_back(v[...,:3],v[...,3]/255,cover)
            arr=np.dstack([np.clip(br+0.5,0,255),np.clip(ba*255+0.5,0,255)]).astype('uint8')
            arr[arr[...,3]==0]=0
            im=Image.open(before/L['file']);w,h=im.size
            Image.fromarray(arr[L['top']:L['top']+h,L['left']:L['left']+w]).save(dest/L['file'])
            meta[n]={'left':L['left'],'top':L['top']};continue
        rgb,a=parts[n];a8=np.clip(a*255+0.5,0,255).astype('uint8');ys,xs=np.nonzero(a8)
        l=max(0,int(xs.min())-2);t=max(0,int(ys.min())-2);r=min(a8.shape[1],int(xs.max())+3);b=min(a8.shape[0],int(ys.max())+3)
        arr=np.dstack([np.clip(rgb+0.5,0,255).astype('uint8'),a8])[t:b,l:r];arr[arr[...,3]==0]=0
        Image.fromarray(arr).save(dest/L['file']);L['left']=l+400;L['top']=t;meta[n]={'left':l+400,'top':t}
    (dest/'layers_hair.json').write_text(json.dumps(spec,indent=1));(dest/'_meta.json').write_text(json.dumps(meta,indent=1))
    old=Image.open(before/'rest.png');new=R.render(dest);new.save(dest/'rest.png')
    h0=R.background(R.hair_only(before,['Hair/Front','Hair/Side']));h1=R.background(R.hair_only(dest,['Hair/Front','Hair/Side']))
    for tag,box in R.BOXES.items():
        scale=4 if tag in ('bridge','hinge_L') else 5 if tag in ('stripe_R','gap','stray_tip') else 2
        R.sheet([old,new,h0,h1],box,['before full','candidate full','before hair / no over','candidate hair / no over'],R.REVIEW/f'candidate_{tag}.png',scale,2)
    print('Preview:',dest)

if __name__=='__main__':preview()
