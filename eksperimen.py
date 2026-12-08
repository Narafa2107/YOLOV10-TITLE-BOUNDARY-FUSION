"""Eksperimen P09. Semua path data paket relatif terhadap modul ini."""
import argparse
import json
import math
from collections import Counter
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
OUTPUT = ROOT / 'hasil'

def read(path):
    return json.loads(path.read_text())

def save(path, value):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(value, indent=2))

def iou(a, b):
    area = lambda q: max(0, q[2]-q[0]) * max(0, q[3]-q[1])
    inter = max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))
    union = area(a) + area(b) - inter
    return inter/union if union else 0

def pairs_for(rows):
    candidates = []
    for i, a in enumerate(rows):
        for j, b in enumerate(rows):
            if a['crop_id'] == 0 and b['crop_id'] == 1 and a['class_id'] == b['class_id']:
                overlap = iou(a['xyxy'], b['xyxy'])
                if overlap >= .5:
                    candidates.append((-overlap, i, j))
    used, pairs = set(), []
    for _, i, j in sorted(candidates):
        if i not in used and j not in used:
            pairs.append((i,j))
            used.update((i,j))
    return pairs

def fuse(raw, pairs, distance):
    rows = raw['crop_detections_global_coordinates']
    start = raw['crop_origins'][1][0]
    end = raw['image_size_wh'][0] - start
    used = {i for pair in pairs for i in pair}
    out = [r.copy() for i,r in enumerate(rows) if i not in used]
    details = []
    for i,j in pairs:
        a,b = rows[i],rows[j]
        ds = [end-a['xyxy'][2], b['xyxy'][0]-start]
        weights = [r['confidence'] * (min(1,max(.1,d/32)) if distance else 1) for r,d in zip((a,b),ds)]
        box = [(weights[0]*x+weights[1]*y)/sum(weights) for x,y in zip(a['xyxy'],b['xyxy'])]
        out.append(dict(class_id=a['class_id'],confidence=max(a['confidence'],b['confidence']),xyxy=box))
        details.append(dict(pair=[i,j], distances=ds, weights=weights, xyxy=box, pair_iou=iou(a['xyxy'],b['xyxy'])))
    return out, details

def target(row, annotations, cat_ids):
    candidates=[]
    for g in annotations:
        if g['iscrowd'] or g['category_id'] != cat_ids[row['class_id']]: continue
        x,y,w,h = g['bbox']
        candidates.append((iou(row['xyxy'],[x,y,x+w,y+h]),g['id']))
    overlap, gid = max(candidates, default=(0,None))
    return gid if overlap >= .5 else None

def evaluate(raw, coco):
    rows=raw['crop_detections_global_coordinates']
    cat_ids=sorted(c['id'] for c in coco['categories'])
    annotations=[g for g in coco['annotations'] if g['image_id']==raw['coco_image_id']]
    start=raw['crop_origins'][1][0]; end=raw['image_size_wh'][0]-start
    # Seams: ground-truth boxes intersecting the overlap strip.
    seam={g['id'] for g in annotations if g['bbox'][0]<end and g['bbox'][0]+g['bbox'][2]>start}
    def duplicates(items):
        hits=Counter(target(r,annotations,cat_ids) for r in items)
        return sum(max(0,hits[g]-1) for g in seam)
    t=perf_counter(); pairs=pairs_for(rows); pairing=perf_counter()-t
    results={'utuh':raw['full_image_detections']}
    detail={}; times={}
    for name,distance in [('skor',False),('jarak',True)]:
        t=perf_counter(); results[name],detail[name]=fuse(raw,pairs,distance)
        times[name]=1000*(perf_counter()-t+pairing)
    for k,(i,j) in enumerate(pairs):
        left,right=[target(rows[n],annotations,cat_ids) for n in (i,j)]
        for name in detail:
            d=detail[name][k];d.update(gt_left=left,gt_right=right)
            if left is not None and left==right:
                g=next(g for g in annotations if g['id']==left);x,y,w,h=g['bbox']
                d['iou_target']=iou(d['xyxy'],[x,y,x+w,y+h])
    dup={name:duplicates(items) for name,items in results.items()}
    dup['mentah']=duplicates(rows)
    return dict(image_id=raw['coco_image_id'],predictions=results,pairs=detail,duplicates=dup,fusion_ms=times)

def replay():
    result=evaluate(read(DATA/'prediksi_awal.json'),read(DATA/'instances_subset.json'))
    for name,ds in result['pairs'].items():
        for d in ds: print(name,d['gt_left'], 'bobot', [round(w,4) for w in d['weights']], 'IoU',round(d['iou_target'],4))
    return result

def infer(model, im, image_id, settings):
    w,h=im.size; cw=math.ceil(w/1.8);start=w-cw
    def predict(view, offset, crop_id):
        result=model.predict(view,**settings)[0]
        return [dict(xyxy=[x+offset,y,x2+offset,y2],confidence=s,class_id=int(c),crop_id=crop_id)
                for x,y,x2,y2,s,c in result.boxes.data.cpu().tolist()]
    t=perf_counter();full=predict(im,0,None);full_ms=1000*(perf_counter()-t)
    t=perf_counter();rows=[]
    for k,x in enumerate([0,start]): rows.extend(predict(im.crop((x,0,x+cw,h)),x,k))
    return dict(coco_image_id=image_id,image_size_wh=[w,h],crop_origins=[[0,0],[start,0]],
                full_image_detections=full,crop_detections_global_coordinates=rows,
                full_ms=full_ms,tile_ms=1000*(perf_counter()-t))

def run(images,weights):
    import torch, ultralytics, hashlib, platform
    from PIL import Image
    from ultralytics import YOLO
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    coco=read(DATA/'instances_subset.json'); ids=read(DATA/'manifest.json')['image_ids']
    torch.set_num_threads(2); model=YOLO(weights)
    settings=dict(imgsz=640,conf=.25,device='cpu',nms=False,verbose=False)
    summary=dict(image_ids=ids,torch=torch.__version__,ultralytics=ultralytics.__version__,device='cpu',threads=2,platform=platform.platform(),settings=settings)
    wp=Path(getattr(model,'ckpt_path',None) or weights)
    if wp.is_file(): summary['weights_sha256']=hashlib.sha256(wp.read_bytes()).hexdigest()
    with Image.open(images/f'{ids[0]:012}.jpg') as im: model.predict(im.convert('RGB'),**settings)
    detections={k:[] for k in ('utuh','skor','jarak')}; per_image=[]
    cat_ids=sorted(c['id'] for c in coco['categories'])
    gt=COCO(str(DATA/'instances_subset.json'))
    for image_id in ids:
        with Image.open(images/f'{image_id:012}.jpg') as im: raw=infer(model,im.convert('RGB'),image_id,settings)
        save(OUTPUT/f'{image_id:012}_mentah.json',raw)
        res=evaluate(raw,coco);save(OUTPUT/f'{image_id:012}_gabungan.json',res)
        for name,rows in res['predictions'].items():
            for r in rows:
                x,y,x2,y2=r['xyxy'];detections[name].append(dict(image_id=image_id,category_id=cat_ids[r['class_id']],bbox=[x,y,x2-x,y2-y],score=r['confidence']))
        per_image.append(dict(id=image_id,full_ms=raw['full_ms'],tile_ms=raw['tile_ms'],fusion_ms=res['fusion_ms'],duplicates=res['duplicates']))
    summary.update(per_image=per_image,AP_small={})
    for name,rows in detections.items():
        if not rows:
            summary['AP_small'][name]=0.0; continue
        ev=COCOeval(gt,gt.loadRes(rows),'bbox');ev.params.imgIds=ids
        ev.evaluate();ev.accumulate();ev.summarize()
        summary['AP_small'][name]=float(ev.stats[3])
    save(OUTPUT/'ringkasan.json',summary)
    return summary

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--images',type=Path);parser.add_argument('--weights',default='yolov10n.pt')
    args=parser.parse_args()
    if args.images:run(args.images,args.weights)
    else:replay()
