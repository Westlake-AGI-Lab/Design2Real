"""Capture RGB crops from committed frames and retrieve them by stable object label."""
import json
import math
from pathlib import Path

import av
import numpy as np
from PIL import Image


def prepare_crop(image, mask, destination):
    if mask.size != image.size or not mask.getbbox():
        raise ValueError('Reference mask must be nonempty and aligned with its photograph')
    ratio = min(448 / max(image.size), max(1.,224 / max(image.size)))
    w,h = [max(1,round(v*ratio)) for v in image.size]
    size = (max(128,32*math.ceil(w/32)), max(128,32*math.ceil(h/32)))
    xy = ((size[0]-w)//2,(size[1]-h)//2)
    canvas = Image.new('RGB',size,(127,127,127))
    foreground = Image.new('L',size,0)
    patch = mask.resize((w,h),Image.Resampling.NEAREST)
    foreground.paste(patch,xy)
    canvas.paste(image.resize((w,h),Image.Resampling.LANCZOS),xy,patch)
    cells=np.asarray(foreground).reshape(size[1]//32,32,size[0]//32,32).mean((1,3))
    if not (cells>=127.5).any():
        raise ValueError('Reference foreground is too small for one readable VAE patch')
    destination.mkdir(parents=True,exist_ok=True)
    canvas.save(destination/'ref.png')
    foreground.save(destination/'mask.png')
    return dict(prepared_image=str(destination/'ref.png'),prepared_mask=str(destination/'mask.png'))


class AppearanceMemory:
    def __init__(self,scene,out,plan,meta,owner):
        self.out,self.plan,self.meta,self.owner=out,plan,meta,owner
        self.objects = {int(o['label']):o for o in meta['objects'] if not o.get('deleted')}
        self.records = {}

    def observe_video(self,start,path,offset):
        i=self.plan.index_of(start)
        left,end=self.plan.fresh(i)
        if start+offset!=left or path.resolve()!=(self.out/'segments'/f'{i:03d}'/'generated-rgb.mkv').resolve():
            raise ValueError('Memory must come from this rollout’s committed frames')
        by_frame={}
        for label,obj in self.objects.items():
            if obj['structural'] or label in self.records:continue
            best=None
            for f in range(max(1,left),end):
                y,x=np.where(self.owner[f]==label)
                if len(x)<400:continue
                w,h=int(x.max()-x.min()+1),int(y.max()-y.min()+1)
                if min(w,h)<12 or min(x.min(),y.min())==0 or x.max()==self.owner.shape[2]-1 or y.max()==self.owner.shape[1]-1:continue
                score=math.sqrt(len(x))*(.65+.35*len(x)/(w*h))
                if best is None or score>best[0]:best=(score,f)
            if best:
                by_frame.setdefault(best[1]-start,[]).append((label,obj))
        if not by_frame:return
        with av.open(str(path)) as stream:
            for local,frame in enumerate(stream.decode(video=0)):
                entries=by_frame.pop(local,[])
                if not entries:continue
                im=frame.to_image().convert('RGB')
                for label,obj in entries:
                    support=Image.fromarray((self.owner[start+local]==label).astype('uint8')*255).resize(im.size,Image.Resampling.NEAREST)
                    a,b,c,d=support.getbbox()
                    pad=max(5,round(.08*max(c-a,d-b)))
                    px,py=max(pad,math.ceil((70-c+a)/2)),max(pad,math.ceil((70-d+b)/2))
                    box=(max(0,a-px),max(0,b-py),min(im.width,c+px),min(im.height,d+py))
                    crop=im.crop(box)
                    folder=self.out/'memory'/f'object-{label}-f{start+local}'
                    rec=dict(label=label,object_id=obj['object_id'],category=obj['category'],source_frame=start+local,
                             source_segment=i,crop_xyxy=box,**prepare_crop(crop,Image.new('L',crop.size,255),folder))
                    (folder/'observation.json').write_text(json.dumps(rec,indent=2)+'\n')
                    self.records[label]=rec
        if by_frame:raise ValueError('Generated segment is shorter than the expected observation interval')

    def select(self,start,stop):
        i=self.plan.index_of(start)
        left,end=self.plan.fresh(i)
        return [r for label,r in sorted(self.records.items()) if r['source_frame']<left and (self.owner[left:end]==label).any()]


def external_refs(manifest,objects,out):
    if not manifest:return {}
    refs={}
    for row in json.loads(manifest.read_text()):
        label=row['label']
        if label not in objects or label in refs:raise ValueError(f'Unknown or repeated reference label {label}')
        source=manifest.parent/row['image']
        with Image.open(source) as im:
            mask=im.getchannel('A') if 'A' in im.getbands() else Image.new('L',im.size,255)
            if row.get('mask'):
                with Image.open(manifest.parent/row['mask']) as user_mask:mask=user_mask.convert('L')
            refs[label]=dict(label=label,object_id=objects[label]['object_id'],category=objects[label]['category'],
                             source='external',**prepare_crop(im.convert('RGB'),mask,out/'external-refs'/str(label)))
    return refs
