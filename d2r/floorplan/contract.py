"""Validate the structured plan fields used by the renderer."""
import copy
import math
import re

import numpy as np

from .build_scenes import cameras, objects_from_plan
from .collisions import check_layout


def require(condition, message):
    if not condition:
        raise ValueError(message)


def vector(value, n, name):
    result=np.asarray(value,dtype=float)
    require(result.shape==(n,) and np.isfinite(result).all(),f'{name}: expected {n} finite numbers')
    return result


def positive(value, name):
    require(isinstance(value,(int,float)) and math.isfinite(value) and value>0,f'{name}: must be positive')


def validate(plan, registry=None, *, expected_frames=56):
    p=copy.deepcopy(plan)
    require(p.get('schema')=='floorplan-preview.plan.v1','Unsupported plan schema')
    require(re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*',p.get('case_id','')) is not None,'case_id must be a safe basename')
    require(p.get('units')=='metres','Explicit metric scale required; do not guess from pixels')
    positive(p.get('height'),'height')
    require(p.get('floors'),'floors must contain rectangular floor regions')
    for f in p['floors']:
        x0,y0,x1,y1=vector(f,4,'floor rectangle')
        require(0<=x0<x1 and 0<=y0<y1,'Floor coordinates must start at nonnegative origin; use unions of rectangles for L rooms')
    ids=set()
    for w in p['walls']:
        require(isinstance(w.get('id'),str) and w['id'] not in ids,'Wall IDs must be unique strings');ids.add(w['id'])
        a=vector(w['start'],2,'wall start');b=vector(w['end'],2,'wall end')
        length=float(np.linalg.norm(b-a));positive(length,'wall length');positive(w['thickness'],'wall thickness')
        previous=-1.
        for o in sorted(w.get('openings',[]),key=lambda o:o['start']):
            start,end,sill,top=vector([o['start'],o['end'],o['sill'],o['top']],4,'opening')
            require(o['kind'] in ('doorway','window'),'Opening must be doorway or window')
            require(0<=start<end<=length+1e-7 and start>=previous,'Opening outside wall or overlaps another opening')
            require(0<=sill<top<=p['height'],'Invalid opening height')
            require(o['kind']!='doorway' or sill==0,'Doorway must reach the floor')
            previous=end
        w.setdefault('openings',[])
    for obj in p['objects']:
        require(isinstance(obj.get('id'),str) and obj['id'] not in ids,'Object IDs must be unique and different from wall IDs');ids.add(obj['id'])
        vector(obj['xy'],2,'object xy');size=vector(obj['size'],3,'object local size')
        require((size>0).all(),'Object extents must be positive')
        vector([obj['yaw_deg'],obj.get('base_z',0)],2,'object yaw/base')
        require(obj.get('base_z',0)>=0 and obj.get('base_z',0)+size[2]<=p['height'],'Object must fit between floor and ceiling')
        require(isinstance(obj.get('category'),str) and obj['category'].strip(),'Object category required')
        require(isinstance(obj.get('caption'),str) and obj['caption'].strip(),'Authored object caption required')
    c=p['camera']
    require(type(expected_frames)==int and expected_frames>=22,'Expected frame count must be an integer >= 22')
    require(c.get('frames')==expected_frames and c.get('fps')==24,
            f'This workflow requires {expected_frames} frames / 24 fps')
    require(20<=c['hfov_deg']<=120,'hfov_deg must be between 20 and 120')
    knots=c.get('keyframes') or [dict(t=0,position=c['start'],yaw_deg=c['yaw_start'],pitch_deg=c['pitch_start']),
                               dict(t=1,position=c['end'],yaw_deg=c['yaw_end'],pitch_deg=c['pitch_end'])]
    require(len(knots)>=2 and knots[0]['t']==0 and knots[-1]['t']==1,'Camera keyframes must span t=0..1')
    times=[k['t'] for k in knots]
    require(all(math.isfinite(t) for t in times) and all(a<b for a,b in zip(times,times[1:])),'Keyframe times must strictly increase')
    for k in knots:
        vector(k['position'],3,'camera position');vector([k['yaw_deg'],k['pitch_deg']],2,'camera angles')
        require(abs(k['pitch_deg'])<85,'Avoid vertical camera singularity')
    reg = dict(p.get('label_registry', {}))
    for name, label in (registry or {}).items():
        require(reg.setdefault(name, label) == label, f'Conflicting labels for {name}')
    require(all(type(x) == int and 0 < x <= 65535 for x in reg.values())
            and len(set(reg.values())) == len(reg), 'Invalid/repeated label registry values')
    objects = objects_from_plan(p, reg)
    require(len({o['object_id'] for o in objects}) == len(objects), 'Duplicate structural or object ID')
    poses, _ = cameras(p)
    if p.get('open_sky'):
        objects = [o for o in objects if o['category'] != 'ceiling']
    check_layout(p, objects, poses, knots)
    return p,reg
