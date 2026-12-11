"""CPU-only input and continuous-camera checks for the agent handoff."""
import copy
import math
import re
import sys
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[3]
from .build_scenes import objects_from_plan, cameras


def require(condition, message):
    if not condition:
        raise ValueError(message)


def vector(value, n, name):
    result=np.asarray(value,dtype=float)
    require(result.shape==(n,) and np.isfinite(result).all(),f'{name}: expected {n} finite numbers')
    return result


def positive(value, name):
    require(isinstance(value,(int,float)) and math.isfinite(value) and value>0,f'{name}: must be positive')


def segment_interval(a,b,lo,hi):
    """Closed segment / axis-aligned box intersection in arbitrary dimension."""
    enter,leave=0.,1.
    for x,d,l,h in zip(a,b-a,lo,hi):
        if abs(d)<1e-12:
            if x<l or x>h:return None
        else:
            t0,t1=sorted(((l-x)/d,(h-x)/d))
            enter=max(enter,t0);leave=min(leave,t1)
            if enter>leave:return None
    return enter,leave


def floor_covers(a,b,floors):
    intervals=[]
    for x0,y0,x1,y1 in floors:
        hit=segment_interval(a[:2],b[:2],np.array([x0,y0]),np.array([x1,y1]))
        if hit is not None:intervals.append(hit)
    covered=0.
    for lo,hi in sorted(intervals):
        if lo>covered+1e-8:return False
        covered=max(covered,hi)
    return covered>=1-1e-8


def validate(plan, registry=None, *, expected_frames=56):
    p=copy.deepcopy(plan)
    require(p.get('schema')=='floorplan-preview.plan.v1','Unsupported plan schema')
    require(re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*',p.get('case_id','')) is not None,'case_id must be a safe basename')
    require(p.get('units')=='metres','Explicit metric scale required; do not guess from pixels')
    for key in ('title','source','style'):
        require(isinstance(p.get(key),str) and bool(p[key].strip()),f'{key} is required')
    require(isinstance(p.get('tests'),list),'tests must list intended checks')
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
    clearance=c.get('clearance_m',.12)
    require(math.isfinite(clearance) and .01<=clearance<=.5,'clearance_m must be in [0.01, 0.5]')
    knots=c.get('keyframes') or [dict(t=0,position=c['start'],yaw_deg=c['yaw_start'],pitch_deg=c['pitch_start']),
                               dict(t=1,position=c['end'],yaw_deg=c['yaw_end'],pitch_deg=c['pitch_end'])]
    require(len(knots)>=2 and knots[0]['t']==0 and knots[-1]['t']==1,'Camera keyframes must span t=0..1')
    times=[k['t'] for k in knots]
    require(all(math.isfinite(t) for t in times) and all(a<b for a,b in zip(times,times[1:])),'Keyframe times must strictly increase')
    for k in knots:
        vector(k['position'],3,'camera position');vector([k['yaw_deg'],k['pitch_deg']],2,'camera angles')
        require(abs(k['pitch_deg'])<85,'Avoid vertical camera singularity')
    reg=dict(registry or {})
    require(all(type(x)==int and 0<x<65535 for x in reg.values()) and len(set(reg.values()))==len(reg),'Invalid/repeated label registry values')
    objects=objects_from_plan(p,reg)
    require(len({o['object_id'] for o in objects})==len(objects),'Generated structural ID collides with an object ID')
    poses,Ks=cameras(p)
    positions=[pose[:3,3] for pose in poses]
    # Check both planned keyframe segments and links between exported frames.
    segments=list(zip(positions,positions[1:]))+list(zip([np.array(k['position']) for k in knots],[np.array(k['position']) for k in knots][1:]))
    for index,(a,b) in enumerate(segments):
        require(floor_covers(a,b,p['floors']),f'Camera segment {index} leaves the floor union')
        for obj in objects:
            R=np.asarray(obj['R']);center=np.asarray(obj['center']);half=np.asarray(obj['size'])/2+clearance
            hit=segment_interval((a-center)@R,(b-center)@R,-half,half)
            require(hit is None,f'Camera segment {index} intersects/approaches {obj["object_id"]} (clearance {clearance}m)')
    angles=[math.degrees(math.acos(np.clip((np.trace(a[:3,:3].T@b[:3,:3])-1)/2,-1,1))) for a,b in zip(poses,poses[1:])]
    moves=[float(np.linalg.norm(a-b)) for a,b in zip(positions,positions[1:])]
    require(max(angles)<=7.,'Camera rotates over 7 degrees/frame; simplify or split the shot')
    require(max(moves)<=.1,'Camera moves over 0.1 metre/frame; shorten or split the shot')
    require(all(np.allclose(pose[:3,:3].T@pose[:3,:3],np.eye(3),atol=1e-8) and np.isclose(np.linalg.det(pose[:3,:3]),1) for pose in poses),'Camera rotation must be right-handed orthonormal')
    warnings=[]
    # Furniture/wall overlap is reported, not silently repaired or confused with path failure.
    walls=[o for o in objects if o['category']=='wall']
    for obj in [o for o in objects if not o['structural']]:
        for w in walls:
            local=(np.array(obj['center'])-w['center'])@np.array(w['R'])
            if np.all(np.abs(local)<np.array(w['size'])/2):warnings.append(f'{obj["object_id"]}: centre lies inside {w["object_id"]}; review the drawing')
    return p,reg,dict(passed=True,frames=len(poses),clearance_m=clearance,continuous_segments_checked=len(segments),
                      max_degrees_per_frame=max(angles),max_metres_per_frame=max(moves),warnings=warnings,
                      limits=['Floor v1 uses a union of rectangles, not arbitrary polygons.',
                              'Camera clearance uses conservatively expanded solid proxy boxes, not a human navigation mesh.',
                              'Furniture collision warning tests centres only; full architectural validity still needs review.'])
