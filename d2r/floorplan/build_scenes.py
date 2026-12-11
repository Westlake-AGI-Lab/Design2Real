"""Editable synthetic floorplans -> camera-aligned training-compatible DUVF.

This is a deterministic vector-plan bridge, NOT an image-to-floorplan parser.
The raster plan is an auditable illustration of the authored vector input.
There are no GT frames, GT latents or scanned-video captions in these assets.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[3]
TARGET_WH = (1024, 768)
PROXY_WH = (384, 288)
from d2r.proxy.duvf import duv_frames, front_faces, is_architectural, is_frontal, BUILDING_STRUCTURE, PROP, VOID


def box(ident, category, xy, size, yaw=0, caption=None, base=0):
    return dict(id=ident, category=category, xy=xy, size=size, yaw_deg=yaw, base_z=base,
                caption=caption or category)


def wall(ident, a, b, openings=None):
    return dict(id=ident, start=a, end=b, thickness=.16, openings=openings or [])


def plan_living():
    return dict(
        schema='floorplan-preview.plan.v1', case_id='fp_living_dining', title='L-shaped living and dining suite',
        source='Authored synthetic floorplan; no captured GT or dataset assets', units='metres', height=2.8,
        floors=[[0, 0, 4.2, 4.2], [4.2, 0, 8, 6]],
        walls=[wall('south', [0, 0], [8, 0]), wall('east', [8, 0], [8, 6]),
               wall('north_dining', [8, 6], [4.2, 6]), wall('l_notch', [4.2, 6], [4.2, 4.2]),
               wall('north_living', [4.2, 4.2], [0, 4.2]),
               wall('west', [0, 4.2], [0, 0], [dict(kind='window', start=1.0, end=3.1, sill=.9, top=2.3)]),
               wall('partition', [4.2, 0], [4.2, 4.2], [dict(kind='doorway', start=1.1, end=3.5, sill=0, top=2.35)])],
        objects=[
            box('sofa', 'sofa', [1.55, .65], [.9, 2.2, .9], 90,
                'sofa: an ivory linen three-seat sofa with rounded cushions, low curved arms and slender oak feet'),
            box('coffee', 'coffee table', [1.8, 1.8], [.65, 1.15, .42], 90,
                'coffee table: an oval walnut tabletop on four tapered wooden legs, open space underneath'),
            box('armchair', 'armchair', [3.15, 1.9], [.82, .78, .9], 155,
                'armchair: a rust-orange fabric lounge chair with a curved back and slim black metal legs'),
            box('tv', 'television', [4.06, .57], [.12, .9, .58], 180,
                'television: a thin black wall-mounted flat screen', base=.95),
            box('dining', 'dining table', [6.25, 2.55], [1.45, .92, .76], 0,
                'dining table: a rectangular pale oak table with four slim legs'),
            box('chair_left', 'chair', [5.15, 2.55], [.5, .48, .9], 0,
                'chair: a forest-green upholstered dining chair with slender wooden legs'),
            box('chair_right', 'chair', [7.35, 2.55], [.5, .48, .9], 180,
                'chair: a forest-green upholstered dining chair with slender wooden legs'),
            box('sideboard', 'cabinet', [7.55, 4.55], [.55, 1.75, .95], 180,
                'cabinet: a low walnut sideboard with fluted doors and slim dark legs'),
            box('painting', 'painting', [7.86, 4.55], [.05, 1.1, .8], 180,
                'painting: a large framed abstract artwork in muted blue and ochre', base=1.35),
        ],
        camera=dict(start=[2.0, 3.15, 1.55], end=[2.6, 2.8, 1.55], yaw_start=-105, yaw_end=0,
                    pitch_start=-6, pitch_end=-5, hfov_deg=78, frames=56, fps=24),
        style='Warm contemporary interior, natural oak and walnut, ivory plaster, soft daylight, realistic furniture.',
        tests=['105 degree reveal through a real wall opening', 'L-shaped room topology',
               'previously invisible dining furniture and appearance controlled only by authored semantics'])


def plan_bedroom():
    return dict(
        schema='floorplan-preview.plan.v1', case_id='fp_bedroom_study', title='Bedroom to study through a doorway',
        source='Authored synthetic floorplan; no captured GT or dataset assets', units='metres', height=2.8,
        floors=[[0, 0, 4.6, 5], [4.6, 0, 7.6, 5]],
        walls=[wall('south', [0, 0], [7.6, 0]), wall('east', [7.6, 0], [7.6, 5]),
               wall('north', [7.6, 5], [0, 5]),
               wall('west', [0, 5], [0, 0], [dict(kind='window', start=1.1, end=3.2, sill=.8, top=2.3)]),
               wall('partition', [4.6, 0], [4.6, 5], [dict(kind='doorway', start=2.0, end=3.8, sill=0, top=2.35)])],
        objects=[
            box('bed', 'bed', [2.3, 1.3], [2.15, 1.8, .65], 90,
                'bed: a double bed with a soft upholstered sage-green headboard, white linen and a charcoal wool throw'),
            box('nightstand_a', 'nightstand', [1.0, .63], [.5, .5, .57], 90,
                'nightstand: a small floating oak nightstand with one shallow drawer'),
            box('nightstand_b', 'nightstand', [3.6, .63], [.5, .5, .57], 90,
                'nightstand: a small floating oak nightstand with one shallow drawer'),
            box('wardrobe', 'wardrobe', [1.0, 4.56], [.62, 1.65, 2.35], -90,
                'wardrobe: a tall built-in off-white wardrobe with vertical wood handles'),
            box('desk', 'desk', [6.95, 2.7], [.7, 1.65, .76], 180,
                'desk: a walnut writing desk with a thin tabletop and open black metal legs'),
            box('desk_chair', 'chair', [5.98, 2.7], [.6, .58, 1.0], 0,
                'chair: a dark blue ergonomic office chair on a five-spoke base, facing the desk'),
            box('bookshelf', 'bookshelf', [6.1, 4.55], [.55, 1.25, 2.0], -90,
                'bookshelf: an open pale oak bookcase with a few books and ceramic objects; empty gaps between shelves'),
        ],
        camera=dict(start=[2.5, 3.65, 1.55], end=[4.9, 2.9, 1.55], yaw_start=-95, yaw_end=0,
                    pitch_start=-7, pitch_end=-5, hfov_deg=78, frames=56, fps=24),
        style='Quiet Scandinavian apartment, sage green, pale wood, off-white plaster and soft natural light.',
        tests=['Move through a doorway without crossing solid walls', 'Bedroom and study maintain distinct identities',
               'Chair front direction opposed to desk front direction'])


def plan_living_edit():
    plan=copy.deepcopy(plan_living())
    plan['case_id']='fp_living_dining_hidden_edit'
    plan['title']='Same living view; unseen dining table moved and rotated'
    for o in plan['objects']:
        if o['id']=='dining':
            o['xy'][1]+=.65
            o['yaw_deg']+=90
    plan['intervention']=dict(object_id='dining',translation_m=[0,.65,0],yaw_delta_deg=90,
                              invariant='Camera, all other objects and appearance descriptions unchanged')
    plan['tests'].append('Counterfactual layout edit wholly outside the first view; use the exact same first photo')
    return plan


def plan_kitchen():
    return dict(
        schema='floorplan-preview.plan.v1', case_id='fp_kitchen_island', title='Kitchen island, dining nook and occlusion',
        source='Authored synthetic floorplan; no captured GT or dataset assets', units='metres', height=2.9,
        floors=[[0, 0, 7.4, 5.6]],
        walls=[wall('south', [0, 0], [7.4, 0]), wall('east', [7.4, 0], [7.4, 5.6]),
               wall('north', [7.4, 5.6], [0, 5.6], [dict(kind='window', start=.9, end=3.3, sill=1.1, top=2.4)]),
               wall('west', [0, 5.6], [0, 0], [dict(kind='doorway', start=2.0, end=3.2, sill=0, top=2.35)])],
        objects=[
            box('cabinets', 'cabinet', [3.1, .43], [.65, 4.0, .92], 90,
                'cabinet: a continuous run of matte navy-blue kitchen base cabinets with a pale stone countertop'),
            box('fridge', 'refrigerator', [6.05, .5], [.8, .8, 2.05], 90,
                'refrigerator: a tall brushed stainless-steel refrigerator with two vertical doors'),
            box('island', 'kitchen island', [3.6, 2.45], [1.0, 2.3, .94], 90,
                'kitchen island: a pale quartz slab on a warm oak island base, with an overhanging breakfast ledge'),
            box('stool_a', 'chair', [3.0, 3.35], [.47, .44, .95], -90,
                'chair: a tan leather counter stool with a low curved back and slender black legs'),
            box('stool_b', 'chair', [4.1, 3.35], [.47, .44, .95], -90,
                'chair: a tan leather counter stool with a low curved back and slender black legs'),
            box('round_table', 'dining table', [6.1, 4.35], [1.0, 1.0, .76], 0,
                'dining table: a small round white pedestal table, with open space beneath the circular top'),
            box('nook_chair_a', 'chair', [5.2, 4.35], [.5, .48, .88], 0,
                'chair: a terracotta dining chair with a curved upholstered back and slender legs'),
            box('nook_chair_b', 'chair', [6.85, 4.35], [.5, .48, .88], 180,
                'chair: a terracotta dining chair with a curved upholstered back and slender legs'),
        ],
        camera=dict(start=[1.3, 4.4, 1.55], end=[2.4, 4.7, 1.55], yaw_start=-65, yaw_end=5,
                    pitch_start=-8, pitch_end=-6, hfov_deg=78, frames=56, fps=24),
        style='Contemporary designer kitchen, navy cabinetry, oak island, pale quartz, brushed steel, soft daylight.',
        tests=['Foreground island occludes background counters', 'Round furniture is specified by semantics despite box proxy',
               'Several similarly labelled chairs preserve separate regional identities'])


def rot_z(degrees):
    a = math.radians(degrees)
    return np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1.]])


def objects_from_plan(plan, label_registry=None):
    objects = []

    def add(ident, category, center, size, yaw=0, caption=''):
        objects.append(dict(object_id=ident, label=len(objects) + 1, category=category,
                            structural=is_architectural(category), center=list(center), size=list(size),
                            R=rot_z(yaw).tolist(), caption=caption or category))

    for i, (x0, y0, x1, y1) in enumerate(plan['floors']):
        for cat, z in [('floor', -.08), ('ceiling', plan['height'] + .08)]:
            add(f'{cat}_{i}', cat, [(x0+x1)/2, (y0+y1)/2, z], [x1-x0, y1-y0, .16],
                caption=f'{cat}: continuous {"natural oak flooring" if cat == "floor" else "off-white plaster ceiling"}')
    for w in plan['walls']:
        start, end = np.array(w['start']), np.array(w['end'])
        length = np.linalg.norm(end-start)
        unit = (end-start)/length
        yaw = math.degrees(math.atan2(unit[1], unit[0]))
        cuts = sorted({0., float(length)} | {float(o[k]) for o in w['openings'] for k in ('start', 'end')})
        assert cuts[0] >= 0 and cuts[-1] <= length + 1e-6
        for j, (a, b) in enumerate(zip(cuts, cuts[1:])):
            middle = (a+b)/2
            opening = next((o for o in w['openings'] if o['start'] < middle < o['end']), None)
            spans = [(0., plan['height'])] if opening is None else [(0., opening['sill']), (opening['top'], plan['height'])]
            xy = start + unit*middle
            for k, (lo, hi) in enumerate(spans):
                if hi-lo > 1e-6:
                    add(f'{w["id"]}_{j}_{k}', 'wall', [*xy, (lo+hi)/2], [b-a, w['thickness'], hi-lo], yaw,
                        'wall: continuous warm off-white plaster, no texture from proxy colours')
            if opening is not None and opening['kind']=='window':
                add(f'{w["id"]}_window_{j}', 'window', [*xy, (opening['sill']+opening['top'])/2],
                    [b-a, .035, opening['top']-opening['sill']], yaw, 'window: a large clear glass window with a slim white frame and soft daylight')
    for o in plan['objects']:
        add(o['id'], o['category'], [*o['xy'], o.get('base_z',0)+o['size'][2]/2], o['size'], o['yaw_deg'], o['caption'])
    if label_registry is not None:
        for obj in objects:
            ident=obj['object_id']
            if ident not in label_registry:
                label_registry[ident]=max(label_registry.values(),default=0)+1
            obj['label']=label_registry[ident]
    return objects


def cameras(plan):
    c = plan['camera']; poses=[]
    knots=c.get('keyframes') or [dict(t=0,position=c['start'],yaw_deg=c['yaw_start'],pitch_deg=c['pitch_start']),
                                    dict(t=1,position=c['end'],yaw_deg=c['yaw_end'],pitch_deg=c['pitch_end'])]
    for t in np.linspace(0, 1, c['frames']):
        j=min(max(np.searchsorted([k['t'] for k in knots],t,side='right')-1,0),len(knots)-2)
        a,b=knots[j:j+2]; u=(t-a['t'])/(b['t']-a['t']); s=u*u*(3-2*u)
        pos=np.array(a['position'])*(1-s)+np.array(b['position'])*s
        yaw=math.radians(a['yaw_deg']*(1-s)+b['yaw_deg']*s)
        pitch=math.radians(a['pitch_deg']*(1-s)+b['pitch_deg']*s)
        forward=np.array([math.cos(pitch)*math.cos(yaw), math.cos(pitch)*math.sin(yaw), math.sin(pitch)])
        right=np.cross(forward,[0.,0.,1.]); right/=np.linalg.norm(right)
        down=np.cross(forward,right)
        pose=np.eye(4); pose[:3,:3]=np.stack([right,down,forward],axis=1); pose[:3,3]=pos
        poses.append(pose)
    fx=TARGET_WH[0]/(2*math.tan(math.radians(c['hfov_deg']/2)))
    K=np.array([[fx,0,TARGET_WH[0]/2],[0,fx,TARGET_WH[1]/2],[0,0,1.]])
    return poses, [K.copy() for _ in poses]


def arrays(objects):
    return [dict(o,**{k:np.asarray(o[k],np.float64) for k in ('center','size','R')}) for o in objects]


def guide_objects(objects):
    """A few untextured primitives for the human/image-model guide; DUVF always uses the original OBBs."""
    parts=[]
    for o in arrays(objects):
        cat=o['category']; dx,dy,h=o['size']
        if cat in ('sofa','armchair','chair'):
            specs=[([0,0,-.08*h],[.88*dx,.86*dy,.18*h]), ([-.39*dx,0,.18*h],[.18*dx,.88*dy,.64*h])]
            if cat!='chair': specs += [([0,y*.41*dy,.06*h],[.85*dx,.14*dy,.44*h]) for y in (-1,1)]
            specs += [([x*.32*dx,y*.32*dy,-.32*h],[.06,.06,.36*h]) for x in (-1,1) for y in (-1,1)]
        elif 'table' in cat or cat=='desk':
            specs=[([0,0,.44*h],[dx,dy,.12*h])]
            specs += [([x*.36*dx,y*.36*dy,-.05*h],[.07,.07,.90*h]) for x in (-1,1) for y in (-1,1)]
        elif cat=='bed': specs=[([0,0,-.02*h],[dx,dy,.7*h]), ([-.46*dx,0,.20*h],[.08*dx,dy,.6*h])]
        else:
            parts.append(o); continue
        for offset,size in specs:
            parts.append(dict(o,center=o['center']+o['R']@np.array(offset),size=np.array(size)))
    return parts


def structure_guide(objects,pose,K,width,height):
    _,depth,label,normals=render_proxy(guide_objects(objects),pose,K,width,height,normals=True)
    color=np.ones((height,width,3),np.float64)*.94
    light=np.array([-.3,-.5,.8]); light/=np.linalg.norm(light)
    world_normal=normals@pose[:3,:3].T
    shade=.78+.22*np.maximum(0,world_normal@light)
    palette={'wall':[.87,.86,.82],'floor':[.66,.59,.48],'ceiling':[.94,.93,.9],
             'window':[.66,.82,.88],'sofa':[.73,.74,.70],'armchair':[.65,.58,.50],
             'chair':[.58,.67,.62],'bed':[.72,.76,.71],'television':[.13,.15,.17],
             'painting':[.51,.61,.67],'cabinet':[.65,.60,.51],'wardrobe':[.76,.74,.68]}
    for o in objects:
        hit=label==o['label']; base=np.array(palette.get(o['category'],[.65,.60,.50]))
        color[hit]=base*shade[hit,None]
    return Image.fromarray(np.uint8(np.clip(color,0,1)*255))


def draw_plan(plan,out):
    scale=100; margin=70
    xmax=max(r[2] for r in plan['floors']); ymax=max(r[3] for r in plan['floors'])
    im=Image.new('RGB',(int(xmax*scale)+2*margin,int(ymax*scale)+2*margin+60),'white'); d=ImageDraw.Draw(im)
    try: font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',16)
    except OSError: font=ImageFont.load_default()
    def xy(p): return (margin+p[0]*scale,margin+(ymax-p[1])*scale)
    for x0,y0,x1,y1 in plan['floors']: d.rectangle([xy([x0,y1]),xy([x1,y0])],fill='#f2f1eb')
    for w in plan['walls']:
        a,b=np.array(w['start']),np.array(w['end']); unit=(b-a)/np.linalg.norm(b-a)
        d.line([xy(a),xy(b)],fill='#333333',width=12)
        for op in w['openings']:
            d.line([xy(a+unit*op['start']),xy(a+unit*op['end'])],fill='#8fc8e0' if op['kind']=='window' else '#ffffff',width=13)
    for i,o in enumerate(plan['objects'],1):
        R=rot_z(o['yaw_deg'])[:2,:2]; corners=np.array([[-.5,-.5],[-.5,.5],[.5,.5],[.5,-.5]])*o['size'][:2]
        corners=corners@R.T+o['xy']; d.polygon([xy(p) for p in corners],fill='#d9c3a5',outline='#79664f')
        p=np.array(o['xy']); q=p+R[:,0]*.42
        d.line([xy(p),xy(q)],fill='#b04731',width=3)
        d.ellipse([xy(q)[0]-3,xy(q)[1]-3,xy(q)[0]+3,xy(q)[1]+3],fill='#b04731')
        d.text((xy(p)[0]+6,xy(p)[1]-10),o['id'],fill='black',font=font)
    poses,_=cameras(plan); path=[xy(p[:2,3]) for p in poses]
    d.line(path,fill='#257aab',width=4)
    for index,name in [(0,'START'),(-1,'END')]:
        p=poses[index]; pos=xy(p[:2,3]); end=xy(p[:2,3]+p[:2,2]*.8)
        d.ellipse([pos[0]-5,pos[1]-5,pos[0]+5,pos[1]+5],fill='#257aab'); d.line([pos,end],fill='#257aab',width=4)
        d.text((pos[0]+8,pos[1]+8),name,fill='#17527b',font=font)
    d.text((margin,20),plan['title']+' | metres | red arrows: object front',fill='black',font=font)
    d.text((margin,im.height-40),f'World XY, Z up | target 1024x768 | {plan["camera"]["hfov_deg"]} degree horizontal FOV',fill='black',font=font)
    im.save(out)


def build(plan,out,label_registry=None):
    out.mkdir(parents=True,exist_ok=True); (out/'duvf').mkdir(exist_ok=True); (out/'proxy').mkdir(exist_ok=True)
    (out/'floorplan.json').write_text(json.dumps(plan,indent=2)+'\n')
    draw_plan(plan,out/'floorplan.png')
    objects=objects_from_plan(plan,label_registry); poses,Ks=cameras(plan)
    for i,p in enumerate(poses):
        for o in arrays(objects):
            if np.all(np.abs((p[:3,3]-o['center'])@o['R']) < o['size']/2):
                raise ValueError(f'Camera frame {i} is inside {o["object_id"]}')
    relrot=[math.degrees(math.acos(np.clip((np.trace(a[:3,:3].T@b[:3,:3])-1)/2,-1,1))) for a,b in zip(poses,poses[1:])]
    pathlength=sum(np.linalg.norm(a[:3,3]-b[:3,3]) for a,b in zip(poses,poses[1:]))
    motion=dict(total_deg=sum(relrot) if plan['camera'].get('keyframes') else abs(plan['camera']['yaw_end']-plan['camera']['yaw_start']),path_m=float(pathlength),
                max_deg_per_frame=max(relrot),median_deg_per_frame=float(np.median(relrot)),
                max_m_per_frame=max(float(np.linalg.norm(a[:3,3]-b[:3,3])) for a,b in zip(poses,poses[1:])))
    meta=dict(schema='ca1m-clip.v1',source=plan['source'],video_id=plan['case_id'],split='synthetic-unseen',
              frames=len(poses),target_wh=list(TARGET_WH),proxy_wh=list(PROXY_WH),fps_source=plan['camera']['fps'],
              timestamps_ns=[round(i/plan['camera']['fps']*1e9) for i in range(len(poses))],motion=motion,
              c2w=[x.tolist() for x in poses],K_target=[x.tolist() for x in Ks],objects=objects,
              proxy_encoding='exact ca1m_duv DUVF: fixed log camera-z depth + semantic chroma + local +x front',
              gt_available=False,plan_source='floorplan.json',appearance_source='authored design brief + generated first photo',
              coordinate_convention='metres, world Z up; OpenCV camera-to-world columns right/down/forward')
    (out/'meta.json').write_text(json.dumps(meta,indent=2)+'\n')
    (out/'scene.json').write_text(json.dumps(dict(schema='floorplan-preview.scene.v1',objects=objects,
                                               c2w=meta['c2w'],K_target=meta['K_target']),indent=2)+'\n')
    captions={str(o['label']):dict(caption=o['caption'],source='authored design brief',object_id=o['object_id']) for o in objects}
    (out/'captions.json').write_text(json.dumps(dict(video_id=plan['case_id'],objects=captions),indent=2)+'\n')
    structure_guide(objects,poses[0],Ks[0],*TARGET_WH).save(out/'first_structure.png')
    print('FIRST_GUIDE_READY',str(out),flush=True)
    depths=[]; labels=[]; objs=arrays(objects)
    for f,(pose,K) in enumerate(zip(poses,Ks)):
        Kp=K.copy(); Kp[:2]*=PROXY_WH[0]/TARGET_WH[0]
        rgb,depth,label=render_proxy(objs,pose,Kp,*PROXY_WH)
        Image.fromarray(rgb).save(out/'proxy'/f'{f:04d}.png')
        depths.append(depth); labels.append(label)
    depths=np.stack(depths).astype(np.float32); labels=np.stack(labels)
    # Match the training archive's float16 depth round trip before front-face classification.
    depth16=depths.astype(np.float16)
    np.savez_compressed(out/'proxy-geometry.npz',depth=depth16,label=labels)
    cls=np.full(max(o['label'] for o in objects)+1,VOID,np.int64)
    for o in objects: cls[o['label']]=BUILDING_STRUCTURE if o['structural'] else PROP
    front=front_faces(depth16.astype(np.float32),labels,meta)
    video=duv_frames(depth16.astype(np.float32),labels,cls,front)
    for f,frame in enumerate(video): Image.fromarray(frame).save(out/'duvf'/f'{f:04d}.png')
    selected=[round(x) for x in np.linspace(0,len(poses)-1,6)]
    sheet=Image.new('RGB',(384*3,288*2))
    for i,f in enumerate(selected): sheet.paste(Image.fromarray(video[f]),((i%3)*384,(i//3)*288))
    sheet.save(out/'duvf_contact.png')
    gs=Image.new('RGB',(384*3,288*2))
    for i,f in enumerate(selected):
        Kp=Ks[f].copy(); Kp[:2]*=384/1024
        gs.paste(structure_guide(objects,poses[f],Kp,384,288),((i%3)*384,(i//3)*288))
    gs.save(out/'structure_contact.png')
    object_stats=[]
    for o in objects:
        fractions=(labels==o['label']).mean((1,2))
        object_stats.append(dict(id=o['object_id'],label=o['label'],first_fraction=float(fractions[0]),
                                 max_fraction=float(fractions.max()),last_fraction=float(fractions[-1]),
                                 revealed_later=bool(fractions[0]<.001 and fractions.max()>.005)))
    camera_consistency=max(float(np.abs(p[:3,:3].T@p[:3,:3]-np.eye(3)).max()) for p in poses)
    check=dict(case=plan['case_id'],motion=motion,orthonormal_error=camera_consistency,
               camera_inside_boxes=False,frame_count=len(video),objects=len(objects),
               valid_depth_fraction=float((depths>0).mean()),frame_label_change_max=float((labels[1:]!=labels[:-1]).mean((1,2)).max()),
               tests=plan['tests'],object_visibility=object_stats,
               no_gt_contract='No frames/ directory or target video. First photo must be supplied separately; encoder must not read future GT.',
               raster_parser_tested=False)
    (out/'validation.json').write_text(json.dumps(check,indent=2)+'\n')
    prompt=(f'Convert the provided untextured structural guide into a photorealistic finished interior. '
            f'Keep exactly the same camera perspective, room architecture, window/doorway positions and furniture locations. '
            f'Preserve the portal and the sightline to the adjacent room. Furniture must have natural realistic shapes '
            f'and open space underneath where appropriate, rather than solid cuboids. {plan["style"]}\n'
            +'\n'.join(o['caption'] for o in objects if not o['structural'])+
            '\nThe guide colors are not material instructions. No labels, text, floorplan inset, people or collage. '
            'Output one landscape 4:3 image matching the guide framing.')
    (out/'first_photo_prompt.txt').write_text(prompt+'\n')
    suite=[json.loads(p.read_text()) for p in sorted(out.parent.glob('*/validation.json'))]
    (out.parent/'suite_summary.json').write_text(json.dumps(suite,indent=2)+'\n')
    print('SCENE_READY',str(out),json.dumps(motion),flush=True)
    return check


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=ROOT/'outputs/floorplan-validation/scenes')
    p.add_argument('--case',choices=['living','living_edit','bedroom','kitchen','all'],default='all')
    p.add_argument('--plan',type=Path,help='Build an edited vector floorplan JSON instead of the bundled cases')
    a=p.parse_args()
    if a.plan:
        plan=json.loads(a.plan.read_text()); build(plan,a.out/plan['case_id']); return
    makers={'living':plan_living,'living_edit':plan_living_edit,'bedroom':plan_bedroom,'kitchen':plan_kitchen}
    for name,make in makers.items():
        if a.case in ('all',name):
            plan=make(); build(plan,a.out/plan['case_id'])


if __name__=='__main__': main()
