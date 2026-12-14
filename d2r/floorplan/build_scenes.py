"""Construct boxes and camera matrices from a measured floor plan."""
from __future__ import annotations

import math

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from d2r.proxy.duvf import is_architectural

TARGET_WH = (1024, 768)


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
                # Retain deleted IDs so an old reference cannot attach to a new object.
                label = max(label_registry.values(), default=0) + 1
                if label > 65535:
                    raise ValueError("No more uint16 labels available")
                label_registry[ident] = label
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
