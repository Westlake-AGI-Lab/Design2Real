"""Check fixed 3D surfaces and IDs across the exported camera sequence."""
import json
from pathlib import Path
import numpy as np


def audit(scene):
    scene=Path(scene);meta=json.loads((scene/'meta.json').read_text())
    with np.load(scene/'proxy-geometry.npz') as data:
        depth=data['depth'].astype(np.float64);labels=data['label']
    frames,height,width=depth.shape
    ys,xs=np.mgrid[4:height:8,4:width:8];xs=xs.ravel();ys=ys.ravel()
    checked=agreements=0;residuals=[]
    for f in range(frames-1):
        K=np.array(meta['K_target'][f]);K[:2]*=width/meta['target_wh'][0]
        nextK=np.array(meta['K_target'][f+1]);nextK[:2]*=width/meta['target_wh'][0]
        a=np.array(meta['c2w'][f]);b=np.array(meta['c2w'][f+1]);z=depth[f,ys,xs]
        rays=np.stack([(xs+.5-K[0,2])/K[0,0],(ys+.5-K[1,2])/K[1,1],np.ones(len(xs))],-1)
        world=a[:3,3]+(rays*z[:,None])@a[:3,:3].T
        cam=(world-b[:3,3])@b[:3,:3]
        uv=cam[:,:2]/np.maximum(cam[:,2:],1e-8)*nextK[[0,1],[0,1]]+nextK[:2,2]
        ix=np.floor(uv[:,0]).astype(int);iy=np.floor(uv[:,1]).astype(int)
        take=np.flatnonzero((z>0)&(cam[:,2]>.05)&(ix>=0)&(ix<width)&(iy>=0)&(iy<height))
        ix=ix[take];iy=iy[take]
        delta=np.abs(depth[f+1,iy,ix]-cam[take,2])
        visible=(delta<np.maximum(.03,.01*cam[take,2]))&(depth[f+1,iy,ix]>0)
        same=labels[f+1,iy[visible],ix[visible]]==labels[f,ys[take[visible]],xs[take[visible]]]
        checked+=len(same);agreements+=int(same.sum())
        for obj in meta['objects']:
            hit=(labels[f,ys,xs]==obj['label'])&(z>0)
            if hit.any():
                local=(world[hit]-obj['center'])@np.array(obj['R'])
                residuals.extend(np.abs(np.abs(local)-np.array(obj['size'])/2).min(1).tolist())
    result=dict(sampled_correspondences=checked,label_agreement=agreements/max(checked,1),
                p99_surface_residual_m=float(np.quantile(residuals,.99)) if residuals else None,
                scope='Proxy geometry only, not generated-video quality or architectural correctness')
    result['passed']=checked>1000 and result['label_agreement']>.98 and bool(residuals) and result['p99_surface_residual_m']<.015
    (scene/'geometry-check.json').write_text(json.dumps(result,indent=2)+'\n')
    if not result['passed']:raise ValueError(f'Geometry consistency check failed: {result}')
    return result
