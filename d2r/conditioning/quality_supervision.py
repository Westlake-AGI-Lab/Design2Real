"""Reliable-frame masks affect ROI loss only; native appearance paths stay intact."""
from __future__ import annotations
import numpy as np
import torch

QUALITY_VERSION=1

def make_quality_occupancy(label_maps, labels, references, grid=(24,32)):
    from d2r.conditioning.objects import latent_groups
    maps=np.asarray(label_maps)
    frames,h,w=maps.shape;gh,gw=grid
    if h%gh or w%gw:raise ValueError('Quality ROI grid differs from geometry')
    groups=latent_groups(frames)
    out=np.zeros((len(labels),len(groups),gh*gw),dtype=np.float32)
    lookup={int(label):i for i,label in enumerate(labels)}
    evidence=[]
    for ref in references:
        label=int(ref['label'])
        if label not in lookup:raise ValueError('Trusted-frame object missing from geometry')
        reliable=ref.get('reliable_target_frames')
        if not isinstance(reliable,list) or len(set(reliable))<8:
            raise ValueError('Reference must explicitly identify >=8 reliable RGB target frames')
        if any(isinstance(f,bool) or not isinstance(f,int) or not 0<=f<frames for f in reliable):
            raise ValueError('Reliable target frame outside actual full window')
        trusted=set(reliable);valid_groups=[];mixed_groups=[]
        for j,members in enumerate(groups):
            if j==0:continue
            # A latent couples several RGB frames. Do not multiply a full
            # occupancy average by a separate confidence average: that would
            # allocate the wrong pixels. Entire mixed/unverified groups stay off.
            occupied=[f for f in members if (maps[f]==label).any()]
            if not occupied or not set(occupied)<=trusted:
                if occupied:mixed_groups.append(j)
                continue
            mask=(maps[members]==label).astype(np.float32)
            out[lookup[label],j]=mask.reshape(len(members),gh,h//gh,gw,w//gw).mean((0,2,4)).reshape(-1)
            valid_groups.append(j)
        evidence.append(dict(label=label,object_id=ref['object_id'],reliable_RGB_frames=sorted(trusted),
            ROI_loss_latent_groups=valid_groups,excluded_mixed_or_unverified_groups=mixed_groups,
            temporal_policy='All owner-positive RGB members of a latent group must be reliable; first latent excluded. VAE receptive fields may extend beyond these groups.'))
    return torch.from_numpy(out.reshape(len(labels),-1).astype(np.float16)),evidence

def validate_quality_values(values):
    marker=values.get('quality_roi_version')
    base=values.get('object_occupancy');qc=values.get('quality_roi_loss_occupancy')
    if not isinstance(marker,torch.Tensor) or marker.dtype!=torch.int64 or marker.ndim or int(marker)!=QUALITY_VERSION:
        raise ValueError('Quality-aware cache requires quality_roi_version int64 scalar1')
    if (not isinstance(qc,torch.Tensor) or not qc.is_floating_point() or base is None
            or qc.shape!=base.shape or not torch.isfinite(qc).all()
            or (qc<0).any() or (qc>base.float()+.002).any()):
        raise ValueError('Reliable ROI must be finite, nonnegative and within original object occupancy')
    first=int(values['target_shape'][3])*int(values['target_shape'][4])//4
    if qc[:,:first].any():raise ValueError('Locked first latent must have no ROI loss supervision')
    lookup=values['object_labels'].tolist()
    for label in values['ref_labels'].tolist():
        if qc[lookup.index(label),first:].float().sum()<1:
            raise ValueError('Reference lacks a complete usable reliable latent group')
    return True

def loss_occupancy(values):
    validate_quality_values(values)
    return values['quality_roi_loss_occupancy']
