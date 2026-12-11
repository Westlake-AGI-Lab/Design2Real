"""Encode static observed RGB history through H3's actual temporal VAE."""
import numpy as np
import torch
from PIL import Image

def encode_start(vae, photo, owner, meta, device):
    poses=np.asarray(meta['c2w'])[:22]
    if not np.allclose(poses,poses[:1],atol=2e-7,rtol=0) or not np.all(owner[:22]==owner[:1]):
        raise ValueError('A static opening history requires exactly matching poses and owners for frames 0–21')
    from diffusers.modular_pipelines.minimax_h3.encoders import encode_vae_condition
    image=torch.from_numpy(np.array(Image.open(photo).convert('RGB'))).permute(2,0,1)[None,:,None]
    # The temporal encoder takes contiguous camera frames; its terminal context uses native padding.
    pixels=image.expand(-1,-1,56,-1,-1).contiguous().to(device)
    with torch.inference_mode():
        z=encode_vae_condition(vae,pixels,(.485,.456,.406),(.229,.224,.225),encode_seed=42)
    prefix=z[:,:,:7].float().cpu().contiguous()
    if prefix.shape!=(1,24,7,48,64) or not torch.isfinite(prefix).all():raise ValueError('Unexpected native history')
    return prefix
