"""Decode a window for memory and the next camera anchor."""
import torch
from PIL import Image

from d2r.h3_runtime.stream_decode import decoded_chunks


def window_rgb(vae, generated):
    """Yield the same RGB pixels used by the final H.264 writer, before compression."""
    mean = torch.tensor((.485, .456, .406)).view(3, 1, 1)
    std = torch.tensor((.229, .224, .225)).view(3, 1, 1)
    with torch.inference_mode():
        for chunk in decoded_chunks(vae, generated, device=next(vae.parameters()).device):
            for frame in chunk[0].unbind(1):
                rgb = (frame.float() * std + mean).clamp(0, 1)
                yield Image.fromarray(rgb.mul(255).round().byte().permute(1, 2, 0).numpy())
