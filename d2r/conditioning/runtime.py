"""Packed native Ref2VA runtime with optional, spatially bound object images.

Target supervision is deliberately not part of Conditions. PRoPE is disabled:
arbitrary product photos have no calibrated camera in the scene coordinate system.
"""
from __future__ import annotations

import sys
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / 'local/experiments/ref2va_proxy_memory'), str(ROOT / 'src')]


@dataclass
class Conditions:
    values: dict
    refs: list
    layout: dict
    nc: int
    shape: tuple
    mask: object
    image_indices: list
    enabled: list
    image_spans: list
    rgb_frames: int
    audio_frames: int  # Audio latent frames per channel; packed rows are twice this.
    prompt_embeds: torch.Tensor
    semantic_spans: list
    private_semantics_schema: str | None
    binding_plan: object | None = None
    binding_enabled: bool = True


def load_conditions(path, *, device='cpu', selected=None, enabled=None, rollout_history=0):
    """selected=[] is a real zero-slot input; enabled=False retains slots for ablation."""
    from .joint_spatial import load_joint_spatial_conditions
    values = load_file(str(path)) if not isinstance(path, dict) else path
    if "target" in values or "clean_video" in values:
        raise ValueError("Inference conditions may not contain target video")
    return load_joint_spatial_conditions(values, device=device, selected=selected,
                                         enabled=enabled, rollout_history=rollout_history)


def prepare_silence(silence, c):
    """Match a channel-major stereo silence latent to the target duration.

    A legacy [1,526,32] tensor contains 263 left rows followed by 263 right
    rows. For a 22-frame video, take left[:37] and right[:37], never [:74]
    of the packed tensor. Short inputs are rejected rather than repeated.
    """
    if (not isinstance(silence,torch.Tensor) or silence.ndim!=3
            or silence.shape[0]!=1 or silence.shape[2]!=32 or silence.shape[1]%2):
        raise ValueError('Silence must have channel-major shape [1,2*audio_frames,32]')
    source_frames=silence.shape[1]//2
    if source_frames<c.audio_frames:
        raise ValueError('Silence is shorter than the generated video duration')
    return silence.reshape(1,2,source_frames,32)[:,:,:c.audio_frames,:].reshape(
        1,2*c.audio_frames,32).contiguous()


def random_tensor(shape, seed, stream):
    # Reference count/shape can never consume the target or audio random stream.
    gen=torch.Generator(device='cpu').manual_seed((int(seed)+1000003*int(stream)) % (2**63-1))
    return torch.randn(tuple(shape),generator=gen,dtype=torch.float32)


def noises(c, seed):
    refs=[random_tensor(r[1].shape,seed,100+i) for i,r in enumerate(c.refs)]
    return refs,random_tensor((1,2*c.audio_frames,32),seed,2),random_tensor(c.shape,seed,1)
