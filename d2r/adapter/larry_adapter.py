"""Load the published Larry H3 Turbo LoRA as an independent, unfused PEFT adapter."""
from __future__ import annotations

from collections import Counter
from pathlib import Path

import torch
from safetensors.torch import load_file

import hashlib
def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(4 << 20), b''): h.update(b)
    return h.hexdigest()

LARRY_NAME = 'larry_turbo'


def converted_weights(path):
    from diffusers.loaders.lora_conversion_utils import _convert_non_diffusers_minimax_h3_lora_to_diffusers
    original = load_file(str(path), device='cpu')
    if len(original) != 518:
        raise ValueError('This runner expects the reviewed Larry v4 step600 EMA checkpoint')
    converted = _convert_non_diffusers_minimax_h3_lora_to_diffusers(dict(original))
    values = {key.removeprefix('transformer.'): value for key, value in converted.items()}
    names = sorted(key.removesuffix('.lora_A.weight') for key in values if key.endswith('.lora_A.weight'))
    if len(names) != 363 or len(values) != 726:
        raise ValueError('Larry target count differs after QKV conversion')
    for name in names:
        a, b = values[name + '.lora_A.weight'], values[name + '.lora_B.weight']
        if a.ndim != 2 or b.ndim != 2 or a.shape[0] != b.shape[1]:
            raise ValueError(f'Invalid low-rank factors: {name}')
        if not torch.isfinite(a).all() or not torch.isfinite(b).all():
            raise ValueError(f'Nonfinite Larry weights: {name}')
    return values, names


def inject_larry(bundle, path):
    import peft
    values, names = converted_weights(path)
    base = bundle.model.get_base_model()
    ranks = {}
    for name in names:
        module = base.get_submodule(name)
        weight = module.get_base_layer().weight if hasattr(module, 'get_base_layer') else module.weight
        a, b = values[name + '.lora_A.weight'], values[name + '.lora_B.weight']
        if tuple(weight.shape) != (b.shape[0], a.shape[1]):
            raise ValueError(f'Base/Larry shape mismatch: {name}: {weight.shape}, {a.shape}, {b.shape}')
        ranks[name] = a.shape[0]
    bundle.model.add_adapter(LARRY_NAME, peft.LoraConfig(
        r=64, lora_alpha=64, rank_pattern=ranks, alpha_pattern=ranks,
        target_modules=names, lora_dropout=0., bias='none'), autocast_adapter_dtype=False)
    with torch.no_grad():
        for name in names:
            module = base.get_submodule(name)
            for factor in ['A', 'B']:
                parameter = getattr(module, f'lora_{factor}')[LARRY_NAME].weight
                source = values[f'{name}.lora_{factor}.weight']
                if parameter.shape != source.shape:
                    raise ValueError(f'Injected PEFT shape mismatch: {name}')
                parameter.copy_(source.to(device=parameter.device, dtype=parameter.dtype))
                if not torch.equal(parameter.cpu(), source.to(dtype=parameter.dtype)):
                    raise ValueError(f'Larry copy mismatch: {name}')
            if module.scaling[LARRY_NAME] != 1. or module.r[LARRY_NAME] != ranks[name]:
                raise ValueError(f'Larry must have alpha=rank, strength=1: {name}')
    bundle.model.requires_grad_(False)
    receipt = dict(path=str(path), sha256=sha(path), original_tensors=518,
                   converted_tensors=len(values), targets=len(names), rank_counts=dict(Counter(ranks.values())),
                   strength=1., merged=False, exact_factor_copy_verified=True,
                   converter='diffusers._convert_non_diffusers_minimax_h3_lora_to_diffusers')
    return names, receipt


