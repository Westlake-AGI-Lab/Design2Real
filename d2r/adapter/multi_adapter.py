"""PEFT LoRA target discovery and parameter lookup helpers for MiniMax-H3 Ref2VA."""
from __future__ import annotations

from collections import OrderedDict
import hashlib
import torch

LAYOUT_NAME = "proxy_layout"
SCHEMA = "design2real.layout-adapter.v1"
TARGET_SUFFIXES = ("attn.to_q", "attn.to_k", "attn.to_v", "attn.to_out.0")


def tensor_sha256(tensor: torch.Tensor) -> str:
    arr = tensor.detach().cpu().float().contiguous().numpy()
    return hashlib.sha256(arr.tobytes()).hexdigest()


def layout_targets(transformer: torch.nn.Module, *, expected_blocks: int = 50) -> tuple[str, ...]:
    names = []
    for i in range(expected_blocks):
        for suffix in TARGET_SUFFIXES:
            target = f"transformer_blocks.{i}.{suffix}"
            transformer.get_submodule(target)
            names.append(target)
    return tuple(names)


def _parameters_for(model: torch.nn.Module, adapter_name: str) -> OrderedDict[str, torch.nn.Parameter]:
    needle = f".{adapter_name}."
    found = OrderedDict()
    for name, param in model.named_parameters():
        if needle in name:
            clean = name.replace(needle, ".")
            found[clean] = param
    return found
