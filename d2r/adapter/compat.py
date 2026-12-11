"""Narrow, reversible process-local PyTorch 2.6 / A100 Flex backward fix.

With max_autotune=False, torch 2.6 chooses an eight-warp backward default for
128-wide fp16/bf16 heads on A100, then its own candidate loop skips every
eight-warp choice (PyTorch issue 141603). This leaves zero valid kernels.

Only this process's default-config function is wrapped; installed packages
are never edited. Other torch versions, GPU names/capabilities, dtypes and
defaults are untouched. Max-autotune remains an explicit alternative.
"""
from __future__ import annotations

from functools import wraps
import importlib

import torch


_MODULE = 'torch._inductor.kernel.flex_attention'
_FUNCTION = '_get_default_config_bwd'
_MARKER = '_object_image_ref_original_backward_config'
_REPLACEMENT = (32, 32, 4, 4)


def _torch26():
    return str(torch.__version__).split('+')[0].split('.')[:2] == ['2', '6']


def _a100_sm80(device=None):
    return (torch.cuda.get_device_capability(device) == (8, 0)
            and 'A100' in torch.cuda.get_device_name(device))


def _kernel_module():
    # Initialize the lowering registry first. Importing kernel.flex_attention
    # directly in a fresh torch 2.6 process otherwise takes a circular path
    # through kernel.mm -> CppGemmTemplate -> quantized_lowerings.
    importlib.import_module('torch._inductor.lowering')
    return importlib.import_module(_MODULE)


def install_torch26_flex_backward_workaround():
    """Install once and return a JSON-serializable compatibility receipt.

    Call only for the standard-kernel path (attention_autotune=False), before
    compiling FlexAttention. Unsupported environments are not patched; callers
    can inspect the receipt and explicitly select max-autotune when necessary.
    """
    receipt = dict(installed=False, torch_version=str(torch.__version__),
                   symbol=f'{_MODULE}.{_FUNCTION}', replacement=list(_REPLACEMENT),
                   scope='process-local; no site-packages edits')
    if not _torch26():
        return dict(receipt, reason='Not torch 2.6; no compatibility override applied')
    if not torch.cuda.is_available():
        return dict(receipt, reason='CUDA unavailable; no compatibility override applied')
    receipt.update(device=torch.cuda.get_device_name(),
                   capability=list(torch.cuda.get_device_capability()))
    if not _a100_sm80():
        return dict(receipt, reason='Only NVIDIA A100 with exact sm80 is covered; consider explicit max-autotune')
    module = _kernel_module()
    original = getattr(module, _FUNCTION)
    if hasattr(original, _MARKER):
        return dict(receipt, installed=True, already_installed=True,
                    reason='Existing object-image-ref compatibility wrapper reused')

    @wraps(original)
    def safe_default(query):
        config = original(query)
        # Recheck the actual query device: installing on A100 must not change
        # kernels compiled for some other GPU in the same process.
        if (_torch26() and query.get_device().type == 'cuda'
                and query.get_dtype() in (torch.float16, torch.bfloat16)
                and _a100_sm80(query.get_device()) and config[2] == 8):
            return _REPLACEMENT
        return config

    setattr(safe_default, _MARKER, original)
    setattr(module, _FUNCTION, safe_default)
    return dict(receipt, installed=True, already_installed=False,
                reason='Replace the skipped eight-warp default only for torch 2.6 A100 sm80 fp16/bf16')


def restore_torch26_flex_backward_workaround():
    """Restore our saved function if our wrapper is currently installed."""
    module = _kernel_module()
    current = getattr(module, _FUNCTION)
    original = getattr(current, _MARKER, None)
    if original is None:
        return False
    setattr(module, _FUNCTION, original)
    return True


__all__ = ['install_torch26_flex_backward_workaround',
           'restore_torch26_flex_backward_workaround']
