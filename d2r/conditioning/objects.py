"""Per-object semantics and per-clip proxy occupancy for spatial binding on CA-1M.

Per capture: Qwen (layer 50, mean over the text's own tokens after a fixed
prefix) features of each coarse object's category text and caption, with
validity flags ("object"/empty are invalid).
Per clip: occupancy[object, target_row] = fraction of each target token's
12x12 proxy-pixel cell owned by the object (z-buffered proxy labels), averaged
over the RGB frames that each H3 latent covers. Rows follow patchify order.
Only the editable proxy is read; GT pixels never enter the conditions.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

TOKEN_GRID = (24, 32)  # 1024x768 target -> 48x64 latent -> 2x2 patches
GENERIC = {'', 'object'}
PREFIX = 'Object description: '


def latent_groups(frames=56):
    groups = []
    for base in range(0, frames, 17):
        for offset, length in ((0, 1), (1, 4), (5, 4), (9, 4), (13, 4)):
            start = base + offset
            if start < frames:
                groups.append(list(range(start, min(start + length, frames))))
    return groups


def occupancy(label_maps, labels, grid=TOKEN_GRID):
    """label_maps [F,288,384] -> [n_objects, latents*gh*gw] float16 fractions on a token grid."""
    frames, height, width = label_maps.shape
    gh, gw = grid
    cell_h, cell_w = height // gh, width // gw
    groups = latent_groups(frames)
    result = np.zeros((len(labels), len(groups), gh * gw), np.float32)
    for g, members in enumerate(groups):
        maps = label_maps[members]
        for i, label in enumerate(labels):
            owned = (maps == label).astype(np.float32)
            pooled = owned.reshape(len(members), gh, cell_h, gw, cell_w).mean((0, 2, 4))
            result[i, g] = pooled.reshape(-1)
    return torch.from_numpy(result.reshape(len(labels), -1).astype(np.float16))


