"""Regional object prompt formatting and first-frame-relative SE(3) camera views."""
from __future__ import annotations

import collections
import numpy as np
import torch

from d2r.proxy.duvf import front_vector, is_frontal
from d2r.h3_runtime.camera import validate_absolute_c2w
from d2r.h3_runtime.geometry import latent_aligned_pixel_indices

DUVF_PROMPT = (
    "Generate one continuous photorealistic video of the indoor room shown in <Picture 1>. "
    "<Video 1> is the proxy video of the same room along the same camera path: its brightness is depth and "
    "its tints only separate room structure, objects and the front face of each object. Objects:\n"
)


def _invert_se3(matrices: torch.Tensor) -> torch.Tensor:
    rot = matrices[..., :3, :3]
    rot_inv = rot.transpose(-1, -2)
    out = torch.zeros_like(matrices)
    out[..., :3, :3] = rot_inv
    out[..., :3, 3] = -torch.einsum("...ij,...j->...i", rot_inv, matrices[..., :3, 3])
    out[..., 3, 3] = 1.0
    return out


def relative_views(c2w: np.ndarray) -> torch.Tensor:
    poses = torch.as_tensor(np.asarray(c2w), dtype=torch.float32).contiguous()
    validate_absolute_c2w(poses.numpy())
    if poses.ndim != 3 or len(poses) == 0:
        raise ValueError("Expected nonempty (N, 4, 4) camera-to-world sequence")
    first_w2c = _invert_se3(poses[:1])[0]
    rel_c2w = torch.matmul(first_w2c.unsqueeze(0), poses)
    rel_c2w[0] = torch.eye(4, dtype=rel_c2w.dtype)
    views = _invert_se3(rel_c2w).contiguous()
    views[0] = torch.eye(4, dtype=views.dtype)
    return views


def cameras(meta: dict) -> tuple[torch.Tensor, torch.Tensor]:
    views = relative_views(np.asarray(meta["c2w"], dtype=np.float64))
    indices = torch.from_numpy(latent_aligned_pixel_indices(len(meta["c2w"]))).long()
    return views[indices].float().contiguous(), indices


def facing(obj: dict, walls: list[dict], c2w) -> str:
    front = np.asarray(c2w)[:3, :3].T @ front_vector(obj, walls)
    if abs(front[2]) >= abs(front[0]):
        return "the camera" if front[2] < 0 else "away from the camera"
    return "screen-right" if front[0] > 0 else "screen-left"


def regional_phrases(meta: dict, labels: np.ndarray, captions: dict, limit: int = 40, min_fraction: float = 5e-4, with_facing: bool = False):
    values, counts = np.unique(labels, return_counts=True)
    area = collections.Counter(dict(zip(values.tolist(), (counts / labels.size).tolist())))
    visible = [
        o for o in meta["objects"]
        if area[o["label"]] >= min_fraction and str(o["label"]) in captions and not o.get("deleted")
    ]
    visible.sort(key=lambda o: -area[o["label"]])
    walls = [o for o in meta["objects"] if o["category"] == "wall"]
    phrases = []
    for o in visible[:limit]:
        text = captions[str(o["label"])]["caption"]
        if with_facing and is_frontal(o["category"]):
            text += f"; front faces {facing(o, walls, meta['c2w'][0])} at the start"
        phrases.append((o["label"], f"- {text}\n"))
    return phrases
