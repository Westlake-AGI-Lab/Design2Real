"""Native joint-Qwen conditioning, without private refiner or spatial attention gates.

A joint embedding is inseparable from the exact reference set encoded with it.
Removing VAE slots cannot turn it into a reference-free input: appearance also
survives in the scene's Qwen features. Alternate conditions must be re-encoded.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import torch

SCHEMA = "h3-object-native-joint-qwen.v1"
CACHE_SCHEMA = "h3-object-image-conditions.native-joint.v1"
VERSION = 1
MAX_REFERENCES = 8


def validate_native_values(values, *, max_references=MAX_REFERENCES):
    marker = values.get("native_joint_version")
    if (not isinstance(marker, torch.Tensor) or marker.ndim != 0
            or marker.dtype != torch.int64 or int(marker) != VERSION):
        raise ValueError("Native joint cache requires native_joint_version int64 scalar 1")
    if ("private_qwen_version" in values or "ref_semantic_labels" in values
            or any(k.startswith(("ref_prompt_embeds_", "ref_text_token_tags_")) for k in values)):
        raise ValueError("Native joint and independent/private Qwen caches cannot be mixed")
    labels = values.get("ref_labels")
    bound = values.get("native_ref_labels")
    if (not isinstance(labels, torch.Tensor) or labels.ndim != 1 or labels.dtype != torch.int64
            or len(labels) > max_references or len(set(labels.tolist())) != len(labels)
            or not isinstance(bound, torch.Tensor) or bound.dtype != torch.int64
            or not torch.equal(labels.cpu(), bound.cpu())):
        raise ValueError("Native joint reference labels must exactly bind the permitted image set")
    object_labels = values.get("object_labels")
    if (not isinstance(object_labels, torch.Tensor) or object_labels.ndim != 1
            or not set(labels.tolist()).issubset(object_labels.tolist())):
        raise ValueError("Every native reference must bind an object in the target geometry/ROI table")
    embeds, tags = values.get("prompt_embeds"), values.get("text_token_tags")
    if (not isinstance(embeds, torch.Tensor) or embeds.ndim != 3 or embeds.shape[0] != 1
            or not embeds.is_floating_point() or not torch.isfinite(embeds).all()
            or min(embeds.shape[1:]) < 1 or not isinstance(tags, torch.Tensor)
            or tags.dtype != torch.int64 or tuple(tags.shape) != (embeds.shape[1],)
            or not torch.all((tags == 0) | (tags == 1))):
        raise ValueError("Invalid full native joint Qwen embedding/tag geometry")
    return SCHEMA


def load_native_conditions(values, *, device="cpu", selected=None, enabled=None, max_references=MAX_REFERENCES):
    from diffusers.modular_pipelines.minimax_h3.before_denoise import MiniMaxH3Ref2VAPrepareLayoutStep
    from diffusers.modular_pipelines.minimax_h3.modular_pipeline import (
        audio_latent_num_frames, video_latent_num_frames)
    from .runtime import Conditions

    validate_native_values(values, max_references=max_references)
    count = len(values["ref_labels"])
    complete = list(range(count))
    if selected is not None and list(selected) != complete:
        raise ValueError("Native joint reference subsets require separately re-encoding the complete Qwen input; "
                         "do not retain reference-conditioned features while dropping VAE slots")
    if enabled is not None and (len(enabled) != count or not all(enabled)):
        raise ValueError("Native joint refs-OFF requires a separately re-encoded gray/no-reference cache")
    if {"target", "clean_video"} & values.keys():
        raise ValueError("Native inference conditions must not contain GT supervision")
    shape = tuple(int(x) for x in values["target_shape"])
    if (len(shape) != 5 or shape[:2] != (1, 24) or shape[2] < 2
            or any(n < 1 for n in shape) or shape[3] % 2 or shape[4] % 2):
        raise ValueError("Invalid native target geometry")
    frames = int(values["rgb_frames"])
    if video_latent_num_frames(frames, 17, 5) != shape[2]:
        raise ValueError("Native joint RGB/latent frame alignment differs")
    if tuple(values["photo"].shape) != (1, 24, 1, shape[3], shape[4]):
        raise ValueError("Native first photo must match the target canvas")
    if tuple(values["proxy"].shape) != shape:
        raise ValueError("Native DUVF must have exactly the first-photo/target resolution and full frame count")
    refs = [("image", values["photo"], None, None), ("video", values["proxy"], None, None)]
    for i in complete:
        latent = values[f"ref_image_{i:03d}"]
        if (latent.ndim != 5 or tuple(latent.shape[:3]) != (1, 24, 1)
                or min(latent.shape[3:]) < 2 or latent.shape[3] % 2 or latent.shape[4] % 2):
            raise ValueError("Native extra references require valid single-image H3 latents")
        refs.append(("image", latent, None, None))
    audio_frames = audio_latent_num_frames(frames)
    kinds = [SimpleNamespace(kind=kind, has_audio=False) for kind, *_ in refs]
    position, tags, video, audio, text, nc, nac = MiniMaxH3Ref2VAPrepareLayoutStep.build_ref2va_packed_sequence(
        values["text_token_tags"].cpu(), kinds, [r[1] for r in refs], [],
        shape[2], shape[3], shape[4], audio_frames, (1, 2, 2), 2, 2, 0)
    if nac or len(audio) != 2 * audio_frames:
        raise ValueError("Unexpected native audio layout")
    sizes = [r[1].shape[2] * r[1].shape[3] * r[1].shape[4] // 4 for r in refs]
    spans, cursor = [], sum(sizes[:2])
    for size in sizes[2:]:
        rows = video[cursor:cursor + size]
        start = int(rows[0])
        if not torch.equal(rows, torch.arange(start, start + size)):
            raise ValueError("Native extra VAE reference is not contiguous")
        spans.append((start, start + size)); cursor += size
    expected = (len(values["object_labels"]), shape[2] * shape[3] * shape[4] // 4)
    if tuple(values["object_occupancy"].shape) != expected:
        raise ValueError("Object occupancy must align with native target ROI supervision")
    return Conditions(values, refs, dict(position_ids=position, token_tags=tags, video_indices=video,
        audio_indices=audio, text_indices=text), nc, shape, None, complete, [True] * count,
        spans, frames, audio_frames, values["prompt_embeds"], [], None)


def proxy_anchor(label_maps, label, fps=24.):
    """Geometry-only anchor; object IDs are not claimed to be visible text in DUVF."""
    maps = np.asarray(label_maps)
    area = (maps == label).sum((1, 2))
    if not area.any():
        raise ValueError(f"Object {label} has no visible proxy pixels")
    frame = int(area.argmax())
    ys, xs = np.where(maps[frame] == label)
    height, width = maps.shape[1:]
    box = [float(xs.min() / width), float(ys.min() / height),
           float((xs.max() + 1) / width), float((ys.max() + 1) / height)]
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    horizontal = "left" if cx < 1 / 3 else "right" if cx > 2 / 3 else "center"
    vertical = "upper" if cy < 1 / 3 else "lower" if cy > 2 / 3 else "middle"
    return dict(frame=frame, seconds=frame / fps, normalized_xyxy=box,
                screen_position=f"{vertical} {horizontal}", pixel_area=int(area[frame]))


def build_native_prompt(base_prompt, phrases, refs, label_maps, *, binding="explicit", fps=24.,
                        max_references=MAX_REFERENCES, reference_anchors=None):
    """Return a complete prompt and binding receipt without appearance GT captions.

    Generic omits explicit picture->object assignment. Swapped changes only
    that assignment, preserving images, phrase order and geometric anchors.
    """
    if binding not in {"explicit", "generic", "swapped"}:
        raise ValueError("Unknown native reference binding mode")
    if len(refs) > max_references:
        raise ValueError(f"Native presentation exceeds the configured {max_references} reference slots")
    if binding == "swapped" and len(refs) < 2:
        raise ValueError("A binding-swap control requires at least two reference images")
    # The legacy prompt's Picture-1 priority is made conditional on whether a
    # specific object's appearance memory exists, rather than contradicting it.
    text = base_prompt.replace("Objects:\n", "")
    text = text.replace("Objects visible in <Picture 1> keep that appearance, other objects take it from their description below.",
        "For an object with an assigned additional reference, that reference determines its identity, "
        "shape, color and material. For all other objects, keep the appearance visible in <Picture 1> "
        "or use its description below.")
    text = text.replace("other objects take it from their description below.",
        "objects with an additional appearance reference retain that reference appearance, "
        "and other objects take it from their description below.")
    text = text.replace("appearance follows <Picture 1>, then the descriptions.",
        "appearance follows the assigned object reference when supplied, otherwise <Picture 1> "
        "and the descriptions. Keep the room lighting from <Picture 1>.")
    if refs:
        text += ("\nAdditional pictures are appearance memories of objects in this same scene. "
            "Preserve each remembered object's identity, shape, color, material and texture when it "
            "returns into view. Ignore the cutout background and source viewing angle. "
            "Use <Video 1> for all placement, scale, facing and camera motion. "
            "Object numbers below are text identifiers; no numeric labels are drawn in the proxy. "
            "Proxy tints encode geometry classes and front faces, not unique object identities.\n")
    else:
        text += ("\nNo additional object appearance memories are supplied. Use <Picture 1> and "
                 "the descriptions for object appearance, and <Video 1> for geometry and camera motion.\n")
    entries = []
    labels = {int(label) for label, _ in phrases}
    assigned = list(range(len(refs)))
    if binding == "swapped":
        assigned = assigned[1:] + assigned[:1]
    for i, ref in enumerate(refs):
        label = int(ref["label"])
        if label not in labels:
            raise ValueError("An extra reference object is absent from the visible object description list")
        anchor = (reference_anchors[label] if reference_anchors and label in reference_anchors
                  else proxy_anchor(label_maps, label, fps))
        entry = dict(reference_slot=i, picture=i + 2, label=label,
            object_id=ref["object_id"], category=ref["category"], anchor=anchor,
            assigned_picture=assigned[i] + 2 if binding != "generic" else None)
        entries.append(entry)
    by_label = {entry["label"]: entry for entry in entries}
    text += "Objects:\n"
    for label, phrase in phrases:
        description = phrase.strip().removeprefix("- ")
        text += f"- Object {label}: {description}"
        entry = by_label.get(int(label))
        if entry:
            anchor = entry["anchor"]
            coords = ", ".join(f"{value:.3f}" for value in anchor["normalized_xyxy"])
            text += (f"; proxy anchor at {anchor['seconds']:.3f} seconds: {anchor['screen_position']}, "
                     f"normalized box [left, top, right, bottom]=[{coords}]")
            if binding != "generic":
                text += f"; use <Picture {entry['assigned_picture']}> as this object's appearance memory"
        text += ".\n"
    return text, entries
