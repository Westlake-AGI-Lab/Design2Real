"""One joint Qwen/refiner; regionally addressed captions and native image rows."""
from __future__ import annotations

import torch

from d2r.adapter.binding_adapter import BindingObject, BindingPlan, validate_binding_plan
from .routing import CoverageSegment, coverage_bits, prepare_routing, build_block_mask
from .joint_contract import ROUTING_SCHEMA as SCHEMA, validate_joint_presentation

CACHE_SCHEMA = "h3-native-joint-spatial-binding.v4"
VERSION = 3


def _spans(values, key, count, width):
    spans = values.get(key)
    if (not isinstance(spans, torch.Tensor) or spans.dtype != torch.int64
            or tuple(spans.shape) != (count, 2)):
        raise ValueError(f"{key} must have int64 shape [{count},2]")
    previous = 0
    for start, end in spans.tolist():
        if not previous <= start < end <= width:
            raise ValueError(f"{key} must contain ordered, nonempty Qwen-row spans")
        previous = end
    return spans


def validate_spatial_values(values, *, rollout_history=0):
    marker = values.get("joint_spatial_version")
    if (not isinstance(marker, torch.Tensor) or marker.dtype != torch.int64
            or marker.ndim != 0 or int(marker) != VERSION):
        raise ValueError("Spacetime routing requires joint_spatial_version int64 scalar3")
    if any(key in values for key in ("native_joint_version", "native_ref_labels",
            "private_qwen_version", "ref_semantic_labels", "contextual_joint_version")):
        raise ValueError("Joint spatial conditions cannot mix legacy/private cache markers")
    # Reuse native validation on a shallow view, without modifying any cached
    # embedding or reintroducing an old loader marker into the serialized cache.
    from .native_joint import validate_native_values
    native = dict(values, native_joint_version=torch.tensor(1, dtype=torch.int64),
                  native_ref_labels=values["ref_labels"])
    history_marker = values.get('rollout_locked_latents')
    if rollout_history:
        if (not isinstance(history_marker, torch.Tensor) or history_marker.dtype != torch.int64
                or history_marker.ndim or int(history_marker) != rollout_history
                or not 1 <= rollout_history < int(values['target_shape'][2])
                or any(key in values for key in ('target','clean_video','quality_roi_loss_occupancy'))):
            raise ValueError('Rollout requires its actual locked prefix and inference-only geometry')
    elif history_marker is not None:
        raise ValueError('Rollout conditions require an explicit inference history length')
    validate_native_values(native, max_references=63 if rollout_history else 8)
    if not rollout_history:
        from .quality_supervision import validate_quality_values
        validate_quality_values(values)
    width = values["prompt_embeds"].shape[1]
    labels = values["object_labels"]
    if (labels.dtype != torch.int64 or len(labels) > 63 or labels.unique().numel() != len(labels)):
        raise ValueError("Spatial caption binding requires at most63 distinct object labels")
    spans = _spans(values, "spatial_object_spans", len(labels), width)
    pads = _spans(values, "spatial_ref_qwen_spans", len(values["ref_labels"]), width)
    tags = values["text_token_tags"]
    occupied = torch.zeros(width, dtype=torch.bool)
    for start, end in spans.tolist():
        if not torch.all(tags[start:end] == 1):
            raise ValueError("Object caption spans must contain only native text rows")
        occupied[start:end] = True
    for start, end in pads.tolist():
        if occupied[start:end].any() or not torch.all(tags[start:end] == 0):
            raise ValueError("Reference source spans must contain only their native image-pad rows")
    full = _spans(values, "spatial_ref_qwen_full_spans", len(pads), width)
    if any(not a <= c < d <= b for (a,b),(c,d) in zip(full.tolist(), pads.tolist())):
        raise ValueError("Native ref image-pad spans must lie within their complete vision blocks")
    return native


def load_joint_spatial_conditions(values, *, device="cpu", selected=None, enabled=None, rollout_history=0):
    from .native_joint import load_native_conditions

    validate_joint_presentation(values)
    native = validate_spatial_values(values, rollout_history=rollout_history)
    c = load_native_conditions(native, device=device, selected=selected, enabled=enabled, max_references=63 if rollout_history else 8)
    c.values = values
    video = c.layout["video_indices"].cpu()
    text = c.layout["text_indices"].cpu()
    sizes = [r[1].shape[2] * r[1].shape[3] * r[1].shape[4] // 4 for r in c.refs]
    target_count = c.shape[2] * c.shape[3] * c.shape[4] // 4
    target = video[c.nc:]
    target_start = int(target[0])
    if not torch.equal(target, torch.arange(target_start, target_start + target_count)):
        raise ValueError("Binding target must follow native contiguous video patch order")
    proxy = video[sizes[0]:sum(sizes[:2])]
    proxy_start = int(proxy[0])
    if not torch.equal(proxy, torch.arange(proxy_start, proxy_start + sizes[1])):
        raise ValueError("Proxy region ownership requires a contiguous native DUVF segment")
    labels = values["object_labels"].tolist()
    occupancy = values["object_occupancy"]
    proxy_occ = values["proxy_occupancy"]
    if (tuple(proxy_occ.shape) != (len(labels), sizes[1])
            or not torch.isfinite(occupancy).all() or not torch.isfinite(proxy_occ).all()
            or torch.any(occupancy < 0) or torch.any(occupancy > 1)
            or torch.any(proxy_occ < 0) or torch.any(proxy_occ > 1)):
        raise ValueError("Region occupancy must match native patch geometry and stay in [0,1]")
    captions = []
    for start, end in values["spatial_object_spans"].tolist():
        rows = text[start:end]
        a = int(rows[0])
        if not torch.equal(rows, torch.arange(a, a + end - start)):
            raise ValueError("Object caption must map to a contiguous packed text span")
        captions.append((a, a + end - start))
    first = c.shape[3] * c.shape[4] // 4
    locked_rows = first * (rollout_history or 1)
    bindings = []
    regional_visual_spans = []
    for slot, label in enumerate(values["ref_labels"].tolist()):
        foreground = values[f"ref_foreground_{slot:03d}"]
        if (foreground.ndim != 1 or len(foreground) != sizes[slot + 2]
                or not torch.all((foreground == 0) | (foreground == 1)) or not foreground.any()):
            raise ValueError("Reference foreground must select real native VAE patch rows")
        va, vb = c.image_spans[slot]
        vae_rows = torch.arange(va, vb)[foreground.cpu().bool()]
        start, end = values["spatial_ref_qwen_spans"][slot].tolist()
        qwen_rows = text[start:end]
        source_rows = torch.cat((qwen_rows, vae_rows)).sort().values
        obj = labels.index(label)
        if not rollout_history and occupancy[obj,:first].any():
            raise ValueError('An extra ref object is already visible in the locked first target latent')
        regional_visual_spans.append((va, vb, obj))
        # Include the original joint-Qwen block and both vision delimiters.
        full_start,full_end=values['spatial_ref_qwen_full_spans'][slot].tolist()
        full_rows=text[full_start:full_end]
        if not torch.equal(full_rows,torch.arange(int(full_rows[0]),int(full_rows[0])+len(full_rows))):
            raise ValueError('A complete original Qwen image block must remain contiguous')
        regional_visual_spans.append((int(full_rows[0]), int(full_rows[-1]) + 1, obj))
        keep = occupancy[obj].cpu() > .02
        keep[:locked_rows] = False
        target_rows = target[keep]
        bindings.append(BindingObject(int(label), source_rows, target_rows,
                                      occupancy[obj].cpu()[keep].float()))
    # Strictly unseen reference objects have zero first-latent coverage.
    # Preserve other objects' caption binding, including the first latent.
    target_coverage=coverage_bits(occupancy).clone()
    route=prepare_routing(int(c.layout['position_ids'].shape[0]),captions,
        [CoverageSegment(target_start,target_coverage),
         CoverageSegment(proxy_start,coverage_bits(proxy_occ))],
        regional_visual_spans=regional_visual_spans, device=device)
    c.mask=build_block_mask(route)
    c.spatial_routing=route
    c.native_reference_spacetime_gate=True
    c.binding_plan = validate_binding_plan(BindingPlan(
        int(c.layout["position_ids"].shape[0]), target_start, target_count, locked_rows, tuple(bindings)), max_objects=63 if rollout_history else 8)
    # Keep legacy adapter parameters for serialization; native attention is
    # the only path from the regional source rows into the target.
    c.binding_enabled = False
    # No private token-refiner hook: all native Qwen rows refine jointly.
    c.semantic_spans = []
    c.private_semantics_schema = None
    return c


__all__ = ["SCHEMA", "CACHE_SCHEMA", "VERSION", "validate_spatial_values", "load_joint_spatial_conditions"]
