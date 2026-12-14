"""Encode the first photo, full-size proxy, bound crops and object captions in the native joint order."""
from pathlib import Path

from .presentation import extract_presentation
from .joint_contract import ROW_CAP, ROUTING_SCHEMA, temporal_layout, validate_joint_presentation


def encode(comp, meta, maps, proxy, photo_path, records, *, history=1, instructions="", extra_masks=None, descriptions=None, prompt=None):
    import numpy as np
    import torch
    from PIL import Image
    from d2r.conditioning.prompt_encode import DUVF_PROMPT, cameras, regional_phrases
    from d2r.conditioning.objects import occupancy
    from .joint_spatial import validate_spatial_values
    from .native_joint import build_native_prompt, proxy_anchor
    from diffusers.modular_pipelines.minimax_h3.encoders import (
        MiniMaxH3Ref2VATextEncoderStep, encode_vae_condition, get_qwen3vl_prompt_embeds)
    from diffusers.modular_pipelines.minimax_h3.references import MiniMaxH3ImageReference, MiniMaxH3VideoReference

    device = next(comp.text_encoder.parameters()).device
    frames = len(maps)
    if frames not in (56, 90) or history not in (1, 7) or proxy.shape != (frames, 768, 1024, 3):
        raise ValueError("Expected a full-resolution 56/90-frame DUVF and 1 or 7 locked latent frames")
    extra_masks = extra_masks or {}
    bound = [int(r['label']) for r in records]
    desc = descriptions if descriptions is not None else {str(o['label']): {'caption': o.get('caption') or o['category']} for o in meta['objects']}
    phrases = regional_phrases(meta, maps, desc, limit=len(desc), min_fraction=0., with_facing=True)
    physical = [label for label in bound if label not in extra_masks]
    from .phrases import select_visible_phrases
    phrases = select_visible_phrases(phrases, maps, physical, limit=63-len(extra_masks))
    extra_anchors = {}
    for row in records:
        label = row['label']
        if label in extra_masks:
            mask = extra_masks[label]
            if mask.shape != maps.shape or mask.dtype != np.bool_ or not mask.any():
                raise ValueError("Architecture view mask does not align with the window")
            phrases.append((label,row['caption']))
            extra_anchors[label] = proxy_anchor(mask,1)
    labels = [int(label) for label,_ in phrases]
    base_prompt=(DUVF_PROMPT if prompt is None else prompt).replace('no text.', 'no overlaid captions.')
    if instructions:
        base_prompt = base_prompt.replace('Objects:\n',instructions+' Objects:\n')
    prompt, assignment = build_native_prompt(base_prompt,phrases,records,maps,binding='explicit',
                                              max_references=63,reference_anchors=extra_anchors)
    prompt=prompt.replace('Ignore the cutout background and source viewing angle.',
            'Use the centered object in each cropped picture. Ignore the surrounding background and source viewing angle.')
    with Image.open(photo_path) as source:
        photo = source.convert('RGB')
    if photo.size != (1024,768):
        raise ValueError(f'Input photo must be 1024x768, got {photo.size}')
    images = [Image.open(item['prepared_image']).convert('RGB') for item in records]
    refs = [MiniMaxH3ImageReference(image=photo), MiniMaxH3VideoReference(frames=proxy,fps=24.)]
    refs += [MiniMaxH3ImageReference(image=im) for im in images]
    local_indices = list(range(0,frames,6))
    step = MiniMaxH3Ref2VATextEncoderStep(video_sample_fps=4.)
    vision, counts, video_counts, stamps = step._gather_vision_features(comp.processor, refs, 24.)
    ids, tags = step._build_presentation(comp.tokenizer, prompt, refs, counts, video_counts, stamps)
    grid = vision['video_grid_thw'].tolist()
    observed, _ = step._sample_video_condition_frames(np.arange(frames),24,4.,comp.processor.video_processor.temporal_patch_size)
    if observed != local_indices or (grid,stamps) != temporal_layout(frames) or len(ids)>ROW_CAP:
        raise ValueError(f"Qwen stride, resolution, or context budget mismatch: {grid}, {len(ids)} rows")
    audit = extract_presentation(comp.tokenizer,prompt=prompt,object_labels=labels,
              image_token_counts=counts,video_block_token_counts=video_counts,video_timestamps=stamps,
              native_input_ids=ids,native_token_tags=tags)
    print('Joint Qwen', len(ids), 'rows, bound labels', bound, flush=True)
    with torch.inference_mode():
        embeds = get_qwen3vl_prompt_embeds(comp.text_encoder,comp.processor,ids,vision,
                  text_encoder_layer=50,device=device,dtype=torch.bfloat16).cpu().contiguous()
    image_grids = vision['image_grid_thw'].tolist()
    del vision
    def vae(rgb):
        pixels = torch.from_numpy(np.array(rgb,copy=True)).permute(3,0,1,2)[None].to(device)
        with torch.inference_mode():
            value = encode_vae_condition(comp.video_vae,pixels,(.485,.456,.406),(.229,.224,.225),encode_seed=42)
        return value.float().cpu().contiguous()
    views, indices = cameras(meta)
    i64 = lambda xs: torch.tensor(xs,dtype=torch.int64)
    cover = occupancy(maps,labels,(24,32))
    if extra_masks:
        for label,mask in extra_masks.items():
            cover[labels.index(label)] = occupancy(mask.astype(np.int32),[1],(24,32))[0]
    values = dict(photo=vae(np.asarray(photo)[None]), proxy=vae(proxy),
                  prompt_embeds=embeds,text_token_tags=i64(tags),native_input_ids=i64(ids),
                  target_views=views,latent_rgb_indices=indices,target_shape=i64([1,24,len(indices),48,64]),
                  rgb_frames=i64(frames),object_labels=i64(labels),object_spans=i64([]).reshape(0,2),
                  object_occupancy=cover,proxy_occupancy=cover.clone(),
                  ref_labels=i64(bound),joint_spatial_version=i64(3),
                  rollout_locked_latents=i64(history),
                  spatial_reconstructed_input_ids=i64(ids),
                  spatial_object_spans=i64(audit['object_spans']).reshape(-1,2),
                  spatial_ref_qwen_spans=i64([x['pad_span'] for x in audit['images'][1:]]).reshape(-1,2),
                  spatial_ref_qwen_full_spans=i64([x['full_span'] for x in audit['images'][1:]]).reshape(-1,2))
    for i, (im, ref) in enumerate(zip(images,records)):
        mask = np.array(Image.open(ref['prepared_mask']).convert('L'), dtype=np.float32)/255.
        foreground = torch.nn.functional.avg_pool2d(torch.from_numpy(mask)[None,None],32,32).flatten() >= .5
        values[f'ref_image_{i:03d}'] = vae(np.asarray(im)[None])
        values[f'ref_foreground_{i:03d}'] = foreground
    values.update(qwen_duvf_frame_stride=i64(6),qwen_duvf_sample_indices=i64(local_indices))
    validate_joint_presentation(values)
    validate_spatial_values(values,rollout_history=history)
    if values['proxy'].shape != (1,24,len(indices),48,64) or not torch.isfinite(values['proxy']).all():
        raise ValueError('DUVF VAE geometry or values invalid')
    receipt = dict(frames=frames,refs=records,labels=labels,prompt=prompt,reference_bindings=assignment,
                   qwen_sample_indices=local_indices,qwen_video_grids=grid,video_timestamps=stamps,
                   qwen_rows=len(ids),qwen_image_grids=image_grids,caption_spans=audit['object_spans'],
                   qwen_frame_stride=6,vae_rgb_frames=frames,joint_encode_calls=1,rollout_locked_latents=history,
                   forward_routing_schema=ROUTING_SCHEMA,GT_read=False)
    return values,receipt
