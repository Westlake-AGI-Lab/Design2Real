"""Map real Qwen input IDs to whole image blocks and object caption rows."""
import hashlib
import json
from pathlib import Path
import re
from types import SimpleNamespace

OBJECT_LINE = re.compile(r"^- Object (\d+):[^\r\n]*(?:\r?\n|$)", re.M)

def digest_json(value):
    return hashlib.sha256(json.dumps(value, separators=(',', ':'), ensure_ascii=False).encode()).hexdigest()


def sha(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def builder_info():
    from diffusers.modular_pipelines.minimax_h3.encoders import MiniMaxH3Ref2VATextEncoderStep
    import diffusers.modular_pipelines.minimax_h3.encoders as module
    return MiniMaxH3Ref2VATextEncoderStep._build_presentation, Path(module.__file__)


def recipe(receipt, reference_count):
    images, videos, stamps = (receipt.get(k) for k in
        ('qwen_image_tokens', 'qwen_video_tokens', 'video_timestamps'))
    if (not isinstance(images, list) or len(images) != reference_count + 1
            or any(type(n) is not int or n < 1 for n in images)
            or not isinstance(videos, list) or len(videos) != 1
            or any(type(n) is not int or n < 1 for n in videos)
            or not isinstance(stamps, list) or len(stamps) != 1 or not stamps[0]
            or any(type(t) not in (int, float) for t in stamps[0])):
        raise ValueError('Exact stored native image/video counts and timestamps required')
    refs = [SimpleNamespace(kind='image', has_audio=False), SimpleNamespace(kind='video', has_audio=False)]
    refs.extend(SimpleNamespace(kind='image', has_audio=False) for _ in range(reference_count))
    return refs, images, videos, stamps


def recover_presentation(receipt, values, shapes, tokenizer):
    """Recover IDs + verified ObjectN and image wrapper/pad/special row spans."""
    import torch
    build, builder_path = builder_info()
    expected = receipt.get('implementation_sha256', {}).get('diffusers/minimax_h3/encoders.py')
    current = sha(builder_path)
    if expected != current:
        raise ValueError('Native presentation builder SHA differs from encoding receipt')
    labels = values['object_labels'].tolist()
    if labels != receipt['labels'] or len(set(labels)) != len(labels) or len(labels) > 63:
        raise ValueError('Receipt/occupancy object label order differs or contains duplicates')
    if int(values['native_joint_version']) != 1 or values['object_spans'].numel():
        raise ValueError('Expected the original native_joint v1 cache with empty object_spans')
    if not torch.equal(values['ref_labels'], values['native_ref_labels']):
        raise ValueError('Native reference labels differ from the encoded slot order')
    if len(set(values['ref_labels'].tolist())) != len(values['ref_labels']):
        raise ValueError('Reference labels repeat across slots')
    refs, images, videos, stamps = recipe(receipt, len(values['ref_labels']))
    prompt = receipt['prompt']
    ids, tags = build(tokenizer, prompt, refs, images, videos, stamps)
    prefix_ids, prefix_tags = build(tokenizer, '', refs, images, videos, stamps)
    tokenized = tokenizer(prompt, add_special_tokens=False, return_offsets_mapping=True)
    prompt_ids, offsets = tokenized['input_ids'], tokenized['offset_mapping']
    if ids != prefix_ids + prompt_ids or tags != prefix_tags + [1] * len(prompt_ids):
        raise ValueError('Independent full prompt tokenization differs from native builder')
    if not torch.equal(values['text_token_tags'].cpu(), torch.tensor(tags, dtype=torch.int64)):
        raise ValueError('Recovered token tags differ from original cached tags')
    if len(ids) != shapes['prompt_embeds'][1] or len(ids) != receipt['qwen_rows']:
        raise ValueError('Recovered rows differ from original cached Qwen feature rows')
    specials = {name: tokenizer.convert_tokens_to_ids(f'<|{name}|>') for name in
        ('vision_start', 'vision_end', 'image_pad', 'video_pad')}
    if len(set(specials.values())) != 4 or any(v is None or v == tokenizer.unk_token_id for v in specials.values()):
        raise ValueError('Native vision special tokens missing or not unique')
    image_entries, vision_blocks, cursor, image_number = [], [], 0, 0
    for ref_index, ref in enumerate(refs):
        previous = cursor
        partial, partial_tags = build(tokenizer, '', refs[:ref_index + 1], images, videos, stamps)
        cursor = len(partial)
        if partial != prefix_ids[:cursor] or partial_tags != prefix_tags[:cursor]:
            raise ValueError('Per-reference native prefix is not an exact full-prefix slice')
        kind = ref.kind
        if kind == 'image':
            image_number += 1
            wrapper = tokenizer(f'<Picture {image_number}>: ', add_special_tokens=False)['input_ids']
            start = previous + len(wrapper)
            count = images[image_number - 1]
            expected_ids = wrapper + [specials['vision_start']] + [specials['image_pad']] * count + [specials['vision_end']]
            expected_tags = [1] * len(wrapper) + [0] * (count + 2)
            if ids[previous:cursor] != expected_ids or tags[previous:cursor] != expected_tags:
                raise ValueError('Image wrapper/special/pad layout differs from exact native recipe')
            entry = dict(picture=image_number, reference_index=ref_index,
                full_span=[previous, cursor], wrapper_span=[previous, start],
                vision_span=[start, cursor], pad_span=[start + 1, cursor - 1],
                vision_start_span=[start, start + 1], vision_end_span=[cursor - 1, cursor],
                pad_rows=count, wrapper_text=f'<Picture {image_number}>: ',
                input_ids_sha256=digest_json(ids[previous:cursor]))
            image_entries.append(entry)
            vision_blocks.append(dict(kind='image', picture=image_number, pad_span=entry['pad_span']))
        else:
            wrapper = tokenizer('<Video 1>: ', add_special_tokens=False)['input_ids']
            video_cursor = previous
            if ids[video_cursor:video_cursor + len(wrapper)] != wrapper:
                raise ValueError('Video wrapper mismatch')
            video_cursor += len(wrapper)
            for block_index, timestamp in enumerate(stamps[0]):
                stamp_ids = tokenizer(f'<{timestamp:.1f} seconds>', add_special_tokens=False)['input_ids']
                block = stamp_ids + [specials['vision_start']] + [specials['video_pad']] * videos[0] + [specials['vision_end']]
                block_tags = [1] * len(stamp_ids) + [0] * (videos[0] + 2)
                end = video_cursor + len(block)
                if ids[video_cursor:end] != block or tags[video_cursor:end] != block_tags:
                    raise ValueError('Video timestamp/special/pad rows differ from native recipe')
                pad_start = video_cursor + len(stamp_ids) + 1
                vision_blocks.append(dict(kind='video', video=1, block_index=block_index,
                    timestamp=timestamp, pad_span=[pad_start, pad_start + videos[0]]))
                video_cursor = end
            if video_cursor != cursor:
                raise ValueError('Unclaimed rows remain inside the video prefix')
    if cursor != len(prefix_ids):
        raise ValueError('Reference prefix span reconstruction incomplete')
    matches = list(OBJECT_LINE.finditer(prompt))
    if [int(m.group(1)) for m in matches] != labels:
        raise ValueError('ObjectN line order differs from occupancy labels')
    objects, spans, previous = [], [], -1
    for object_index, match in enumerate(matches):
        char_start, char_end = match.start(), match.end()
        while char_end > char_start and prompt[char_end - 1] in '\r\n':
            char_end -= 1
        selected = [i for i, (lo, hi) in enumerate(offsets) if hi > char_start and lo < char_end]
        if not selected or selected != list(range(selected[0], selected[-1] + 1)):
            raise ValueError('Object line lacks a contiguous token mapping')
        token_start, token_end = selected[0], selected[-1] + 1
        for i in selected:
            lo, hi = offsets[i]
            if lo < char_start and prompt[lo:char_start].strip() or hi > char_end and prompt[char_end:hi].strip():
                raise ValueError('An ObjectN boundary token contains neighboring semantic text')
        if offsets[token_start][0] > char_start or offsets[token_end - 1][1] < char_end:
            raise ValueError('Object line not completely covered by tokenizer offsets')
        start, end = len(prefix_ids) + token_start, len(prefix_ids) + token_end
        if start < previous or any(t != 1 for t in tags[start:end]):
            raise ValueError('Object token spans overlap each other or vision rows')
        previous = end
        spans.append([start, end])
        objects.append(dict(object_index=object_index, label=labels[object_index],
            text=prompt[char_start:char_end], character_span=[char_start, char_end],
            prompt_token_span=[token_start, token_end], presentation_row_span=[start, end],
            token_ids_sha256=digest_json(ids[start:end]),
            decoded_tokens=tokenizer.decode(ids[start:end], skip_special_tokens=False)))
    return dict(input_ids=ids, tags=tags, object_spans=spans, objects=objects,
        images=image_entries, vision_blocks=vision_blocks, prefix_rows=len(prefix_ids),
        prompt_rows=len(prompt_ids), presentation_rows=len(ids), special_token_ids=specials,
        input_ids_sha256=digest_json(ids), token_tags_sha256=digest_json(tags),
        builder=dict(path=str(builder_path), original_sha256=expected, current_sha256=current,
            exact_historical_bytes_match=True),
        evidence=dict(original_input_ids_saved=False, original_tokenizer_fingerprint_saved=False,
            original_input_ids_direct_comparison_possible=False,
            historical_tokenizer_bytes_direct_comparison_possible=False,
            cached_tags_exactly_equal=True, cached_rows_exactly_equal=True,
            independent_prompt_ids_exactly_equal=True, all_prefixes_exactly_equal=True,
            limitation='IDs are deterministic reconstruction under the frozen current tokenizer; original IDs and historical tokenizer fingerprint were not saved.'))


def extract_presentation(tokenizer, *, prompt, object_labels, image_token_counts,
        video_block_token_counts, video_timestamps, native_input_ids,
        native_token_tags, expected_builder_sha256=None):
    """Audit a NEW native presentation using the actual IDs passed into Qwen.

    Native order must be [first photo, proxy video, zero or more extra images].
    `object_labels` exactly follows complete ``- Object N: ...`` prompt lines.
    Returns half-open Qwen row spans, not packed H3 offsets. `images[0]` is the
    first photo; `images[slot + 1]` is extra slot `slot`. `full_span` includes
    the Picture wrapper and both vision specials; `pad_span` excludes them.

    Unlike historical reconstruction, this API performs direct equality with
    the supplied REAL input IDs and tags. The caller must store those IDs,
    the returned spans, and tokenizer_fingerprint() alongside new embeddings.
    """
    import torch
    if hasattr(native_input_ids, 'tolist'):
        native_input_ids = native_input_ids.tolist()
    if hasattr(native_token_tags, 'tolist'):
        native_token_tags = native_token_tags.tolist()
    if not isinstance(native_input_ids, list) or not isinstance(native_token_tags, list):
        raise ValueError('Pass the exact one-dimensional native input IDs and tags')
    _, builder_path = builder_info()
    current = sha(builder_path)
    expected = expected_builder_sha256 or current
    if current != expected:
        raise ValueError('Native presentation builder SHA differs from explicit expected SHA')
    labels = [int(label) for label in object_labels]
    count = len(image_token_counts) - 1
    if count < 0:
        raise ValueError('The first photo must have an image token count')
    # Common validation is shared with historical cache audits. These metadata
    # values describe the same native presentation protocol, not a model/cache.
    values = dict(object_labels=torch.tensor(labels, dtype=torch.int64),
        object_spans=torch.empty((0, 2), dtype=torch.int64),
        native_joint_version=torch.tensor(1, dtype=torch.int64),
        ref_labels=torch.arange(count, dtype=torch.int64),
        native_ref_labels=torch.arange(count, dtype=torch.int64),
        text_token_tags=torch.tensor(native_token_tags, dtype=torch.int64))
    receipt = dict(prompt=prompt, labels=labels, qwen_rows=len(native_input_ids),
        qwen_image_tokens=list(image_token_counts), qwen_video_tokens=list(video_block_token_counts),
        video_timestamps=video_timestamps,
        implementation_sha256={'diffusers/minimax_h3/encoders.py': expected})
    result = recover_presentation(receipt, values, {'prompt_embeds': [1, len(native_input_ids), 0]}, tokenizer)
    if result['input_ids'] != native_input_ids:
        raise ValueError('Recovered IDs differ from actual IDs passed into Qwen')
    if result['tags'] != native_token_tags:
        raise ValueError('Recovered tags differ from actual tags passed into Qwen')
    result['evidence'] = dict(original_input_ids_saved=True,
        original_input_ids_direct_comparison_possible=True,
        native_ids_directly_compared=True, native_tags_directly_compared=True,
        independent_prompt_ids_exactly_equal=True, all_prefixes_exactly_equal=True,
        historical_reconstruction=False,
        tokenizer_fingerprint_requirement='Caller stores tokenizer_fingerprint() and actual input_ids with new embeddings.')
    return result
