"""Object-specific appearance routing for H3's packed Ref2VA sequence.

All offsets are absolute *packed sequence rows*, not offsets into video_indices.
Object ``i`` is the ``i``-th text span and the ``i``-th bit in coverage masks.
Images are private reference slots: target/proxy rows covered by object ``i``
can read its foreground; image queries can only read their own foreground or
themselves. They cannot read the target, prompt, or another image slot.
Independent Qwen presentations may join that same private slot. Every semantic
row (including instructions and vision tags) is private and inherits its image
slot's object binding and enable flag. The two representations can read each
other; neither can acquire scene/GT context through this attention mask.

The v3 native-joint route uses ORIGINAL jointly encoded Qwen image blocks in
the semantic slots, with no independent Qwen encode/concat. The joint refiner
has already mixed reference information into context; this mask restricts
direct reads and does not claim to undo that mixing. Full target self-attention
can also propagate appearance between regions/times at later layers.

No GPU is initialized here. Block metadata is constructed on CPU in O(tiles^2),
without materializing a sequence-length-squared token mask. Captured lookup
tables and BlockMask metadata have static shapes for PyTorch 2.6 FlexAttention.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import torch


MAX_OBJECTS = 63
DEFAULT_BLOCK_SIZE = 128


@dataclass(frozen=True)
class CoverageSegment:
    """A target/proxy run with one int64 object-coverage bitset per row."""

    start: int
    bits: torch.Tensor


@dataclass(frozen=True)
class ImageReferenceSegment:
    """One image slot; disabled slots keep their rows and packed positions.

    ``foreground`` is a boolean vector after pooling the segmentation mask to
    H3 visual-token resolution. A disabled slot exposes no keys to any other
    row. Its own queries retain their diagonal to avoid all-masked softmax.
    """

    start: int
    object_index: int
    foreground: torch.Tensor
    enabled: bool = True


@dataclass(frozen=True)
class SemanticReferenceSegment:
    """A Qwen vision block linked to an image slot; joint or independent rows."""

    start: int
    slot_index: int
    rows: int


# One rectangular lookup tensor avoids differently shaped captured tensors in
# the PyTorch 2.6 dynamic FlexAttention autotuning key.
_PHRASE, _COVERAGE, _BINDABLE, _SLOT, _OBJECT, _FOREGROUND, _ENABLED = range(7)


@dataclass(frozen=True)
class RoutingTables:
    """Validated lookup state. Use ``mask_mod`` for tests or FlexAttention."""

    sequence_length: int
    block_size: int
    lookup: torch.Tensor
    restricted_blocks: torch.Tensor  # CPU bool, one entry per real block.
    mask_mod: Callable

    def dense(self, *, max_rows: int = 2048) -> torch.Tensor:
        """Small CPU/test diagnostic; production does not build this matrix."""
        if self.sequence_length > max_rows:
            raise ValueError("dense routing diagnostic exceeds max_rows")
        rows = torch.arange(self.sequence_length, device=self.lookup.device)
        return self.mask_mod(None, None, rows[:, None], rows[None, :])


def coverage_bits(occupancy: torch.Tensor, threshold: float = 0.02) -> torch.Tensor:
    """Convert [objects, rows] occupancy to [rows] int64 object bitsets."""
    if occupancy.ndim != 2 or occupancy.shape[0] > MAX_OBJECTS:
        raise ValueError(f"occupancy must be [objects <= {MAX_OBJECTS}, rows]")
    powers = torch.arange(occupancy.shape[0], dtype=torch.int64, device=occupancy.device)
    return ((occupancy > threshold).to(torch.int64) << powers[:, None]).sum(0)


def _vector(value: torch.Tensor, *, name: str, boolean: bool = False) -> torch.Tensor:
    result = torch.as_tensor(value).detach().cpu()
    if result.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if boolean:
        if result.dtype != torch.bool:
            if not torch.all((result == 0) | (result == 1)):
                raise ValueError(f"{name} must contain bool/0/1 foreground flags")
        return result.to(torch.bool)
    if result.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
        raise ValueError(f"{name} must contain integer coverage bitsets")
    if torch.any(result < 0):
        raise ValueError(f"{name} cannot contain negative bitsets")
    return result.to(torch.int64)


def prepare_routing(
    sequence_length: int,
    text_spans: Sequence[tuple[int, int]],
    coverage_segments: Sequence[CoverageSegment],
    image_segments: Sequence[ImageReferenceSegment] = (),
    *,
    semantic_segments: Sequence[SemanticReferenceSegment] = (),
    regional_visual_spans: Sequence[tuple[int, int, int]] = (),
    device: torch.device | str = "cpu",
    block_size: int = DEFAULT_BLOCK_SIZE,
) -> RoutingTables:
    """Validate explicit row ownership and build static lookup tables.

    Every span/segment must be disjoint and in bounds. Text spans are ordered
    by object index and must be ascending. An empty span ``(p, p)`` reserves an
    object index without adding a phrase. Objects are limited to 63 by int64
    coverage bitsets, but sequence, target, proxy, and image lengths are dynamic.
    """
    if not isinstance(sequence_length, int) or sequence_length < 1:
        raise ValueError("sequence_length must be a positive integer")
    if not isinstance(block_size, int) or block_size < 1 or block_size & (block_size - 1):
        raise ValueError("block_size must be a positive power of two")
    if len(text_spans) > MAX_OBJECTS:
        raise ValueError(f"at most {MAX_OBJECTS} object spans are supported")
    blocks = (sequence_length + block_size - 1) // block_size
    padded_blocks = 1 << (blocks - 1).bit_length()
    capacity = padded_blocks * block_size
    lookup = torch.zeros((7, capacity), dtype=torch.int64)
    lookup[_PHRASE].fill_(-1)
    lookup[_SLOT].fill_(-1)
    lookup[_OBJECT].fill_(-1)
    claimed = torch.zeros(sequence_length, dtype=torch.bool)
    restricted_rows = torch.zeros(capacity, dtype=torch.bool)

    def claim(start: int, length: int, name: str) -> slice:
        if not isinstance(start, int) or start < 0 or start + length > sequence_length:
            raise ValueError(f"{name} is outside the packed sequence")
        rows = slice(start, start + length)
        if claimed[rows].any():
            raise ValueError(f"{name} overlaps another span/segment")
        claimed[rows] = True
        return rows

    previous_end = 0
    for obj, span in enumerate(text_spans):
        if len(span) != 2:
            raise ValueError("text spans must be (start, end) pairs")
        start, end = span
        if not isinstance(start, int) or not isinstance(end, int) or end < start or start < previous_end:
            raise ValueError("text spans must be ordered, non-overlapping intervals")
        rows = claim(start, end - start, f"text span {obj}")
        lookup[_PHRASE, rows] = obj
        restricted_rows[rows] = True
        previous_end = end

    # These are original rows of the single native joint presentation or
    # its VAE image. Give them the same owner as the corresponding caption.
    # The existing predicate handles same-owner rows and multi-owner cells.
    # Mark every affected tile partial so FlexAttention applies the predicate.
    for start, end, owner in regional_visual_spans:
        if type(owner) is not int or not 0 <= owner < len(text_spans) or end <= start:
            raise ValueError("Invalid regional visual span or object index")
        rows = claim(start, end - start, "regional visual span")
        lookup[_PHRASE, rows] = owner
        restricted_rows[rows] = True

    for index, segment in enumerate(coverage_segments):
        bits = _vector(segment.bits, name=f"coverage segment {index}")
        # There is no signed-int64 1 << 63, so skip the upper comparison when
        # all 63 usable non-sign bits are assigned object indices.
        if len(text_spans) < MAX_OBJECTS and torch.any(bits >= (1 << len(text_spans))):
            raise ValueError("coverage refers to an object without a text-span index")
        rows = claim(segment.start, len(bits), f"coverage segment {index}")
        lookup[_COVERAGE, rows] = bits
        lookup[_BINDABLE, rows] = 1

    for slot, segment in enumerate(image_segments):
        if not isinstance(segment.object_index, int) or not 0 <= segment.object_index < len(text_spans):
            raise ValueError("image object_index must index text_spans")
        foreground = _vector(segment.foreground, name=f"image slot {slot}", boolean=True)
        if not len(foreground):
            raise ValueError("an image slot must contain at least one visual row")
        if not isinstance(segment.enabled, bool):
            raise ValueError("image enabled must be a boolean")
        rows = claim(segment.start, len(foreground), f"image slot {slot}")
        lookup[_SLOT, rows] = slot
        lookup[_OBJECT, rows] = segment.object_index
        lookup[_FOREGROUND, rows] = foreground
        lookup[_ENABLED, rows] = int(segment.enabled)
        restricted_rows[rows] = True

    seen_semantic_slots = set()
    for segment in semantic_segments:
        slot = segment.slot_index
        if not isinstance(slot, int) or not 0 <= slot < len(image_segments):
            raise ValueError("semantic slot_index must index an image segment")
        if slot in seen_semantic_slots:
            raise ValueError("one independent Qwen segment is allowed per image slot")
        if not isinstance(segment.rows, int) or segment.rows < 1:
            raise ValueError("a private semantic segment needs positive rows")
        seen_semantic_slots.add(slot)
        image = image_segments[slot]
        rows = claim(segment.start, segment.rows, f"semantic slot {slot}")
        lookup[_SLOT, rows] = slot
        lookup[_OBJECT, rows] = image.object_index
        lookup[_FOREGROUND, rows] = 1
        lookup[_ENABLED, rows] = int(image.enabled)
        restricted_rows[rows] = True

    restricted = restricted_rows.reshape(padded_blocks, block_size).any(-1)[:blocks]
    # The last incomplete block must be partial as well, so padded row indices
    # cannot bypass the bounds guard through a full tile.
    if sequence_length % block_size:
        restricted[-1] = True
    lookup = lookup.to(device)
    torch._dynamo.mark_static(lookup)
    # PyTorch 2.6 treats table[field, scalar_cuda_index] as basic indexing and
    # attempts scalar extraction while FlexAttention traces mask_mod. One
    # captured flat table instead uses tensor-only one-dimensional indexing;
    # no .item()/host synchronization or differently shaped captured views.
    flat_lookup = lookup.flatten()
    torch._dynamo.mark_static(flat_lookup)
    length = torch.tensor(sequence_length, dtype=torch.int64, device=device)

    def mask_mod(_batch, _head, query, key):
        # Derive this constant from a marked-static tensor shape. Capturing the
        # Python capacity integer directly lets dynamic=True lift a SymInt
        # into mask_mod's buffers, breaking torch 2.6's autotuning cache key.
        table_width = flat_lookup.shape[0] // 7
        q = query.clamp(0, table_width - 1)
        k = key.clamp(0, table_width - 1)
        q_phrase, k_phrase = flat_lookup[_PHRASE*table_width + q], flat_lookup[_PHRASE*table_width + k]
        q_slot, k_slot = flat_lookup[_SLOT*table_width + q], flat_lookup[_SLOT*table_width + k]
        q_bindable = flat_lookup[_BINDABLE*table_width + q] != 0
        k_bindable = flat_lookup[_BINDABLE*table_width + k] != 0

        q_covers_phrase = q_bindable & (((flat_lookup[_COVERAGE*table_width + q] >> k_phrase.clamp(0, 62)) & 1) != 0)
        k_covers_phrase = k_bindable & (((flat_lookup[_COVERAGE*table_width + k] >> q_phrase.clamp(0, 62)) & 1) != 0)
        phrase_key = ((q_phrase >= 0) & (q_phrase == k_phrase)) | q_covers_phrase
        phrase_query = ~k_bindable | k_covers_phrase
        original_route = torch.where(k_phrase >= 0, phrase_key,
                                     torch.where(q_phrase >= 0, phrase_query, True))

        private_key = q_bindable & (flat_lookup[_FOREGROUND*table_width + k] != 0) & (flat_lookup[_ENABLED*table_width + k] != 0)
        private_key = private_key & (((flat_lookup[_COVERAGE*table_width + q] >> flat_lookup[_OBJECT*table_width + k].clamp(0, 62)) & 1) != 0)
        private_query = (query == key) | ((q_slot == k_slot)
            & (flat_lookup[_FOREGROUND*table_width + k] != 0)
            & (flat_lookup[_ENABLED*table_width + q] != 0) & (flat_lookup[_ENABLED*table_width + k] != 0))

        route = torch.where(q_slot >= 0, private_query,
                            torch.where(k_slot >= 0, private_key, original_route))
        in_bounds = (query >= 0) & (query < length) & (key >= 0) & (key < length)
        return route & in_bounds

    return RoutingTables(sequence_length, block_size, lookup, restricted, mask_mod)


def _ordered(tiles: torch.Tensor, padded_blocks: int, device: torch.device | str):
    ordered = torch.zeros((padded_blocks, padded_blocks), dtype=torch.int32)
    ordered[:tiles.shape[0], :tiles.shape[1]] = tiles
    counts = ordered.sum(-1).to(torch.int32)
    indices = torch.argsort(ordered, dim=-1, descending=True, stable=True).to(torch.int32)
    return counts[None, None].to(device), indices[None, None].to(device)


def build_block_mask(routing: RoutingTables):
    """Build a FlexAttention BlockMask without token-pair mask materialization."""
    from torch.nn.attention.flex_attention import BlockMask

    special = routing.restricted_blocks
    partial = special[:, None] | special[None, :]
    blocks = len(special)
    padded_blocks = 1 << (blocks - 1).bit_length()
    partial_counts, partial_indices = _ordered(partial, padded_blocks, routing.lookup.device)
    full_counts, full_indices = _ordered(~partial, padded_blocks, routing.lookup.device)
    mask = BlockMask.from_kv_blocks(
        partial_counts, partial_indices, full_counts, full_indices,
        BLOCK_SIZE=routing.block_size, mask_mod=routing.mask_mod,
        seq_lengths=(routing.sequence_length, routing.sequence_length),
    )
    for metadata in (mask.kv_num_blocks, mask.kv_indices,
                     mask.full_kv_num_blocks, mask.full_kv_indices,
                     mask.q_num_blocks, mask.q_indices,
                     mask.full_q_num_blocks, mask.full_q_indices):
        torch._dynamo.mark_static(metadata)
    return mask


def build_object_reference_mask(
    sequence_length: int,
    text_spans: Sequence[tuple[int, int]],
    coverage_segments: Sequence[CoverageSegment],
    image_segments: Sequence[ImageReferenceSegment] = (),
    *,
    semantic_segments: Sequence[SemanticReferenceSegment] = (),
    device: torch.device | str = "cpu",
    block_size: int = DEFAULT_BLOCK_SIZE,
):
    """Convenience wrapper returning the BlockMask consumed by H3 forward()."""
    return build_block_mask(prepare_routing(sequence_length, text_spans,
        coverage_segments, image_segments, semantic_segments=semantic_segments,
        device=device, block_size=block_size))


__all__ = ["CoverageSegment", "ImageReferenceSegment", "SemanticReferenceSegment", "RoutingTables",
           "coverage_bits", "prepare_routing", "build_block_mask",
           "build_object_reference_mask"]
