"""The native 24 fps presentation used by regional-joint_qwen training and inference."""
import torch


STRIDE = 6
FPS = 24
SAMPLE_FPS = FPS // STRIDE
CANVAS = [1024, 768]
ROW_CAP = 16384
ROUTING_SCHEMA = "design2real.joint-regional.v1"


def sample_indices(frames):
    return list(range(0, frames, STRIDE))


def temporal_layout(frames):
    indices = sample_indices(frames)
    padded = indices + indices[-1:] * (len(indices) % 2)
    stamps = [(a + b) / (2 * FPS) for a, b in zip(padded[::2], padded[1::2])]
    return [[len(stamps), 48, 64]], [stamps]


def validate_sample_indices(values):
    marker = values.get("qwen_duvf_frame_stride")
    sampled = values.get("qwen_duvf_sample_indices")
    if (not isinstance(marker, torch.Tensor) or marker.dtype != torch.int64
            or marker.ndim != 0 or int(marker) != STRIDE):
        raise ValueError("A v9 forward requires joint stride-6 condition tensors")
    if (not isinstance(sampled, torch.Tensor) or sampled.dtype != torch.int64
            or sampled.tolist() != sample_indices(int(values["rgb_frames"]))):
        raise ValueError("The embedded DUVF sample indices differ from the stride-6 grid")


def validate_joint_presentation(values):
    validate_sample_indices(values)
    ids = values.get("native_input_ids")
    audited = values.get("spatial_reconstructed_input_ids")
    if (not isinstance(ids, torch.Tensor) or ids.dtype != torch.int64 or ids.ndim != 1
            or not isinstance(audited, torch.Tensor) or not torch.equal(ids, audited)):
        raise ValueError("The joint presentation must contain the audited native token IDs")
    # video_token_id from the pinned MiniMax-H3 Qwen tokenizer. Each original-
    # size temporal pair has 48*64/4 visual rows between its native delimiters.
    video = ids == 151656
    starts = torch.where(video & ~torch.nn.functional.pad(video[:-1], (1, 0)))[0]
    ends = torch.where(video & ~torch.nn.functional.pad(video[1:], (0, 1)))[0]
    expected = (len(sample_indices(int(values["rgb_frames"]))) + 1) // 2
    if (len(starts) != expected or len(ends) != expected
            or not torch.all(ends - starts + 1 == 48*64//4)):
        raise ValueError("Actual Qwen video token runs differ from the stride-6 temporal grid")


def verify_sampling_receipt(receipt):
    frames = receipt.get("frames")
    if frames not in (56, 90):
        raise ValueError("Unexpected frame count for the frozen v9 dataset")
    x = receipt.get("sampling_experiment", {})
    indices = sample_indices(frames)
    grids, stamps = temporal_layout(frames)
    if (x.get("qwen_frame_stride") != STRIDE or x.get("qwen_sample_fps") != SAMPLE_FPS
            or x.get("qwen_input_wh") != CANVAS or x.get("qwen_actual_wh") != CANVAS
            or x.get("sampled_RGB_indices") != indices or x.get("sampled_frame_count") != len(indices)
            or x.get("temporal_patch_size") != 2 or x.get("padded_frame_count") != 2 * grids[0][0]
            or receipt.get("qwen_video_grids") != grids or receipt.get("video_timestamps") != stamps
            or receipt.get("joint_qwen_row_cap") != ROW_CAP or not 0 < receipt.get("qwen_rows", 0) <= ROW_CAP
            or x.get("vae_full_frame_count") != frames or x.get("vae_proxy_wh") != CANVAS
            or x.get("rows_truncated") is not False or x.get("GT_future_frames_read") is not False
            or x.get("joint_encode_calls") != 1 or x.get("same_geometry_occupancy") is not True
            or x.get("all_caption_token_contents_unchanged") is not True
            or x.get("all_spans_recomputed_from_actual_new_input_ids") is not True
            or receipt.get("VAE_and_geometry_bitwise_unchanged") is not True
            or receipt.get("Qwen_joint_presentation_reencoded") is not True
            or receipt.get("Qwen_independently_reencoded") is not False
            or receipt.get("forward_routing_schema") != ROUTING_SCHEMA):
        raise ValueError("Invalid joint stride-6 presentation, alignment or routing provenance")
