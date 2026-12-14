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
        raise ValueError("Inference requires joint stride-6 condition tensors")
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
