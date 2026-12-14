# Modified by the Design2Real authors from SolarWM (minimax_h3/full_inference.py).
# Copyright 2026 SolarWM Contributors. Apache-2.0. See NOTICE.
"""Streaming temporal VAE decode and H.264 MP4 writer."""
from __future__ import annotations

from pathlib import Path
from PIL import Image, ImageDraw
import imageio.v2 as imageio
import torch

from .stream_decode import decoded_chunks


def decode_write(vae, generated, geometry, output: Path, fps: float, device, *, streaming: bool = True, progress=None):
    """Decode continuous latent sequence with temporal overlap blending and stream frames to MP4."""
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if streaming:
        chunks = decoded_chunks(vae, generated[:, :, : geometry.decode_latents], device=device)
    else:
        z = generated[:, :, : geometry.decode_latents].float()
        mean = torch.tensor(vae.config.latents_mean, device=device).view(1, -1, 1, 1, 1)
        std = torch.tensor(vae.config.latents_std, device=device).view(1, -1, 1, 1, 1)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            pixels = vae.decode(z * std + mean, return_dict=False)[0]
        if pixels.shape[2] != geometry.decoded_frames:
            raise ValueError("VAE output frame count differs")
        chunks = (pixels.cpu(),)

    def frames():
        count = 0
        for chunk in chunks:
            for frame in chunk[0].unbind(1):
                if count < geometry.source_frames:
                    yield count, frame
                count += 1
            if progress is not None:
                progress(count)
        if count != geometry.decoded_frames:
            raise ValueError(f"VAE returned {count} frames, expected {geometry.decoded_frames}")

    part = output.with_name("." + output.stem + ".tmp.mp4")
    pixel_mean = torch.tensor((0.485, 0.456, 0.406)).view(3, 1, 1)
    pixel_std = torch.tensor((0.229, 0.224, 0.225)).view(3, 1, 1)
    story_indices = sorted(
        set(round((geometry.source_frames - 1) * p) for p in (0.0, 0.15, 0.35, 0.55, 0.75, 1.0))
    )
    story = []
    with imageio.get_writer(
        str(part),
        fps=fps,
        codec="libx264",
        quality=8,
        macro_block_size=1,
        ffmpeg_params=["-threads", "4", "-pix_fmt", "yuv420p", "-movflags", "+faststart"],
    ) as writer:
        for i, decoded in frames():
            frame = (decoded.float() * pixel_std + pixel_mean).clamp(0, 1)
            if not bool(torch.isfinite(frame).all()):
                raise FloatingPointError("Non-finite decoded frame")
            array = frame.mul(255).round().byte().permute(1, 2, 0).numpy()
            writer.append_data(array)
            if i in story_indices:
                story.append((i, Image.fromarray(array).resize((384, 288))))
    part.replace(output)

    if story:
        sheet = Image.new("RGB", (384 * len(story), 312), "#141820")
        draw = ImageDraw.Draw(sheet)
        for j, (idx, im) in enumerate(story):
            sheet.paste(im, (384 * j, 24))
            draw.text((384 * j + 8, 5), f"{idx / fps:.2f}s (frame {idx})", fill="white")
        sheet.save(output.with_suffix(".storyboard.jpg"), quality=90)
    return {"frames": geometry.source_frames, "fps": fps}
