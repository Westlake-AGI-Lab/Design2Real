#!/usr/bin/env python3
"""Download Design2Real (`d2r_ckpt`), Larry 8-step acceleration LoRA, and MiniMax-H3 Ref2VA base weights."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from d2r.config import (
    D2R_HF_REPO,
    H3_BASE_REVISION,
    LARRY_LORA_REPO,
    LARRY_LORA_REVISION,
    WEIGHTS_ROOT,
)
from tools.prepare_base import prepare_base


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--only",
        default="d2r,larry,base",
        help="Comma-separated subset to download: d2r, larry, base (default: d2r,larry,base)",
    )
    parser.add_argument("--weights-dir", type=Path, default=WEIGHTS_ROOT, help="Target weights directory (default: ./weights)")
    parser.add_argument("--d2r-repo", default=D2R_HF_REPO, help="Hugging Face repo ID for d2r_ckpt")
    args = parser.parse_args()

    from huggingface_hub import hf_hub_download, snapshot_download

    wanted = {x.strip().lower() for x in args.only.split(",") if x.strip()}
    weights_dir = args.weights_dir.resolve()
    weights_dir.mkdir(parents=True, exist_ok=True)

    if "d2r" in wanted:
        d2r_dir = weights_dir / "d2r_ckpt"
        print(f"[1/3] Downloading d2r_ckpt from {args.d2r_repo} -> {d2r_dir}", flush=True)
        snapshot_download(
            repo_id=args.d2r_repo,
            local_dir=str(d2r_dir),
            allow_patterns=["d2r_ckpt.safetensors", "config.json", "SHA256SUMS", "README.md"],
        )

    if "larry" in wanted:
        larry_dir = weights_dir / "larry"
        print(f"[2/3] Downloading Larry 8-step LoRA from {LARRY_LORA_REPO} -> {larry_dir}", flush=True)
        hf_hub_download(
            repo_id=LARRY_LORA_REPO,
            filename="minimax_h3_turbo_v4_step600_ema.safetensors",
            revision=LARRY_LORA_REVISION,
            local_dir=str(larry_dir),
        )

    if "base" in wanted:
        raw_dir = weights_dir / "H3-official"
        ref2va_dir = weights_dir / "H3-Ref2VA"
        print(f"[3/3] Downloading MiniMaxAI/MiniMax-H3 Ref2VA components -> {raw_dir}", flush=True)
        snapshot_download(
            repo_id="MiniMaxAI/MiniMax-H3",
            revision=H3_BASE_REVISION,
            local_dir=str(raw_dir),
            allow_patterns=[
                "transformer_ref/*",
                "vae/*",
                "audio_vae/*",
                "text_encoder/*",
                "tokenizer/*",
                "processor/*",
                "scheduler/*",
                "audio_scheduler/*",
                "LICENSE",
            ],
        )
        if not ref2va_dir.exists():
            prepare_base(raw_dir, ref2va_dir, revision=H3_BASE_REVISION)
            print(f"[Base Ready] Linked Ref2VA directory at {ref2va_dir}", flush=True)

    print("All requested weights are ready.", flush=True)


if __name__ == "__main__":
    main()
