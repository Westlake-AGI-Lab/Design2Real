"""Default weight locations and environment variable overrides for Design2Real."""
from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
WEIGHTS_ROOT = Path(os.environ.get("D2R_WEIGHTS_DIR", str(REPO_ROOT / "weights")))

DEFAULT_BASE_MODEL = Path(os.environ.get("D2R_BASE_MODEL", str(WEIGHTS_ROOT / "H3-Ref2VA")))
DEFAULT_D2R_CKPT = Path(os.environ.get("D2R_CKPT", str(WEIGHTS_ROOT / "d2r_ckpt")))
DEFAULT_LARRY_LORA = Path(
    os.environ.get("D2R_LARRY_LORA", str(WEIGHTS_ROOT / "larry/minimax_h3_turbo_v4_step600_ema.safetensors"))
)
SILENCE_ASSET = Path(__file__).resolve().parent / "assets/h3_silence.safetensors"

D2R_CKPT_SHA256 = "e1269339366610bcdf2b7e54e17cae9310108519450767fe620b0eab3c6ed3a8"
LARRY_LORA_SHA256 = "5f3a626cd72c93a8b9318d6760c510bc5092d2ab13aaba1f932c5bab07a416d3"
H3_BASE_REVISION = "42ed227ee7df40d41602854ae760620d6eb651fe"
LARRY_LORA_REPO = "larryvrh/MiniMax-H3-Turbo-Lora"
LARRY_LORA_REVISION = "43a74557ac3f6539db8e0f2a959d03feb7a81480"
D2R_HF_REPO = os.environ.get("D2R_HF_REPO", "Chenxis27/Design2Real")
D2R_HF_REVISION = "fa225e0891704a97f8f4c6d8483f7d6771f39613"
D2R_CONFIG_SHA256 = "586b6312588d9027e54ad2cfc0608b974014ac6a380445afdeeecaa5004d1b16"
