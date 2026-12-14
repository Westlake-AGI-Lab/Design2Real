#!/usr/bin/env python3
"""Run Design2Real walkthrough video inference on a bundled example or a custom 3D proxy scene."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from d2r.config import DEFAULT_BASE_MODEL, DEFAULT_D2R_CKPT, DEFAULT_LARRY_LORA
from d2r.rollout.runner import run_case


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, required=True, help="Path to scene/example folder (e.g. examples/modern_family_home)")
    parser.add_argument("--out", type=Path, default=None, help="Output directory (default: outputs/<case_name>)")
    parser.add_argument(
        "--variant",
        choices=["graphite", "mint", "both"],
        default=None,
        help="For examples/specify_object_appearance: select reference appearance variant (graphite, mint, or both)",
    )
    parser.add_argument("--config", default="config.json", help="Config filename inside --case (default: config.json)")
    parser.add_argument("--base", type=Path, default=DEFAULT_BASE_MODEL, help="Path to prepared MiniMax-H3 Ref2VA base directory")
    parser.add_argument("--ckpt", type=Path, default=DEFAULT_D2R_CKPT, help="Path to d2r_ckpt directory or d2r_ckpt.safetensors")
    parser.add_argument("--larry", type=Path, default=DEFAULT_LARRY_LORA, help="Path to Larry 8-step acceleration LoRA (.safetensors)")
    parser.add_argument("--preset", choices=["larry8", "native50"], default="larry8", help="Sampling preset (recommended: larry8)")
    parser.add_argument("--memory", choices=["auto", "off"], default="auto", help="Spatial & appearance memory mode across sliding windows")
    parser.add_argument("--seed", type=int, default=None, help="Optional random seed override")
    parser.add_argument("--workers", type=int, default=8, help="CPU workers if DUVF proxy needs to be rendered first")
    parser.add_argument("--device", default="cuda:0", help="CUDA device inside current visible devices (default: cuda:0)")
    args = parser.parse_args()

    case_dir = args.case.resolve()
    if not case_dir.is_dir():
        raise FileNotFoundError(f"Case directory not found: {case_dir}")

    if args.variant is not None:
        if args.config != "config.json" or not (case_dir / "config_mint.json").is_file():
            parser.error("--variant requires both appearance configs and cannot override --config")
        variants = ["graphite", "mint"] if args.variant == "both" else [args.variant]
        base_out = args.out.resolve() if args.out else (ROOT / "outputs" / case_dir.name)
        for v in variants:
            cfg_name = "config.json" if v == "graphite" else f"config_{v}.json"
            sub_out = base_out / v
            run_case(
                case_dir=case_dir,
                out_dir=sub_out,
                config_name=cfg_name,
                base_model=args.base,
                ckpt_path=args.ckpt,
                larry_path=args.larry,
                preset=args.preset,
                seed_override=args.seed,
                memory_mode=args.memory,
                cpu_workers=args.workers,
                device_str=args.device,
            )
        return

    out_dir = args.out.resolve() if args.out else (ROOT / "outputs" / case_dir.name)
    run_case(
        case_dir=case_dir,
        out_dir=out_dir,
        config_name=args.config,
        base_model=args.base,
        ckpt_path=args.ckpt,
        larry_path=args.larry,
        preset=args.preset,
        seed_override=args.seed,
        memory_mode=args.memory,
        cpu_workers=args.workers,
        device_str=args.device,
    )


if __name__ == "__main__":
    main()
