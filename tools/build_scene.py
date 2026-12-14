#!/usr/bin/env python3
"""Build a 3D proxy (`meta.json`, `proxy-geometry.npz`, `duvf/*.png`, `floorplan.png`) from a floor-plan JSON
or an existing `meta.json` camera/box specification."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from d2r.floorplan.contract import validate
from d2r.floorplan.build_scenes import cameras, draw_plan, objects_from_plan
from d2r.floorplan.export_gltf import export as export_gltf
from d2r.proxy.geometry import render as render_proxy


def write_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def build_from_floorplan(plan_path: Path, out_case_dir: Path, workers: int = 8, registry: Path | None = None):
    out_case_dir.mkdir(exist_ok=True, parents=True)
    if any(out_case_dir.iterdir()):
        raise FileExistsError(f"Use a new or empty output directory: {out_case_dir}")
    raw_plan = json.loads(plan_path.read_text(encoding="utf-8"))
    raw_plan.setdefault("schema", "floorplan-preview.plan.v1")
    raw_plan.setdefault("case_id", out_case_dir.name)
    raw_plan.setdefault("title", out_case_dir.name)
    raw_plan.setdefault("source", "Custom floor plan")
    raw_plan.setdefault("units", "metres")
    if "floors" not in raw_plan and "rooms" in raw_plan:
        raw_plan["floors"] = [r[1] for r in raw_plan["rooms"]]
    n_frames = int(raw_plan["camera"]["frames"])
    if n_frames != 56 and (n_frames < 90 or (n_frames - 90) % 68):
        raise ValueError("Select 56 or 90 + 68*k frames for inference")
    reg_path = registry or plan_path.parent / "label-registry.json"
    reg = None
    if registry is not None or reg_path.is_file():
        reg = json.loads(reg_path.read_text(encoding="utf-8"))

    plan, reg = validate(raw_plan, reg, expected_frames=n_frames)
    objects = objects_from_plan(plan, reg)
    poses, ks = cameras(plan)

    materials = raw_plan.get("materials", {})
    for o in objects:
        cat = o["category"]
        if cat == "wall" and "wall" in materials:
            o["caption"] = f"wall: {materials['wall']}; continuous opaque solid wall closed to the ceiling except at measured openings"
        elif cat == "floor" and "floor" in materials:
            o["caption"] = f"floor: {materials['floor']}"
        elif cat == "window" and "window" in materials:
            o["caption"] = f"window: {materials['window']}"
        elif cat == "ceiling" and "ceiling" in materials:
            o["caption"] = f"ceiling: {materials['ceiling']}"

    for obj in objects:
        category = obj["category"]
        if obj["structural"] and category in raw_plan.get("surface_captions", {}):
            obj["caption"] = raw_plan["surface_captions"][category]
    if raw_plan.get("open_sky", False):
        objects = [obj for obj in objects if obj["category"] != "ceiling"]
    # Context beyond the walkable floor, e.g. the skyline of an open terrace.
    ids = {obj["object_id"] for obj in objects}
    for obj in raw_plan.get("background_boxes", []):
        ident, label = obj["object_id"], obj["label"]
        if ident in ids or reg.get(ident, label) != label or (ident not in reg and label in reg.values()):
            raise ValueError(f"Background box conflicts with the label registry: {ident}")
        ids.add(ident)
        reg[ident] = label
        objects.append(obj)

    meta = {
        "schema": "ca1m-clip.v1",
        "video_id": plan.get("case_id", out_case_dir.name),
        "split": "custom",
        "frames": n_frames,
        "target_wh": [1024, 768],
        "proxy_wh": [384, 288],
        "fps_source": 24,
        "timestamps_ns": [round(i * 1e9 / 24) for i in range(n_frames)],
        "c2w": np.asarray(poses).tolist(),
        "K_target": np.asarray(ks).tolist(),
        "objects": objects,
        "gt_available": False,
    }

    design_dir = out_case_dir / "design"
    design_dir.mkdir(parents=True, exist_ok=True)
    write_json(design_dir / "meta.json", meta)
    write_json(design_dir / "floorplan.json", dict(plan, label_registry=reg))
    write_json(design_dir / "label-registry.json", reg)
    write_json(design_dir / "scene.json", {"objects": objects, "c2w": meta["c2w"], "K_target": meta["K_target"]})
    draw_plan(plan, design_dir / "floorplan.png")
    export_gltf(design_dir / "scene.json")

    if not (out_case_dir / "global.txt").is_file() and plan.get("style"):
        (out_case_dir / "global.txt").write_text(plan["style"].strip() + "\n", encoding="utf-8")
    if not (out_case_dir / "config.json").is_file():
        write_json(
            out_case_dir / "config.json",
            {
                "frames": n_frames,
                "window": 90 if n_frames >= 90 else 56,
                "fps": 24,
                "seed": 42,
                "anchor_mode": "single-photo",
                "global_prompt": plan.get("style", "An empty architectural interior in natural daylight."),
            },
        )

    scene_dir = out_case_dir / "scene"
    render_proxy(design_dir / "meta.json", scene_dir, n_frames, workers)
    print(f"[Built Scene] {out_case_dir} ({n_frames} frames, {len(objects)} 3D boxes) -> {scene_dir}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--plan", type=Path, help="Path to a floorplan.json specification")
    group.add_argument("--meta", type=Path, help="Path to an existing meta.json with c2w, K_target, and 3D objects")
    parser.add_argument("--out", type=Path, required=True, help="Output case directory (when using --plan) or scene directory (when using --meta)")
    parser.add_argument("--registry", type=Path, help="Reuse a previous design/label-registry.json with --plan")
    parser.add_argument("--frames", type=int, default=None, help="Optional frame count override when rendering from --meta")
    parser.add_argument("--workers", type=int, default=8, help="Parallel CPU raycasting workers")
    args = parser.parse_args()

    if args.plan is not None:
        build_from_floorplan(args.plan.resolve(), args.out.resolve(), workers=args.workers, registry=args.registry)
    else:
        if args.registry is not None:
            parser.error("--registry requires --plan")
        meta = json.loads(args.meta.read_text(encoding="utf-8"))
        n_frames = args.frames if args.frames is not None else len(meta["c2w"])
        out_dir = args.out.absolute()
        render_proxy(args.meta.resolve(), out_dir, n_frames, args.workers)
        print(f"[Rendered Proxy] {out_dir} ({n_frames} frames)", flush=True)


if __name__ == "__main__":
    main()
