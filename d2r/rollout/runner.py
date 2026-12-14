"""End-to-end Design2Real inference runner: 3D proxy check/render -> sliding-window 8-step rollout -> MP4."""
from __future__ import annotations

import gc
import hashlib
import json
import re
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
import torch
from safetensors.torch import load_file
from diffusers import AutoencoderKLMiniMaxH3

from d2r.config import (
    D2R_CKPT_SHA256,
    DEFAULT_BASE_MODEL,
    DEFAULT_D2R_CKPT,
    DEFAULT_LARRY_LORA,
    LARRY_LORA_SHA256,
    SILENCE_ASSET,
)
from d2r.adapter.model import build_d2r_model, resolve_ckpt_files
from d2r.conditioning.conditioning import encode as encode_window_conditions
from d2r.conditioning.runtime import load_conditions, random_tensor
from d2r.h3_runtime.loaders import load_conditioners
from d2r.h3_runtime.video_writer import decode_write
from d2r.proxy.geometry import render as render_proxy_geometry
from .memory import AppearanceMemory, external_refs
from .plan import Plan
from .rgb import window_rgb
from .sampling import sample_window
from .still import encode_start

INSTRUCTIONS = (
    " The unmarked areas remain empty. Continue the material and light at each wall, floor, ceiling, "
    "opening and threshold; keep the route clear. Place each described object only in its indicated box. "
    "<Picture 1> supplies the appearance of the initial viewpoint. Continue from it and follow the camera in "
    "<Video 1>. In the proxy brightness encodes depth, its tints encode geometry and front faces. Preserve "
    "the extent and orientation of each marked volume. Static architecture throughout a single continuous "
    "photorealistic shot, without captions. Objects:\n"
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(2 << 20), b""):
            h.update(block)
    return h.hexdigest()


def tensor_digest(tensor: torch.Tensor) -> str:
    return hashlib.sha256(tensor.detach().contiguous().cpu().numpy().tobytes()).hexdigest()


def read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: Path, payload) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def ensure_scene_proxy(case_dir: Path, out_dir: Path, workers: int = 8) -> Path:
    source = next((p for p in (case_dir / "design/meta.json", case_dir / "meta.json") if p.is_file()), None)
    scene = case_dir / "scene"
    if scene.exists():
        if source:
            expected = read_json(source)
            expected["frames"] = len(expected["c2w"])
            if expected != read_json(scene / "meta.json"):
                raise ValueError("Proxy and design differ. Rebuild the scene into a new case.")
        return scene
    if source is None:
        raise FileNotFoundError("Provide design/meta.json or build a scene with tools/build_scene.py")
    target = out_dir / "scene_proxy"
    render_proxy_geometry(source, target, len(read_json(source)["c2w"]), workers)
    return target


def validate_inputs(scene_dir: Path, photo_path: Path, frames: int, window: int, refs_path: Path | None):
    meta = read_json(scene_dir / "meta.json")
    if not 56 <= frames <= len(meta["c2w"]) or len(meta["K_target"]) != len(meta["c2w"]):
        raise ValueError("Frame count must be >= 56 and match camera c2w / K_target length")
    if meta.get("target_wh", [1024, 768]) != [1024, 768] or meta.get("fps_source", 24) != 24:
        raise ValueError("Camera intrinsics must target 1024x768 at 24 fps")
    with Image.open(photo_path) as im:
        if im.size != (1024, 768):
            raise ValueError(f"Opening photo {photo_path} must be 1024x768, got {im.size}")
    with np.load(scene_dir / "proxy-geometry.npz", allow_pickle=False) as geo:
        owner = geo["label"][:frames]
    if owner.shape != (frames, 288, 384):
        raise ValueError(f"Expected (frames, 288, 384) proxy owner array, got {owner.shape}")
    objects = {int(obj["label"]): obj for obj in meta["objects"] if not obj.get("deleted")}
    if not set(np.unique(owner)).issubset({0, *objects}):
        raise ValueError("Proxy geometry contains an unregistered object label")
    rows = []
    if refs_path is not None:
        rows = read_json(refs_path)
        for row in rows:
            if "object_id" in row:
                name = row["object_id"]
                matches = [label for label, obj in objects.items() if obj["object_id"] == name]
                if len(matches) != 1:
                    raise ValueError(f"Unknown or ambiguous reference object_id: {name}")
                if row.setdefault("label", matches[0]) != matches[0]:
                    raise ValueError(f"Reference label does not match object_id: {name}")
            if type(row.get("label")) is not int or not row.get("image"):
                raise ValueError("Each reference needs an object_id or integer label and an image")
        labels = [r["label"] for r in rows]
        if len(labels) != len(set(labels)) or not set(labels).issubset(objects):
            raise ValueError("Reference labels in refs.json must exist in meta.json and be unique")
        for row in rows:
            for k in ("image", "mask"):
                if row.get(k):
                    p = (refs_path.parent / row[k]).resolve()
                    with Image.open(p) as im:
                        im.verify()
    return meta, owner, Plan(frames, window), rows


def select_default_refs(bank: AppearanceMemory, external: dict, plan: Plan, win_idx: int) -> list[dict]:
    """Select external references + spatial memory crops visible in the current window (up to 7 total)."""
    start = plan.start(win_idx)
    left, end = plan.fresh(win_idx)
    views = bank.owner[left:end]
    memory = bank.select(start, start + plan.real)
    remembered = {r["label"] for r in memory}
    priority = []
    for r in memory:
        label = int(r["label"])
        areas = (views == label).sum((1, 2))
        if not len(areas) or areas.max() == 0:
            continue
        observed = (bank.owner[max(0, left - 90) : left] == label).any((1, 2))
        gap = max((len(m.group()) for m in re.finditer("0+", "".join("1" if x else "0" for x in observed))), default=0)
        priority.append((float(areas.max()) * (1.6 if gap >= 17 else 1.0), label, r))
    selected = [
        r for label, r in external.items()
        if label not in remembered and (views == label).any() and (win_idx > 0 or not (bank.owner[0] == label).any())
    ]
    if len(selected) > 7:
        raise ValueError("At most 7 active object reference images are supported per window")
    selected += [r for _, _, r in sorted(priority, key=lambda row: (-row[0], row[1]))[: 7 - len(selected)]]
    return sorted(selected, key=lambda r: r["label"])


def resolve_case_path(case_dir: Path, rel_or_abs: str) -> Path:
    p = Path(rel_or_abs)
    return p if p.is_absolute() else (case_dir / p).resolve()


def run_case(
    *,
    case_dir: Path,
    out_dir: Path,
    config_name: str = "config.json",
    base_model: Path = DEFAULT_BASE_MODEL,
    ckpt_path: Path = DEFAULT_D2R_CKPT,
    larry_path: Path | None = DEFAULT_LARRY_LORA,
    preset: str = "larry8",
    seed_override: int | None = None,
    memory_mode: str = "auto",
    cpu_workers: int = 8,
    device_str: str = "cuda:0",
) -> Path:
    case_dir = Path(case_dir).resolve()
    out_dir = Path(out_dir).resolve()
    # A run owns its output directory. Never mix windows from two runs.
    try:
        out_dir.mkdir(parents=True, exist_ok=False)
    except FileExistsError as exc:
        raise FileExistsError(f"Choose a new --out directory. Already exists: {out_dir}") from exc

    cfg_file = case_dir / config_name
    if config_name != "config.json" and not cfg_file.is_file():
        raise FileNotFoundError(cfg_file)
    cfg = read_json(cfg_file) if cfg_file.is_file() else {}

    if cfg.get("fps", 24) != 24 or cfg.get("overlap", 22) != 22:
        raise ValueError("Only 24 fps and 22-frame overlap are supported")
    if cfg.get("anchor_mode", "single-photo") not in {"single-photo", "static"}:
        raise ValueError("Use anchor_mode single-photo or static")
    scene_dir = ensure_scene_proxy(case_dir, out_dir, workers=cpu_workers)
    meta_raw = read_json(scene_dir / "meta.json")
    frames = int(cfg.get("frames", len(meta_raw["c2w"])))
    window = int(cfg.get("window", 90 if frames >= 90 else 56))
    if window not in (56, 90):
        raise ValueError("Choose a 56- or 90-frame window")
    if window == 90 and (frames < 90 or (frames - 90) % 68 != 0):
        raise ValueError(f"90-frame sliding-window trajectories require 90 + 68*k frames (e.g. 90, 158, 226, 294); got {frames}")
    if window == 56 and frames != 56:
        raise ValueError("56-frame single-window mode requires frames == 56")

    photo_path = resolve_case_path(case_dir, cfg.get("photo", "photo.png"))
    refs_rel = cfg.get("refs_file", "refs.json")
    refs_path = resolve_case_path(case_dir, refs_rel) if refs_rel and (case_dir / refs_rel).is_file() else None
    if cfg.get("refs_file") and not refs_path:
        raise FileNotFoundError(case_dir / refs_rel)
    no_external = memory_mode == "off" and not cfg.get("keep_external_refs_when_memory_off", True)
    if no_external:
        refs_path = None

    meta, owner, plan, ref_rows = validate_inputs(scene_dir, photo_path, frames, window, refs_path)
    if not no_external:
        available = {r["label"] for r in ref_rows}
        for key in ("reference_allowlist", "explicit_reference_windows"):
            for index, row in cfg.get(key, {}).items():
                labels = [int(label) for label in row]
                if str(index) not in {str(i) for i in range(plan.count)}:
                    raise ValueError(f"Unknown window {index} in {key}")
                if set(labels) - available or len(labels) != len(set(labels)):
                    raise ValueError(f"Unknown or repeated reference IDs in {key} window {index}")
                for label in labels:
                    if int(index) < int(cfg.get("external_reference_start_windows", {}).get(str(label), 0)):
                        raise ValueError(f"Reference {label} is scheduled too early")

    global_text = cfg.get("global_prompt", "").strip()
    if not global_text and (case_dir / "global.txt").is_file():
        global_text = (case_dir / "global.txt").read_text(encoding="utf-8").strip()
    if not global_text:
        raise ValueError(f"Provide `global_prompt` in {cfg_file} or `global.txt` in {case_dir}")

    directions = INSTRUCTIONS
    if cfg.get("style"):
        directions = directions.replace("photorealistic shot", "shot in the medium of <Picture 1>")

    seed = int(seed_override if seed_override is not None else cfg.get("seed", 42))
    nfe = 8 if preset == "larry8" else 50
    alpha = 128.0 if preset == "larry8" else float(cfg.get("alpha", 96.0))
    use_larry = Path(larry_path) if preset == "larry8" else None

    weight_file, _ = resolve_ckpt_files(Path(ckpt_path))
    if sha256_file(weight_file) != D2R_CKPT_SHA256:
        raise ValueError(f"d2r_ckpt SHA-256 mismatch: {weight_file}")
    if use_larry is not None and sha256_file(use_larry) != LARRY_LORA_SHA256:
        raise ValueError(f"Larry 8-step LoRA SHA-256 mismatch: {use_larry}")

    dev = torch.device(device_str)
    torch.set_num_threads(4)
    torch.cuda.set_device(dev)

    print(f"[Model] Loading MiniMax-H3 Ref2VA + d2r_ckpt (preset={preset}, steps={nfe}, alpha={alpha})...", flush=True)
    rt = build_d2r_model(
        base_path=Path(base_model),
        ckpt_path=Path(ckpt_path),
        larry_path=use_larry,
        rank=128,
        alpha=128.0,
        larry_strength=1.0,
        device=dev,
    )
    rt.set_scales(unified_alpha=alpha)

    comp = load_conditioners(
        {"checkpoint_path": str(base_model), "torch_dtype": "bfloat16"},
        device=torch.device("cpu"),
        video_vae=True,
        audio_vae=False,
        schedulers=False,
    )
    comp.video_vae.set_attention_backend("native")

    bank = AppearanceMemory(scene_dir, out_dir, plan, meta, owner)
    external = external_refs(refs_path, bank.objects, out_dir, ref_rows)
    silence = load_file(str(SILENCE_ASSET))["silence"]

    history_latents = [1 if cfg.get("anchor_mode", "single-photo") == "single-photo" else 7] + [7] * (plan.count - 1)
    new_noise = {int(k): int(v) for k, v in cfg.get("fresh_noise", {}).items()}
    chunks = [random_tensor((1, 24, 17, 48, 64), seed + 1009 * j, 1) for j in range(1 + (max(0, plan.total - 17) + 9) // 10)]
    total_noise = torch.cat([v[:, :, 7:] if j else v for j, v in enumerate(chunks)], dim=2)[:, :, : plan.total]

    allow = cfg.get("reference_allowlist")

    def choose_refs_for_window(win_i: int) -> list[dict]:
        if no_external:
            return []
        start_windows = cfg.get("external_reference_start_windows", {})
        permitted_ext = {lab: r for lab, r in external.items() if win_i >= int(start_windows.get(str(lab), 0))}
        if allow is not None:
            chosen = [int(x) for x in allow.get(str(win_i), [])]
            arch = cfg.get("architectural_reads", {}).get(str(win_i), cfg.get("registered_architecture", {}))
            use_arch = win_i in arch.get("windows", [])
            budget = 6 if use_arch else 7
            saved = [] if memory_mode == "off" else [r for r in select_default_refs(bank, {}, plan, win_i) if int(r["label"]) not in chosen]
            explicit = [permitted_ext[l] for l in chosen]
            records = sorted(explicit + saved[: max(0, budget - len(explicit))], key=lambda r: r["label"])
        else:
            records = select_default_refs(bank, permitted_ext, plan, win_i) if memory_mode != "off" else [
                r for lab, r in sorted(permitted_ext.items())
                if (owner[plan.fresh(win_i)[0] : plan.fresh(win_i)[1]] == lab).any() and (win_i > 0 or not (owner[0] == lab).any())
            ]

        recall_windows = cfg.get("generated_recall_labels", {})
        if str(win_i) in recall_windows:
            allowed_recall = {int(x) for x in recall_windows[str(win_i)]}
            records = [r for r in records if r.get("source_frame") is None or int(r["label"]) in allowed_recall]

        pinned = cfg.get("explicit_reference_windows", {}).get(str(win_i), [])
        if pinned:
            pinned_set = {int(x) for x in pinned}
            records = [r for r in records if int(r["label"]) not in pinned_set] + [permitted_ext[l] for l in sorted(pinned_set)]
            records = sorted(records, key=lambda r: r["label"])
            if len(records) > 7:
                raise ValueError("Exceeded maximum of 7 regional reference images in one window")
        return records

    stitched = None
    t_total = time.monotonic()

    for i, start in enumerate(plan.starts):
        t0 = time.monotonic()
        seg = out_dir / "segments" / f"{i:03d}"
        seg.mkdir(parents=True, exist_ok=True)
        prev = seg.parent / f"{i - 1:03d}"
        bp = seg / "bindings.json"
        wp = seg / "window.json"
        anchor = seg / "next-photo.png"
        first_img = (prev / "next-photo.png") if i > 0 else photo_path

        locked = history_latents[i]
        prefix = stitched[:, :, plan.zstart(i) :].contiguous() if i > 0 else None
        if i == 0 and locked == 7:
            rt.model.to("cpu")
            comp.video_vae.to(dev)
            prefix = encode_start(comp.video_vae, photo_path, owner, meta, dev)
            comp.video_vae.to("cpu")
            gc.collect()
            torch.cuda.empty_cache()

        win_seed = new_noise.get(i, seed + 1009 * i)
        stream = total_noise[:, :, plan.zstart(i) : plan.zstart(i) + plan.z].contiguous()
        if i in new_noise:
            stream = stream.clone()
            draw = random_tensor((1, 24, plan.z, 48, 64), win_seed, 1)
            stream[:, :, locked:] = draw[:, :, locked:]

        records = choose_refs_for_window(i)

        arch = cfg.get("architectural_reads", {}).get(str(i), cfg.get("registered_architecture", {}))
        use_arch = i in arch.get("windows", [])
        wall_ref = None
        if use_arch:
            wall_ref = dict(arch["reference"])
            wall_ref["prepared_image"] = str(resolve_case_path(case_dir, wall_ref["prepared_image"]))
            wall_ref["prepared_mask"] = str(resolve_case_path(case_dir, wall_ref["prepared_mask"]))
            if "rgb_sha256" in arch and sha256_file(Path(wall_ref["prepared_image"])) != arch["rgb_sha256"]:
                raise ValueError("Architectural reference image checksum mismatch")
            if "mask_sha256" in arch and sha256_file(Path(wall_ref["prepared_mask"])) != arch["mask_sha256"]:
                raise ValueError("Architectural mask checksum mismatch")
            records = sorted([*records, wall_ref], key=lambda r: r["label"])

        ids = [int(r["label"]) for r in records]

        if len(ids) > 7 or len(set(ids)) != len(ids):
            raise ValueError(f"Window {i} needs at most seven distinct references including architecture")
        print(f"[Window {i + 1}/{plan.count}] Encoding conditions (frames {start}..{start + plan.real - 1}, refs={ids})...", flush=True)
        rt.model.to("cpu")
        gc.collect()
        torch.cuda.empty_cache()
        comp.video_vae.to(dev)
        comp.text_encoder.to(dev)

        inds = plan.frame_indices(i)
        maps = owner[inds]
        segment_meta = dict(meta, c2w=[meta["c2w"][f] for f in inds], K_target=[meta["K_target"][f] for f in inds])

        shell_text = cfg.get("shell_prompt_windows", {}).get(str(i), global_text)
        if use_arch:
            arch_tmpl = cfg.get("architecture_prompts", {}).get(
                str(i),
                cfg.get("architecture_prompt", "<Picture {}> anchors the measured wall surfaces."),
            )
            shell_text += " " + arch_tmpl.format(ids.index(int(wall_ref["label"])) + 2)

        local_overrides = cfg.get("local_prompt_windows", {}).get(str(i), {})
        if local_overrides:
            segment_meta["objects"] = [
                dict(obj, caption=local_overrides.get(str(obj["label"]), obj["caption"]))
                for obj in meta["objects"]
            ]

        proxy = np.stack([np.asarray(Image.open(scene_dir / "duvf" / f"{f:04d}.png").convert("RGB")) for f in inds])
        extra_masks = {}
        if use_arch and wall_ref is not None:
            extra_masks[int(wall_ref["label"])] = np.isin(maps, arch["owner_labels"])
            if "first_readable_target_frame" in arch:
                eligible = np.asarray(inds) >= int(arch["first_readable_target_frame"])
                extra_masks[int(wall_ref["label"])] &= eligible[:, None, None]

        val, info = encode_window_conditions(
            comp, segment_meta, maps, proxy, first_img, records, history=locked, extra_masks=extra_masks,
            prompt=shell_text + directions,
        )
        write_json(bp, info)
        del proxy, maps

        comp.text_encoder.to("cpu")
        comp.video_vae.to("cpu")
        comp.text_encoder.model.rope_deltas = None
        gc.collect()
        torch.cuda.empty_cache()

        rt.model.to(dev)
        cond = load_conditions(val, device=dev, rollout_history=locked)
        del val
        noise = random_tensor(cond.shape, win_seed, 1)
        count = min(plan.z, plan.total - plan.zstart(i))
        noise[:, :, :count] = stream[:, :, :count]

        z = sample_window(
            rt.model,
            cond,
            silence,
            seed=win_seed,
            history=prefix,
            nfe=nfe,
            device=dev,
            target_noise=noise,
            opening=(i == 0),
            callback=lambda step: print(f"  [Window {i + 1}/{plan.count}] step {step}/{nfe}", flush=True),
        )
        del cond
        gc.collect()
        torch.cuda.empty_cache()

        if prefix is not None and not torch.equal(z[:, :, :locked], prefix):
            raise RuntimeError("A locked history latent was modified during sampling")
        if i + 1 < plan.count:
            comp.video_vae.to(dev)
            bank.observe_window(i, window_rgb(comp.video_vae, z), anchor, remember=memory_mode == "auto")
            comp.video_vae.to("cpu")

        write_json(
            wp,
            {
                "index": i,
                "generated_references": {str(r["label"]): r["source_frame"] for r in records
                                         if r.get("source_frame") is not None},
                "start": start,
                "fresh": list(plan.fresh(i)),
                "locked": locked,
                "seed": win_seed,
                "reference_labels": ids,
                "latent_tensor_sha256": tensor_digest(z),
                "seconds": round(time.monotonic() - t0, 2),
            },
        )

        kept = z[:, :, : plan.retained(i)]
        stitched = kept.contiguous() if i == 0 else torch.cat((stitched, kept[:, :, locked:]), dim=2)
        print(f"[Window {i + 1}/{plan.count}] Finished in {time.monotonic() - t0:.1f}s", flush=True)

    # Final continuous temporal VAE decode across the stitched trajectory
    rt.model.to("cpu")
    del rt, comp
    gc.collect()
    torch.cuda.empty_cache()

    print(f"[Decode] Decoding full {frames}-frame continuous walkthrough at 1024x768 (24 fps)...", flush=True)
    vae = (
        AutoencoderKLMiniMaxH3.from_pretrained(str(base_model), subfolder="vae", torch_dtype=torch.bfloat16, local_files_only=True)
        .eval()
        .requires_grad_(False)
        .to(dev)
    )
    vae.set_attention_backend("native")
    geom = SimpleNamespace(source_frames=frames, decode_latents=plan.total, decoded_frames=plan.starts[-1] + plan.real)
    video_path = out_dir / "video.mp4"
    decode_write(vae, stitched, geom, video_path, 24.0, dev, streaming=True)
    del vae
    gc.collect()
    torch.cuda.empty_cache()

    write_json(
        out_dir / "result.json",
        {
            "case": case_dir.name,
            "storyboard_sha256": sha256_file(out_dir / "video.storyboard.jpg"),
            "config": config_name,
            "frames": frames,
            "fps": 24,
            "resolution": [1024, 768],
            "preset": preset,
            "steps": nfe,
            "alpha": alpha,
            "seed": seed,
            "memory_mode": memory_mode,
            "segments": plan.count,
            "video_sha256": sha256_file(video_path),
            "continuous_latent_sha256": tensor_digest(stitched),
            "elapsed_seconds": round(time.monotonic() - t_total, 2),
        },
    )
    print(f"[Done] Saved walkthrough video to {video_path} ({time.monotonic() - t_total:.1f}s total)", flush=True)
    return video_path
