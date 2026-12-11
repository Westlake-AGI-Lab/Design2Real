# Design2Real

<div align="center">

[![arXiv](https://img.shields.io/badge/arXiv-Paper-b31b1b)](https://chenxi-song.github.io/design2real/)&nbsp;
[![Project Page](https://img.shields.io/badge/Project%20Page-Design2Real-145bd2)](https://chenxi-song.github.io/design2real/)&nbsp;
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-d2r__ckpt-ffcc4d)](https://huggingface.co/Chenxis27/Design2Real)

</div>

## Introduction

**Design2Real** turns floor plans, 3D object bounding boxes, and an opening view into continuous photorealistic `1024×768` (`24 fps`) walkthrough videos with controllable camera trajectories, persistent spatial memory on room revisits, and reference-guided object appearance.

<div align="center">
<a href="https://chenxi-song.github.io/design2real/"><img src="assets/teaser.webp" alt="Design2Real 2x2 split-wipe walkthrough teaser" width="94%"></a>
</div>

This release provides the **inference pipeline**, the **CPU floor-plan / 3D proxy raycaster**, four bundled showcase examples, and the pretrained **`d2r_ckpt`** weights. `d2r_ckpt` is designed to pair directly with the **Larry 8-step acceleration LoRA** ([`larryvrh/MiniMax-H3-Turbo-Lora`](https://huggingface.co/larryvrh/MiniMax-H3-Turbo-Lora)), which we recommend for fast 8-step window generation.

## Roadmap / TODO

- [x] Inference pipeline, CPU 3D proxy raycaster & floor-plan builder
- [x] Pretrained `d2r_ckpt` weights (paired with Larry 8-step acceleration LoRA)
- [x] Bundled showcase examples (indoor, outdoor, spatial memory, object reference control)
- [ ] Training & data preparation code

## Installation

Tested on Linux (80 GB+ A100 / H200 GPU), CUDA 12.4, Python 3.10, and a C++17 compiler (`g++` / `c++`, used to compile the lightweight CPU 3D raycaster on first run) plus `ffmpeg`.

```bash
git clone https://github.com/Westlake-AGI-Lab/Design2Real.git && cd Design2Real
conda create -n d2r python=3.10 -y && conda activate d2r

# 1. PyTorch 2.6 (CUDA 12.4)
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124

# 2. Runtime dependencies
pip install -r requirements.txt

# 3. Prebuilt FlashAttention wheel for Python 3.10 + PyTorch 2.6 + CUDA 12
pip install https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.4.post1/flash_attn-2.7.4.post1+cu12torch2.6cxx11abiFALSE-cp310-cp310-linux_x86_64.whl

# 4. Register the local d2r package
pip install --no-deps -e .
```

### Model Weights

Inference uses three weight components placed under `./weights/` by default (resumable via `huggingface_hub`):

1. **`d2r_ckpt`** — Pretrained Design2Real unified adapter (`d2r_ckpt.safetensors` + `config.json`, `alpha = 128`).
2. **Larry 8-step acceleration LoRA** — [`larryvrh/MiniMax-H3-Turbo-Lora`](https://huggingface.co/larryvrh/MiniMax-H3-Turbo-Lora) (`minimax_h3_turbo_v4_step600_ema.safetensors`, recommended pairing for 8-step sampling).
3. **MiniMax-H3 (`Ref2VA` branch)** — [`MiniMaxAI/MiniMax-H3`](https://huggingface.co/MiniMaxAI/MiniMax-H3) (`transformer_ref`, `vae`, `text_encoder`, `tokenizer`, `processor`, `scheduler`). `download_weights.py` downloads only the required `Ref2VA` subset and links it into `weights/H3-Ref2VA`.

```bash
python tools/download_weights.py
```

If you already store weights elsewhere, point to them via CLI flags (`--base`, `--ckpt`, `--larry`) or environment variables (`D2R_BASE_MODEL`, `D2R_CKPT`, `D2R_LARRY_LORA`).

## Run the Bundled Examples

Four showcase scenes are included under `examples/`, each illustrating a distinct capability. On the first run, the CPU raycaster automatically renders the `DUVF` geometry proxy in ~2 seconds before launching 8-step GPU generation (`--preset larry8` by default).

```bash
# 1. Indoor multi-room floor plan -> walkthrough (294 frames / 12.25 s, seed 41827)
CUDA_VISIBLE_DEVICES=0 python tools/run_inference.py \
  --case examples/modern_family_home \
  --out outputs/modern_family_home

# 2. Outdoor scene — Roof garden walkthrough (158 frames / 6.58 s, seed 37103)
CUDA_VISIBLE_DEVICES=0 python tools/run_inference.py \
  --case examples/roof_garden \
  --out outputs/roof_garden

# 3. Historical revisit & spatial memory — Glass studio detour and return (294 frames / 12.25 s, seed 49501)
CUDA_VISIBLE_DEVICES=0 python tools/run_inference.py \
  --case examples/glass_studio \
  --memory auto \
  --out outputs/glass_studio

# 4. Specify object appearance via reference image — Matte graphite vs. Retro mint washer (158 frames / 6.58 s, seed 56409)
CUDA_VISIBLE_DEVICES=0 python tools/run_inference.py \
  --case examples/specify_object_appearance \
  --variant both \
  --out outputs/specify_object_appearance
```

Generated `1024×768` (`24 fps`) videos are saved to `outputs/<case>/video.mp4` (and `outputs/specify_object_appearance/{graphite,mint}/video.mp4` for Case 4), accompanied by a keyframe summary strip (`video.storyboard.jpg`) and `result.json`. For Case 4, you can also run a single reference variant with `--variant graphite` or `--variant mint`.

## Custom Scenes

<details>
<summary><b>Run on your own scene (input directory structure &amp; guide)</b></summary>

A custom scene folder follows a simple layout (see [`examples/custom_room_template/floorplan.json`](examples/custom_room_template/floorplan.json) for a minimal editable template):

```text
workspace/my_scene/
├── floorplan.json          # Option A: 2D walls/openings + 3D object boxes + camera keyframes
├── photo.png               # Opening 1024x768 view matching frame 0
├── config.json             # Global shell prompt, frame count, seed (auto-created by build_scene.py)
├── refs.json               # (Optional) Extra object reference bindings [{"label": 12, "image": ...}]
├── materials/              # (Optional) Reference object images & masks
│   ├── armchair.png
│   └── armchair_mask.png
├── design/                 # Auto-generated by build_scene.py (meta.json, floorplan.png, label-registry.json)
└── scene/                  # Auto-generated 3D proxy (meta.json, proxy-geometry.npz, duvf/0000.png...)
```

### 1. Build a 3D Proxy from Your Floor Plan / Layout

Edit `floorplan.json` (in metres, Z-up) defining:
- `rooms` & `walls`: wall segments with `window` and `doorway` openings (`start`, `end`, `sill`, `top`).
- `objects`: 3D oriented bounding boxes (`id`, `category`, `xy`, `size: [w, d, h]`, `yaw_deg`, `base_z`, `caption`).
- `camera`: `frames` (`56` for a single short clip, or `90 + 68*k` such as `90`, `158`, `226`, `294`, `362`, `430`, `498` for multi-window rollouts at `24 fps`), `hfov_deg`, and `keyframes` (`position: [x, y, z]`, `yaw_deg`, `pitch_deg`).

Compile the floor plan into 3D camera matrices, `384×288` object-ID/depth maps (`proxy-geometry.npz`), and `1024×768` `DUVF` proxy frames (`scene/duvf/*.png`) on CPU:

```bash
python tools/build_scene.py \
  --plan examples/custom_room_template/floorplan.json \
  --out workspace/my_scene
```

*(Option B: if you already export OpenCV `c2w` matrices, `1024×768` `K_target` intrinsics, and 3D `objects` from Blender/CAD into `meta.json`, run `python tools/build_scene.py --meta my_meta.json --out workspace/my_scene/scene` directly.)*

Place your `1024×768` opening frame (real photo or 2D render matching `camera.keyframes[0]`) at `workspace/my_scene/photo.png`.

### 2. Write Scene & Object Descriptions

Keep architectural shell descriptions and per-object descriptions separate:
- **Global architectural shell** (`global_prompt` in `config.json` or `workspace/my_scene/global.txt`): describe **only** the empty room shell, wall/floor/ceiling finishes, and lighting (do not list movable furniture here).
- **Per-object appearance** (`caption` on each box in `floorplan.json` / `meta.json`): format as `"<category>: <color, material, and geometric form>"` (check `workspace/my_scene/design/label-registry.json` to see each object's integer `label`). During inference, each object description is regionally routed to tokens where that 3D box projects (`>2%` cell occupancy).

### 3. Specify Extra Object Reference Photos (Optional)

To control specific 3D boxes with reference product/object photos, create `workspace/my_scene/refs.json`:

```json
[
  {
    "label": 12,
    "image": "materials/armchair.png",
    "mask": "materials/armchair_mask.png"
  }
]
```

- `label` is the target object's integer ID in `design/label-registry.json` / `meta.json`.
- `mask` (white foreground on black) is optional; transparent RGBA PNGs automatically use their alpha channel.
- Up to **7** reference images can be active in a single 90-frame window, and a reference is automatically activated in windows where its 3D box enters the camera frustum.

### 4. Spatial & Appearance Memory for Long / Revisit Trajectories

For multi-window trajectories (`90 + 68*k` frames, sliding by `68` frames with a locked `22`-frame / `7`-latent overlap):
- **`--memory auto` (default)**: After each 90-frame window finishes, `d2r` projects the 3D boxes onto the newly generated frames, extracts clean masked RGB crops of observed objects into `outputs/<case>/memory/`, and automatically re-supplies them as regional visual references when the camera turns back to revisit those object IDs later in the tour.
- **Pinning opening-view objects across detours**: For objects already visible in `photo.png` that leave the view during a multi-room detour and reappear on return (as in `examples/glass_studio`), you can also list their crops in `refs.json` and optionally pin per-window recall IDs via `explicit_reference_windows` in `config.json`.
- Pass `--memory off` to disable automatic cross-window object crop recall (e.g., for ablation studies).

```bash
CUDA_VISIBLE_DEVICES=0 python tools/run_inference.py \
  --case workspace/my_scene \
  --memory auto \
  --seed 42 \
  --out outputs/my_scene
```

</details>

## Acknowledgments

Built upon [`MiniMaxAI/MiniMax-H3`](https://huggingface.co/MiniMaxAI/MiniMax-H3) and [`larryvrh/MiniMax-H3-Turbo-Lora`](https://huggingface.co/larryvrh/MiniMax-H3-Turbo-Lora). Please also adhere to the upstream model licenses when using their weights.

## Citation

```bibtex
@article{song2026design2real,
  title   = {Design2Real},
  author  = {Song, Chenxi and Yan, Yujie and Zhang, Jiuyun and Li, Zirui and Hu, Minghui and Zhang, Chi},
  journal = {arXiv preprint arXiv:},
  year    = {2026}
}
```
