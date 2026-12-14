<h1 align="center"><img src="assets/mark.svg" width="40" align="absmiddle" alt=""> Design2Real</h1>

<p align="center">
  <strong>Programmable Indoor Walkthrough Video Generation from Floor Plans</strong>
</p>

<p align="center">
  Chenxi&nbsp;Song<sup>1</sup> &ensp; Yujie&nbsp;Yan<sup>2</sup> &ensp; Jiuyun&nbsp;Zhang<sup>2</sup> &ensp;
  Zirui&nbsp;Li<sup>2</sup> &ensp; Minghui&nbsp;Hu<sup>3</sup> &ensp; Chi&nbsp;Zhang<sup>1</sup><br>
  <sub><sup>1</sup>&nbsp;AGI&nbsp;Lab,&nbsp;Westlake&nbsp;University &ensp; <sup>2</sup>&nbsp;Nanyang&nbsp;Technological&nbsp;University &ensp; <sup>3</sup>&nbsp;Spellbrush</sub>
</p>

<p align="center">
  <a href="https://chenxi-song.github.io/design2real/"><img src="assets/project-page.svg" alt="Project Page" height="34"></a>
  <a href="https://huggingface.co/Chenxis27/Design2Real"><img src="assets/model-weights.svg" alt="Model Weights on Hugging Face" height="34"></a>
</p>

<p align="center">
  <a href="https://chenxi-song.github.io/design2real/"><img src="assets/teaser.webp" width="96%" alt="AI-generated walkthroughs with matching 3D object box overlays"></a>
</p>

**Design2Real** turns a [structured floor plan](examples/custom_room_template/floorplan.json) and a matching opening image into a video along your camera path. You control the position, size and orientation of each piece of furniture. Reference images guide its appearance, and object memory helps preserve it when the camera returns.

## Quick start

### Installation

Use Bash on Linux x86-64 with Python 3.10, a CUDA 12.4-compatible NVIDIA driver and a C++17 compiler available as `c++`.

We tested the examples on a single H200. The pipeline automatically moves inactive components to CPU memory to reduce GPU memory use. Peak usage varies with the window length and number of reference images. Allow about 146 GB of disk space for model weights, plus space for the environment and outputs.

```bash
git clone https://github.com/Westlake-AGI-Lab/Design2Real.git
cd Design2Real

python3.10 -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
python -m pip install https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.4.post1/flash_attn-2.7.4.post1+cu12torch2.6cxx11abiFALSE-cp310-cp310-linux_x86_64.whl
python -m pip install --no-deps -e .
python -m pip check
```

### Model weights

The examples pair the [Design2Real adapter](https://huggingface.co/Chenxis27/Design2Real) with the Larry H3 Turbo LoRA for faster inference.

```bash
python tools/download_weights.py
```

To store the weights elsewhere, export `D2R_WEIGHTS_DIR` before downloading and keep it set for inference.

<details>
<summary>Model files and local paths</summary>

The downloader checks the model files against pinned SHA-256 digests.

| Component | Path under `weights/` |
| --- | --- |
| [MiniMax H3 Ref2VA](https://huggingface.co/MiniMaxAI/MiniMax-H3) | `H3-official/`, linked into `H3-Ref2VA/` |
| [Design2Real adapter](https://huggingface.co/Chenxis27/Design2Real) | `d2r_ckpt/` |
| [Larry H3 Turbo](https://huggingface.co/larryvrh/MiniMax-H3-Turbo-Lora) | `larry/minimax_h3_turbo_v4_step600_ema.safetensors` |

Keep the linked base files in place. If you already have these components, use `--base`, `--ckpt` and `--larry` to point inference at the prepared Ref2VA directory, adapter directory and accelerator file.

See the [MiniMax H3 terms](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/42ed227ee7df40d41602854ae760620d6eb651fe/LICENSE) and [third-party notices](THIRD_PARTY.md) for usage and display restrictions.

</details>

## Walkthrough examples

<p align="center">
  <a href="examples/roof_garden"><img src="examples/roof_garden/photo.png" width="23%" alt="Roof Garden"></a>
  <a href="examples/modern_family_home"><img src="examples/modern_family_home/photo.png" width="23%" alt="Modern Family Home"></a>
  <a href="examples/glass_studio"><img src="examples/glass_studio/photo.png" width="23%" alt="Glass Studio"></a>
  <a href="examples/specify_object_appearance"><img src="examples/specify_object_appearance/photo.png" width="23%" alt="Appliance references"></a>
</p>

Each example includes the scene layout, camera path and opening image. Click an image to explore its files.

### Roof Garden

Run this two-window walkthrough from the repository root. Choose a new output directory for each run.

```bash
CUDA_VISIBLE_DEVICES=0 python tools/run_inference.py \
  --case examples/roof_garden --out outputs/roof_garden
```

Open `outputs/roof_garden/video.mp4` to see the 158-frame walkthrough. Each run also writes a storyboard, a `result.json` summary and per-window object bindings in `segments/`. Videos are silent, 1024 × 768 at 24 fps.

### Object memory

**Modern Family Home** automatically saves and reuses object crops from generated frames. **Glass Studio** uses supplied references from the opening view when the camera returns. Both walkthroughs run for 294 frames.

```bash
CUDA_VISIBLE_DEVICES=0 python tools/run_inference.py \
  --case examples/modern_family_home --out outputs/modern_family_home

CUDA_VISIBLE_DEVICES=0 python tools/run_inference.py \
  --case examples/glass_studio --out outputs/glass_studio
```

### Appearance by reference

Render the same 158-frame camera path with two washing machine designs. Each variant pairs a reference image with its description.

```bash
CUDA_VISIBLE_DEVICES=0 python tools/run_inference.py \
  --case examples/specify_object_appearance --variant both \
  --out outputs/specify_object_appearance
```

The command writes `graphite/video.mp4` and `mint/video.mp4` under the output directory. Choose `--variant graphite` or `--variant mint` to render one design.

## Scene and camera settings

<details>
<summary><strong>How the walkthrough continues</strong></summary>

Long trajectories use 90-frame windows spaced 68 frames apart. Each continuation keeps seven latent time steps covering the 22 shared frames. The decoded image at the start of the overlap anchors the next window. The model decodes the assembled latent sequence into one video.

With `--memory auto`, the pipeline stores rectangular crops from generated frames under `memory/`. It can reuse a crop when the same object is visible in a later window. Inspect `generated_references` in each `segments/*/window.json` to find the source frames. Glass Studio schedules supplied references explicitly and disables generated crop retrieval. The `--memory off` switch disables automatic retrieval and keeps supplied references by default.

</details>

<details>
<summary><strong>Build a custom scene</strong></summary>

1. Copy and edit the [study template](examples/custom_room_template/floorplan.json). Use metres, Z up and a union of rectangular floor regions. Specify wall openings, oriented furniture boxes and camera keyframes from `t=0` to `t=1`. The builder checks camera clearance, furniture footprints and box collisions. Review any warnings about furniture overlapping walls. Choose 56 frames for a short clip or `90 + 68*k` frames for a walkthrough, with integer `k ≥ 0`.
2. Build into a new directory. The command below uses the unmodified template.

```bash
python tools/build_scene.py --plan examples/custom_room_template/floorplan.json --out workspace/my_scene
```

The builder writes the plan preview and label registry to `design/`. In `scene/` it renders the 1024 × 768 DUVF geometry video and a separate 384 × 288 object-ID and depth pass. For edits, keep each object’s `id` and rebuild from the saved `design/floorplan.json` into a new directory. It carries the label registry, including retired labels. To edit a separate plan, pass `--registry workspace/my_scene/design/label-registry.json`.

3. Add a matching 1024 × 768 image at `workspace/my_scene/photo.png`. In `config.json`, use `global_prompt` for the empty room, finishes and lighting. Put furniture descriptions in each object's `caption` in the plan. For each object, the model routes direct attention to its description and optional image using the projected box coverage.
4. Optionally add `workspace/my_scene/refs.json`. Use the object’s `id` from the plan, or its numeric `label` from `design/label-registry.json`. Image paths are relative to the JSON file. A mask uses white for the object and black for the background. Omit the mask to use image alpha or the full photograph.

```json
[
  {"object_id": "desk_chair", "image": "materials/chair.png", "mask": "materials/chair_mask.png"}
]
```

Up to seven additional images can be active in a window, including supplied references and memory crops. By default, objects already visible in the opening image skip extra references in the first window. In the study template, label 14 is the desk chair. To bind its supplied image in the first window even if it is already visible, add `"explicit_reference_windows": {"0": [14]}` to `config.json`. See [Glass Studio](examples/glass_studio/config.json) for explicit per-window assignments.

```bash
CUDA_VISIBLE_DEVICES=0 python tools/run_inference.py --case workspace/my_scene --seed 42 --out outputs/my_scene
```

For a prepared 3D scene, follow the [example metadata](examples/roof_garden/design/meta.json) and use `python tools/build_scene.py --meta my_meta.json --out workspace/another_scene/scene`. Supply `photo.png` and a `global.txt` room description in `workspace/another_scene/`.

</details>

## Citation

```bibtex
@misc{song2026design2real,
  title  = {{Design2Real}: Programmable Indoor Walkthrough Video Generation from Floor Plans},
  author = {Song, Chenxi and Yan, Yujie and Zhang, Jiuyun and Li, Zirui and Hu, Minghui and Zhang, Chi},
  year   = {2026},
  url    = {https://chenxi-song.github.io/design2real/}
}
```
