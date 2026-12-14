"""Inference model builder for Design2Real (`d2r_ckpt` + optional Larry 8-step acceleration LoRA)."""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace
import torch
import peft
from peft.tuners.tuners_utils import BaseTunerLayer
from safetensors.torch import load_file

from .binding_adapter import install_binding_adapter
from .compat import install_torch26_flex_backward_workaround
from .larry_adapter import LARRY_NAME, inject_larry
from .multi_adapter import _parameters_for, layout_targets
from d2r.h3_runtime import model as h3_backend
from d2r.h3_runtime.distributed import init_sequence_parallel
from d2r.h3_runtime.loaders import load_transformer

UNIFIED_NAME = "object_unified"


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_base_family(base_path: Path) -> dict:
    base_path = Path(base_path)
    if (base_path / "transformer_ref").exists():
        raise ValueError("Raw MiniMax-H3 folder. Select Ref2VA with tools/prepare_base.py first.")
    index = base_path / "transformer/diffusion_pytorch_model.safetensors.index.json"
    if _sha(index) != "ac30a3b58963f2e735d493475fbb81853a5735ec947619648b3e045acda6783e":
        raise ValueError("Expected the pinned Ref2VA transformer shard index")
    # FL2VA has the same index and config. Check actual weights for manual --base paths.
    shard = base_path / "transformer/diffusion_pytorch_model-00014-of-00014.safetensors"
    if _sha(shard) != "b340f44b5690cc745d48ae399381ec15b26a4fe25d483f677ccb4960dadb50d4":
        raise ValueError("Wrong MiniMax-H3 branch or damaged shard. Prepare the pinned Ref2VA base.")
    receipt = base_path / "local-conversion.json"
    if receipt.exists():
        variant = json.loads(receipt.read_text()).get("transformer_variant")
        if variant != "Ref2VA":
            raise ValueError("Design2Real requires the Ref2VA branch of MiniMax-H3, not FL2VA")
        return {"verified": True, "variant": variant}
    return {"verified": False, "variant": "Ref2VA"}


def resolve_ckpt_files(ckpt_path: Path) -> tuple[Path, dict | None]:
    p = Path(ckpt_path)
    if p.is_file():
        cfg_p = p.parent / "config.json"
        if not cfg_p.is_file():
            cfg_p = p.parent / "manifest.json"
        return p, (json.loads(cfg_p.read_text()) if cfg_p.is_file() else None)
    for w_name in ("d2r_ckpt.safetensors", "appearance.safetensors"):
        if (p / w_name).is_file():
            cfg_p = p / "config.json" if (p / "config.json").is_file() else (p / "manifest.json")
            return p / w_name, (json.loads(cfg_p.read_text()) if cfg_p.is_file() else None)
    raise FileNotFoundError(f"Could not find d2r_ckpt.safetensors in {p}")


@dataclass
class Design2RealRuntime:
    model: torch.nn.Module
    parameters: OrderedDict
    targets: tuple[str, ...]
    rank: int
    alpha: float
    adapter_name: str = UNIFIED_NAME
    larry_receipt: dict | None = None
    effective_scales: dict = field(default_factory=dict)

    def activate(self):
        names = [self.adapter_name]
        if self.larry_receipt is not None:
            names.append(LARRY_NAME)
        self.model.base_model.set_adapter(names)
        self.model.requires_grad_(False)
        binding = getattr(self.model.get_base_model(), "object_binding_adapter", None)
        if binding is not None:
            binding.runtime_enabled = False
        for mod in self.model.modules():
            if isinstance(mod, BaseTunerLayer) and mod.merged_adapters:
                raise RuntimeError("Merged adapters are disabled; keep runtime adapters unfused")

    def set_scales(self, *, unified_alpha: float = 128.0, larry_strength: float | None = None):
        settings = {self.adapter_name: float(unified_alpha)}
        if larry_strength is not None:
            if self.larry_receipt is None:
                raise ValueError("larry_strength supplied without a loaded Larry LoRA")
            settings[LARRY_NAME] = float(larry_strength)
        for name, val in settings.items():
            if not math.isfinite(val) or val < 0:
                raise ValueError(f"Invalid adapter scale for {name}: {val}")
            for mod in self.model.modules():
                ranks = getattr(mod, "r", {})
                if isinstance(ranks, dict) and name in ranks:
                    mod.scaling[name] = val if name == LARRY_NAME else val / ranks[name]
            self.effective_scales[name] = val
        binding = getattr(self.model.get_base_model(), "object_binding_adapter", None)
        if binding is not None:
            binding.runtime_strength = float(unified_alpha) / self.alpha
        self.activate()

    def load_checkpoint(self, ckpt_path: Path):
        weight_file, meta = resolve_ckpt_files(Path(ckpt_path))
        if meta is not None:
            if meta.get("rank", self.rank) != self.rank:
                raise ValueError(f"Checkpoint rank mismatch: {meta.get('rank')} != {self.rank}")
            expected_sha = meta.get("weights_sha256")
            if expected_sha and _sha(weight_file) != expected_sha:
                raise ValueError(f"Checkpoint SHA-256 mismatch for {weight_file}")
        values = load_file(str(weight_file), device="cpu")
        if set(values) != set(self.parameters):
            raise ValueError("Checkpoint parameter keys do not match model adapter targets")
        with torch.no_grad():
            for key, param in self.parameters.items():
                tensor = values[key]
                if tensor.shape != param.shape or not torch.isfinite(tensor).all():
                    raise ValueError(f"Invalid tensor shape or non-finite values in checkpoint: {key}")
                param.copy_(tensor.to(device=param.device, dtype=param.dtype))
        self.activate()


def build_d2r_model(
    *,
    base_path: Path,
    ckpt_path: Path,
    larry_path: Path | None = None,
    rank: int = 128,
    alpha: float = 128.0,
    larry_strength: float = 1.0,
    device: str | torch.device = "cuda:0",
    seed: int = 42,
) -> Design2RealRuntime:
    selected = torch.device(device)
    torch.cuda.set_device(selected)
    init_sequence_parallel(1)

    compile_options = {"max_autotune": False, "triton.cudagraphs": False}
    h3_backend._compiled_training_flex_attention = torch.compile(
        h3_backend._training_flex_attention, backend="inductor", fullgraph=True, dynamic=True, options=compile_options
    )
    h3_backend._compiled_validation_flex_attention = torch.compile(
        h3_backend._validation_flex_attention, backend="inductor", fullgraph=True, dynamic=True, options=compile_options
    )
    install_torch26_flex_backward_workaround()

    torch.manual_seed(int(seed))
    torch.cuda.manual_seed_all(int(seed))
    verify_base_family(Path(base_path))

    cfg = {
        "checkpoint_path": str(base_path),
        "transformer_subfolder": "transformer",
        "torch_dtype": "bfloat16",
        "transformer_device_map": None,
        "attention_backend": "flash",
        "local_files_only": True,
    }
    modules = load_transformer(cfg, device=selected)
    transformer = modules.transformer
    transformer.requires_grad_(False)

    targets = layout_targets(transformer, expected_blocks=50)
    peft_model = peft.get_peft_model(
        transformer,
        peft.LoraConfig(r=rank, lora_alpha=alpha, target_modules=list(targets), lora_dropout=0.0, bias="none"),
        adapter_name=UNIFIED_NAME,
        autocast_adapter_dtype=False,
    )
    parameters = _parameters_for(peft_model, UNIFIED_NAME)
    for p in parameters.values():
        p.data = p.data.to(dtype=torch.bfloat16)

    larry_receipt = None
    if larry_path is not None:
        _, larry_receipt = inject_larry(SimpleNamespace(model=peft_model), Path(larry_path))

    binding = install_binding_adapter(peft_model)
    for k, p in binding.named_parameters():
        parameters["binding_adapter." + k] = p

    rt = Design2RealRuntime(
        model=peft_model,
        parameters=parameters,
        targets=targets,
        rank=rank,
        alpha=alpha,
        larry_receipt=larry_receipt,
    )
    rt.load_checkpoint(Path(ckpt_path))
    rt.set_scales(unified_alpha=alpha, larry_strength=larry_strength if larry_receipt is not None else None)
    rt.model.eval()
    torch.cuda.empty_cache()
    return rt
