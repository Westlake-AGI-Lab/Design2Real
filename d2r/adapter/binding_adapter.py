"""Learn a local reference read on top of unchanged native joint conditioning.

References still enter the original all-ref Qwen presentation, native joint
token refiner, VAE slots and main trunk. This side path additionally lets each
object's current target ROI attend its own fine-grained native source tokens.
It provides no guarantee that the unchanged native paths cannot spread refs.

Sources are gathered from the packed hidden state before the first main block:
the caller supplies exact native Qwen vision-pad and VAE foreground row IDs.
No full packed snapshot, pooling, image resizing, or extra Qwen call is used.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import wraps
import math
from typing import Sequence

import torch
from torch import nn
from torch.nn import functional as F

SCHEMA = "design2real.binding-adapter.v1"
MODULE_NAME = "object_binding_adapter"


@dataclass(frozen=True)
class BindingObject:
    label: int
    source_rows: torch.Tensor
    target_rows: torch.Tensor
    weights: torch.Tensor | None = None


@dataclass(frozen=True)
class BindingPlan:
    sequence_length: int
    target_start: int
    target_rows: int
    first_target_rows: int
    objects: tuple[BindingObject, ...]


@dataclass
class BindingState:
    plan: BindingPlan
    enabled: bool
    strength: float = 1.
    prepared: tuple | None = None
    capture_calls: int = 0
    injection_calls: dict = field(default_factory=dict)
    checkpoint_calls: int = 0
    captured_source_rows: int = 0


def _integer_rows(rows, name):
    value = torch.as_tensor(rows).detach().cpu()
    if value.ndim != 1 or value.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"{name} must be a one-dimensional integer row vector")
    value = value.to(torch.int64)
    if len(value) and (value.min() < 0 or torch.any(value[1:] <= value[:-1])):
        raise ValueError(f"{name} must be sorted, unique, nonnegative row IDs")
    return value.contiguous().clone()


def validate_binding_plan(plan, *, max_objects=8):
    if not isinstance(plan, BindingPlan):
        raise ValueError("An explicit BindingPlan is required")
    if (any(type(x) is not int for x in (plan.sequence_length, plan.target_start,
            plan.target_rows, plan.first_target_rows)) or plan.sequence_length < 1
            or plan.target_start < 0 or plan.target_rows < 1
            or not 1 <= plan.first_target_rows <= plan.target_rows
            or plan.target_start + plan.target_rows > plan.sequence_length):
        raise ValueError("Invalid packed target/first-latent geometry")
    if len(plan.objects) > max_objects or len({obj.label for obj in plan.objects}) != len(plan.objects):
        raise ValueError("Distinct object bindings must fit the configured capacity")
    checked, used_sources = [], set()
    for obj in plan.objects:
        if type(obj.label) is not int or obj.label < 0:
            raise ValueError("Binding object label must be a nonnegative integer")
        source = _integer_rows(obj.source_rows, "source_rows")
        target = _integer_rows(obj.target_rows, "target_rows")
        if not len(source) or int(source[-1]) >= plan.sequence_length:
            raise ValueError("Reference source rows must be nonempty and in bounds")
        in_target = (source >= plan.target_start) & (source < plan.target_start + plan.target_rows)
        if in_target.any():
            raise ValueError("Reference source rows must never read target/GT video tokens")
        if used_sources.intersection(source.tolist()):
            raise ValueError("Different object bindings cannot share the same packed reference source rows")
        used_sources.update(source.tolist())
        if len(target) and (int(target[0]) < plan.target_start + plan.first_target_rows
                or int(target[-1]) >= plan.target_start + plan.target_rows):
            raise ValueError("Binding queries must stay inside non-first-latent target ROI")
        weights = torch.ones(len(target), dtype=torch.float32) if obj.weights is None else torch.as_tensor(obj.weights).detach().cpu()
        if (weights.ndim != 1 or len(weights) != len(target) or not weights.is_floating_point()
                or not torch.isfinite(weights).all() or torch.any(weights <= 0) or torch.any(weights > 1)):
            raise ValueError("ROI weights must be finite fractions in (0,1] matching target rows")
        checked.append(BindingObject(obj.label, source, target, weights.contiguous().clone()))
    return BindingPlan(plan.sequence_length, plan.target_start, plan.target_rows,
                       plan.first_target_rows, tuple(checked))


class _BindingLayer(nn.Module):
    def __init__(self, hidden_dim, inner_dim, heads):
        super().__init__()
        self.hidden_dim, self.inner_dim, self.heads = hidden_dim, inner_dim, heads
        self.to_q = nn.Linear(hidden_dim, inner_dim, bias=False)
        self.to_k = nn.Linear(hidden_dim, inner_dim, bias=False)
        self.to_v = nn.Linear(hidden_dim, inner_dim, bias=False)
        self.to_out = nn.Linear(inner_dim, hidden_dim, bias=False)
        nn.init.zeros_(self.to_out.weight)

    def forward(self, query, source):
        # Token-local normalization; keep all native source tokens as separate
        # KV entries. Both Qwen pads and VAE foreground rows may be supplied.
        query = F.rms_norm(query, (self.hidden_dim,), eps=1e-5)
        source = F.rms_norm(source, (self.hidden_dim,), eps=1e-5)
        def heads(value):
            return value.unflatten(-1, (self.heads, self.inner_dim // self.heads)).transpose(1, 2)
        q, k, v = heads(self.to_q(query)), heads(self.to_k(source)), heads(self.to_v(source))
        output = F.scaled_dot_product_attention(q, k, v, dropout_p=0., is_causal=False)
        output = output.transpose(1, 2).flatten(-2)
        return self.to_out(output)


class BindingAdapter(nn.Module):
    def __init__(self, *, hidden_dim=5376, inner_dim=256, heads=4, layer_indices=(8,24,40)):
        super().__init__()
        if (hidden_dim < 1 or inner_dim < 1 or heads < 1 or inner_dim % heads
                or not layer_indices or tuple(sorted(set(layer_indices))) != tuple(layer_indices)):
            raise ValueError("Invalid binding dimensions/heads/ordered unique layer indices")
        self.hidden_dim, self.inner_dim, self.heads = hidden_dim, inner_dim, heads
        self.layer_indices = tuple(layer_indices)
        self.layers = nn.ModuleDict({str(i): _BindingLayer(hidden_dim,inner_dim,heads) for i in self.layer_indices})
        self.runtime_strength = 1.
        self.runtime_enabled = False
        self._binding_context = ContextVar(f"native_binding_{id(self)}", default=None)

    def manifest(self):
        return dict(schema=SCHEMA, hidden_dim=self.hidden_dim, inner_dim=self.inner_dim,
            heads=self.heads, layer_indices=list(self.layer_indices), zero_based_layer_indices=True,
            parameters=sum(p.numel() for p in self.parameters()), output_zero_initialized=True,
            source_snapshot="before_first_native_main_block", source_snapshot_detached=True,
            native_joint_qwen_unchanged=True, native_joint_refiner_unchanged=True,
            native_reference_attention_unchanged=True, native_ref_spacetime_gated=False,
            local_reader_used_in_recipe=False, retained_for_checkpoint_compatibility=True,
            strict_appearance_isolation=False)

    def capture(self, hidden, state):
        if hidden.ndim != 3 or tuple(hidden.shape[:2]) != (1,state.plan.sequence_length) or hidden.shape[2] != self.hidden_dim:
            raise ValueError("Packed source snapshot geometry differs from the BindingPlan")
        state.capture_calls += 1
        if state.prepared is not None:
            return  # checkpoint replay uses the exact same immutable banks
        mass = torch.zeros(state.plan.sequence_length, device=hidden.device, dtype=torch.float32)
        objects = []
        for obj in state.plan.objects:
            source_rows = obj.source_rows.to(device=hidden.device)
            target_rows = obj.target_rows.to(device=hidden.device)
            weights = obj.weights.to(device=hidden.device, dtype=torch.float32)
            source = hidden.index_select(1, source_rows).detach()
            mass.index_add_(0,target_rows,weights)
            objects.append((obj.label, target_rows, weights, source))
        state.prepared = tuple((label, rows, weights / mass.index_select(0,rows).clamp_min(1.), source)
            for label,rows,weights,source in objects)
        state.captured_source_rows = sum(source.shape[1] for _,_,_,source in state.prepared)

    def inject(self, layer_index, hidden, prepared, *, strength=1.):
        layer = self.layers[str(layer_index)]
        active = [item for item in prepared if item[1].numel()]
        if not active or strength == 0:
            # Every adapter parameter participates even on a no-ref rank, with
            # a zero gradient. Required by DDP(find_unused_parameters=False).
            zero = sum((p.reshape(-1)[0] * 0 for p in layer.parameters()), hidden.new_zeros(()))
            return hidden + zero.to(hidden.dtype)
        rows_all, values_all = [], []
        for _label, rows, weights, source in active:
            query = hidden.index_select(1,rows)
            update = layer(query,source.to(dtype=hidden.dtype))
            rows_all.append(rows)
            values_all.append(update * (weights * strength).to(dtype=update.dtype)[None,:,None])
        return hidden.index_add(1, torch.cat(rows_all), torch.cat(values_all,dim=1))


def _base(model):
    from torch.nn.parallel import DistributedDataParallel
    result = model.module if isinstance(model,DistributedDataParallel) else model
    return result.get_base_model() if hasattr(result,"get_base_model") else result


def _wrap_checkpoint(base, adapter):
    original = getattr(base,"_gradient_checkpointing_func",None)
    if original is None or getattr(original,"_binding_adapter_owner",None) == id(adapter):
        return
    @wraps(original)
    def checkpoint_with_binding(function,*args,**kwargs):
        state = adapter._binding_context.get()
        if state is None:
            return original(function,*args,**kwargs)
        state.checkpoint_calls += 1
        def captured(*inner_args,**inner_kwargs):
            token = adapter._binding_context.set(state)
            try:
                return function(*inner_args,**inner_kwargs)
            finally:
                adapter._binding_context.reset(token)
        return original(captured,*args,**kwargs)
    checkpoint_with_binding._binding_adapter_owner = id(adapter)
    base._gradient_checkpointing_func = checkpoint_with_binding


def install_binding_adapter(model, *, layer_indices=(8,24,40), hidden_dim=5376, inner_dim=256, heads=4):
    """Register a real trainable submodule before optimizer/DDP construction.

    Main block indices are zero-based. Hooks persist but are inert without an
    active ``use_binding_adapter`` context. Checkpoint closures explicitly
    retain that forward's state for backward after the context has exited.
    """
    base = _base(model)
    blocks = getattr(base,"transformer_blocks",None)
    if blocks is None or any(type(i) is not int or i < 0 or i >= len(blocks) for i in layer_indices):
        raise ValueError("Binding layers must index actual native main transformer blocks")
    if hasattr(base,MODULE_NAME):
        adapter = getattr(base,MODULE_NAME)
        if not isinstance(adapter,BindingAdapter) or (adapter.hidden_dim,adapter.inner_dim,adapter.heads,adapter.layer_indices) != (hidden_dim,inner_dim,heads,tuple(layer_indices)):
            raise ValueError("An incompatible binding adapter is already installed")
        _wrap_checkpoint(base,adapter)
        return adapter
    adapter = BindingAdapter(hidden_dim=hidden_dim,inner_dim=inner_dim,heads=heads,layer_indices=layer_indices)
    parameter = next(blocks[0].parameters())
    adapter.to(device=parameter.device,dtype=parameter.dtype)
    base.add_module(MODULE_NAME,adapter)
    def capture_hook(_module,args):
        state = adapter._binding_context.get()
        if state is not None and state.enabled:
            adapter.capture(args[0],state)
    blocks[0].register_forward_pre_hook(capture_hook)
    for index in adapter.layer_indices:
        def inject_hook(_module,_args,output,index=index):
            state = adapter._binding_context.get()
            if state is None:
                return output
            if not isinstance(output,torch.Tensor):
                raise ValueError("Native main block must return a packed tensor")
            state.injection_calls[index] = state.injection_calls.get(index,0)+1
            if state.enabled and state.prepared is None:
                raise RuntimeError("Binding source snapshot was not captured before injection")
            return adapter.inject(index,output,state.prepared if state.enabled else (),strength=state.strength)
        blocks[index].register_forward_hook(inject_hook)
    _wrap_checkpoint(base,adapter)
    return adapter


@contextmanager
def use_binding_adapter(model, plan: BindingPlan, *, enabled=True):
    """Activate one immutable case; native conditioning is always untouched."""
    base = _base(model)
    adapter = getattr(base,MODULE_NAME,None)
    if not isinstance(adapter,BindingAdapter):
        raise ValueError("Install the binding adapter before using a BindingPlan")
    if adapter._binding_context.get() is not None:
        raise ValueError("Binding contexts on the same model cannot be nested")
    plan = validate_binding_plan(plan)
    _wrap_checkpoint(base,adapter)
    strength = float(getattr(adapter,"runtime_strength",1.))
    if not math.isfinite(strength) or strength < 0:
        raise ValueError("Runtime binding strength must be finite and nonnegative")
    # Retain this forward's strength in its checkpoint state, not a mutable
    # module attribute which could change before backward recomputation.
    state = BindingState(plan,bool(enabled) and bool(getattr(adapter,"runtime_enabled",True)) and strength > 0,
                         strength=strength)
    token = adapter._binding_context.set(state)
    try:
        yield state
    finally:
        adapter._binding_context.reset(token)
